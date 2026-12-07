/*
  This file is part of MADNESS.

  Copyright (C) 2007,2010 Oak Ridge National Laboratory

  This program is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program; if not, write to the Free Software
  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307 USA

  For more information please contact:

  Robert J. Harrison
  Oak Ridge National Laboratory
  One Bethel Valley Road
  P.O. Box 2008, MS-6367

  email: harrisonrj@ornl.gov
  tel:   865-241-3937
  fax:   865-572-0680
*/

/// \file device/bsh_resident.cc
/// \brief The device-resident BSH residual (see bsh.cc for SCF::apply_bsh_mrattg).

#include <algorithm>
#include <optional>
#include "common.h"

namespace madness {

/// BSH residual on the device: with fockp the Fock matrix minus eps on the diagonal,
///   rneg = G(-2 (Vpsi - psi fockp)) - psi,   rnorm_i = ||rneg_i||
/// i.e., the negative of the residual r = psi - new psi. psi is kept, Vpsi is consumed.
///
/// The orbitals are processed in tiles, one graph each, which bounds the device memory of the
/// convolution. A tile is a part of every group of the orbitals (as many parts of each group as
/// there are tiles), so that it is in the groups of the orbitals, smaller: the transforms select
/// its parts within each group, without communication. A part is every ntiles-th orbital of the
/// group (device_spread_tiles: a tile of neighboring localized orbitals would lie on a few devices)
/// or a contiguous range. A tile computes
///   Vpsi'_t = -2 Vpsi_t + 2 psi fockp(:, t),   rneg_t = G_t(Vpsi'_t) - psi_t
/// with Vpsi_t, psi_t selected by 0/1 matrices, and places rneg_t into rneg (a transform to the N
/// functions, the others empty, summed with the tiles so far).
///
/// A Fock matrix that couples orbitals of different groups (localized orbitals) cannot be applied
/// per group in the tiles: then Vpsi' = -2 Vpsi + 2 psi fockp is formed first for all orbitals, by
/// a transform across the groups, into Vpsi (which is consumed anyway), and the tiles select it.
/// the BSH tiles per graph by default (see device_bsh_residual; MRA_TTG_BSH_OVERLAP overrides it,
/// 1: one graph per tile). water20 HF at k=8, one A100, 6 tiles (s for the two k=8 BSH steps):
/// one graph per tile 7.8-10.5 / 11.9-12.4, 3 per graph 8.0 / 11.7, all 6 in one 7.3 / 11.1 (the
/// GPU 79% busy instead of 72%, the convolution kernels 8.5 s of 11.7), none evicting.
static constexpr long bsh_overlap_tiles = 8;

DeviceFunctions device_bsh_residual(World& world, DeviceFunctions& psi, DeviceFunctions& Vpsi,
                                    const Tensor<double>& fockp, const tensorT& eps,
                                    const CalculationParameters& param, std::vector<double>& rnorm,
                                    DeviceOperatorCache* cache, std::size_t tile) {
    const long N = long(psi.size());
    // in the orbitals' groups: each group is computed by its processes
    const DeviceLayout L = layout_of(psi);
    MADNESS_CHECK_THROW(same_groups(*L, *layout_of(Vpsi)), "device_bsh_residual: psi and Vpsi in different groups");
    const mra::FunctionGroup nb = L->num_groups();
    const auto off = [&](mra::FunctionGroup b) { return long(L->offset(b)); };
    const auto size = [&](mra::FunctionGroup b) { return long(L->group_size(b)); };
    bool coupled = false;   // whether fockp couples orbitals of different groups
    for (mra::FunctionGroup b = 0; b < nb && !coupled; ++b)
        for (long i = 0; i < N && !coupled; ++i) {
            if (i >= off(b) && i < off(b) + size(b)) continue;
            for (long j = off(b); j < off(b) + size(b) && !coupled; ++j) coupled = (fockp(i, j) != 0.0);
        }
    if (coupled) {
        // [ttg: transform across the groups + gaxpy] Vpsi' = -2 Vpsi + 2 psi fockp, into Vpsi
        DeviceGraph g(world, "bsh_fock_psi");
        auto p = g.feed(psi, true);
        auto v = g.feed(Vpsi, false);
        auto fp = g.transform(p, 2.0 * fockp, 0.0, "fock_psi");
        g.store(g.gaxpy(-2.0, v, 1.0, fp, 0.0), Vpsi);
        g.execute();
    }
    const double thresh = FunctionDefaults<3>::get_thresh();
    std::vector<poperatorT> ops = SCF::make_bsh_operators(world, eps, param);

    if (tile == device_bsh_auto_tile) tile = device_bsh_tile(world, Vpsi);
    const long ntiles = device_num_tiles(*L, tile);

    DeviceOperatorCache local_cache;
    if (!cache) cache = &local_cache;
    if (ntiles > 1) {
        // the term tables of all orbitals' operators, which every tile's operator then finds its
        // terms in (made here, as each tile's operators alone would replace them with their own)
        mra::GaussianConvolutionOperator<double, 3> all(ops, cache->bsh_tables);
        cache->bsh_tables = all.term_tables();
    }

    const bool spread = device_spread_tiles();
    DeviceFunctions r;
    rnorm.assign(N, 0.0);

    // Tiles per graph (MRA_TTG_BSH_OVERLAP, default bsh_overlap_tiles), with the orbitals in one
    // group: within a graph, tile t forms Vpsi'_t (the Fock transform of psi, then the convolution)
    // once tile t-1 is complete. So the convolutions run back to back, without graph boundaries
    // between the tiles, and only one is in flight. The tile's functions are taken from Vpsi and
    // psi, and its residual placed into r, by index (DeviceGraph::gaxpy_indexed) instead of by
    // transforms with 0/1 matrices.
    const long per_graph = std::max(1L, [] {
        const char* v = std::getenv("MRA_TTG_BSH_OVERLAP");
        return v ? std::atol(v) : bsh_overlap_tiles;
    }());
    if (nb == 1 && ntiles > 1 && per_graph > 1) {
        for (long t0 = 0; t0 < ntiles; t0 += per_graph) {
            const long t1 = std::min(ntiles, t0 + per_graph);
            DeviceGraph g(world, "bsh_residual");
            auto p = g.feed(psi, true);
            auto v = g.feed(Vpsi, t1 < ntiles);   // consumed by the last graph
            std::vector<DeviceTile> tiles;
            std::vector<DeviceGraph::Result> done;   // the norms of the residual of each tile so far
            // U applied to f, once the tile `lag` tiles before this one is complete
            const auto after = [&](DeviceGraph::Functions f, const Tensor<double>& U, long lag, const char* name) {
                const long i = long(done.size()) - lag;
                if (i < 0) return g.transform(f, U, 0.0, name);
                auto m = g.decide(done[i], [U](const Tensor<double>&) { return U; });
                return g.transform(f, m, std::size_t(U.dim(1)), 0.0);
            };
            // the tiles' residuals placed into the N functions and summed, with r of the graphs so far
            std::optional<DeviceGraph::Functions> acc;
            if (r.size() != 0) acc = g.feed(r, false);
            std::optional<std::pair<DeviceGraph::Functions, std::vector<long>>> first;   // a tile not placed yet
            for (long t = t0; t < t1; ++t) {
                tiles.push_back(device_tile(L, ntiles, t, spread));
                const DeviceTile& T = tiles.back();
                const std::vector<long>& orb = T.orb[0];   // tile function j is orbital orb[j]
                const long nt = long(orb.size());
                Tensor<double> F(N, nt);
                std::vector<poperatorT> tops;
                std::vector<long> id(nt), place(N, -1);
                for (long j = 0; j < nt; ++j) {
                    for (long i = 0; i < N; ++i) F(i, j) = 2.0 * fockp(i, orb[j]);
                    tops.push_back(ops[orb[j]]);
                    id[j] = j;
                    place[orb[j]] = j;
                }
                // Vpsi'_t = -2 Vpsi_t + 2 psi fockp(:, t), or Vpsi_t when Vpsi already holds it
                auto vp = coupled ? after(v, T.select[0], 1, "Vpsi_tile")
                                  : g.gaxpy_indexed(-2.0, v, orb, 1.0, after(p, F, 1, "fock_psi"), id, "Vpsi_tile");
                auto conv = g.convolution(tops, vp, thresh, cache);
                // -r = new psi - psi (see below)
                DeviceGraph::Result rt_norms;
                auto rt = g.gaxpy_indexed(1.0, conv, id, -1.0, p, orb, "residual", &rt_norms);
                done.push_back(rt_norms);
                if (acc) {
                    std::vector<long> all(N);
                    for (long i = 0; i < N; ++i) all[i] = i;
                    acc = g.gaxpy_indexed(1.0, *acc, all, 1.0, rt, place, "place_r");
                } else if (first) {
                    acc = g.gaxpy_indexed(1.0, first->first, first->second, 1.0, rt, place, "place_r");
                    first.reset();
                } else {
                    first.emplace(rt, place);
                }
            }
            if (first) {   // a single tile and no r so far (not reached: the first graph has two or more)
                std::vector<std::pair<DeviceGraph::Functions, std::function<int(int)>>> parts;
                parts.emplace_back(g.transform(first->first, tiles.back().place, L, 0.0, "place_r"), [](int b) { return b; });
                acc = g.sum_into(parts, L, "r");
            }
            g.store(*acc, r);
            g.execute();
            for (std::size_t k = 0; k < tiles.size(); ++k) {
                const Tensor<double> n = g.get(done[k]);
                for (long j = 0; j < long(tiles[k].orb[0].size()); ++j) rnorm[tiles[k].orb[0][j]] = n(tiles[k].index(0, j));
            }
        }
        check_device_tree(r, "device_bsh_residual");
        return r;
    }

    for (long t = 0; t < ntiles; ++t) {
        const bool last = (t == ntiles - 1);
        const DeviceTile T = device_tile(L, ntiles, t, spread);
        const auto& orb = T.orb;
        const DeviceLayout& LT = T.layout;
        const auto& Sel = T.select;
        const auto& Place = T.place;
        std::vector<Tensor<double>> F(nb);
        std::vector<poperatorT> tops;
        for (mra::FunctionGroup b = 0; b < nb; ++b) {
            const long nt = long(orb[b].size());
            F[b] = Tensor<double>(size(b), nt);
            for (long i = 0; i < size(b); ++i)
                for (long j = 0; j < nt; ++j) F[b](i, j) = 2.0 * fockp(off(b) + i, orb[b][j]);
            for (long j = 0; j < nt; ++j) tops.push_back(ops[orb[b][j]]);   // in the order of the tile's functions
        }

        DeviceGraph g(world, "bsh_residual");
        auto p = g.feed(psi, true);
        auto v = g.feed(Vpsi, !last);   // consumed by the last tile
        // [ttg: transform (+ transform) + gaxpy] Vpsi'_t = -2 Vpsi_t + 2 psi fockp(:, t)
        auto vt = (ntiles == 1) ? v : g.transform(v, Sel, LT, 0.0, "Vpsi_tile");
        auto vp = coupled ? vt : g.gaxpy(-2.0, vt, 1.0, g.transform(p, F, LT, 0.0, "fock_psi"), 0.0);
        // [ttg: nonstandard + convolution + compress/truncate] one BSH operator per orbital
        auto conv = g.convolution(tops, vp, thresh, cache);
        // -r = new psi - psi. Not psi - new psi: gaxpy forwards an operand with scalar 1 unchanged
        // where the other one is empty, which would hand a kept psi node to the store of r (see
        // mra::FunctionVector)
        auto pt = (ntiles == 1) ? p : g.transform(p, Sel, LT, 0.0, "psi_tile");
        auto rt = g.gaxpy(1.0, conv, -1.0, pt, 0.0);
        auto norms = g.norms(rt);
        if (ntiles == 1) {
            g.store(rt, r);
        } else {
            // [ttg: transform + sum] placed into the N functions, added to the tiles so far
            std::vector<std::pair<DeviceGraph::Functions, std::function<int(int)>>> parts;
            parts.emplace_back(g.transform(rt, Place, L, 0.0, "place_r"), [](int b) { return b; });
            if (r.size() != 0) parts.emplace_back(g.feed(r, false), [](int b) { return b; });
            g.store(g.sum_into(parts, L, "r"), r);
        }
        g.execute();
        const Tensor<double> n = g.get(norms);   // per group, at its offset in the tile
        for (mra::FunctionGroup b = 0; b < nb; ++b)
            for (long j = 0; j < long(orb[b].size()); ++j) rnorm[orb[b][j]] = n(T.index(b, j));
    }
    check_device_tree(r, "device_bsh_residual");
    return r;
}

} // namespace madness
