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

/// \file device/potential.cc
/// \brief Local potential times the orbitals, and the density, on MRA-TTG.

#include "graph_impl.h"
#include <mutex>

namespace madness {

/// Vpsi_i = v psi_i for one (host) function v, compressed and truncated with tol unless tol == 0;
/// psi is kept, Vpsi receives the result
void device_apply_local_potential(World& world, const functionT& v, DeviceFunctions& psi,
                                  DeviceFunctions& Vpsi, double tol) {
    DeviceGraph g(world, "local_potential");
    g.store(g.apply_local_potential(v, g.feed(psi, true), tol), Vpsi);
    g.execute();
}

/// Vpsi = (vlocal + vxc) psi - hf_coeff K psi and pe = <Vpsi_i|psi_j>, in tiles of the orbitals
/// (see scf_device.h). A tile t computes, from psi_t and K psi_t selected by 0/1 matrices,
///   Vpsi_t = v psi_t - hf_coeff K psi_t,   pe(t, :) = <Vpsi_t|psi>,   kx_t = diag <K psi_t|psi_t>
/// and places Vpsi_t into Vpsi (a transform to the N functions, the others empty, summed with the
/// tiles so far). The products v psi_t are made, and truncated, one tile at a time.
Tensor<double> device_potential(World& world, DeviceFunctions& psi, DeviceFunctions& vlocal,
                                const functionT& vxc, DeviceFunctions& Kpsi, double hf_coeff, double vtol,
                                DeviceFunctions& Vpsi, std::vector<double>& kx, std::size_t tile,
                                double min_nodes_per_orbital) {
    const long N = long(psi.size());
    const DeviceLayout L = layout_of(psi);
    const bool hf = hf_coeff != 0.0;
    if (hf) MADNESS_CHECK_THROW(same_groups(*L, *layout_of(Kpsi)), "device_potential: psi and K psi in different groups");
    const double thresh = FunctionDefaults<3>::get_thresh();
    if (tile == device_vpsi_auto_tile) tile = device_vpsi_tile(world, psi, min_nodes_per_orbital);
    const long ntiles = device_num_tiles(*L, tile);
    const bool spread = device_spread_tiles();

    Tensor<double> pe(N, N);
    kx.assign(hf ? N : 0, 0.0);
    for (long t = 0; t < ntiles; ++t) {
        const bool last = (t == ntiles - 1);
        const DeviceTile T = device_tile(L, ntiles, t, spread);
        DeviceGraph g(world, "vpsi_pe");
        auto p = g.feed(psi, true);
        auto pt = (ntiles == 1) ? p : g.transform(p, T.select, T.layout, 0.0, "psi_tile");
        // [ttg: gaxpy + truncate] v = vlocal + vxc, truncated (vlocal already is); consumed by the last tile
        auto v = g.feed(vlocal, !last);
        if (vxc.is_initialized()) v = g.gaxpy(1.0, v, 1.0, g.load(vxc), thresh);
        // [ttg: norm trees + multiply_compressed (screened) + compress (+ transform + gaxpy) + truncate]
        // as apply_potential: Vpsi = mul_sparse(v, psi, vtol) - c K psi, truncated once
        auto vt = g.apply_local_potential(v, pt, hf ? 0.0 : thresh, vtol);
        DeviceGraph::Result kx_r;
        if (hf) {
            auto k = g.feed(Kpsi, !last);
            auto kt = (ntiles == 1) ? k : g.transform(k, T.select, T.layout, 0.0, "Kpsi_tile");
            // the diagonal of <K psi_t|psi_t> (matrix_inner, not inner: the reductions of a
            // graph share one batch group, whose instances must have the same parameters)
            kx_r = g.matrix_inner(kt, pt);
            vt = g.gaxpy(1.0, vt, -hf_coeff, kt, thresh);
        }
        // [ttg: matrix_inner] the rows of the tile
        auto pe_r = g.matrix_inner(vt, p);
        if (ntiles == 1) {
            g.store(vt, Vpsi);
        } else {
            // [ttg: transform + sum] placed into the N functions, added to the tiles so far
            std::vector<std::pair<DeviceGraph::Functions, std::function<int(int)>>> parts;
            parts.emplace_back(g.transform(vt, T.place, L, 0.0, "place_Vpsi"), [](int b) { return b; });
            if (Vpsi.size() != 0) parts.emplace_back(g.feed(Vpsi, false), [](int b) { return b; });
            g.store(g.sum_into(parts, L, "Vpsi"), Vpsi);
        }
        g.execute();
        // per group, at its offset in the tile
        const Tensor<double> pe_t = g.get(pe_r);
        const Tensor<double> kx_t = hf ? g.get(kx_r) : Tensor<double>();
        for (mra::FunctionGroup b = 0; b < L->num_groups(); ++b)
            for (long j = 0; j < long(T.orb[b].size()); ++j) {
                const long i = T.orb[b][j], it = T.index(b, j);
                for (long l = 0; l < N; ++l) pe(i, l) = pe_t(it, l);
                if (hf) kx[i] = kx_t(it, it);
            }
    }
    check_device_tree(Vpsi, "device_potential");
    return pe;
}

/// sum_i occ_i psi_i^2 (cf. SCF::make_density), compressed: one function, on all processes.
/// With the orbitals in several groups, each group's processes forms its partial density
/// sum_{i in b} occ_i psi_i^2, and the partial densities are summed into one function (one
/// function's worth of nodes moving from each group).
DeviceGraph::Functions DeviceGraph::density(Functions psi, const tensorT& occ) {
    using T = double;
    auto& g = pimpl->g;
    const mra::size_type N = psi.size;
    MADNESS_CHECK_THROW(occ.size() >= long(N), "DeviceGraph::density: an occupation for every function");
    const DeviceLayout layout = pimpl->get(psi).layout;
    const mra::FunctionGroup nb = layout->num_groups();
    auto fns = make_mrattg_functionset(layout);
    NodeEdge sq_c_e, rho_e;
    RecEdge sq_e;
    // squared straight from the compressed orbitals, without reconstructing them
    g.add(mra::make_square_compressed<T, 3>(pimpl->domain(), fns, g.functiondata, g.K, pimpl->get(psi).compressed,
                                            sq_e, "psi^2", device_procmap(fns), device_devicemap(fns)));
    g.add(device_ops::make_compress(fns, g.K, false, g.functiondata, sq_e, sq_c_e, "compress_psi^2"));
    // the occupations as one column per group: block-diagonal in the groups, one function each
    Tensor<double> w(static_cast<long>(N), static_cast<long>(nb));
    for (mra::FunctionGroup b = 0; b < nb; ++b)
        for (mra::size_type l = 0; l < layout->group_size(b); ++l) w(layout->global_index(b, l), b) = occ[layout->global_index(b, l)];
    const DeviceLayout parts = std::make_shared<const mra::FunctionGroupLayout>(
                                 std::vector<mra::size_type>(nb, 1), layout->procs());
    auto fns_parts = make_mrattg_functionset(parts);
    // on the maps of fns_parts: the groups of fns
    g.add(device_ops::make_transform(fns, fns_parts, g.K, device_matrix(w), sq_c_e, rho_e, "sum_occ"));
    if (nb == 1) return pimpl->add_functions(rho_e, one_group(1));
    // the partial densities summed into one function on all processes
    const DeviceLayout one = one_group(1);
    NodeEdge sum = pimpl->add_sum_into({{rho_e, parts, [](mra::FunctionGroup) { return 0; }}}, one, "rho-sum");
    return pimpl->add_functions(sum, one);
}

/// sum_i occ_i psi_i^2 (cf. SCF::make_density), compressed, with the process map of `like`; psi is kept
functionT device_density(World& world, DeviceFunctions& psi, const tensorT& occ, const functionT& like) {
    DeviceGraph g(world, "density");
    functionT rho;
    g.store(g.density(g.feed(psi, true), occ), rho, like);
    g.execute();
    return rho;
}

} // namespace madness
