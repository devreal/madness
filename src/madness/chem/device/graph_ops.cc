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

/// \file device/graph_ops.cc
/// \brief DeviceGraph operations producing functions: local potential, transform, concat.

#include "graph_impl.h"

namespace madness {

DeviceGraph::Functions DeviceGraph::load(const functionT& f) {
    auto& g = pimpl->g;
    pimpl->keepalive.push_back({f});   // the loader refers to it until the graph has run
    NodeEdge e;
    load_compressed_mrattg(pimpl->keepalive.back(), make_mrattg_functionset(1), g.K, g.functiondata, g.control, e,
                           g.tts, "host");
    return pimpl->add_functions(e, 1);
}

void DeviceGraph::store(Functions f, functionT& out, const functionT& like) {
    MADNESS_CHECK_THROW(f.size == 1, "DeviceGraph::store: one function can be stored to the host");
    pimpl->host_out.emplace_back(1);
    vecfuncT& v = pimpl->host_out.back();
    v[0].set_impl(like, false);
    pimpl->g.add(device_ops::make_vmra_store(v, pimpl->get(f).compressed, "store_host", pimpl->get(f).layout));
    pimpl->host_targets.push_back(&out);
}

DeviceGraph::Functions DeviceGraph::gaxpy(double a, Functions x, double b, Functions y, double tol) {
    MADNESS_CHECK_THROW(x.size == y.size, "DeviceGraph::gaxpy: x and y must have the same size");
    const DeviceLayout layout = pimpl->get(x).layout;
    MADNESS_CHECK_THROW(same_groups(*layout, *pimpl->get(y).layout), "DeviceGraph::gaxpy: x and y in different groups");
    auto& g = pimpl->g;
    auto fns = make_mrattg_functionset(layout);
    NodeEdge out_e, trunc_e;
    g.add(device_ops::make_gaxpy(a, b, fns, g.K, pimpl->get(x).compressed, pimpl->get(y).compressed, out_e, "gaxpy"));
    if (tol <= 0.0) return pimpl->add_functions(out_e, layout);
    g.add(device_ops::make_truncate(fns, g.K, tol, FunctionDefaults<3>::get_truncate_mode(),
                                    FunctionDefaults<3>::get_cell_min_width(), out_e, trunc_e, "gaxpy-truncate"));
    return pimpl->add_functions(trunc_e, layout);
}

DeviceGraph::Functions DeviceGraph::gaxpy_indexed(double a, Functions x, const std::vector<long>& ix, double b,
                                                  Functions y, const std::vector<long>& iy, const std::string& name,
                                                  Result* norms) {
    MADNESS_CHECK_THROW(ix.size() == iy.size() && !ix.empty(), "DeviceGraph::gaxpy_indexed: maps of different sizes");
    const DeviceLayout x_layout = pimpl->get(x).layout, y_layout = pimpl->get(y).layout;
    MADNESS_CHECK_THROW(x_layout->num_groups() == 1 && y_layout->num_groups() == 1,
                        "DeviceGraph::gaxpy_indexed: x and y must be in one group");
    auto maps = std::make_shared<mra::GaxpyIndexMaps>();
    for (std::size_t j = 0; j < ix.size(); ++j) {
        MADNESS_CHECK_THROW(ix[j] < long(x.size) && iy[j] < long(y.size), "DeviceGraph::gaxpy_indexed: index out of range");
        maps->ia.push_back(std::int32_t(ix[j] < 0 ? -1 : ix[j]));
        maps->ib.push_back(std::int32_t(iy[j] < 0 ? -1 : iy[j]));
    }
    auto& g = pimpl->g;
    const DeviceLayout layout = one_group(ix.size());
    auto fns = make_mrattg_functionset(layout);
    static const bool fuse_env = [] {
        const char* v = std::getenv("MRA_TTG_GAXPY_FUSED_NORMS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // the squared norms of the result's nodes from the gaxpy kernel, summed up the tree
    const bool fuse = norms != nullptr && fuse_env && mra::detail::results_via_slot();
    std::optional<ttg::Edge<mra::Key<3>, std::vector<double>>> normsq_e;
    if (fuse) normsq_e.emplace(name + "-normsq");
    NodeEdge out_e;
    g.add(mra::make_gaxpy_indexed<double, 3>(a, b, make_mrattg_functionset(x_layout), make_mrattg_functionset(y_layout),
                                             fns, std::shared_ptr<const mra::GaxpyIndexMaps>(maps), g.K,
                                             pimpl->get(x).compressed, pimpl->get(y).compressed, out_e, name.c_str(),
                                             device_procmap(layout), device_devicemap(layout), true, normsq_e));
    Functions out = pimpl->add_functions(out_e, layout);
    if (norms != nullptr) {
        if (fuse) {
            Impl::Res& r = pimpl->add_result(long(ix.size()), 0);
            r.vector.emplace();
            r.layout = layout;
            g.add(mra::make_norm_reduce<double, 3>(fns, *normsq_e, *r.vector, name + "-norm", device_procmap(layout)));
            g.add(make_group_vector_sink(*r.vector, r.value, layout, "norm_sink"));
            *norms = Result{int(pimpl->results.size()) - 1};
        } else {
            *norms = this->norms(out);
        }
    }
    return out;
}

DeviceGraph::Functions DeviceGraph::combine(const std::vector<double>& c, const std::vector<Functions>& f) {
    MADNESS_CHECK_THROW(f.size() >= 2 && c.size() == f.size(), "DeviceGraph::combine: two or more sets, a coefficient each");
    auto& g = pimpl->g;
    const std::size_t N = f.front().size;
    const DeviceLayout layout = pimpl->get(f.front()).layout;
    for (const auto& x : f) {
        MADNESS_CHECK_THROW(x.size == N, "DeviceGraph::combine: the sets must have the same size");
        MADNESS_CHECK_THROW(same_groups(*layout, *pimpl->get(x).layout), "DeviceGraph::combine: the sets in different groups");
    }
    auto fns = make_mrattg_functionset(layout);
    // a chain of gaxpys, none forwarding an input node: c0 f0 + c1 f1, then + c2 f2, ...
    NodeEdge acc = pimpl->get(f.front()).compressed;
    double ca = c.front();
    for (std::size_t k = 1; k < f.size(); ++k) {
        NodeEdge out_e;
        g.add(device_ops::make_gaxpy(ca, c[k], fns, g.K, acc, pimpl->get(f[k]).compressed, out_e, "combine",
                                     /*forward=*/false));
        acc = out_e;
        ca = 1.0;
    }
    return pimpl->add_functions(acc, layout);
}

DeviceGraph::Functions DeviceGraph::apply_local_potential(const functionT& v, Functions psi, double tol,
                                                          double screen_tol) {
    return apply_local_potential(load(v), psi, tol, screen_tol);
}

DeviceGraph::Functions DeviceGraph::apply_local_potential(Functions v, Functions psi, double tol, double screen_tol) {
    MADNESS_CHECK_THROW(v.size == 1, "DeviceGraph::apply_local_potential: one potential applies to all functions");
    return multiply(v, psi, tol, "multiply", screen_tol);
}

DeviceGraph::Functions DeviceGraph::multiply(Functions a, Functions b, double tol, const std::string& name,
                                             double screen_tol, const NormSelection* a_norms,
                                             const NormSelection* b_norms) {
    using T = double;
    MADNESS_CHECK_THROW(a.size == b.size || a.size == 1, "DeviceGraph::multiply: a must have the size of b, or 1");
    const DeviceLayout layout = pimpl->get(b).layout;
    auto& g = pimpl->g;
    NodeEdge a_e = pimpl->get(a).compressed;
    DeviceLayout a_layout = pimpl->get(a).layout;
    if (a.size == b.size) {
        MADNESS_CHECK_THROW(same_groups(*a_layout, *layout), "DeviceGraph::multiply: a and b in different groups");
    } else if (layout->num_groups() > 1) {
        // the single factor, held in group 0, in every group of b: one copy per process group
        MADNESS_CHECK_THROW(a_layout->num_groups() == 1, "DeviceGraph::multiply: a single factor must be in one group");
        NodeEdge rep_e;
        g.add(mra::make_replicate<double, 3>(a_e, rep_e, layout->num_groups(), name + "-replicate",
                                             device_procmap(a_layout), device_devicemap(a_layout)));
        a_e = rep_e;
        a_layout = std::make_shared<const mra::FunctionGroupLayout>(
                     std::vector<mra::size_type>(layout->num_groups(), 1), layout->procs());
    }
    const mra::size_type N = b.size;
    auto fns = make_mrattg_functionset(layout);
    RecEdge prod_e;
    NodeEdge comp_e;
    static const bool separate_truncate = std::getenv("MRA_TTG_SEPARATE_TRUNCATE") != nullptr;
    // the screening of madness::mul_sparse (mulXXveca), MRA_TTG_MULTIPLY_SCREEN=0: none
    static const bool screen_enabled = [] {
        const char* e = std::getenv("MRA_TTG_MULTIPLY_SCREEN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    mra::MultiplyScreening<T> screening;
    if (screen_tol > 0.0 && screen_enabled) {
        screening.thresh = screen_tol * MUL_SCREENING_SAFETY;
        screening.truncate_mode = FunctionDefaults<3>::get_truncate_mode();
        screening.cell_min_width = FunctionDefaults<3>::get_cell_min_width();
    }
    if (mra::get_multiply_compressed_levels() == 2 && !(tol > 0.0 && separate_truncate) && !screening.enabled()) {
        // two levels per multiply task (MRA_TTG_MULTIPLY_LEVELS=2): the product nodes at odd
        // levels stay packed per task and the compression reads them from there
        ttg::Edge<mra::Key<3>, mra::CombinedReconstructedNode<T, 3>> packed_e(name + "-packed");
        g.add(mra::make_multiply_compressed_combined<T, 3>(pimpl->domain(), make_mrattg_functionset(a_layout), fns,
                                                           g.functiondata, g.K, a_e, pimpl->get(b).compressed,
                                                           prod_e, packed_e, name, device_procmap(layout),
                                                           device_devicemap(layout)));
        g.add(mra::make_compress_combined<T, 3>(fns, g.K, false, g.functiondata, prod_e, packed_e, comp_e,
                                                name + "-compress", device_procmap(layout), device_devicemap(layout),
                                                /*enable_truncate=*/tol > 0.0, tol,
                                                FunctionDefaults<3>::get_truncate_mode(),
                                                FunctionDefaults<3>::get_cell_min_width()));
        return pimpl->add_functions(comp_e, layout);
    }
    // the norm trees of the factors that are selections of a set with a norm tree: selected
    // from it on the host instead of computed (MRA_TTG_SHARED_NORM_TREES=0: always computed)
    static const bool shared_trees = [] {
        const char* e = std::getenv("MRA_TTG_SHARED_NORM_TREES");
        return e == nullptr || std::atoi(e) != 0;
    }();
    auto selected = [&](const NormSelection* sel, std::size_t size, const DeviceLayout& fl,
                        const std::string& suffix) -> std::optional<NormTreeEdge> {
        if (!sel || !screening.enabled() || !shared_trees) return std::nullopt;
        MADNESS_CHECK_THROW(sel->tree.id >= 0 && sel->tree.id < int(pimpl->norm_trees.size()),
                            "DeviceGraph::multiply: invalid norm tree handle");
        MADNESS_CHECK_THROW(sel->cols.size() == size, "DeviceGraph::multiply: a selection of another size");
        if (fl->num_groups() != 1) return std::nullopt;
        auto& nt = pimpl->norm_trees[sel->tree.id];
        nt.present_used = true;
        std::vector<mra::size_type> cols;
        for (long c : sel->cols) {
            MADNESS_CHECK_THROW(c >= 0 && std::size_t(c) < sel->tree.size, "DeviceGraph::multiply: selected function out of range");
            cols.push_back(mra::size_type(c));
        }
        NormTreeEdge out(name + suffix);
        g.add(device_ops::make_norm_tree_select(make_mrattg_functionset(fl), std::move(cols), nt.tree, nt.present, out,
                                                name + suffix));
        return out;
    };
    auto dn_a = selected(a_norms, a.size, a_layout, "-dnorm_a_sel");
    auto dn_b = selected(b_norms, b.size, layout, "-dnorm_b_sel");
    // multiplied in compressed form: the factors are not reconstructed for this
    g.add(mra::make_multiply_compressed<T, 3>(pimpl->domain(), make_mrattg_functionset(a_layout), fns, g.functiondata,
                                              g.K, a_e, pimpl->get(b).compressed, prod_e,
                                              name, device_procmap(layout), device_devicemap(layout), screening,
                                              dn_a, dn_b));
    add_compress(g.tts, fns, g.K, g.functiondata, prod_e, comp_e, tol, name + "-compress");
    return pimpl->add_functions(comp_e, layout);
}

DeviceGraph::Functions DeviceGraph::multiply_indexed(Functions a, const std::vector<long>& ia, Functions b,
                                                     const std::vector<long>& ib, double tol, const std::string& name,
                                                     double screen_tol, std::optional<NormTree> a_tree,
                                                     std::optional<NormTree> b_tree, std::optional<Matrix> after) {
    using T = double;
    MADNESS_CHECK_THROW(ia.size() == ib.size() && !ia.empty(), "DeviceGraph::multiply_indexed: maps of different sizes");
    const DeviceLayout a_layout = pimpl->get(a).layout, b_layout = pimpl->get(b).layout;
    MADNESS_CHECK_THROW(a_layout->num_groups() == 1 && b_layout->num_groups() == 1,
                        "DeviceGraph::multiply_indexed: a and b must be in one group");
    auto maps = std::make_shared<mra::MultiplyIndexMaps>();
    for (std::size_t p = 0; p < ia.size(); ++p) {
        MADNESS_CHECK_THROW(ia[p] >= 0 && std::size_t(ia[p]) < a.size && ib[p] >= 0 && std::size_t(ib[p]) < b.size,
                            "DeviceGraph::multiply_indexed: index out of range");
        maps->ia.push_back(mra::size_type(ia[p]));
        maps->ib.push_back(mra::size_type(ib[p]));
    }
    auto& g = pimpl->g;
    const DeviceLayout layout = one_group(ia.size());
    auto fns = make_mrattg_functionset(layout);
    static const bool screen_enabled = [] {
        const char* e = std::getenv("MRA_TTG_MULTIPLY_SCREEN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    mra::MultiplyScreening<T> screening;
    std::optional<NormTreeEdge> dn_a, dn_b;
    if (screen_tol > 0.0 && screen_enabled) {
        screening.thresh = screen_tol * MUL_SCREENING_SAFETY;
        screening.truncate_mode = FunctionDefaults<3>::get_truncate_mode();
        screening.cell_min_width = FunctionDefaults<3>::get_cell_min_width();
        auto tree = [&](const std::optional<NormTree>& t, std::size_t size) -> std::optional<NormTreeEdge> {
            if (!t) return std::nullopt;
            MADNESS_CHECK_THROW(t->id >= 0 && t->id < int(pimpl->norm_trees.size()) && t->size == size,
                                "DeviceGraph::multiply_indexed: a norm tree of another set");
            return pimpl->norm_trees[t->id].tree;
        };
        dn_a = tree(a_tree, a.size);
        dn_b = tree(b_tree, b.size);
    }
    std::optional<MatrixEdge> gate;
    if (after) gate = pimpl->matrix(*after);
    RecEdge prod_e;
    NodeEdge comp_e;
    g.add(mra::make_multiply_compressed_indexed<T, 3>(pimpl->domain(), make_mrattg_functionset(a_layout),
                                                      make_mrattg_functionset(b_layout), fns, g.functiondata, g.K,
                                                      pimpl->get(a).compressed, pimpl->get(b).compressed, prod_e,
                                                      std::shared_ptr<const mra::MultiplyIndexMaps>(maps), name,
                                                      device_procmap(layout), device_devicemap(layout), screening,
                                                      dn_a, dn_b, gate));
    add_compress(g.tts, fns, g.K, g.functiondata, prod_e, comp_e, tol, name + "-compress");
    return pimpl->add_functions(comp_e, layout);
}

namespace {
    /// out_j = sum_i in_i U(i,j) with U fixed or from an edge (at the root of each group, cut to
    /// it), truncated with tol unless tol == 0 and screened with screen_tol (mra::TransformScreening;
    /// < 0: tol)
    template <typename UT>
    NodeEdge add_transform(MraGraph& g, NodeEdge in, const DeviceLayout& in_layout, const DeviceLayout& out_layout,
                           UT&& U, double tol, const std::string& name, double screen_tol = -1.0) {
        if (screen_tol < 0.0) screen_tol = tol;
        auto fns_out = make_mrattg_functionset(out_layout);
        NodeEdge out_e, trunc_e;
        g.add(device_ops::make_transform(make_mrattg_functionset(in_layout), fns_out, g.K, std::forward<UT>(U), in,
                                         out_e, name, screen_tol));
        if (tol <= 0.0) return out_e;
        g.add(device_ops::make_truncate(fns_out, g.K, tol, FunctionDefaults<3>::get_truncate_mode(),
                                        FunctionDefaults<3>::get_cell_min_width(), out_e, trunc_e, name + "-truncate"));
        return trunc_e;
    }

    /// The layout of the result of a transform of a set in `in` by an N x M matrix: with
    /// several groups, each transforms its own functions (U block-diagonal, M == N); a single
    /// group of M otherwise.
    DeviceLayout transform_layout(const DeviceLayout& in, std::size_t M, const std::string& name) {
        if (in->num_groups() == 1) return one_group(M);
        device_check(M == in->num_functions(), name + ": with several groups, U must be square (block-diagonal in the groups)");
        return in;
    }
}

namespace {
    /// whether U (N x N) is block-diagonal in the groups of `layout`: no function of a group
    /// contributes to the outputs of another
    bool block_diagonal(const Tensor<double>& U, const DeviceLayout& layout) {
        for (mra::FunctionGroup b = 0; b < layout->num_groups(); ++b) {
            const long o = layout->offset(b), n = layout->group_size(b);
            for (long i = 0; i < U.dim(0); ++i) {
                if (i >= o && i < o + n) continue;
                for (long j = o; j < o + n; ++j) if (U(i, j) != 0.0) return false;
            }
        }
        return true;
    }

    /// U, arriving once at the root of group 0 on U_full (N x N), cut into blocks sent to the
    /// roots of `blocks`, block p being U's rows of group rows(p) and columns of group cols(p)
    template <typename Rows, typename Cols>
    MatrixEdge distribute_blocks(MraGraph& g, MatrixEdge U_full, const DeviceLayout& layout, std::size_t nblocks,
                                 Rows rows, Cols cols, const std::string& name) {
        MatrixEdge blocks;
        g.add(ttg::make_tt([layout, nblocks, rows, cols](const mra::Key<3>& key, const mra::DenseTensor<double, 2>& u) {
            const mra::size_type N = u.dim(0);
            const double* p = u.current_view().data();
            for (std::size_t q = 0; q < nblocks; ++q) {
                const mra::FunctionGroup bi = rows(q), bo = cols(q);
                const mra::size_type oi = layout->offset(bi), ni = layout->group_size(bi);
                const mra::size_type oo = layout->offset(bo), no = layout->group_size(bo);
                mra::DenseTensor<double, 2> blk(std::array<mra::size_type, 2>{ni, no});
                double* b = blk.buffer().host_ptr();
                for (mra::size_type i = 0; i < ni; ++i)
                    for (mra::size_type j = 0; j < no; ++j) b[i*no + j] = p[(oi + i)*N + oo + j];
                ttg::send<0>(mra::Key<3>(mra::FunctionGroup(q), mra::Level(0)), std::move(blk));
            }
        }, ttg::edges(U_full), ttg::edges(blocks), name + "-distribute"));
        return blocks;
    }

    /// U, arriving once at the root of group 0 on U_full (N x N) and declared block-diagonal in
    /// the groups of `layout`, cut into the groups' blocks, each sent to its group's root. U is
    /// computed in the graph, so a U that couples the groups is found only here, when it
    /// arrives, and ends the run (mra::detail::group_block, as make_transform checks a fixed U).
    MatrixEdge distribute_diagonal_blocks(MraGraph& g, MatrixEdge U_full, const DeviceLayout& layout,
                                          const std::string& name) {
        MatrixEdge blocks;
        auto fns = make_mrattg_functionset(layout);
        g.add(ttg::make_tt([fns, name](const mra::Key<3>& key, const mra::DenseTensor<double, 2>& u) {
            for (mra::FunctionGroup b = 0; b < mra::FunctionGroup(fns->num_groups()); ++b)
                ttg::send<0>(mra::Key<3>(b, mra::Level(0)), mra::detail::group_block<double>(u, *fns, *fns, b, name));
        }, ttg::edges(U_full), ttg::edges(blocks), name + "-distribute"));
        return blocks;
    }

    /**
     * out_j = sum_i in_i U(i,j) for a set in several groups and a U that couples them (N x N,
     * arriving once at the root of group 0). Each pair of groups (bi, bo) transforms the
     * functions of bi by U's block of bi's rows and bo's columns, under the key of the pair on
     * the group of bi, where bi's nodes are; the partial results of the pairs (k, bo) of each
     * input group k are then moved to bo and summed there (Impl::add_sum_into, whose gaxpys
     * reconcile their trees): this is where the groups' processes exchange functions.
     */
    NodeEdge add_dense_transform(DeviceGraph::Impl& impl, NodeEdge in, const DeviceLayout& layout, MatrixEdge U_full,
                                 double tol, const std::string& name, double screen_tol = -1.0) {
        if (screen_tol < 0.0) screen_tol = tol;
        auto& g = impl.g;
        const mra::FunctionGroup nb = layout->num_groups();
        MADNESS_CHECK_THROW(long(nb) * nb < 32767, "DeviceGraph::transform: too many pairs of groups");
        std::vector<mra::FunctionGroup> homes;
        std::vector<mra::size_type> sizes_in, sizes_out;
        for (mra::FunctionGroup bi = 0; bi < nb; ++bi) {
            for (mra::FunctionGroup bo = 0; bo < nb; ++bo) {
                homes.push_back(bi);
                sizes_in.push_back(layout->group_size(bi));
                sizes_out.push_back(layout->group_size(bo));
            }
        }
        const mra::FunctionGroupProcs pg = layout->procs().placed_as(homes);
        const DeviceLayout pin = std::make_shared<const mra::FunctionGroupLayout>(sizes_in, pg);
        const DeviceLayout pout = std::make_shared<const mra::FunctionGroupLayout>(sizes_out, pg);
        // the input of group bi to its pairs (bi, bo), q = bi*nb + bo
        NodeEdge in_p, part;
        g.add(mra::make_regroup<double, 3>(in, in_p, [nb](mra::FunctionGroup bi) {
            std::vector<mra::FunctionGroup> q(nb);
            for (mra::FunctionGroup bo = 0; bo < nb; ++bo) q[bo] = mra::FunctionGroup(bi*nb + bo);
            return q;
        }, name + "-pairs", device_procmap(layout), device_devicemap(layout)));
        MatrixEdge U_p = distribute_blocks(g, U_full, layout, std::size_t(nb) * nb,
                                           [nb](std::size_t q) { return mra::FunctionGroup(q / nb); },
                                           [nb](std::size_t q) { return mra::FunctionGroup(q % nb); }, name);
        // each of the nb partial results of an output is screened with screen_tol / nb
        g.add(device_ops::make_transform(make_mrattg_functionset(pin), make_mrattg_functionset(pout), g.K, U_p,
                                         in_p, part, name, screen_tol / nb));
        // the partial results of all input groups, moved to their output groups and summed
        NodeEdge sum = impl.add_sum_into({{part, pout, [nb](mra::FunctionGroup q) { return int(q % nb); }}}, layout,
                                         name + "-sum");
        auto fns = make_mrattg_functionset(layout);
        if (tol <= 0.0) return sum;
        NodeEdge trunc_e;
        g.add(device_ops::make_truncate(fns, g.K, tol, FunctionDefaults<3>::get_truncate_mode(),
                                        FunctionDefaults<3>::get_cell_min_width(), sum, trunc_e, name + "-truncate"));
        return trunc_e;
    }
}

DeviceGraph::Functions DeviceGraph::transform(Functions in, const Tensor<double>& U, double tol, const std::string& name,
                                              double screen_tol) {
    MADNESS_CHECK_THROW(U.dim(0) == long(in.size), "DeviceGraph::transform: U must have in.size rows");
    const DeviceLayout in_layout = pimpl->get(in).layout;
    const DeviceLayout out_layout = transform_layout(in_layout, U.dim(1), "DeviceGraph::transform");
    if (in_layout->num_groups() > 1 && !block_diagonal(U, in_layout)) {
        // a U that couples the groups: sent once into the graph, at the root of group 0
        auto& g = pimpl->g;
        auto Uh = std::make_shared<Tensor<double>>(copy(U));
        MatrixEdge U_full;
        g.add(ttg::make_tt([Uh](const mra::Key<3>& key) {
            if (key.group() != 0) return;
            ttg::send<0>(key, std::move(*device_matrix(*Uh)));
        }, ttg::edges(g.control), ttg::edges(U_full), name + "-U"));
        return pimpl->add_functions(add_dense_transform(*pimpl, pimpl->get(in).compressed, in_layout, U_full, tol, name,
                                                        screen_tol),
                                    out_layout);
    }
    // MRA-TTG cuts U to each group's block (one group: all of it)
    return pimpl->add_functions(add_transform(pimpl->g, pimpl->get(in).compressed, in_layout, out_layout,
                                              device_matrix(U), tol, name, screen_tol), out_layout);
}

DeviceGraph::Functions DeviceGraph::transform(Functions in, Matrix U, std::size_t M, double tol, bool block_diagonal,
                                              double screen_tol) {
    const DeviceLayout in_layout = pimpl->get(in).layout;
    const DeviceLayout out_layout = transform_layout(in_layout, M, "DeviceGraph::transform");
    MatrixEdge U_e = pimpl->matrix(U);
    if (in_layout->num_groups() > 1 && !block_diagonal) {
        return pimpl->add_functions(add_dense_transform(*pimpl, pimpl->get(in).compressed, in_layout, U_e, tol,
                                                        "transform", screen_tol), out_layout);
    }
    if (in_layout->num_groups() > 1) {
        // block-diagonal: each group's root gets its block (checked when it arrives)
        U_e = distribute_diagonal_blocks(pimpl->g, U_e, in_layout, "transform");
    }
    return pimpl->add_functions(add_transform(pimpl->g, pimpl->get(in).compressed, in_layout, out_layout, U_e, tol,
                                              "transform", screen_tol), out_layout);
}

NodeEdge DeviceGraph::Impl::add_sum_into(const std::vector<SumSource>& sources, const DeviceLayout& out,
                                         const std::string& name) {
    using T = double;
    const mra::FunctionGroup nc = out->num_groups();
    // the elements summed into each group c of out, (source, group), and their counts
    std::vector<std::vector<std::pair<int, mra::FunctionGroup>>> elems(nc);
    for (int s = 0; s < int(sources.size()); ++s) {
        for (mra::FunctionGroup b = 0; b < sources[s].layout->num_groups(); ++b) {
            const int c = sources[s].target(b);
            if (c < 0) continue;
            device_check(c < nc && out->group_size(mra::FunctionGroup(c)) == sources[s].layout->group_size(b),
                         name + ": a target group that does not exist or has another size");
            elems[c].emplace_back(s, b);
        }
    }
    std::vector<int> cnt(nc);
    for (mra::FunctionGroup c = 0; c < nc; ++c) {
        cnt[c] = int(elems[c].size());
        device_check(cnt[c] >= 1, name + ": a group with nothing summed into it");
    }

    // The elements (c, j), j < count[c], of a level as the groups of a set, c by c, each on
    // the group of c; with one element per c, the set is out itself. Each level halves the
    // counts: element j goes to the operand x (j even) or y (j odd) of the gaxpy of (c, j/2) at
    // the next level, or past it (the last of an odd count), so a node is sent once per level.
    struct Level { std::vector<int> first; DeviceLayout layout; };
    auto level_of = [&](const std::vector<int>& count) {
        Level l{std::vector<int>(nc), out};
        std::vector<mra::size_type> sizes;
        std::vector<mra::FunctionGroup> homes;
        bool single = true;
        for (mra::FunctionGroup c = 0; c < nc; ++c) {
            l.first[c] = int(sizes.size());
            single = single && count[c] == 1;
            for (int j = 0; j < count[c]; ++j) {
                sizes.push_back(out->group_size(c));
                homes.push_back(c);
            }
        }
        device_check(sizes.size() < 32767, name + ": too many groups to sum");
        if (!single) l.layout = std::make_shared<const mra::FunctionGroupLayout>(sizes, out->procs().placed_as(homes));
        return l;
    };
    constexpr int X = 0, Y = 1, PASS = 2;
    using Routes = std::vector<std::pair<int, std::vector<mra::FunctionGroup>>>;
    // the routes of the elements of an input set (by its groups) to the next level
    auto route = [&](NodeEdge in, const DeviceLayout& in_layout, std::shared_ptr<const Routes> routes,
                     std::array<NodeEdge, 3> outs, const std::string& what) {
        g.add(mra::make_route<3, T, 3>(in, outs, [routes](mra::FunctionGroup b) { return (*routes)[b]; }, what,
                                       device_procmap(in_layout), device_devicemap(in_layout)));
    };

    // element j of c at the current level: where it is (the first level: in the sources)
    std::vector<int> count = cnt;
    if (*std::max_element(count.begin(), count.end()) == 1) {
        // one element per group: moved to it
        NodeEdge sum;
        for (int s = 0; s < int(sources.size()); ++s) {
            auto routes = std::make_shared<Routes>(sources[s].layout->num_groups(), Routes::value_type{-1, {}});
            for (mra::FunctionGroup c = 0; c < nc; ++c)
                if (elems[c][0].first == s) (*routes)[elems[c][0].second] = {0, {c}};
            g.add(mra::make_route<1, T, 3>(sources[s].e, {sum}, [routes](mra::FunctionGroup b) { return (*routes)[b]; },
                                           name + "-move", device_procmap(sources[s].layout),
                                           device_devicemap(sources[s].layout)));
        }
        return sum;
    }
    NodeEdge cur;
    DeviceLayout cur_layout;
    std::vector<std::pair<mra::FunctionGroup, int>> cur_elem;   // (c, j) of each group of the current level
    for (int step = 0; *std::max_element(count.begin(), count.end()) > 1; ++step) {
        std::vector<int> next(nc);
        for (mra::FunctionGroup c = 0; c < nc; ++c) next[c] = (count[c] + 1) / 2;
        const Level nl = level_of(next);
        auto to = [&](mra::FunctionGroup c, int j) -> Routes::value_type {
            const int o = (j % 2) ? Y : (j + 1 < count[c] ? X : PASS);
            return {o, {mra::FunctionGroup(nl.first[c] + j / 2)}};
        };
        NodeEdge x, y, pass, sum;
        const std::string lvl = name + "-" + std::to_string(step);
        if (step == 0) {
            for (int s = 0; s < int(sources.size()); ++s) {
                auto routes = std::make_shared<Routes>(sources[s].layout->num_groups(), Routes::value_type{-1, {}});
                for (mra::FunctionGroup c = 0; c < nc; ++c)
                    for (int j = 0; j < count[c]; ++j)
                        if (elems[c][j].first == s) (*routes)[elems[c][j].second] = to(c, j);
                route(sources[s].e, sources[s].layout, routes, {x, y, pass}, lvl + "-route");
            }
        } else {
            auto routes = std::make_shared<Routes>();
            for (const auto& [c, j] : cur_elem) routes->push_back(to(c, j));
            route(cur, cur_layout, routes, {x, y, pass}, lvl + "-route");
        }
        // (a literal name: make_gaxpy keeps the pointer)
        g.add(device_ops::make_gaxpy(T(1.0), T(1.0), make_mrattg_functionset(nl.layout), g.K, x, y, sum, "sum-gaxpy"));
        cur = ttg::fuse(sum, pass);   // (pass connected even when nothing passes at this level)
        cur_layout = nl.layout;
        cur_elem.clear();
        for (mra::FunctionGroup c = 0; c < nc; ++c)
            for (int j = 0; j < next[c]; ++j) cur_elem.emplace_back(c, j);
        count = next;
    }
    return cur;
}

DeviceGraph::Functions DeviceGraph::sum_into(const std::vector<std::pair<Functions, std::function<int(int)>>>& sources,
                                             Layout out, const std::string& name) {
    std::vector<Impl::SumSource> src;
    for (const auto& [f, target] : sources)
        src.push_back({pimpl->get(f).compressed, pimpl->get(f).layout, [target](mra::FunctionGroup b) { return target(b); }});
    return pimpl->add_functions(pimpl->add_sum_into(src, out, name), out);
}

DeviceGraph::Layout DeviceGraph::layout(Functions f) {
    return pimpl->get(f).layout;
}

DeviceGraph::Functions DeviceGraph::regroup(Functions in, Layout out, std::function<std::vector<int>(int)> targets,
                                            const std::string& name) {
    const DeviceLayout in_layout = pimpl->get(in).layout;
    // the targets of every input group, checked now rather than in the graph's tasks
    auto to_all = std::make_shared<std::vector<std::vector<mra::FunctionGroup>>>(in_layout->num_groups());
    for (mra::FunctionGroup b = 0; b < in_layout->num_groups(); ++b) {
        for (int x : targets(b)) {
            device_check(x >= 0 && x < out->num_groups() && out->group_size(mra::FunctionGroup(x)) == in_layout->group_size(b),
                         name + ": a target group that does not exist or has another size");
            (*to_all)[b].push_back(mra::FunctionGroup(x));
        }
    }
    auto to = [to_all](mra::FunctionGroup b) { return (*to_all)[b]; };
    NodeEdge out_e;
    pimpl->g.add(mra::make_regroup<double, 3>(pimpl->get(in).compressed, out_e, std::move(to), name,
                                              device_procmap(in_layout), device_devicemap(in_layout)));
    return pimpl->add_functions(out_e, out);
}

DeviceGraph::Functions DeviceGraph::transform(Functions in, const std::vector<Tensor<double>>& blocks, Layout out,
                                              double tol, const std::string& name) {
    const DeviceLayout in_layout = pimpl->get(in).layout;
    const mra::FunctionGroup nb = in_layout->num_groups();
    device_check(out->num_groups() == nb && long(blocks.size()) == nb, name + ": one block per group, as many groups in and out");
    auto bh = std::make_shared<std::vector<mra::DenseTensor<double, 2>>>();
    for (mra::FunctionGroup b = 0; b < nb; ++b) {
        device_check(blocks[b].dim(0) == long(in_layout->group_size(b)) && blocks[b].dim(1) == long(out->group_size(b)),
                     name + ": a block of the wrong size");
        bh->push_back(std::move(*device_matrix(blocks[b])));
    }
    // each group's block, sent once into the graph to the root of the group
    auto& g = pimpl->g;
    MatrixEdge U_e;
    g.add(ttg::make_tt([bh](const mra::Key<3>& key) {
        if (key.group() != 0) return;
        for (std::size_t b = 0; b < bh->size(); ++b)
            ttg::send<0>(mra::Key<3>(mra::FunctionGroup(b), mra::Level(0)), std::move((*bh)[b]));
    }, ttg::edges(g.control), ttg::edges(U_e), name + "-U"));
    return pimpl->add_functions(add_transform(g, pimpl->get(in).compressed, in_layout, out, U_e, tol, name), out);
}

DeviceGraph::Functions DeviceGraph::concat(Functions a, Functions b) {
    require_one_group(*pimpl->get(a).layout, "DeviceGraph::concat");
    require_one_group(*pimpl->get(b).layout, "DeviceGraph::concat");
    auto& g = pimpl->g;
    NodeEdge out_e;
    g.add(mra::make_concat<double, 3>(make_mrattg_functionset(a.size), make_mrattg_functionset(b.size), g.K,
                                      pimpl->get(a).compressed, pimpl->get(b).compressed, out_e, "concat",
                                      device_procmap(), device_devicemap(), pimpl->concat_group));
    return pimpl->add_functions(out_e, a.size + b.size);
}

} // namespace madness
