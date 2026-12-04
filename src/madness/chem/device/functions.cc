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

/// \file device/functions.cc
/// \brief Device vectors of functions: upload, download, inner products, transform, update.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif
#if !defined(MRA_ENABLE_HOST)   // Umpire comes with TTG only in device builds
#include <umpire/ResourceManager.hpp>
#endif
#include "common.h"
#if defined(MRA_ENABLE_CUDA) || defined(MRA_ENABLE_HIP)
#include <parsec/utils/zone_malloc.h>
#endif

#if defined(MRA_ENABLE_CUDA)
#include <nvtx3/nvToolsExt.h>
#endif

namespace madness {

static bool memory_report_enabled() {
    static const bool enabled = std::getenv("MRA_TTG_MEMORY_REPORT") != nullptr;
    return enabled;
}

/// the report of device_memory_report; rank < 0: not known (DeviceRange)
static void memory_report(int rank, const std::string& where) {
    constexpr double GB = 1024.0 * 1024.0 * 1024.0;
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    os << "memory [" << where << "]";
    if (rank >= 0) os << " rank " << rank;
    os << ":";
    // /proc/self/status reports kB
    {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            for (const char* key : {"VmRSS:", "VmHWM:", "RssAnon:", "RssShmem:"}) {
                if (line.rfind(key, 0) == 0) {
                    std::istringstream is(line.substr(std::strlen(key)));
                    double kb = 0;
                    is >> kb;
                    os << " " << std::string(key, std::strlen(key) - 1) << " " << kb * 1024.0 / GB;
                }
            }
        }
    }
#if defined(__GLIBC__)
    // glibc: in use (arena blocks and mmapped ones) and free in the arenas (held, not returned)
    {
        const struct mallinfo2 mi = mallinfo2();
        os << " | malloc used " << double(mi.uordblks + mi.hblkhd) / GB << " free " << double(mi.fordblks) / GB
           << " mmapped " << double(mi.hblkhd) / GB;
    }
#elif defined(__APPLE__)
    // macOS, all malloc zones: in use, and held from the system but not in use; high-water mark of use
    {
        malloc_statistics_t ms{};
        malloc_zone_statistics(nullptr, &ms);
        os << " | malloc used " << double(ms.size_in_use) / GB << " free "
           << double(ms.size_allocated - ms.size_in_use) / GB << " max used " << double(ms.max_size_in_use) / GB;
    }
#endif
    os << " GB\n";
#if !defined(MRA_ENABLE_HOST)
    // Umpire: in use, held from upstream (a pool's actual size), high-water mark
    auto& rm = umpire::ResourceManager::getInstance();
    for (const auto& name : rm.getAllocatorNames()) {
        try {
            auto a = rm.getAllocator(name);
            if (a.getActualSize() == 0 && a.getHighWatermark() == 0) continue;
            os << "    umpire " << name << ": used " << double(a.getCurrentSize()) / GB << " held "
               << double(a.getActualSize()) / GB << " hwm " << double(a.getHighWatermark()) / GB
               << " GB, " << a.getAllocationCount() << " allocations\n";
        } catch (...) {
        }
    }
#endif
#if defined(MRA_ENABLE_CUDA) || defined(MRA_ENABLE_HIP)
    // PaRSEC's device pools: in use (zone allocator) and the cumulative counters of the device:
    // copies evicted to make room, and the bytes copied in (host to device, device to device) and out
    // (device to host). Differences between two reports give the traffic in between.
    for (int d = 0; d < ttg::device::num_devices(); ++d) {
        const int parsec_id = ttg_parsec::detail::ttg_device_to_parsec_device(
            ttg::device::Device(d, ttg::device::available_execution_space));
        auto* gpu = reinterpret_cast<parsec_device_gpu_module_t*>(parsec_mca_device_get(parsec_id));
        if (gpu == nullptr || gpu->memory == nullptr) continue;
        const double pool = double(gpu->mem_block_size) * double(gpu->mem_nb_blocks);
        const double used = double(zone_in_use(gpu->memory));
        double h2d = 0, d2d = 0;
        for (std::uint32_t i = 0; i < parsec_nb_devices; ++i) {
            if (i == 0) h2d += double(gpu->super.data_in_from_device[i]);
            else d2d += double(gpu->super.data_in_from_device[i]);
        }
        os << "    device " << d << ": pool used " << used / GB << " of " << pool / GB << " GB, evictions "
           << gpu->super.nb_evictions << ", discarded " << gpu->super.nb_discarded << ", in from host "
           << h2d / GB << " from devices " << d2d / GB << " out to host " << double(gpu->super.data_out_to_host) / GB
           << " GB\n";
    }
#endif
    std::fputs(os.str().c_str(), stdout);
    std::fflush(stdout);
}

void device_memory_report(World& world, const std::string& where) {
    if (memory_report_enabled()) memory_report(world.rank(), where);
}

#if defined(MRA_ENABLE_CUDA)
static nvtxDomainHandle_t scf_nvtx_domain() {
    static nvtxDomainHandle_t domain = nvtxDomainCreateA("MRA-TTG SCF");
    return domain;
}
#endif

DeviceRange::DeviceRange(const char* name) : name_(name) {
#if defined(MRA_ENABLE_CUDA)
    nvtxEventAttributes_t attr = {};
    attr.version = NVTX_VERSION;
    attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attr.colorType = NVTX_COLOR_ARGB;
    attr.color = 0xff76b900;
    attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attr.message.ascii = name;
    nvtxDomainRangePushEx(scf_nvtx_domain(), &attr);
#else
    (void)name;
#endif
}

DeviceRange::~DeviceRange() {
#if defined(MRA_ENABLE_CUDA)
    nvtxDomainRangePop(scf_nvtx_domain());
#endif
    if (memory_report_enabled()) memory_report(-1, std::string("end of ") + name_);
}

DeviceFunctions::DeviceFunctions() : pimpl(std::make_unique<Impl>()) {}
DeviceFunctions::~DeviceFunctions() = default;
DeviceFunctions::DeviceFunctions(DeviceFunctions&&) noexcept = default;
DeviceFunctions& DeviceFunctions::operator=(DeviceFunctions&&) noexcept = default;

std::size_t DeviceFunctions::size() const { return pimpl ? pimpl->v.size() : 0; }

DeviceFunctions::Impl& DeviceFunctions::impl() {
    if (!pimpl) pimpl = std::make_unique<Impl>();   // moved from
    return *pimpl;
}

int device_count(World& world) {
#if defined(MRA_ENABLE_HOST)
    int n = 1;
#else
    int n = std::max(1, ttg::device::num_devices());
#endif
    world.gop.max(n);
    return n;
}

void set_device_function_groups(int ngroup) {
    MADNESS_CHECK_THROW(ngroup >= 1 && ngroup <= std::numeric_limits<mra::FunctionGroup>::max(),
                        "set_device_function_groups: between 1 and 32767 groups");
    device_function_groups_ref() = mra::FunctionGroup(ngroup);
}

int device_function_groups() { return device_function_groups_ref(); }

void set_device_dot_dir(const std::string& dir) { device_dot_dir_ref() = dir; }

void device_add_lb_cost(LoadBalanceDeux<3>& lb, DeviceFunctions& v) {
    constexpr int nchild = mra::Key<3>::num_children();
    const DeviceLayout layout = layout_of(v);
    fv(v).for_each_local_node([&](const mra::Key<3>& key, const auto& node) {
        const int N = int(layout->group_size(key.group()));   // the functions of the node's group
        // the functions with children here, and per child those of them for which it is a leaf
        long interior = 0;
        std::array<long, nchild> leafs{};
        for (int i = 0; i < N; ++i) {
            if (node.is_zero(i) && node.is_all_child_leaf(i)) continue;   // its tree ended above
            ++interior;
            for (int c = 0; c < nchild; ++c) leafs[c] += node.is_child_leaf(i, c);
        }
        lb.add_cost(key.to_madness_key(), 8.0*double(interior), interior > 0);
        for (int c = 0; c < nchild; ++c) {
            if (leafs[c] > 0) lb.add_cost(key.child_at(c).to_madness_key(), double(leafs[c]), false);
        }
    });
}

double device_lb_pair_weight() {
    static const double w = [] {
        const char* v = std::getenv("MRA_TTG_LB_PAIR_WEIGHT");
        return v ? std::max(0.0, std::atof(v)) : device_lb_pair_weight_default;
    }();
    return w;
}

double device_add_exchange_lb_cost(LoadBalanceDeux<3>& lb, DeviceFunctions& v, double weight) {
    if (weight <= 0.0) return 0.0;
    constexpr int nchild = mra::Key<3>::num_children();
    const DeviceLayout layout = layout_of(v);
    const auto pairs = [](long n) { return 0.5 * double(n) * double(n + 1); };
    double added = 0.0;
    fv(v).for_each_local_node([&](const mra::Key<3>& key, const auto& node) {
        const int N = int(layout->group_size(key.group()));
        long interior = 0;
        std::array<long, nchild> leafs{};
        for (int i = 0; i < N; ++i) {
            if (node.is_zero(i) && node.is_all_child_leaf(i)) continue;   // its tree ended above
            ++interior;
            for (int c = 0; c < nchild; ++c) leafs[c] += node.is_child_leaf(i, c);
        }
        if (interior > 0) {
            const double cost = weight * pairs(interior);
            lb.add_cost(key.to_madness_key(), cost, false);
            added += cost;
        }
        for (int c = 0; c < nchild; ++c) {
            if (leafs[c] == 0) continue;
            const double cost = weight * pairs(leafs[c]);
            lb.add_cost(key.child_at(c).to_madness_key(), cost, false);
            added += cost;
        }
    });
    return added;
}

/// copy MADNESS functions into a device vector
DeviceFunctions device_upload(World& world, const vecfuncT& f) {
    MraGraph g;
    g.name = "upload";
    NodeEdge e;
    DeviceFunctions d;
    // orbitals (or functions of them) in the orbitals' groups; a single function (a potential) on all processes
    const DeviceLayout layout = device_orbital_layout(f.size());
    load_compressed_mrattg(f, make_mrattg_functionset(layout), g.K, g.functiondata, g.control, e, g.tts, "upload");
    g.add(device_ops::make_store(d, e, f.size(), "upload_store", layout));
    g.execute();
    check_device_tree(d, "device_upload");
    return d;
}

/// copy a device vector into (compressed) MADNESS functions with the process map of `like`
vecfuncT device_download(World& world, DeviceFunctions& d, const functionT& like) {
    MraGraph g;
    g.name = "download";
    NodeEdge e;
    vecfuncT out(d.size());
    for (auto& f : out) f.set_impl(like, false);
    const DeviceLayout layout = layout_of(d);
    g.add(device_ops::make_feed(d, g.control, e, true /* keep */, "download", layout));
    g.add(device_ops::make_vmra_store(out, e, "download_store", layout));
    g.execute();
    return out;
}

/// <a_i|b_j>; a and b may be the same vector
Tensor<double> device_matrix_inner(World& world, DeviceFunctions& a, DeviceFunctions& b) {
    DeviceGraph g(world, "matrix_inner");
    auto fa = g.feed(a, true);
    auto fb = (&a == &b) ? fa : g.feed(b, true);
    auto r = g.matrix_inner(fa, fb);
    g.execute();
    return g.get(r);
}

/// ||a_i||
std::vector<double> device_norms(World& world, DeviceFunctions& a) {
    DeviceGraph g(world, "norms");
    auto r = g.norms(g.feed(a, true));
    g.execute();
    Tensor<double> n = g.get(r);
    return std::vector<double>(n.ptr(), n.ptr() + n.size());
}

/// v_j <- sum_i v_i U(i,j), truncated with tol unless tol == 0 (cf. madness::transform)
void device_transform(World& world, DeviceFunctions& v, const Tensor<double>& U, double tol) {
    MADNESS_CHECK_THROW(U.dim(0) == long(v.size()), "device_transform: U must have v.size() rows");
    DeviceGraph g(world, "transform");
    g.store(g.transform(g.feed(v, false), U, tol), v);
    g.execute();
}

/// [a, b]: the functions of a followed by those of b, in a new vector; a and b are kept or consumed
DeviceFunctions device_concat(World& world, DeviceFunctions& a, bool keep_a, DeviceFunctions& b, bool keep_b) {
    DeviceGraph g(world, "concat");
    DeviceFunctions out;
    auto fa = g.feed(a, keep_a);
    g.store(g.concat(fa, g.feed(b, keep_b)), out);
    g.execute();
    return out;
}

/// out_j = sum_i v_i U(i,j) in a new vector, truncated with tol unless tol == 0; v is kept
DeviceFunctions device_transformed(World& world, DeviceFunctions& v, const Tensor<double>& U, double tol) {
    MraGraph g;
    g.name = "transformed";
    const mra::size_type N = v.size(), M = U.dim(1);
    MADNESS_CHECK_THROW(U.dim(0) == long(N), "device_transformed: U must have v.size() rows");
    require_one_group(*layout_of(v), "device_transformed");
    auto fns_out = make_mrattg_functionset(M);
    NodeEdge in_e, out_e, trunc_e;
    DeviceFunctions out;
    g.add(device_ops::make_feed(v, g.control, in_e, true, "feed"));
    g.add(device_ops::make_transform(make_mrattg_functionset(N), fns_out, g.K, device_matrix(U), in_e, out_e,
                                     "transform"));
    if (tol > 0.0) {
        g.add(device_ops::make_truncate(fns_out, g.K, tol, FunctionDefaults<3>::get_truncate_mode(),
                                        FunctionDefaults<3>::get_cell_min_width(), out_e, trunc_e, "truncate"));
    }
    g.add(device_ops::make_store(out, tol > 0.0 ? trunc_e : out_e, M, "store"));
    g.execute();
    check_device_tree(out, "device_transformed");
    return out;
}

/// ||sum_i v_i U(i,j)|| for every column j of U; v is kept
std::vector<double> device_transform_norms(World& world, DeviceFunctions& v, const Tensor<double>& U) {
    using T = double;
    MraGraph g;
    g.name = "transform_norms";
    const mra::size_type N = v.size(), M = U.dim(1);
    MADNESS_CHECK_THROW(U.dim(0) == long(N), "device_transform_norms: U must have v.size() rows");
    require_one_group(*layout_of(v), "device_transform_norms");
    auto fns_out = make_mrattg_functionset(M);
    NodeEdge in_e, out_e;
    ttg::Edge<mra::Key<3>, mra::DenseTensor<T, 1>> norm_e;
    g.add(device_ops::make_feed(v, g.control, in_e, true, "feed"));
    g.add(device_ops::make_transform(make_mrattg_functionset(N), fns_out, g.K, device_matrix(U), in_e, out_e,
                                     "transform"));
    g.add(device_ops::make_norm(fns_out, g.K, out_e, norm_e, "norm"));
    std::vector<double> norms(M, 0.0);
    g.add(ttg::make_tt([&norms, M](const mra::Key<3>& key, const mra::DenseTensor<T, 1>& n) {
        const T* data = n.current_view().data();
        for (mra::size_type i = 0; i < M; ++i) norms[i] = data[i];
    }, ttg::edges(norm_e), ttg::edges(), "norm_sink"));
    g.execute();
    world.gop.sum(norms.data(), norms.size());
    return norms;
}

/// v_i <- c_i v_i
void device_scale(World& world, DeviceFunctions& v, const std::vector<double>& c) {
    Tensor<double> D(static_cast<long>(c.size()), static_cast<long>(c.size()));
    for (size_t i = 0; i < c.size(); ++i) D(i, i) = c[i];
    device_transform(world, v, D, 0.0);
}

/// v_i <- v_i / ||v_i||, in one graph: the scaling is computed from the norms while v waits in it
void device_normalize(World& world, DeviceFunctions& v) {
    DeviceGraph g(world, "normalize");
    auto f = g.feed(v, false);
    auto scale = g.decide(g.norms(f), [](const Tensor<double>& n) {
        Tensor<double> D(n.dim(0), n.dim(0));
        for (long i = 0; i < n.dim(0); ++i) D(i, i) = 1.0 / n(i);
        return D;
    });
    g.store(g.transform(f, scale, v.size(), 0.0, /*block_diagonal=*/true), v);
    g.execute();
}

/// a_i <- a_i - c_i r_i; consumes r
void device_update(World& world, DeviceFunctions& a, DeviceFunctions& r, const std::vector<double>& c) {
    MraGraph g;
    g.name = "update";
    const mra::size_type N = a.size();
    const DeviceLayout layout = layout_of(a);   // a diagonal transform: within each group
    MADNESS_CHECK_THROW(same_groups(*layout, *layout_of(r)), "device_update: a and r in different groups");
    auto fns = make_mrattg_functionset(layout);
    Tensor<double> D(static_cast<long>(N), static_cast<long>(N));
    for (mra::size_type i = 0; i < N; ++i) D(i, i) = c[i];
    NodeEdge a_e, r_e, cr_e, out_e;
    g.add(device_ops::make_feed(r, g.control, r_e, false, "feed_r", layout));
    g.add(device_ops::make_feed(a, g.control, a_e, false, "feed_a", layout));
    g.add(device_ops::make_transform(fns, fns, g.K, device_matrix(D), r_e, cr_e, "scale_r"));
    g.add(device_ops::make_gaxpy(1.0, -1.0, fns, g.K, a_e, cr_e, out_e, "update"));
    g.add(device_ops::make_store(a, out_e, N, "store", layout));
    g.execute();
    check_device_tree(a, "device_update");
}

} // namespace madness
