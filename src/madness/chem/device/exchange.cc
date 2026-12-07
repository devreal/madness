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

/// \file device/exchange.cc
/// \brief The Hartree-Fock exchange K psi_i = sum_j psi_j G(psi_j psi_i) on MRA-TTG, and in general
/// K f_i = sum_k ket_k G(bra_k f_i) with separate bra, ket and argument (e.g., nemo: bra = R^2 nemo).
///
/// As the symmetric host Exchange (exchangeoperator.h), every pair i <= j is formed once:
/// P_ij = psi_i psi_j (truncated), V_ij = G P_ij (truncated), and V_ij contributes psi_j V_ij to
/// K psi_i and, for i != j, psi_i V_ij to K psi_j. With a bra of its own (bra_i psi_j = bra_j psi_i)
/// P_ij = bra_i psi_j, the rest the same. Without the symmetry (the host's general path), every pair
/// (k, i) of a ket and an argument is formed: P_ki = bra_k f_i, and V_ki contributes ket_k V_ki to K f_i.
/// MRA-TTG multiplies two sets elementwise, so the factors are laid out by pair with transforms
/// whose matrices select functions (0/1):
///
///   A = bra_{k(p)}, B = f_{i(p)}                (transform, N -> T pairs)
///   V = G (A B)                                 (multiply, truncate; one operator for all pairs)
///   C = ket_{src(d)}, W = V_{p(d)}              (transform to the D directed products)
///   K_i += sum_{d: target(d) = i} C_d W_d       (multiply, transform D -> M)
///
/// The pairs are processed in tiles of one graph each, which bounds the device memory of the
/// products; K accumulates on the device across the tiles. The products are screened as the host's
/// mul_sparse (mul_tol). With apply_screen, so is the convolution, as the host Exchange's
/// hfex_apply_screen: V is computed in a box only to the accuracy that the kets it is multiplied
/// with leave there (their sup bounds, device_sup_bounds).
///
/// With the functions in several groups, the pairs are formed in blocks of two groups (a <= b of
/// the orbitals with the symmetry; a of the kets and b of the arguments without), each computed by
/// the process group of one of them, to which the other one's functions are sent: the steps above
/// run per block, the transforms within each block. A block's contributions to K of its groups are
/// sent to them and summed there. The blocks are scheduled in rounds in which every group of K
/// receives a contribution (with the symmetry, a round-robin tournament of the groups in which every
/// group is in one block). A tile is a number of rounds or, if a round has more pairs than a tile,
/// a part of one: a chunk of the pairs of each of its blocks.

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include "graph_impl.h"

namespace madness {

/// the device memory a pair holds in an exchange graph, in trees of the average orbital's size.
/// Calibrated on water5 HF at k=8 (one A100, 34 GB pool): with ~290 nodes per orbital the
/// exchange slows down beyond ~100-110 pairs per graph (4.3 s at 96, 6.9 s at 128, 38 s at all
/// 325), i.e. ~18 trees per pair in half the pool. Water10 HF at k=8, thresh 1e-6 (four A100s,
/// half of 159 GB) with 253 nodes per orbital: 425 pairs per graph evict (49.6 s), 255 do not
/// (2.0 s), i.e. 23-38 trees per pair. A graph that evicts is 25-60 times slower, while graphs
/// of half the size cost only ~10 % more, so this errs on the large side. Those were unscreened
/// products; screened as mul_sparse (water47 HF at k=8, thresh 1e-6, four A100s, a pool share of
/// 0.2, four tiles overlapped): 60 tiles of 462 pairs do not evict, nor do 120 or 240, so the
/// pairs hold at most a quarter of the 40 trees assumed before. With the orbitals refined for
/// 1e-6 (~350 nodes each) 60 tiles do not evict either, which is 5 trees per pair in the share.
/// Rechecked after the tile kernels' view lookups stopped scanning the sparsity of the whole
/// tile: 30 tiles of 924 pairs do not evict there either (at most 2.5 trees per pair), and the
/// refined exchanges take 37-40 s with 30 or 60 tiles against 44-47 s with the 120 that 10
/// trees gave. 5 keeps a factor of two; exchange_max_pairs_default then decides the tile on
/// water47 throughout.
static constexpr double exchange_pair_trees = 5.0;
/// whether the potentials' convolutions compact their result nodes (DeviceGraph::convolution's
/// compact; MRA_CONV_COMPACT=1 turns it on): a node is allocated for every function of its sources and
/// keeps the blocks that come out zero. Compacting cuts the potentials ~4x (water20 HF at k=8, one
/// A100: 9.8 -> 2.3 MB per pair) but not what limits the tile, the pair products: the same tiles
/// took ~1 % longer, and tiles 7-14 % larger than exchange_pair_trees allows were slower with
/// compaction as without it.
static constexpr bool exchange_compact = false;
/// the exchange tiles per graph, overlapped (see device_exchange; MRA_TTG_EXCHANGE_OVERLAP overrides
/// it, 1: one graph per tile)
static constexpr std::size_t exchange_overlap_tiles = 4;
/// the share of each device memory pool given to the pairs of one exchange graph, by default:
/// half on one process (the calibration above); less on several, where data sent between the
/// processes takes device memory too (staging for remote sends, received copies) and a GPU
/// manager left without memory it can evict can stall. MRA_TTG_EXCHANGE_POOL_SHARE overrides it.
static constexpr double exchange_pool_share_single = 0.5;
static constexpr double exchange_pool_share_multi = 0.3;

/// the most pairs in a tile, whatever fits: larger exchange graphs are slower without evicting
/// (water47 HF at k=6, four A100s: 15-17 tiles of ~1700 pairs take 23-28 s per exchange, 30-60
/// tiles of 460-920 pairs 12-16 s). Rechecked after the view-lookup fix (same case, s per
/// exchange): 231 pairs 14.6, 462 12.2, 693 12.6, 924 13.3, 1734 20.2.
/// Since the products take their factors by index (multiply_indexed), the tiles hold much less
/// and smaller ones are faster (water20 HF, one A100, k=6 exchange / all 12 exchanges / run, none
/// evicting): 1000 pairs 25.3 / 363 / 646 s, 500 17.1 / 279 / 560 s, 250 14.0 / 232 / 511 s,
/// 175 13.7 / 226 / 505 s, 125 14.7 / 241 / 521 s. That was the host's sparsity bookkeeping
/// (lists of ranges, so per-function loops over a node cost functions x ranges); with one state
/// byte per function the tile size barely matters (same case, k=6 exchange / all 12 / run):
/// 1000 pairs 8.1 / 134 / 372 s, 500 7.7 / 132 / 367 s, 300 8.1 / 132 / 365 s, 175 9.1 / 148 /
/// 381 s. Those runs were a Debug build (host code unoptimized). Optimized, and with the
/// device manager no longer doing per-function work of the convolution chunks and the norm
/// kernels launching only for non-zero functions, larger tiles are faster (same case,
/// RelWithDebInfo, k=6 exchange / run): 300 pairs (17 tiles) ~3.0 / 177 s, 1000 (6) 2.3 / 164 s,
/// no limit (2 tiles at k=6; the memory estimate gives 14 at k=8) 2.15 / 159 s. So by default
/// only the memory estimate limits the tile. Not rechecked on water47 or several GPUs.
/// MRA_TTG_EXCHANGE_MAX_PAIRS overrides it (0: no limit).
static constexpr std::size_t exchange_max_pairs_default = 0;

static double exchange_max_pairs() {
    if (const char* s = std::getenv("MRA_TTG_EXCHANGE_MAX_PAIRS"); s != nullptr && *s != '\0')
        return double(std::stoul(s));
    return double(exchange_max_pairs_default);
}

/// a factor on the pairs that fit into a tile by the memory estimate, before the cap
/// (MRA_TTG_EXCHANGE_PAIRS_SCALE, default 1; for calibrating exchange_pair_trees)
static double exchange_pairs_scale(World& world) {
    if (const char* s = std::getenv("MRA_TTG_EXCHANGE_PAIRS_SCALE"); s != nullptr && *s != '\0') {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end != s && v > 0.0) return v;
        if (world.rank() == 0) print("MRA_TTG_EXCHANGE_PAIRS_SCALE must be positive, ignoring", s);
    }
    return 1.0;
}

/// the share of each device memory pool given to a BSH residual or V*psi graph:
/// MRA_TTG_BSH_POOL_SHARE if set, else the exchange's (exchange_pool_share)
static double exchange_pool_share(World& world);
static double bsh_pool_share(World& world) {
    if (const char* s = std::getenv("MRA_TTG_BSH_POOL_SHARE"); s != nullptr && *s != '\0') {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end != s && v > 0.0 && v <= 1.0) return v;
        if (world.rank() == 0) print("MRA_TTG_BSH_POOL_SHARE must be in (0, 1], ignoring", s);
    }
    return exchange_pool_share(world);
}

static double exchange_pool_share(World& world) {
    if (const char* s = std::getenv("MRA_TTG_EXCHANGE_POOL_SHARE"); s != nullptr && *s != '\0') {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end != s && v > 0.0 && v <= 1.0) return v;
        if (world.rank() == 0) print("MRA_TTG_EXCHANGE_POOL_SHARE must be in (0, 1], ignoring", s);
    }
    return world.size() > 1 ? exchange_pool_share_multi : exchange_pool_share_single;
}

/// bytes of the device memory pools of this process. PaRSEC takes its pool at startup (a share of
/// each device's memory, PARSEC_MCA_device_cuda_memory_use), so the free memory cannot be queried.
static std::size_t local_device_pool_bytes() {
    std::size_t bytes = 0;
#if defined(MRA_ENABLE_CUDA) || defined(MRA_ENABLE_HIP)
    for (int d = 0; d < ttg::device::num_devices(); ++d) {
        const int parsec_id = ttg_parsec::detail::ttg_device_to_parsec_device(
            ttg::device::Device(d, ttg::device::available_execution_space));
        auto* gpu = reinterpret_cast<parsec_device_gpu_module_t*>(parsec_mca_device_get(parsec_id));
        if (gpu != nullptr && gpu->mem_nb_blocks > 0) bytes += gpu->mem_block_size * std::size_t(gpu->mem_nb_blocks);
    }
#endif
    return bytes;
}

/// the nonzero function-nodes (each holds (2k)^3 coefficients) of the orbitals on this process
static double local_orbital_nodes(DeviceFunctions& psi) {
    double local_nodes = 0;
    fv(psi).for_each_local_node([&](const auto&, const auto& node) {
        if (!node.empty()) local_nodes += double(node.coeffs().sparsity().count_nonzero());
    });
    return local_nodes;
}

double device_nodes_per_orbital(World& world, DeviceFunctions& psi) {
    double nodes = local_orbital_nodes(psi);
    world.gop.sum(nodes);
    return psi.size() > 0 ? nodes / double(psi.size()) : 0.0;
}

/// the items (pairs, orbitals) of local_bytes_per_item each on this process that fit into
/// local_budget bytes on every process: the process that fits the fewest decides (summing the pools
/// of all processes would assume a perfectly even distribution). -1: some process knows no device
/// pool. Collective.
static double items_that_fit(World& world, double local_bytes_per_item, double local_budget) {
    double fit = std::numeric_limits<double>::max();
    bool no_pool = false;
    if (local_bytes_per_item > 0) {
        if (local_budget <= 0) no_pool = true;
        else fit = std::floor(local_budget / local_bytes_per_item);
    }
    double any_no_pool = no_pool ? 1.0 : 0.0;
    world.gop.max(any_no_pool);
    world.gop.min(fit);
    return any_no_pool > 0 ? -1.0 : fit;
}

/// the tile of an exchange of npairs pairs (device_exchange_tile), sized for the larger of the
/// functions of ket and arg (null: arg is ket)
static std::size_t exchange_tile(World& world, DeviceFunctions& ket, DeviceFunctions* arg, double npairs,
                                 double min_nodes_per_orbital) {
    // the size of a function on this process and on all of them: the larger of the two sets'
    // averages (a pair holds trees of both)
    const auto per_function = [&](DeviceFunctions& f, double& local, double& global) {
        const double n = double(f.size());
        local = n > 0 ? local_orbital_nodes(f) / n : 0.0;
        global = local;
        world.gop.sum(global);
    };
    double local_nodes = 0, nodes = 0;   // per function
    per_function(ket, local_nodes, nodes);
    if (arg != nullptr) {
        double la = 0, ga = 0;
        per_function(*arg, la, ga);
        if (ga > nodes) {
            local_nodes = la;
            nodes = ga;
        }
    }
    const double local_pool = double(local_device_pool_bytes());
    if (nodes == 0 || npairs == 0) return 0;
    // orbitals not yet refined for this threshold: size the pairs for the orbitals they will
    // become, keeping each process's share of the nodes
    const bool floored = min_nodes_per_orbital > nodes;
    if (floored) {
        const double scale = min_nodes_per_orbital / nodes;
        local_nodes *= scale;
        nodes *= scale;
    }

    // A pair holds, at the same time, its product, the convolution's intermediates and result, and
    // the directed products it contributes to K. Each is a tree about the size of an orbital, made
    // finer by the convolution (the potential extends further than the product). The trees of a
    // pair are distributed over the processes like the orbitals, so this process holds its share
    // of the nodes of every pair.
    const double k = FunctionDefaults<3>::get_k();
    const double node_bytes = 8.0 * 8 * k * k * k;   // (2k)^3 doubles
    const double local_bytes_per_pair = exchange_pair_trees * local_nodes * node_bytes;
    // part of the pool stays with what the graph does not hold per pair: the resident orbitals,
    // K, the operator tables and the buffers PaRSEC keeps for reuse
    const double share = exchange_pool_share(world);
    double fit = items_that_fit(world, local_bytes_per_pair, share * local_pool);
    if (fit > 0) fit = std::floor(fit * exchange_pairs_scale(world));
    const double max_pairs = exchange_max_pairs();
    if (fit < 0 && max_pairs <= 0) return 0;   // no device pool known: one graph
    const bool capped = max_pairs > 0 && (fit < 0 || fit > max_pairs);
    if (capped) fit = max_pairs;
    // for the report: the smallest pool and the largest share of the nodes of a process
    double min_pool = local_pool, max_nodes = local_nodes;
    world.gop.min(min_pool);
    world.gop.max(max_nodes);
    // tiles of even size: as many as needed, each as full as the others (0: all in one graph)
    const double ntiles = std::ceil(npairs / std::max(fit, 1.0));
    const std::size_t tile = fit >= npairs ? 0 : std::size_t(std::ceil(npairs / ntiles));
    if (world.rank() == 0)
        print("device exchange:", std::size_t(npairs), "pairs in", std::size_t(ntiles), "tile(s) (",
              std::size_t(nodes), floored ? "nodes per orbital (expected; fewer now), up to" : "nodes per orbital, up to", std::lround(100.0 * max_nodes / nodes),
              "% of them on one process, about", std::lround(exchange_pair_trees * nodes * node_bytes / 1e6),
              "MB per pair; ", std::lround(100 * share), "% of the smallest device pool,",
              std::lround(min_pool / 1e9), capped ? "GB; at most" : "GB )",
              capped ? std::to_string(std::lround(max_pairs)) + " pairs per tile )" : std::string());
    return tile;
}

std::size_t device_exchange_tile(World& world, DeviceFunctions& psi, double min_nodes_per_orbital) {
    const double N = double(psi.size());
    return exchange_tile(world, psi, nullptr, N * (N + 1) / 2, min_nodes_per_orbital);
}

/// the device memory an orbital holds in a BSH residual graph, in trees of the average size of
/// Vpsi: the shifted Vpsi, its non-standard form, the convolution's result (much finer than its
/// input: the operator spreads every node over its neighbors), the Fock transform of psi and the
/// residual. Sized from Vpsi as it arrives, not from psi: psi is not refined for a new threshold
/// before this BSH step, but Vpsi already is (water10 HF: 9 times the nodes of psi at k=6, 14 times
/// at the start of k=8, where psi still has its k=6 trees), so no expected growth is added.
/// Derived from the earlier psi-based estimate of 120 trees of psi (calibrated on water20 HF, k=8,
/// thresh 1e-6, four A100s: 25 orbitals per graph do not evict, 50 do), about 14 trees of Vpsi on
/// water10 at k=6, with some margin. On water10 at k=8 (1300 nodes per Vpsi, 38 GB) this keeps all
/// 50 orbitals in one graph, which does not evict (3.5 s, against 9-10 s in 5 tiles).
/// Not yet checked on water20.
static constexpr double bsh_vpsi_trees = 20.0;

bool device_spread_tiles() {
    static const bool spread = [] {
        const char* v = std::getenv("MRA_TTG_SPREAD_TILES");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return spread;
}

std::size_t device_bsh_tile(World& world, DeviceFunctions& Vpsi) {
    const double N = double(Vpsi.size());
    const double local_nodes = local_orbital_nodes(Vpsi);
    const double local_pool = double(local_device_pool_bytes());
    double nodes = local_nodes;
    world.gop.sum(nodes);
    if (nodes == 0 || N == 0) return 0;
    const double k = FunctionDefaults<3>::get_k();
    const double node_bytes = 8.0 * 8 * k * k * k;   // (2k)^3 doubles
    // the trees of an orbital are distributed over the processes like the orbitals
    const double local_bytes_per_orbital = bsh_vpsi_trees * (local_nodes / N) * node_bytes;
    const double share = bsh_pool_share(world);
    const double fit = items_that_fit(world, local_bytes_per_orbital, share * local_pool);
    if (fit < 0) return 0;   // no device pool known: one graph
    double min_pool = local_pool;
    world.gop.min(min_pool);
    const double ntiles = std::ceil(N / std::max(fit, 1.0));
    const std::size_t tile = fit >= N ? 0 : std::size_t(std::ceil(N / ntiles));
    if (world.rank() == 0)
        print("device BSH residual:", std::size_t(N), "orbitals in", std::size_t(ntiles), "tile(s) (",
              std::size_t(nodes / N), "nodes per Vpsi, about",
              std::lround(bsh_vpsi_trees * (nodes / N) * node_bytes / 1e6), "MB per orbital; ",
              std::lround(100 * share), "% of the smallest device pool,", std::lround(min_pool / 1e9), "GB )");
    return tile;
}

/// the device memory an orbital holds in a V*psi graph, in trees of the size of psi (at least the
/// expected size of the refined orbitals, as for the exchange): its product with the potential
/// before truncation, the truncated product, K psi and the result placed into Vpsi. Unscreened,
/// on water47 HF at the start of k=8 (thresh 1e-6, 693 nodes per orbital expected, four A100s),
/// the 235 orbitals in one graph held about 236 GB of device and pinned host memory, 44 trees of
/// psi per orbital. Screened as mul_sparse, the products no longer follow the potential's
/// refinement: all 235 in one graph evict only slightly at k=8 (a pool share of 0.2 against all
/// of it), 118 per graph do not.
static constexpr double vpsi_psi_trees = 24.0;

std::size_t device_vpsi_tile(World& world, DeviceFunctions& psi, double min_nodes_per_orbital) {
    const double N = double(psi.size());
    double local_nodes = local_orbital_nodes(psi);
    const double local_pool = double(local_device_pool_bytes());
    double nodes = local_nodes;
    world.gop.sum(nodes);
    if (nodes == 0 || N == 0) return 0;
    // orbitals not yet refined for this threshold: sized for the orbitals they will become
    const bool floored = min_nodes_per_orbital * N > nodes;
    if (floored) {
        const double scale = min_nodes_per_orbital * N / nodes;
        local_nodes *= scale;
        nodes *= scale;
    }
    const double k = FunctionDefaults<3>::get_k();
    const double node_bytes = 8.0 * 8 * k * k * k;   // (2k)^3 doubles
    // the trees of an orbital are distributed over the processes like the orbitals
    const double local_bytes_per_orbital = vpsi_psi_trees * (local_nodes / N) * node_bytes;
    const double share = bsh_pool_share(world);
    const double fit = items_that_fit(world, local_bytes_per_orbital, share * local_pool);
    if (fit < 0) return 0;   // no device pool known: one graph
    double min_pool = local_pool;
    world.gop.min(min_pool);
    const double ntiles = std::ceil(N / std::max(fit, 1.0));
    const std::size_t tile = fit >= N ? 0 : std::size_t(std::ceil(N / ntiles));
    if (world.rank() == 0)
        print("device V*psi:", std::size_t(N), "orbitals in", std::size_t(ntiles), "tile(s) (",
              std::size_t(nodes / N), floored ? "nodes per orbital (expected; fewer now), about" : "nodes per orbital, about",
              std::lround(vpsi_psi_trees * (nodes / N) * node_bytes / 1e6), "MB per orbital; ",
              std::lround(100 * share), "% of the smallest device pool,", std::lround(min_pool / 1e9), "GB )");
    return tile;
}

namespace {

/// the sets of an exchange K arg_i = sum_k ket_k G(bra_k arg_i) (device_exchange); with symmetric,
/// arg is ket and bra_k ket_i = bra_i ket_k
struct ExchangeSets {
    DeviceFunctions* bra;
    DeviceFunctions* ket;
    DeviceFunctions* arg;
    bool symmetric;
};

/// The destination screen of the exchange potentials V_p = G(bra_k arg_i) of a convolution whose
/// function `offset + k` is the pair pairs[offset + k] = (k, i): V_p is multiplied by ket_k (into
/// K arg_i), and with the symmetry used also by ket_i (into K arg_k), so its factor in a box is the
/// sup bound of ket_k there, or the larger of those of ket_k and ket_i, capped at one (the host
/// Exchange's screen, exchangeoperator.cc). Empty without bounds.
DeviceConvolutionScreen exchange_pair_screen(std::shared_ptr<const DeviceSupBounds> sup,
                                             std::vector<std::pair<long, long>> pairs, bool symmetric) {
    if (!sup) return {};
    return [sup = std::move(sup), pairs = std::move(pairs), symmetric](const Key<3>& key, std::size_t offset,
                                                                      std::size_t n, double* factors) {
        thread_local std::vector<double> S;   // the bound of every ket in the box
        S.resize(sup->size());
        sup->bounds(key, S.data());
        for (std::size_t k = 0; k < n; ++k) {
            const auto [a, b] = pairs.at(offset + k);
            factors[k] = std::min(1.0, symmetric ? std::max(S[a], S[b]) : S[a]);
        }
        return true;
    };
}

/// the blocks (a, b), a <= b, of the pairs of nb groups in rounds, every group in one block of
/// each round: a round-robin tournament (circle method). With nb odd, the group paired with the
/// dummy nb does its own block (a, a); with nb even, the blocks (a, a) form a last round.
std::vector<std::vector<std::pair<int, int>>> exchange_rounds(int nb) {
    const int n = nb + nb % 2;
    std::vector<int> ring(n);
    for (int x = 0; x < n; ++x) ring[x] = x;
    std::vector<std::vector<std::pair<int, int>>> rounds;
    for (int r = 0; r < n - 1; ++r) {
        std::vector<std::pair<int, int>> round;
        for (int k = 0; k < n / 2; ++k) {
            const int x = ring[k], y = ring[n - 1 - k];
            if (x == nb) round.emplace_back(y, y);
            else if (y == nb) round.emplace_back(x, x);
            else round.emplace_back(std::min(x, y), std::max(x, y));
        }
        rounds.push_back(std::move(round));
        std::rotate(ring.begin() + 1, ring.end() - 1, ring.end());   // all but the first
    }
    if (nb % 2 == 0) {
        std::vector<std::pair<int, int>> diagonal;
        for (int a = 0; a < nb; ++a) diagonal.emplace_back(a, a);
        rounds.push_back(std::move(diagonal));
    }
    return rounds;
}

/// the blocks (a, b) of the pairs of na groups of kets and nb groups of arguments, without the
/// symmetry: round r has the blocks ((b + r) % na, b) of every argument group b, so that each
/// round contributes to every group of K (a ket group is in several blocks of a round when nb > na)
std::vector<std::vector<std::pair<int, int>>> exchange_rounds(int na, int nb) {
    std::vector<std::vector<std::pair<int, int>>> rounds(na);
    for (int r = 0; r < na; ++r)
        for (int b = 0; b < nb; ++b) rounds[r].emplace_back((b + r) % na, b);
    return rounds;
}

/// pairs (k, i) of the kets (global indices) of group a and the arguments of group b (with the
/// symmetry: of the orbitals of the block of groups a <= b, k <= i)
struct PairChunk { int a, b; std::vector<std::pair<long, long>> pairs; };

/// one tile of the exchange with the functions in several groups: the pairs of `chunks`, their
/// contributions added to K (empty: K is their sum, and every argument group must be in a chunk)
void exchange_tile_grouped(World& world, const ExchangeSets& x, DeviceOperatorCache& cache,
                           const std::vector<PairChunk>& chunks, DeviceFunctions& K,
                           std::shared_ptr<const DeviceSupBounds> sup) {
    const double thresh = FunctionDefaults<3>::get_thresh();
    // the screening of the products, as the host Exchange's mul_sparse(..., mul_tol)
    const double mul_tol = thresh * 0.1;
    // the kets' groups (those of the bra) and the arguments' (with the symmetry, the same)
    const DeviceLayout LO = layout_of(*x.ket), LR = layout_of(*x.arg);
    const auto off_o = [&](int b) { return long(LO->offset(mra::FunctionGroup(b))); };
    const auto size_o = [&](int b) { return long(LO->group_size(mra::FunctionGroup(b))); };
    const auto off_r = [&](int b) { return long(LR->offset(mra::FunctionGroup(b))); };
    const auto size_r = [&](int b) { return long(LR->group_size(mra::FunctionGroup(b))); };

    // the blocks: the pairs (k, i) of a and b, computed by the group `home` (of the kets with
    // on_arg false, of the arguments otherwise), which alternates between a and b (as for
    // matrix_inner)
    struct Home { bool on_arg; int group; };
    struct Block { int a, b; Home home; std::vector<std::pair<long, long>> pairs; };
    std::vector<Block> blocks;
    for (const PairChunk& c : chunks) {
        const bool at_b = (c.a + c.b) % 2 == 1;
        // with the symmetry both groups are the kets'
        blocks.push_back({c.a, c.b, {at_b && !x.symmetric, at_b ? c.b : c.a}, c.pairs});
    }
    // the directed products of each block by the argument group of their targets: (target,
    // source, pair in the block), the source a ket. Without the symmetry, a pair (k, i) gives
    // ket_k V to arg_i; with it, a block of one group has one set of them, a block of two one per group.
    struct Directed { int block, t, s; std::vector<std::array<long, 3>> d; };
    std::vector<Directed> dirs;
    for (int q = 0; q < int(blocks.size()); ++q) {
        const Block& B = blocks[q];
        if (!x.symmetric) {
            Directed d{q, B.b, B.a, {}};
            for (long p = 0; p < long(B.pairs.size()); ++p) d.d.push_back({B.pairs[p].second, B.pairs[p].first, p});
            dirs.push_back(std::move(d));
            continue;
        }
        Directed da{q, B.a, B.b, {}}, db{q, B.b, B.a, {}};
        for (long p = 0; p < long(B.pairs.size()); ++p) {
            const auto [i, j] = B.pairs[p];
            da.d.push_back({i, j, p});
            if (i != j) (B.a == B.b ? da : db).d.push_back({j, i, p});
        }
        dirs.push_back(std::move(da));
        if (B.a != B.b) dirs.push_back(std::move(db));
    }

    // the layouts of the sets per block and per directed set, where their block's home group is
    const auto layout = [&](const std::vector<mra::size_type>& sizes, const std::vector<Home>& homes) {
        std::vector<std::pair<int, int>> ranges, slots;
        for (const Home& h : homes) {
            const auto& P = (h.on_arg ? LR : LO)->procs();
            ranges.push_back(P.group_pes(mra::FunctionGroup(h.group)));
            slots.push_back(P.group_slot(mra::FunctionGroup(h.group)));
        }
        return std::make_shared<const mra::FunctionGroupLayout>(
            sizes, mra::FunctionGroupProcs(std::move(ranges), LO->procs().num_pes(), std::move(slots)));
    };
    std::vector<mra::size_type> s_a, s_b, s_p, s_s, s_v, s_d, s_t;
    std::vector<Home> h_q, h_r;
    for (const Block& B : blocks) {
        s_a.push_back(size_o(B.a));
        s_b.push_back(size_r(B.b));
        s_p.push_back(B.pairs.size());
        h_q.push_back(B.home);
    }
    for (const Directed& D : dirs) {
        s_s.push_back(size_o(D.s));
        s_v.push_back(blocks[D.block].pairs.size());
        s_d.push_back(D.d.size());
        s_t.push_back(size_r(D.t));
        h_r.push_back(blocks[D.block].home);
    }
    const DeviceLayout LA = layout(s_a, h_q), LB = layout(s_b, h_q), LP = layout(s_p, h_q);
    const DeviceLayout LS = layout(s_s, h_r), LV = layout(s_v, h_r), LD = layout(s_d, h_r), LT = layout(s_t, h_r);

    // the matrices selecting the factors, within each block or directed set
    std::vector<Tensor<double>> Ua, Ub, Uc, Uw, Us;
    for (const Block& B : blocks) {
        const long T = long(B.pairs.size());
        Ua.emplace_back(size_o(B.a), T);
        Ub.emplace_back(size_r(B.b), T);
        for (long p = 0; p < T; ++p) {
            Ua.back()(B.pairs[p].first - off_o(B.a), p) = 1.0;
            Ub.back()(B.pairs[p].second - off_r(B.b), p) = 1.0;
        }
    }
    for (const Directed& D : dirs) {
        const long nd = long(D.d.size());
        Uc.emplace_back(size_o(D.s), nd);
        Uw.emplace_back(long(blocks[D.block].pairs.size()), nd);
        Us.emplace_back(nd, size_r(D.t));
        for (long d = 0; d < nd; ++d) {
            const auto [target, source, p] = D.d[d];
            Uc.back()(source - off_o(D.s), d) = 1.0;
            Uw.back()(p, d) = 1.0;
            Us.back()(d, target - off_r(D.t)) = 1.0;
        }
    }
    // where the nodes of a group go: the blocks and directed sets that use it
    std::vector<std::vector<int>> to_a(LO->num_groups()), to_b(LR->num_groups()), to_s(LO->num_groups()),
        v_to(blocks.size());
    for (int q = 0; q < int(blocks.size()); ++q) {
        to_a[blocks[q].a].push_back(q);
        to_b[blocks[q].b].push_back(q);
    }
    for (int r = 0; r < int(dirs.size()); ++r) {
        to_s[dirs[r].s].push_back(r);
        v_to[dirs[r].block].push_back(r);
    }
    const auto targets = [](std::vector<std::vector<int>> to) {
        return [to = std::move(to)](int b) { return to[b]; };
    };

    DeviceGraph g(world, "exchange");
    // each set fed once, also when it has several roles
    auto f_bra = g.feed(*x.bra, true);
    auto f_ket = (x.ket == x.bra) ? f_bra : g.feed(*x.ket, true);
    auto f_arg = (x.arg == x.ket) ? f_ket : (x.arg == x.bra) ? f_bra : g.feed(*x.arg, true);
    // [ttg: regroup x2 + transform x2 + multiply + compress/truncate], per block
    auto A = g.transform(g.regroup(f_bra, LA, targets(to_a), "x-to-A"), Ua, LP, 0.0, "x-A");
    auto Bf = g.transform(g.regroup(f_arg, LB, targets(to_b), "x-to-B"), Ub, LP, 0.0, "x-B");
    auto pair = g.multiply(A, Bf, thresh, "x-pair", mul_tol);
    // [ttg: nonstandard + convolution + compress/truncate], all pairs in one convolution; the pairs
    // of the convolution's set are those of the blocks, in order (the groups of LP)
    std::vector<std::pair<long, long>> set_pairs;
    for (const Block& B : blocks) set_pairs.insert(set_pairs.end(), B.pairs.begin(), B.pairs.end());
    auto v = g.convolution(cache.exchange_op, pair, thresh, &cache,
                           exchange_pair_screen(sup, std::move(set_pairs), x.symmetric), exchange_compact);
    // [ttg: regroup x2 + transform x2 + multiply + compress + transform], per directed set
    auto C = g.transform(g.regroup(f_ket, LS, targets(to_s), "x-to-C"), Uc, LD, 0.0, "x-C");
    auto W = g.transform(g.regroup(v, LV, targets(v_to), "x-to-W"), Uw, LD, 0.0, "x-W");
    auto kp = g.transform(g.multiply(C, W, 0.0, "x-dir", mul_tol), Us, LT, 0.0, "x-sum");
    // the contributions to their argument groups, summed there (and to K so far)
    std::vector<std::pair<DeviceGraph::Functions, std::function<int(int)>>> parts;
    parts.emplace_back(kp, [targets = std::vector<int>([&] {
        std::vector<int> t;
        for (const Directed& D : dirs) t.push_back(D.t);
        return t;
    }())](int r) { return targets[r]; });
    if (K.size() != 0) parts.emplace_back(g.feed(K, false), [](int c) { return c; });
    g.store(g.sum_into(parts, LR, "x-K"), K);
    g.execute();
}

/// the exchange of the sets x with the functions in several groups, in tiles of `tile` pairs (0: one)
DeviceFunctions exchange_grouped(World& world, const ExchangeSets& x, DeviceOperatorCache& cache, std::size_t tile,
                                 std::shared_ptr<const DeviceSupBounds> sup) {
    const DeviceLayout LO = layout_of(*x.ket), LR = layout_of(*x.arg);
    // The rounds, each cut into parts of at most `tile` pairs: every block of the round
    // contributes a chunk of its pairs to each part (the first chunk is never empty, so the
    // first part, which starts K, reaches every group). Consecutive parts form the tiles.
    const auto off_o = [&](int b) { return long(LO->offset(mra::FunctionGroup(b))); };
    const auto size_o = [&](int b) { return long(LO->group_size(mra::FunctionGroup(b))); };
    const auto off_r = [&](int b) { return long(LR->offset(mra::FunctionGroup(b))); };
    const auto size_r = [&](int b) { return long(LR->group_size(mra::FunctionGroup(b))); };
    const auto rounds = x.symmetric ? exchange_rounds(int(LO->num_groups()))
                                    : exchange_rounds(int(LO->num_groups()), int(LR->num_groups()));
    std::vector<std::vector<PairChunk>> parts;
    for (const auto& round : rounds) {
        std::vector<PairChunk> blocks;
        std::size_t npairs = 0;
        for (const auto& [a, b] : round) {
            PairChunk q{a, b, {}};
            for (long k = off_o(a); k < off_o(a) + size_o(a); ++k)
                for (long i = (x.symmetric && a == b) ? k : off_r(b); i < off_r(b) + size_r(b); ++i)
                    q.pairs.emplace_back(k, i);
            npairs += q.pairs.size();
            blocks.push_back(std::move(q));
        }
        // part k holds chunk k of every block, chunks of ceil(T/m) of a block's T pairs; m
        // grows until each part fits a tile, or the chunks are single pairs
        std::size_t max_block = 0;
        for (const PairChunk& q : blocks) max_block = std::max(max_block, q.pairs.size());
        const auto part_pairs = [&](std::size_t m, std::size_t k) {
            std::size_t n = 0;
            for (const PairChunk& q : blocks) {
                const std::size_t c = (q.pairs.size() + m - 1) / m;
                n += std::min(q.pairs.size(), (k + 1) * c) - std::min(q.pairs.size(), k * c);
            }
            return n;
        };
        std::size_t m = (tile == 0) ? 1 : std::max<std::size_t>(1, (npairs + tile - 1) / tile);
        while (tile != 0 && m < max_block && part_pairs(m, 0) > tile) ++m;
        for (std::size_t k = 0; k < m; ++k) {
            std::vector<PairChunk> part;
            for (const PairChunk& q : blocks) {
                const std::size_t c = (q.pairs.size() + m - 1) / m;   // chunk size
                const std::size_t p0 = std::min(k * c, q.pairs.size()), p1 = std::min(p0 + c, q.pairs.size());
                if (p0 < p1) part.push_back({q.a, q.b, {q.pairs.begin() + p0, q.pairs.begin() + p1}});
            }
            if (!part.empty()) parts.push_back(std::move(part));
        }
    }
    const auto npairs = [](const std::vector<PairChunk>& part) {
        std::size_t n = 0;
        for (const PairChunk& q : part) n += q.pairs.size();
        return n;
    };
    DeviceFunctions K;
    for (std::size_t r0 = 0; r0 < parts.size();) {
        std::vector<PairChunk> chunks = parts[r0];
        std::size_t r1 = r0 + 1, count = npairs(parts[r0]);
        while (r1 < parts.size() && (tile == 0 || count + npairs(parts[r1]) <= tile)) {
            count += npairs(parts[r1]);
            chunks.insert(chunks.end(), parts[r1].begin(), parts[r1].end());
            ++r1;
        }
        exchange_tile_grouped(world, x, cache, chunks, K, sup);
        r0 = r1;
    }
    return K;
}

/// whether a and b have the same groups of the same sizes
bool same_groups(const DeviceLayout& a, const DeviceLayout& b) {
    if (a->num_groups() != b->num_groups()) return false;
    for (mra::FunctionGroup g = 0; g < a->num_groups(); ++g)
        if (a->offset(g) != b->offset(g) || a->group_size(g) != b->group_size(g)) return false;
    return true;
}

} // namespace

namespace {

/// Whether the exchange's products take their factors by index (DeviceGraph::multiply_indexed)
/// instead of from selections formed by transforms (MRA_TTG_EXCHANGE_INDEXED=0)
bool exchange_indexed() {
    static const bool indexed = [] {
        const char* e = std::getenv("MRA_TTG_EXCHANGE_INDEXED");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return indexed;
}

DeviceFunctions exchange_impl(World& world, DeviceFunctions& bra, DeviceFunctions& ket, DeviceFunctions& arg,
                              bool symmetric, double lo, DeviceOperatorCache& cache, std::size_t tile,
                              double min_nodes_per_orbital, bool apply_screen) {
    MADNESS_CHECK_THROW(bra.size() == ket.size(), "device_exchange: bra and ket of different sizes");
    MADNESS_CHECK_THROW(same_groups(layout_of(bra), layout_of(ket)),
                        "device_exchange: bra and ket in different groups");
    // the symmetric pairs k <= i walk the kets as the arguments (cf. the host Exchange, which takes
    // the general path for any other set)
    MADNESS_CHECK_THROW(!symmetric || &arg == &ket, "device_exchange: symmetric needs the kets as the argument");
    const ExchangeSets x{&bra, &ket, &arg, symmetric};
    const long N = long(ket.size()), M = long(arg.size());
    const double thresh = FunctionDefaults<3>::get_thresh();
    // the screening of the products, as the host Exchange's mul_sparse(..., mul_tol)
    const double mul_tol = thresh * 0.1;
    if (!cache.exchange_op) cache.exchange_op = poperatorT(CoulombOperatorPtr(world, lo, thresh));
    const double npairs = symmetric ? double(N) * double(N + 1) / 2 : double(N) * double(M);
    if (tile == device_exchange_auto_tile)
        tile = exchange_tile(world, ket, &arg == &ket ? nullptr : &arg, npairs, min_nodes_per_orbital);

    // the destination screen of the potentials (hfex_apply_screen): the kets' sup bounds, once
    // for all tiles
    std::shared_ptr<const DeviceSupBounds> sup;
    if (apply_screen) {
        const double t0 = wall_time();
        {
            DeviceRange range("Exchange sup bounds");
            sup = std::make_shared<const DeviceSupBounds>(device_sup_bounds(world, ket));
        }
        if (world.rank() == 0)
            print("device exchange: apply screen, sup bounds of", sup->size(), "orbitals in", sup->num_boxes(),
                  "boxes in", wall_time() - t0, "s");
    }

    if (layout_of(ket)->num_groups() > 1 || layout_of(arg)->num_groups() > 1)
        return exchange_grouped(world, x, cache, tile, sup);

    // the pairs (k, i): with the symmetry k <= i of the orbitals, otherwise every ket with every argument
    std::vector<std::pair<long, long>> pairs;
    for (long k = 0; k < N; ++k)
        for (long i = symmetric ? k : 0; i < (symmetric ? N : M); ++i) pairs.emplace_back(k, i);
    if (tile == 0) tile = pairs.size();

    // Tiles per graph (MRA_TTG_EXCHANGE_OVERLAP, default exchange_overlap_tiles): within a graph,
    // a tile starts once the convolution of the previous one is complete (the norm reduction of
    // its V finishes only after every node of V), so its products and convolution run while the
    // previous tile forms its directed products and contributions to K, on GPUs that would
    // otherwise idle until that tile's last device finishes. Only one convolution, the bulk of a
    // tile's memory, is in flight at a time. The tiles' contributions are summed in the graph; a
    // graph ends with a fence, as a tile used to.
    const std::size_t ntiles = (pairs.size() + tile - 1) / tile;
    const std::size_t per_graph = std::max<std::size_t>(1, [] {
        const char* v = std::getenv("MRA_TTG_EXCHANGE_OVERLAP");
        return v ? std::size_t(std::max(1L, std::atol(v))) : exchange_overlap_tiles;
    }());
    // The tiles are contiguous rows of pairs, not spread over all orbitals as the BSH residual's
    // (device_spread_tiles): a tile's functions are stored together, node by node, so a tile of
    // pairs of every orbital spans the whole volume and its transforms and products work on many
    // more nodes. Dealing the pairs to the tiles (water20 at k=8, 4 A100s) balanced the devices
    // slightly better but took 23% more kernel time and twice the transfers between devices, and
    // evicted: the exchange went from 131 to 210 s over the protocol.

    DeviceFunctions K;
    for (std::size_t t0 = 0; t0 < ntiles; t0 += per_graph) {
        DeviceGraph g(world, "exchange");
        // each set fed once, also when it has several roles
        auto f_bra = g.feed(bra, true);
        auto f_ket = (&ket == &bra) ? f_bra : g.feed(ket, true);
        auto f_arg = (&arg == &ket) ? f_ket : (&arg == &bra) ? f_bra : g.feed(arg, true);
        std::optional<DeviceGraph::Functions> acc;   // the contributions of this graph's tiles so far
        std::optional<DeviceGraph::Result> prev_v;   // the norms of the latest tile's V
        // The norm trees the screened products need of their factors, the orbitals and V: one
        // tree of each set (computed once per graph for the orbitals), read by index or selected
        // from (A, B, C and W of the transform path) instead of computed per tile.
        std::map<int, DeviceGraph::NormTree> orbital_trees;
        const auto tree_of = [&](DeviceGraph::Functions f) {
            auto it = orbital_trees.find(f.id);
            if (it == orbital_trees.end()) it = orbital_trees.emplace(f.id, g.norm_tree(f)).first;
            return it->second;
        };
        for (std::size_t t = t0; t < std::min(ntiles, t0 + per_graph); ++t) {
            const std::size_t p0 = t * tile;
            const long T = long(std::min(tile, pairs.size() - p0));
            // the directed products of this tile: (target argument, source ket, pair)
            struct Directed { long target, source, pair; };
            std::vector<Directed> dirs;
            for (long p = 0; p < T; ++p) {
                const auto [k, i] = pairs[p0 + p];
                dirs.push_back({i, k, p});
                if (symmetric && k != i) dirs.push_back({k, i, p});
            }
            const long D = long(dirs.size());
            Tensor<double> Ua(N, T), Ub(M, T), Uc(N, D), Uw(T, D), Us(D, M);
            for (long p = 0; p < T; ++p) {
                Ua(pairs[p0 + p].first, p) = 1.0;
                Ub(pairs[p0 + p].second, p) = 1.0;
            }
            for (long d = 0; d < D; ++d) {
                Uc(dirs[d].source, d) = 1.0;
                Uw(dirs[d].pair, d) = 1.0;
                Us(d, dirs[d].target) = 1.0;
            }
            // a selection from a set: right away, or once the V whose norms are `after` is
            // complete (the set's nodes wait in the transform until then)
            const auto select = [&](DeviceGraph::Functions f, const Tensor<double>& U,
                                    std::optional<DeviceGraph::Result> after, const char* name) {
                if (!after) return g.transform(f, U, 0.0, name);
                auto m = g.decide(*after, [U](const Tensor<double>&) { return U; });
                return g.transform(f, m, std::size_t(U.dim(1)), 0.0);
            };
            DeviceGraph::Functions kp;
            if (exchange_indexed()) {
                // The products take their factors from the orbitals and from V by index
                // (DeviceGraph::multiply_indexed), without forming the selections A, B, C and W.
                std::vector<long> ia, ib, ic, iw;
                for (long p = 0; p < T; ++p) {
                    ia.push_back(pairs[p0 + p].first);
                    ib.push_back(pairs[p0 + p].second);
                }
                for (long d = 0; d < D; ++d) {
                    ic.push_back(dirs[d].source);
                    iw.push_back(dirs[d].pair);
                }
                // [ttg: multiply + compress/truncate], after the previous tile's V is complete
                std::optional<DeviceGraph::Matrix> after;
                if (prev_v) after = g.decide(*prev_v, [](const Tensor<double>&) { return Tensor<double>(1, 1); });
                auto pair = g.multiply_indexed(f_bra, ia, f_arg, ib, thresh, "x-pair", mul_tol, tree_of(f_bra),
                                               tree_of(f_arg), after);
                // [ttg: nonstandard + convolution + compress/truncate], all pairs in one convolution
                auto v = g.convolution(cache.exchange_op, pair, thresh, &cache,
                                       exchange_pair_screen(sup, {pairs.begin() + p0, pairs.begin() + p0 + T},
                                                            symmetric),
                                       exchange_compact);
                // V's norm tree, for the directed products' screening; its norms arrive once V is complete
                DeviceGraph::Result v_norms;
                const auto v_tree = g.norm_tree(v, &v_norms);
                prev_v = v_norms;
                // [ttg: multiply + compress + transform (sum over the sources)]
                kp = g.transform(g.multiply_indexed(f_ket, ic, v, iw, 0.0, "x-dir", mul_tol, tree_of(f_ket), v_tree),
                                 Us, 0.0, "x-sum");
            } else {
                // the selected functions, for the norm trees
                DeviceGraph::NormSelection na{tree_of(f_bra), {}}, nb{tree_of(f_arg), {}};
                for (long p = 0; p < T; ++p) {
                    na.cols.push_back(pairs[p0 + p].first);
                    nb.cols.push_back(pairs[p0 + p].second);
                }
                // [ttg: transform x2 + multiply + compress/truncate], after the previous tile's V
                auto pair = g.multiply(select(f_bra, Ua, prev_v, "x-A"), select(f_arg, Ub, prev_v, "x-B"), thresh,
                                       "x-pair", mul_tol, &na, &nb);
                // [ttg: nonstandard + convolution + compress/truncate], all pairs in one convolution
                auto v = g.convolution(cache.exchange_op, pair, thresh, &cache,
                                       exchange_pair_screen(sup, {pairs.begin() + p0, pairs.begin() + p0 + T}, symmetric),
                                       exchange_compact);
                // V's norm tree, for the directed products' screening; its norms arrive once V is complete
                DeviceGraph::Result v_norms;
                DeviceGraph::NormSelection nc{tree_of(f_ket), {}}, nw{g.norm_tree(v, &v_norms), {}};
                for (long d = 0; d < D; ++d) {
                    nc.cols.push_back(dirs[d].source);
                    nw.cols.push_back(dirs[d].pair);
                }
                prev_v = v_norms;
                // [ttg: transform x2 + multiply + compress + transform (sum over the sources)]; the
                // sources (the kets of 2T or T directed products) are selected once V is complete, not
                // held through the convolution
                kp = g.transform(g.multiply(select(f_ket, Uc, prev_v, "x-C"), g.transform(v, Uw, 0.0, "x-W"), 0.0,
                                            "x-dir", mul_tol, &nc, &nw),
                                 Us, 0.0, "x-sum");
            }
            acc = acc ? g.gaxpy(1.0, *acc, 1.0, kp, 0.0) : kp;
        }
        if (K.size() == 0) {
            g.store(*acc, K);
        } else {
            g.store(g.gaxpy(1.0, g.feed(K, false), 1.0, *acc, 0.0), K);
        }
        g.execute();
    }
    return K;
}

} // namespace

DeviceFunctions device_exchange(World& world, DeviceFunctions& bra, DeviceFunctions& ket, DeviceFunctions& arg,
                                bool symmetric, double lo, DeviceOperatorCache& cache, std::size_t tile,
                                double min_nodes_per_orbital, bool apply_screen) {
    device_ops::convolution_screen_stats(); // reset
    device_ops::convolution_compact_stats(); // reset
    DeviceFunctions K = exchange_impl(world, bra, ket, arg, symmetric, lo, cache, tile, min_nodes_per_orbital,
                                      apply_screen);
    {
        const auto cs = device_ops::convolution_compact_stats();
        std::array<double, 4> cv;
        for (int i = 0; i < 4; ++i) cv[i] = double(cs[i]);
        world.gop.sum(cv.data(), cv.size());
        const long N = long(ket.size()), M = long(arg.size());
        const double npairs = symmetric ? double(N) * double(N + 1) / 2 : double(N) * double(M);
        if (world.rank() == 0 && cv[0] > 0)
            print("device exchange compaction:", std::size_t(cv[0]), "nodes,", cv[1] / npairs / 1e6, "->",
                  cv[2] / npairs / 1e6, "MB per pair; all-zero nodes left", std::size_t(cv[3]));
    }
    if (apply_screen) {
        // the contributions (source box -> neighbor box) of the potentials' convolutions that the
        // operator test kept, and those the destination screen dropped of them
        auto [candidates, pruned] = device_ops::convolution_screen_stats();
        double c = double(candidates), p = double(pruned);
        world.gop.sum(c);
        world.gop.sum(p);
        if (world.rank() == 0)
            print("device exchange: apply screen dropped", std::size_t(p), "of", std::size_t(c),
                  "convolution contributions (", c > 0 ? 100.0 * p / c : 0.0, "% )");
    }
    return K;
}

DeviceFunctions device_exchange(World& world, DeviceFunctions& psi, double lo, DeviceOperatorCache& cache,
                                std::size_t tile, double min_nodes_per_orbital, bool apply_screen) {
    return device_exchange(world, psi, psi, psi, true, lo, cache, tile, min_nodes_per_orbital, apply_screen);
}

} // namespace madness
