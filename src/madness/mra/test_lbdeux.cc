/// Unit tests for the LoadBalanceDeux load balancers and their process maps.
///
/// LBDeuxPmap: each map is written by hand, so that every case reaches one lookup branch or one
/// constructor check. The ranks are only labels here, checked against nproc, not against the size
/// of the World.
///
/// Space-filling-curve balancer (LoadBalanceDeux::load_balance_sfc, SFCPmap): the functions are
/// Slater cusps at different places and of different widths, so their trees are deep in a few
/// places and the cost is far from uniform in space.

#include <bit>
#include <cstdint>
#include <madness/mra/mra.h>
#include <madness/mra/lbdeux.h>
#include <madness/world/test_utilities.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace madness;

template <std::size_t NDIM>
using Assignment = std::vector<std::pair<Key<NDIM>, ProcessID>>;

/// Rank bound for the hand-written maps, which use the ranks 0, 1 and 2
static constexpr ProcessID nproc = 3;

static Key<1> key1(Level n, Translation l) {
    return {n, vec(l)};
}

static Key<3> key3(Level n, Translation x, Translation y, Translation z) {
    return {n, vec(x, y, z)};
}

/// True only for MadnessException. An old-style `throw "..."` or a clean return is a failure.
template <std::size_t NDIM>
static bool constructor_throws(const Assignment<NDIM>& assignment) {
    try {
        LBDeuxPmap<NDIM> pmap(assignment, nproc);
    } catch (const MadnessException&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

/// Mapped tree, with a distinct rank for each entry:
///
///     (0,0) -> 0
///       (1,1) -> 1
///         (2,2) -> 2
static int test_nearest_ancestor(World& world) {
    test_output t("owner() returns the nearest mapped ancestor", world.rank() == 0);
    const LBDeuxPmap<1> pmap(Assignment<1>{{Key<1>(0), 0}, {key1(1, 1), 1}, {key1(2, 2), 2}}, nproc);

    t.checkpoint(pmap.owner(Key<1>(0)), 0, "exact key at the root");
    t.checkpoint(pmap.owner(key1(1, 1)), 1, "exact key at an interior level");
    t.checkpoint(pmap.owner(key1(2, 2)), 2, "exact key at the deepest level");
    t.checkpoint(pmap.owner(key1(3, 4)), 2, "child of the deepest entry");
    t.checkpoint(pmap.owner(key1(4, 9)), 2, "grandchild of the deepest entry");
    t.checkpoint(pmap.owner(key1(2, 3)), 1, "mapped sibling is not an ancestor");
    t.checkpoint(pmap.owner(key1(3, 1)), 0, "grandchild of an unmapped key goes to the root");
    return t.end();
}

/// Each level-20 key below has the translation of its level-3 ancestor in the high 3 bits. The
/// two level-3 entries are siblings, so a lookup that stops one level too high finds neither.
static int test_key_below_deepest_level(World& world) {
    test_output t("owner() resolves a key below the deepest entry", world.rank() == 0);
    const LBDeuxPmap<3> pmap(Assignment<3>{{Key<3>(0), 0}, {key3(3, 5, 2, 7), 1}, {key3(3, 5, 2, 6), 2}}, nproc);

    t.checkpoint(pmap.owner(key3(20, 667705, 262145, 1048575)), 1, "level 20 inside (3,[5,2,7])");
    t.checkpoint(pmap.owner(key3(20, 667705, 262145, 917503)), 2, "level 20 inside (3,[5,2,6])");
    t.checkpoint(pmap.owner(key3(20, 0, 0, 0)), 0, "level 20 outside both subtrees");
    return t.end();
}

/// A level-0 key with a nonzero translation is not in the box, and only such a key can reach this
/// branch, because the constructor requires the root.
static int test_unmatched_level_zero_key_throws(World& world) {
    test_output t("owner() throws if no ancestor matches", world.rank() == 0);
    const LBDeuxPmap<1> pmap(Assignment<1>{{Key<1>(0), 0}}, nproc);
    bool threw = false;
    try {
        pmap.owner(key1(0, 1));
    } catch (const MadnessException&) {
        threw = true;
    } catch (...) {
    }
    t.checkpoint(threw, "level-0 key with a nonzero translation");
    return t.end();
}

static int test_missing_root_throws(World& world) {
    test_output t("constructor rejects a map without the root", world.rank() == 0);
    t.checkpoint(constructor_throws<1>({{key1(1, 0), 0}, {key1(1, 1), 1}}), "only level-1 keys");
    t.checkpoint(constructor_throws<1>({}), "empty assignment");
    return t.end();
}

static int test_duplicate_key_throws(World& world) {
    test_output t("constructor rejects a duplicate key", world.rank() == 0);
    t.checkpoint(constructor_throws<1>({{Key<1>(0), 0}, {key1(1, 1), 1}, {key1(1, 1), 1}}), "same rank");
    t.checkpoint(constructor_throws<1>({{Key<1>(0), 0}, {key1(1, 1), 1}, {key1(1, 1), 2}}), "different rank");
    return t.end();
}

static int test_rank_out_of_range_throws(World& world) {
    test_output t("constructor rejects a rank out of range", world.rank() == 0);
    t.checkpoint(constructor_throws<1>({{Key<1>(0), 0}, {key1(1, 1), -1}}), "negative rank");
    t.checkpoint(constructor_throws<1>({{Key<1>(0), 0}, {key1(1, 1), nproc}}), "rank equal to nproc");
    t.checkpoint(!constructor_throws<1>({{Key<1>(0), 0}, {key1(1, 1), nproc - 1}}), "rank nproc-1 is accepted");
    return t.end();
}

static double gaussian(const coord_3d& r) {
    return exp(-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
}

/// A negative cost at the root stands in for roundoff in its residual. The real residual can only
/// go below zero after all children split off, which needs a large fac in load_balance().
struct NegativeRootCost {
    static constexpr double root_cost = -1.e-3;
    double operator()(const Key<3>& key, const FunctionNode<double, 3>&) const {
        return (key.level() == 0) ? root_cost : 1.0;
    }
};

/// A guard, not a regression test: a zero root cost passed the old `cost >= 0` filter too.
struct ZeroCost {
    double operator()(const Key<3>&, const FunctionNode<double, 3>&) const {
        return 0.0;
    }
};

struct NaNCost {
    double operator()(const Key<3>& key, const FunctionNode<double, 3>&) const {
        // Materialize NaN through a volatile integer read so -ffast-math
        // (-ffinite-math-only) cannot fold `(cond) ? NaN : 1.0` to `1.0`.
        volatile std::uint64_t nan_bits = 0x7ff8000000000000ULL;
        const std::uint64_t bits = nan_bits;
        return (key.level() == 2) ? std::bit_cast<double>(bits) : 1.0;
    }
};

/// A non-finite cost must stop load_balance() on every rank, before it reaches the sort.
static int test_driver_rejects_nonfinite_cost(World& world) {
    test_output t("load_balance() rejects a non-finite cost", world.rank() == 0);
    const real_function_3d f = real_factory_3d(world).f(gaussian);
    LoadBalanceDeux<3> lb(world);
    lb.add_tree(f, NaNCost(), true);
    bool threw = false;
    try {
        lb.load_balance();
    } catch (const MadnessException&) {
        threw = true;
    }
    t.checkpoint(threw, "NaN cost below the root");
    return t.end();
}

/// True if load_balance(fac) splits every child off the root, so that only the root's own cost
/// stays as its residual. partition() tests the remaining cost against 1.1 times the average before
/// it subtracts each child, in descending order, so the last test sees the smallest child.
template <typename costT>
static bool all_children_split_off(World& world, const real_function_3d& f, const costT& cost,
                                   const double root_cost, const double fac) {
    std::vector<double> child_cost(8, 0.0);
    const auto& coeffs = f.get_impl()->get_coeffs();
    for (auto it = coeffs.begin(); it != coeffs.end(); ++it) {
        const Key<3>& key = it->first;
        if (key.level() == 0) continue;
        const Key<3> child = key.parent(key.level() - 1);
        child_cost[4 * child.translation()[0] + 2 * child.translation()[1] + child.translation()[2]] +=
            cost(key, it->second);
    }
    world.gop.sum(child_cost.data(), child_cost.size());
    double total = root_cost;
    for (const double c : child_cost) total += c;
    const double threshold = 1.1 * total / (world.size() * fac);
    const double smallest = *std::min_element(child_cost.begin(), child_cost.end());
    return smallest + root_cost > threshold;
}

/// Runs the real driver, then asks the returned map for the root and for every local function key.
template <typename costT>
static int test_driver_keeps_root(World& world, const std::string& name, const costT& cost, const double fac) {
    test_output t(name, world.rank() == 0);
    const real_function_3d f = real_factory_3d(world).f(gaussian);

    if constexpr (std::is_same_v<costT, NegativeRootCost>) {
        // Without this, the root residual stays positive and the test passes without the fix.
        t.checkpoint(all_children_split_off(world, f, cost, NegativeRootCost::root_cost, fac),
                     "precondition: the root residual goes negative");
    }

    LoadBalanceDeux<3> lb(world);
    lb.add_tree(f, cost, true);

    std::shared_ptr<WorldDCPmapInterface<Key<3>>> pmap;
    try {
        pmap = lb.load_balance(fac);
    } catch (const MadnessException&) {
        // The constructor sees the same broadcast map on every rank, so every rank comes here.
        t.checkpoint(false, "load_balance() returns a map");
        return t.end();
    }
    t.checkpoint(true, "load_balance() returns a map");

    const auto valid_rank = [&world](const ProcessID p) { return p >= 0 && p < world.size(); };
    t.checkpoint(valid_rank(pmap->owner(Key<3>(0))), "the map owns the root");

    bool all_keys_owned = true;
    const auto& coeffs = f.get_impl()->get_coeffs();
    for (auto it = coeffs.begin(); it != coeffs.end(); ++it) {
        all_keys_owned = all_keys_owned && valid_rank(pmap->owner(it->first));
    }
    t.checkpoint(all_keys_owned, "the map owns every local function key");
    return t.end();
}

// ---- space-filling-curve load balancer ----

static const std::size_t D = 3;

/// c * exp(-a |r-R|), cusped at R
class Slater : public FunctionFunctorInterface<double, D> {
    double a, c;
    Vector<double, D> R;
public:
    Slater(double a, double c, const Vector<double, D>& R) : a(a), c(c), R(R) {}
    double operator()(const Vector<double, D>& r) const override {
        double r2 = 0.0;
        for (std::size_t i = 0; i < D; ++i) r2 += (r[i]-R[i]) * (r[i]-R[i]);
        return c * std::exp(-a * std::sqrt(r2));
    }
    std::vector<Vector<double,D>> special_points() const override { return {R}; }
};

/// cost of a node as in the SCF: 1 for a leaf, 8 for an interior node
struct Cost {
    double operator()(const Key<D>&, const FunctionNode<double,D>& node) const {
        return node.has_children() ? 8.0 : 1.0;
    }
};

static std::vector<Function<double,D>> make_functions(World& world) {
    std::vector<Vector<double,D>> centres = {
        {{ 0.0,  0.0,  0.0}},
        {{ 1.3, -0.7,  0.4}},
        {{-2.9,  1.1, -1.2}},
        {{ 3.1,  2.3, -0.6}},
    };
    std::vector<double> alpha = {1.0, 1.7, 2.5, 0.8};
    std::vector<Function<double,D>> v;
    for (std::size_t i = 0; i < centres.size(); ++i)
        v.emplace_back(FunctionFactory<double,D>(world)
                       .functor(std::shared_ptr<FunctionFunctorInterface<double,D>>(
                                    new Slater(alpha[i], 1.0 + 0.1*double(i), centres[i]))));
    reconstruct(world, v);
    return v;
}

/// The cost of the nodes of the functions on this process, summed per part of the map
static std::vector<double> local_part_costs(const std::vector<Function<double,D>>& v, const SFCPmap<D>& map,
                                            int nproc) {
    std::vector<double> cost(nproc*map.num_devices(), 0.0);
    const Cost costfn;
    for (const auto& f : v) {
        for (const auto& [key, node] : f.get_impl()->get_coeffs()) {
            cost[map.owner(key)*map.num_devices() + map.device(key)] += costfn(key, node);
        }
    }
    return cost;
}

/// The range of a box contains the ranges of its children, which tile it in child order.
int test_curve(World& world) {
    test_output t("SFCCode: nested, contiguous ranges");
    using C = SFCCode<D>;
    bool ok = true;
    for (Level n = 0; n < 6; ++n) {
        const Translation m = Translation(1) << n;
        for (Translation x = 0; x < m; x += std::max<Translation>(1, m/5)) {
            for (Translation y = 0; y < m; y += std::max<Translation>(1, m/3)) {
                for (Translation z = 0; z < m; z += std::max<Translation>(1, m/4)) {
                    const Key<D> key(n, Vector<Translation,D>{x, y, z});
                    const uint64_t b = C::code(key), e = b + C::extent(key);
                    uint64_t next = b;
                    // the children in curve order: the Morton order of their translation bits
                    std::vector<Key<D>> kids;
                    for (KeyChildIterator<D> kit(key); kit; ++kit) kids.push_back(kit.key());
                    std::sort(kids.begin(), kids.end(), [](const Key<D>& a, const Key<D>& c) {
                        return C::code(a) < C::code(c);
                    });
                    for (const auto& kid : kids) {
                        ok = ok && C::code(kid) == next && C::extent(kid)*8 == C::extent(key);
                        next = C::code(kid) + C::extent(kid);
                    }
                    ok = ok && next == e;
                }
            }
        }
    }
    // deeper than the curve resolves: the ancestor's position, extent one
    const Key<D> deep(C::max_level + 2, Vector<Translation,D>{5, 6, 7});
    ok = ok && C::code(deep) == C::code(deep.parent(2)) && C::extent(deep) == 1;
    t.checkpoint(ok, "children tile their parent's range");
    return t.end();
}

/// A cut shared by a group of processes (SFCPmap::group_part): the group's members and their
/// devices take the parts in contiguous blocks; a group of all processes gets (owner, device).
/// On a map made up here of 6 processes with 2 devices each, 12 parts tiling the curve.
int test_group_part(World& world) {
    test_output t("SFCPmap::group_part");
    const int nproc = 6, ndevice = 2, nparts = nproc*ndevice;
    std::vector<std::pair<uint64_t,int>> pieces;
    const uint64_t extent = SFCCode<D>::extent(Key<D>(0));
    for (int q = 0; q < nparts; ++q) pieces.emplace_back(q*(extent/nparts), q);
    const SFCPmap<D> map(pieces, nproc, ndevice);

    bool identity = true, ranges = true, blocks = true;
    const Translation m = 16;
    for (Translation x = 0; x < m; ++x)
        for (Translation y = 0; y < m; ++y)
            for (Translation z = 0; z < m; ++z) {
                const Key<D> key(4, Vector<Translation,D>{x, y, z});
                const int q = map.part_of(key);
                const auto [p, d] = map.group_part(key, nproc);
                identity = identity && p == map.owner(key) && d == map.device(key);
                for (int size : {1, 2, 3, 4, 5}) {
                    const auto [member, dev] = map.group_part(key, size);
                    ranges = ranges && member >= 0 && member < size && dev >= 0 && dev < ndevice;
                    // a divisor of nproc: each slot of the group takes nproc/size consecutive parts
                    if (nproc % size == 0) blocks = blocks && member*ndevice + dev == q/(nproc/size);
                }
            }
    t.checkpoint(identity, "a group of all processes: owner and device");
    t.checkpoint(ranges, "members and devices in range");
    t.checkpoint(blocks, "contiguous blocks of parts per member and device");
    return t.end();
}

/// Every process builds the same map, every key maps to a valid process and device, and
/// the cost is balanced across processes and devices.
int test_map(World& world, const std::vector<Function<double,D>>& v, int ndevice, double fac) {
    char title[80];
    snprintf(title, sizeof(title), "load_balance_sfc: %d devices per process, fac %.0f", ndevice, fac);
    test_output t(title);
    const int nproc = world.size();

    LoadBalanceDeux<D> lb(world);
    for (const auto& f : v) lb.add_tree(f, Cost(), false);
    world.gop.fence();
    std::shared_ptr<SFCPmap<D>> map = lb.load_balance_sfc(ndevice, fac);

    // the same on every process: a checksum over all boxes at level 5
    double check = 0.0;
    bool valid = true;
    const Translation m = 32;
    for (Translation x = 0; x < m; ++x)
        for (Translation y = 0; y < m; ++y)
            for (Translation z = 0; z < m; ++z) {
                const Key<D> key(5, Vector<Translation,D>{x, y, z});
                const int p = map->owner(key), d = map->device(key);
                valid = valid && p >= 0 && p < nproc && d >= 0 && d < ndevice;
                check += double((p*ndevice + d + 1) * ((x*m + y)*m + z + 1));
            }
    double cmin = check, cmax = check;
    world.gop.min(cmin);
    world.gop.max(cmax);
    t.checkpoint(valid, "every key maps to a valid process and device");
    t.checkpoint(cmin == cmax, "the map is the same on every process");

    // balance, as predicted by the load balancer
    const std::vector<double>& cost = map->costs();
    const double total = std::accumulate(cost.begin(), cost.end(), 0.0);
    const double mean = total/cost.size();
    const double maxc = *std::max_element(cost.begin(), cost.end());
    if (world.rank() == 0)
        printf("  %zu pieces, part costs: mean %.0f max %.0f (%.2fx)\n", map->num_pieces(), mean, maxc, maxc/mean);
    t.checkpoint(maxc/mean < 1.5, "the parts cost at most 1.5x the mean");

    // the costs the functions have under the map are the predicted ones (up to the
    // ancestors at the start of a piece, which go with the piece)
    std::vector<double> actual = local_part_costs(v, *map, nproc);
    world.gop.sum(actual.data(), actual.size());
    double dev = 0.0;
    for (std::size_t i = 0; i < cost.size(); ++i) dev = std::max(dev, std::abs(actual[i] - cost[i]));
    if (world.rank() == 0) printf("  max |actual - predicted| part cost %.0f\n", dev);
    t.checkpoint(dev < 0.1*mean, "the parts cost what the load balancer predicted");
    return t.end();
}

/// Functions moved onto the map are the same functions, and their nodes are where the map says.
int test_redistribute(World& world, std::vector<Function<double,D>>& v) {
    test_output t("redistribute onto an SFCPmap");
    std::vector<double> before = norm2s(world, v);
    const double ip_before = inner(v[0], v[1]);

    LoadBalanceDeux<D> lb(world);
    for (const auto& f : v) lb.add_tree(f, Cost(), false);
    world.gop.fence();
    std::shared_ptr<SFCPmap<D>> map = lb.load_balance_sfc(2, 2.0);
    auto oldpmap = FunctionDefaults<D>::get_pmap();
    FunctionDefaults<D>::redistribute(world, map);

    long misplaced = 0;
    for (const auto& f : v) {
        for (const auto& [key, node] : f.get_impl()->get_coeffs()) misplaced += (map->owner(key) != world.rank());
    }
    world.gop.sum(misplaced);
    t.checkpoint(misplaced == 0, "every node is on the process the map assigns it to");

    std::vector<double> after = norm2s(world, v);
    double err = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) err = std::max(err, std::abs(after[i] - before[i]));
    t.checkpoint(err, 1.e-13, "norms unchanged");
    t.checkpoint(std::abs(inner(v[0], v[1]) - ip_before), 1.e-13, "inner product unchanged");

    // operations on the redistributed functions
    Function<double,D> s = v[0] + v[1];
    s.compress();
    s.reconstruct();
    const double ns = s.norm2(), ref = std::sqrt(before[0]*before[0] + before[1]*before[1] + 2.0*ip_before);
    t.checkpoint(std::abs(ns - ref), 1.e-6, "sum computed on the new map");

    FunctionDefaults<D>::redistribute(world, oldpmap);
    return t.end();
}

int main(int argc, char** argv) {
    World& world = initialize(argc, argv);
    startup(world, argc, argv, true);

    // LBDeuxPmap and the classic load_balance()
    FunctionDefaults<3>::set_k(4);
    FunctionDefaults<3>::set_thresh(1.e-3);
    FunctionDefaults<3>::set_cubic_cell(-4.0, 4.0);

    int failures = 0;
    failures += test_nearest_ancestor(world);
    failures += test_key_below_deepest_level(world);
    failures += test_missing_root_throws(world);
    failures += test_duplicate_key_throws(world);
    failures += test_rank_out_of_range_throws(world);
    failures += test_unmatched_level_zero_key_throws(world);
    failures += test_driver_keeps_root(world, "load_balance() keeps a root with negative residual", NegativeRootCost(), 20.0);
    failures += test_driver_keeps_root(world, "load_balance() keeps a root with zero cost", ZeroCost(), 1.0);
    failures += test_driver_rejects_nonfinite_cost(world);
    world.gop.fence();

    // load_balance_sfc and SFCPmap
    FunctionDefaults<D>::set_k(6);
    FunctionDefaults<D>::set_thresh(1.e-5);
    FunctionDefaults<D>::set_cubic_cell(-8.0, 8.0);
    FunctionDefaults<D>::set_refine(true);
    FunctionDefaults<D>::set_initial_level(2);
    {
        std::vector<Function<double,D>> v = make_functions(world);
        failures += test_curve(world);
        failures += test_group_part(world);
        failures += test_map(world, v, 1, 4.0);
        failures += test_map(world, v, 3, 4.0);
        failures += test_redistribute(world, v);
    }

    world.gop.fence();
    finalize();
    return failures;
}
