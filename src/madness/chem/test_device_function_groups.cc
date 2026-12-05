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
*/

/// \file test_device_function_groups.cc
/// \brief The device operations of the SCF on orbitals split into groups, against MADNESS.
///
/// The orbitals (sums of random Gaussians) are uploaded in 1, 2 and 3 groups
/// (set_device_function_groups), each held and processed by its own processes, and the
/// operations that stay within the groups are compared with MADNESS: upload and download, norms
/// and <psi_i|psi_i>, a potential applied to all orbitals (replicated into every group), a
/// transform block-diagonal in the groups, normalization (a decision from the norms of all
/// groups), the update psi_i - c_i r_i, a linear combination of sets, and the density (partial
/// densities of the groups summed into one function on all processes) with its Coulomb
/// potential, matrices of inner products across the groups (<psi_i|V psi_j>, <psi_i|psi_j>, the
/// kinetic matrix against one group), a decision from such a matrix, and transforms that couple
/// the groups (by a fixed U and by one decided in the graph). Concatenation must refuse several.
///
/// Options (key=value): n (orbitals, 5), k (6), thresh (1e-5), L (20), seed (1), tol (relative
/// tolerance, 1e-10), ctol (of the Coulomb potential, 1e-6). Exit code 0 if every check passes.

#include <madness/mra/mra.h>
#include <madness/mra/operator.h>
#include <madness/chem/SCF.h>
#include <madness/chem/device/scf_device.h>
#include <madness/chem/device/common.h>
#include <mra/mra.h>

#include <cmath>
#include <map>
#include <random>
#include <set>
#include <string>

using namespace madness;

namespace {

struct Gaussians {
    std::vector<coord_3d> centers;
    std::vector<double> exponents, coeffs;
    double operator()(const coord_3d& r) const {
        double s = 0.0;
        for (std::size_t g = 0; g < centers.size(); ++g) {
            const double d2 = (r[0] - centers[g][0]) * (r[0] - centers[g][0]) +
                              (r[1] - centers[g][1]) * (r[1] - centers[g][1]) +
                              (r[2] - centers[g][2]) * (r[2] - centers[g][2]);
            s += coeffs[g] * std::exp(-exponents[g] * d2);
        }
        return s;
    }
};

std::map<std::string, std::string> parse_args(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        const auto eq = a.find('=');
        if (a.rfind("-", 0) == 0 || eq == std::string::npos) continue;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    return args;
}

int failures = 0;

void check(World& world, bool ok, const std::string& what, double err, double tol) {
    if (world.rank() == 0) print(ok ? "PASSED" : "FAILED", what, ": error", err, "tolerance", tol);
    if (!ok) ++failures;
}

/// max_i ||ref_i - d_i|| / max_i ||ref_i||, d downloaded (d is kept)
double rel_diff(World& world, const vecfuncT& ref, DeviceFunctions& d, const functionT& like) {
    vecfuncT dv = device_download(world, d, like);
    const std::vector<double> diff = norm2s(world, sub(world, ref, dv));
    const std::vector<double> n = norm2s(world, ref);
    return *std::max_element(diff.begin(), diff.end()) / std::max(*std::max_element(n.begin(), n.end()), 1e-300);
}

int run(World& world, const std::map<std::string, std::string>& args) {
    auto get = [&](const char* key, const char* def) {
        const auto it = args.find(key);
        return it == args.end() ? std::string(def) : it->second;
    };
    const long N = std::stol(get("n", "5"));
    const int k = std::stoi(get("k", "6"));
    const double thresh = std::stod(get("thresh", "1e-5"));
    const double L = std::stod(get("L", "20"));
    const unsigned seed = std::stoul(get("seed", "1"));
    const double tol = std::stod(get("tol", "1e-10"));
    // the Coulomb potential: two convolutions that screen at the threshold
    const double ctol = std::stod(get("ctol", "1e-6"));

    FunctionDefaults<3>::set_cubic_cell(-L, L);
    FunctionDefaults<3>::set_k(k);
    FunctionDefaults<3>::set_thresh(thresh);
    FunctionDefaults<3>::set_truncate_mode(1);
    FunctionDefaults<3>::set_refine(true);
    FunctionDefaults<3>::set_initial_level(2);

    // the orbitals: 3 Gaussians each near the origin; a potential of 2 Gaussians
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> pos(-2.0, 2.0), coef(-1.0, 1.0);
    auto random_gaussians = [&](int n, const double* exps) {
        Gaussians g;
        for (int e = 0; e < n; ++e) {
            g.centers.push_back(coord_3d{pos(gen), pos(gen), pos(gen)});
            g.exponents.push_back(exps[e] * (0.75 + 0.25 * (coef(gen) + 1.0)));
            g.coeffs.push_back(coef(gen));
        }
        return FunctionFactory<double, 3>(world).functor([g](const coord_3d& r) { return g(r); });
    };
    const double exps[3] = {10.0, 2.0, 0.4};
    vecfuncT psi;
    for (long i = 0; i < N; ++i) psi.push_back(random_gaussians(3, exps));
    truncate(world, psi);
    normalize(world, psi);
    truncate(world, psi);
    functionT V = random_gaussians(2, exps + 1);
    compress(world, psi);
    V.compress();
    const functionT like = psi.front();
    // for the exchange with its own bra and argument: a bra as nemo's R^2 nemo (a positive weight
    // times the orbitals), and M != N other functions to apply K to
    const functionT w = FunctionFactory<double, 3>(world).functor([](const coord_3d& r) {
        return 1.0 + 0.5 * std::exp(-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
    });
    vecfuncT bra = mul(world, w, psi);
    truncate(world, bra);
    const long M = std::max(1L, N - 2);
    vecfuncT arg;
    for (long i = 0; i < M; ++i) arg.push_back(random_gaussians(3, exps));
    truncate(world, arg);
    normalize(world, arg);
    compress(world, bra);
    compress(world, arg);
    poperatorT coulop(CoulombOperatorPtr(world, 1e-6, thresh));

    Tensor<double> kin_one;   // the kinetic matrix with one group
    vecfuncT rneg_one;        // the BSH residual with one group, and its norms
    vecfuncT K_one;           // the exchange with one group
    vecfuncT Ks_one;          // the exchange with the destination screen, with one group
    vecfuncT Kn_ref, Kg_ref;  // the host's exchange with a bra of its own: symmetric, and applied to arg
    vecfuncT Kn_one, Kg_one, Kgs_one;   // the same on the device with one group; Kg screened
    std::vector<double> rnorm_one;
    std::vector<vecfuncT> rneg_full_one(2);   // with a Fock matrix that couples all orbitals, per tiling
    for (int nb : {1, 2, 3}) {
        if (nb > N) continue;
        set_device_function_groups(nb);
        compress(world, psi);   // the references of the previous groups change its form
        const std::string tag = std::to_string(nb) + " groups: ";
        const DeviceLayout layout = device_orbital_layout(N);

        // upload, download, and where the nodes are
        DeviceFunctions psi_d = device_upload(world, psi);
        check(world, rel_diff(world, psi, psi_d, like) < tol, tag + "upload and download", rel_diff(world, psi, psi_d, like), tol);
        long misplaced = 0;
        const mra::FunctionGroupProcs groups = layout->procs();
        fv(psi_d).for_each_local_node([&](const auto& key, const auto&) {
            misplaced += !groups.is_member(key.group(), world.rank());
        });
        world.gop.sum(misplaced);
        check(world, misplaced == 0, tag + "nodes on their group's processes", misplaced, 0);

        // the devices of the nodes (4 per process): groups sharing a process each in their own
        // share of its devices, a group with processes of its own on all of them
        {
            constexpr int ndev = 4;
            const DeviceDevMap devmap(groups, ndev);
            long off_share = 0, shared = 0, spread = 0;
            std::vector<std::set<int>> used(nb);
            fv(psi_d).for_each_local_node([&](const auto& key, const auto&) {
                const auto [d0, d1] = groups.group_devices(key.group(), ndev);
                const int d = devmap(key);
                off_share += (d < d0 || d >= d1);
                used[key.group()].insert(d);
            });
            for (mra::FunctionGroup a = 0; a < nb; ++a) {
                const auto [sa, na] = groups.group_slot(a);
                // with no more groups on the process than devices, a group's share is its own
                for (mra::FunctionGroup b = a + 1; b < nb && na <= ndev; ++b)
                    if (groups.group_pes(a) == groups.group_pes(b))
                        for (int d : used[a]) shared += used[b].count(d);
                // a group alone on its processes uses all their devices
                if (na == 1 && !used[a].empty() && int(used[a].size()) < ndev) ++spread;
            }
            world.gop.sum(off_share);
            world.gop.sum(shared);
            world.gop.sum(spread);
            check(world, off_share == 0, tag + "nodes on their group's devices", off_share, 0);
            check(world, shared == 0, tag + "groups on one process on different devices", shared, 0);
            check(world, spread == 0, tag + "a group alone on its processes on all devices", spread, 0);
        }

        // norms and <psi_i|psi_i>
        {
            const std::vector<double> ref = norm2s(world, psi), d = device_norms(world, psi_d);
            double err = 0.0;
            for (long i = 0; i < N; ++i) err = std::max(err, std::abs(ref[i] - d[i]));
            check(world, err < tol, tag + "norms", err, tol);
            DeviceGraph g(world);
            auto f = g.feed(psi_d, true);
            auto r = g.inner(f, f);
            g.execute();
            const Tensor<double> dd = g.get(r), rr = inner(world, psi, psi);
            check(world, (dd - rr).absmax() < tol, tag + "<psi_i|psi_i>", (dd - rr).absmax(), tol);
        }

        // V psi_i, V replicated into every group
        DeviceFunctions Vpsi_d;
        device_apply_local_potential(world, V, psi_d, Vpsi_d, 0.0);
        vecfuncT Vpsi = mul(world, V, psi);
        compress(world, Vpsi);
        V.compress();
        check(world, rel_diff(world, Vpsi, Vpsi_d, like) < tol, tag + "V psi_i, V replicated",
              rel_diff(world, Vpsi, Vpsi_d, like), tol);

        // the BSH residual: one operator per orbital (its own eps), each group applying those of
        // its orbitals; against one group
        {
            tensorT eps(N), fockp(N, N);
            for (long i = 0; i < N; ++i) {
                eps(i) = -0.4 - 0.3 * i;
                fockp(i, i) = 0.05 * i;
            }
            CalculationParameters param;
            DeviceFunctions Vpsi_u = device_upload(world, Vpsi);
            std::vector<double> rnorm;
            DeviceFunctions r_d = device_bsh_residual(world, psi_d, Vpsi_u, fockp, eps, param, rnorm);
            if (nb == 1) {
                rneg_one = device_download(world, r_d, like);
                rnorm_one = rnorm;
            }
            double dn = 0.0;
            for (long i = 0; i < N; ++i) dn = std::max(dn, std::abs(rnorm[i] - rnorm_one[i]));
            check(world, rel_diff(world, rneg_one, r_d, like) < tol, tag + "BSH residual, against one group",
                  rel_diff(world, rneg_one, r_d, like), tol);
            check(world, dn < tol, tag + "BSH residual norms, against one group", dn, tol);
        }

        // the BSH residual with a Fock matrix that couples orbitals of different groups (localized
        // orbitals), in one tile and in tiles of 2; against one group
        for (int k = 0; k < 2; ++k) {
            const std::size_t tile = (k == 0) ? 0 : 2;
            tensorT eps(N), fockp(N, N);
            for (long i = 0; i < N; ++i) {
                eps(i) = -0.4 - 0.3 * i;
                for (long j = 0; j < N; ++j) fockp(i, j) = (i == j) ? 0.05 * i : 0.02 / (1.0 + std::abs(i - j));
            }
            CalculationParameters param;
            DeviceFunctions Vpsi_u = device_upload(world, Vpsi);
            std::vector<double> rnorm;
            DeviceFunctions r_d = device_bsh_residual(world, psi_d, Vpsi_u, fockp, eps, param, rnorm, nullptr, tile);
            if (nb == 1) rneg_full_one[k] = device_download(world, r_d, like);
            const std::string what = tag + "BSH residual, Fock coupling the groups, " +
                                     (tile == 0 ? std::string("one tile") : "tiles of " + std::to_string(tile));
            check(world, rel_diff(world, rneg_full_one[k], r_d, like) < tol, what + ", against one group",
                  rel_diff(world, rneg_full_one[k], r_d, like), tol);
        }

        // the exchange K psi_i = sum_j psi_j G(psi_j psi_i): blocks of two groups each on one
        // group, in one graph and in tiles of one round; against one group (and its tiles)
        {
            DeviceOperatorCache cache;
            DeviceFunctions K_d = device_exchange(world, psi_d, 1e-4, cache, 0);
            if (nb == 1) K_one = device_download(world, K_d, like);
            check(world, rel_diff(world, K_one, K_d, like) < tol, tag + "exchange, against one group",
                  rel_diff(world, K_one, K_d, like), tol);
            // tiles of one pair with one group, of parts of rounds with several (one pair of
            // each block), and of two and four pairs (rounds cut, parts joined)
            for (std::size_t tile : {1, 2, 4}) {
                DeviceFunctions K_t = device_exchange(world, psi_d, 1e-4, cache, tile);
                check(world, rel_diff(world, K_one, K_t, like) < tol,
                      tag + "exchange in tiles of " + std::to_string(tile) + ", against one group",
                      rel_diff(world, K_one, K_t, like), tol);
            }
        }

        // the sup bounds of the orbitals (the destination screen of the exchange): those of the host's
        // sup_bound_map (madness/mra/supbound.h) in every box of each orbital's tree, which are the same
        // sums of the same coefficients
        {
            const DeviceSupBounds sup = device_sup_bounds(world, psi_d);
            reconstruct(world, psi);
            double err = 0.0;
            std::size_t boxes = 0;
            std::vector<double> b(sup.size());
            for (long i = 0; i < N; ++i) {
                const SupBoundMap<3> host = psi[i].get_impl()->sup_bound_map();
                for (auto it = psi[i].get_impl()->get_coeffs().begin(); it != psi[i].get_impl()->get_coeffs().end(); ++it) {
                    const double ref = host(it->first);
                    sup.bounds(it->first, b.data());
                    err = std::max(err, std::abs(b[i] - ref) / std::max(ref, 1e-300));
                    ++boxes;
                }
            }
            world.gop.max(err);
            compress(world, psi);
            check(world, err < tol && boxes > 0, tag + "sup bounds, against the host's", err, tol);
        }

        // the exchange with the destination screen: within a fraction of the threshold of the
        // unscreened one (the skipped blocks' share of the tolerance, in the product with the
        // orbitals); with groups and in tiles, the same as with one group in one graph, as the
        // same blocks are screened
        {
            const double stol = std::stod(get("stol", "1e-5"));
            DeviceOperatorCache cache;
            DeviceFunctions K_s = device_exchange(world, psi_d, 1e-4, cache, 0, 0.0, true);
            if (nb == 1) Ks_one = device_download(world, K_s, like);
            check(world, rel_diff(world, K_one, K_s, like) < stol, tag + "screened exchange, against unscreened",
                  rel_diff(world, K_one, K_s, like), stol);
            check(world, rel_diff(world, Ks_one, K_s, like) < tol, tag + "screened exchange, against one group",
                  rel_diff(world, Ks_one, K_s, like), tol);
            for (std::size_t tile : {1, 4}) {
                DeviceFunctions K_t = device_exchange(world, psi_d, 1e-4, cache, tile, 0.0, true);
                check(world, rel_diff(world, Ks_one, K_t, like) < tol,
                      tag + "screened exchange in tiles of " + std::to_string(tile) + ", against one group",
                      rel_diff(world, Ks_one, K_t, like), tol);
            }
        }

        // the exchange with a bra of its own (nemo's R^2 nemo) and with other functions as the
        // argument (the host Exchange's general path): against the host, and with groups and in
        // tiles against one group. The general path with bra = ket = arg forms each pair of the
        // symmetric exchange twice, so it matches that.
        {
            const double xtol = std::stod(get("xtol", "1e-4"));
            const double stol = std::stod(get("stol", "1e-5"));
            if (nb == 1) {
                const auto host = [&](const vecfuncT& f, bool symmetric) {
                    Exchange<double, 3> K(world, 1e-4, thresh);
                    K.set_bra_and_ket(bra, psi);
                    K.set_symmetric(symmetric);
                    K.set_algorithm(Exchange<double, 3>::small_memory);
                    return K(f);
                };
                Kn_ref = host(psi, true);
                Kg_ref = host(arg, false);
                // the host exchange leaves its operands in another form
                compress(world, psi);
                compress(world, bra);
                compress(world, arg);
                compress(world, Kn_ref);
                compress(world, Kg_ref);
            }
            DeviceFunctions bra_d = device_upload(world, bra), arg_d = device_upload(world, arg);
            DeviceOperatorCache cache;

            DeviceFunctions K_g = device_exchange(world, psi_d, psi_d, psi_d, false, 1e-4, cache, 0);
            check(world, rel_diff(world, K_one, K_g, like) < stol, tag + "general exchange of the orbitals, against the symmetric one",
                  rel_diff(world, K_one, K_g, like), stol);

            DeviceFunctions K_n = device_exchange(world, bra_d, psi_d, psi_d, true, 1e-4, cache, 0);
            if (nb == 1) Kn_one = device_download(world, K_n, like);
            check(world, rel_diff(world, Kn_ref, K_n, like) < xtol, tag + "exchange with a bra, against the host",
                  rel_diff(world, Kn_ref, K_n, like), xtol);
            check(world, rel_diff(world, Kn_one, K_n, like) < tol, tag + "exchange with a bra, against one group",
                  rel_diff(world, Kn_one, K_n, like), tol);
            DeviceFunctions K_ng = device_exchange(world, bra_d, psi_d, psi_d, false, 1e-4, cache, 0);
            check(world, rel_diff(world, Kn_one, K_ng, like) < stol,
                  tag + "general exchange with a bra, against the symmetric one", rel_diff(world, Kn_one, K_ng, like), stol);
            for (std::size_t tile : {1, 4}) {
                DeviceFunctions K_t = device_exchange(world, bra_d, psi_d, psi_d, true, 1e-4, cache, tile);
                check(world, rel_diff(world, Kn_one, K_t, like) < tol,
                      tag + "exchange with a bra in tiles of " + std::to_string(tile) + ", against one group",
                      rel_diff(world, Kn_one, K_t, like), tol);
            }

            DeviceFunctions K_a = device_exchange(world, bra_d, psi_d, arg_d, false, 1e-4, cache, 0);
            if (nb == 1) Kg_one = device_download(world, K_a, like);
            check(world, K_a.size() == std::size_t(M), tag + "exchange applied to other functions: one per argument",
                  double(K_a.size()), double(M));
            check(world, rel_diff(world, Kg_ref, K_a, like) < xtol, tag + "exchange applied to other functions, against the host",
                  rel_diff(world, Kg_ref, K_a, like), xtol);
            check(world, rel_diff(world, Kg_one, K_a, like) < tol,
                  tag + "exchange applied to other functions, against one group", rel_diff(world, Kg_one, K_a, like), tol);
            for (std::size_t tile : {1, 4}) {
                DeviceFunctions K_t = device_exchange(world, bra_d, psi_d, arg_d, false, 1e-4, cache, tile);
                check(world, rel_diff(world, Kg_one, K_t, like) < tol,
                      tag + "exchange applied to other functions in tiles of " + std::to_string(tile) + ", against one group",
                      rel_diff(world, Kg_one, K_t, like), tol);
            }
            DeviceFunctions K_as = device_exchange(world, bra_d, psi_d, arg_d, false, 1e-4, cache, 0, 0.0, true);
            if (nb == 1) Kgs_one = device_download(world, K_as, like);
            check(world, rel_diff(world, Kg_one, K_as, like) < stol,
                  tag + "screened exchange applied to other functions, against unscreened", rel_diff(world, Kg_one, K_as, like), stol);
            check(world, rel_diff(world, Kgs_one, K_as, like) < tol,
                  tag + "screened exchange applied to other functions, against one group", rel_diff(world, Kgs_one, K_as, like), tol);
            bool refused = false;
            try {
                device_exchange(world, bra_d, psi_d, arg_d, true, 1e-4, cache, 0);
            } catch (const MadnessException&) {
                refused = true;
            }
            check(world, refused, tag + "symmetric exchange applied to other functions: refused", 0.0, 0.0);
        }

        // a transform block-diagonal in the groups
        {
            Tensor<double> U(N, N);
            for (mra::FunctionGroup b = 0; b < layout->num_groups(); ++b) {
                const long o = layout->offset(b), n = layout->group_size(b);
                for (long i = 0; i < n; ++i)
                    for (long j = 0; j < n; ++j) U(o + i, o + j) = (i == j ? 1.0 : 0.0) + 0.2 * coef(gen);
            }
            DeviceFunctions t_d;
            {
                DeviceGraph g(world);
                g.store(g.transform(g.feed(psi_d, true), U, 0.0, "block-transform"), t_d);
                g.execute();
            }
            check(world, rel_diff(world, transform(world, psi, U), t_d, like) < tol, tag + "transform block-diagonal",
                  rel_diff(world, transform(world, psi, U), t_d, like), tol);
        }

        // normalization: the scaling decided from the norms of all groups
        {
            vecfuncT ref = copy(world, Vpsi);
            normalize(world, ref);
            DeviceFunctions w_d = device_upload(world, Vpsi);
            device_normalize(world, w_d);
            check(world, rel_diff(world, ref, w_d, like) < tol, tag + "normalize", rel_diff(world, ref, w_d, like), tol);
        }

        // psi_i - c_i r_i, r = V psi
        {
            std::vector<double> c(N);
            for (long i = 0; i < N; ++i) c[i] = 0.1 * double(i + 1);
            vecfuncT ref = copy(world, psi);
            for (long i = 0; i < N; ++i) ref[i].gaxpy(1.0, Vpsi[i], -c[i], false);
            world.gop.fence();
            DeviceFunctions a_d = device_upload(world, psi), r_d = device_upload(world, Vpsi);
            device_update(world, a_d, r_d, c);
            check(world, rel_diff(world, ref, a_d, like) < tol, tag + "psi_i - c_i r_i", rel_diff(world, ref, a_d, like), tol);
        }

        // a linear combination of sets: 0.5 psi - 1.5 V psi
        {
            vecfuncT ref = copy(world, psi);
            gaxpy(world, 0.5, ref, -1.5, Vpsi);
            DeviceFunctions c_d;
            DeviceGraph g(world);
            g.store(g.combine({0.5, -1.5}, {g.feed(psi_d, true), g.feed(Vpsi_d, true)}), c_d);
            g.execute();
            check(world, rel_diff(world, ref, c_d, like) < tol, tag + "combine", rel_diff(world, ref, c_d, like), tol);
        }

        // the density sum_i occ_i psi_i^2 (partial densities of the groups, summed into one function
        // on all processes) and its Coulomb potential, in one graph
        {
            tensorT occ(N);
            for (long i = 0; i < N; ++i) occ[i] = 2.0 - 0.25 * double(i);
            vecfuncT sq = mul(world, psi, psi);
            functionT rho_ref = FunctionFactory<double, 3>(world);
            rho_ref.compress();
            for (long i = 0; i < N; ++i) {
                sq[i].compress();
                rho_ref.gaxpy(1.0, sq[i], occ[i], false);
            }
            world.gop.fence();
            functionT v_ref = apply(*coulop, rho_ref);
            functionT rho, v;
            {
                DeviceGraph g(world);
                auto r = g.density(g.feed(psi_d, true), occ);
                g.store(r, rho, like);
                g.store(g.convolution(coulop, r, 0.0), v, like);
                g.execute();
            }
            const double drho = (rho_ref - rho).norm2() / rho_ref.norm2();
            const double dv = (v_ref - v).norm2() / v_ref.norm2();
            check(world, drho < tol, tag + "density", drho, tol);
            check(world, dv < ctol, tag + "Coulomb potential of the density", dv, ctol);
        }

        // matrices of inner products across the groups: <psi_i|V psi_j>, and <psi_i|psi_j> (one set)
        {
            Tensor<double> pv, pp;
            {
                DeviceGraph g(world);
                auto f = g.feed(psi_d, true);
                auto rpv = g.matrix_inner(f, g.feed(Vpsi_d, true));
                auto rpp = g.matrix_inner(f, f);
                g.execute();
                pv = g.get(rpv);
                pp = g.get(rpp);
            }
            const Tensor<double> pv_ref = matrix_inner(world, psi, Vpsi), pp_ref = matrix_inner(world, psi, psi);
            check(world, (pv - pv_ref).absmax() < tol * pv_ref.absmax(), tag + "<psi_i|V psi_j>",
                  (pv - pv_ref).absmax(), tol * pv_ref.absmax());
            check(world, (pp - pp_ref).absmax() < tol, tag + "<psi_i|psi_j>", (pp - pp_ref).absmax(), tol);
        }

        // the kinetic matrix (derivatives per group, the matrix across them), against one group
        {
            const Tensor<double> kin = device_kinetic_matrix(world, psi_d);
            if (nb == 1) kin_one = copy(kin);
            const double dk = (kin - kin_one).absmax();
            check(world, dk < tol * kin_one.absmax(), tag + "kinetic matrix, against one group", dk, tol * kin_one.absmax());
        }

        // a decision from a matrix of all groups (the overlap): psi_i / sqrt(S_ii)
        {
            vecfuncT ref = copy(world, psi);
            normalize(world, ref);
            DeviceFunctions n_d;
            {
                DeviceGraph g(world);
                auto f = g.feed(psi_d, true);
                auto D = g.decide(g.matrix_inner(f, f), [](const Tensor<double>& S) {
                    Tensor<double> d(S.dim(0), S.dim(0));
                    for (long i = 0; i < S.dim(0); ++i) d(i, i) = 1.0 / std::sqrt(S(i, i));
                    return d;
                });
                g.store(g.transform(f, D, N, 0.0), n_d);
                g.execute();
            }
            check(world, rel_diff(world, ref, n_d, like) < tol, tag + "decision from the overlap of all groups",
                  rel_diff(world, ref, n_d, like), tol);
        }

        // transforms that couple the groups: a fixed U, and U decided in the graph (the overlap S)
        {
            Tensor<double> U(N, N);
            for (long i = 0; i < N; ++i)
                for (long j = 0; j < N; ++j) U(i, j) = (i == j ? 1.0 : 0.0) + 0.3 * coef(gen);
            DeviceFunctions t_d, s_d;
            {
                DeviceGraph g(world);
                auto f = g.feed(psi_d, true);
                g.store(g.transform(f, U, 0.0, "dense"), t_d);
                auto S = g.decide(g.matrix_inner(f, f), [](const Tensor<double>& S) { return copy(S); });
                g.store(g.transform(f, S, N, 0.0), s_d);
                g.execute();
            }
            check(world, rel_diff(world, transform(world, psi, U), t_d, like) < tol, tag + "transform coupling the groups",
                  rel_diff(world, transform(world, psi, U), t_d, like), tol);
            const Tensor<double> S = matrix_inner(world, psi, psi);
            check(world, rel_diff(world, transform(world, psi, S), s_d, like) < tol,
                  tag + "transform by a U decided from all groups", rel_diff(world, transform(world, psi, S), s_d, like), tol);

            // as SCF::solve_simple rotates the orbitals: truncated at thresh, the input fed without
            // keep, normalized by a decision and stored back into the same vector
            vecfuncT ref = transform(world, psi, U);
            truncate(world, ref, thresh);
            normalize(world, ref);
            DeviceFunctions r_d = device_upload(world, psi);
            {
                DeviceGraph g(world);
                auto rot = g.transform(g.feed(r_d, false), U, thresh);
                auto scale = g.decide(g.norms(rot), [](const Tensor<double>& norms) {
                    Tensor<double> D(norms.dim(0), norms.dim(0));
                    for (long i = 0; i < norms.dim(0); ++i) D(i, i) = 1.0 / norms(i);
                    return D;
                });
                g.store(g.transform(rot, scale, N, 0.0, /*block_diagonal=*/true), r_d);
                g.execute();
            }
            check(world, rel_diff(world, ref, r_d, like) < 10 * thresh, tag + "rotation as in the SCF (truncated, normalized, in place)",
                  rel_diff(world, ref, r_d, like), 10 * thresh);
        }

        // concatenation combines groups: not supported yet
        if (nb > 1) {
            bool refused = false;
            try {
                DeviceGraph g(world);
                auto f = g.feed(psi_d, true);
                g.concat(f, g.feed(Vpsi_d, true));
            } catch (const std::exception& e) {
                // and says why (the message must outlive the throw)
                refused = std::string(e.what()).find("several groups") != std::string::npos;
            }
            check(world, refused, tag + "concat refuses several groups, and says why", refused ? 0 : 1, 0);
            // a regroup into groups of another size: refused when the graph is built
            refused = false;
            try {
                DeviceGraph g(world);
                g.regroup(g.feed(psi_d, true), one_group(N + 1), [](int) { return std::vector<int>{0}; });
            } catch (const std::exception& e) {
                refused = std::string(e.what()).find("another size") != std::string::npos;
            }
            check(world, refused, tag + "regroup refuses a target of another size", refused ? 0 : 1, 0);
        }
    }
    // more groups than orbitals: one group per orbital
    {
        set_device_function_groups(mra::FunctionGroup(N + 2));
        const DeviceLayout layout = device_orbital_layout(N);
        check(world, layout->num_groups() == N, "more groups than orbitals: one per orbital",
              double(layout->num_groups()) - double(N), 0);
        compress(world, psi);
        DeviceFunctions psi_d = device_upload(world, psi);
        check(world, rel_diff(world, psi, psi_d, like) < tol, "more groups than orbitals: upload and download",
              rel_diff(world, psi, psi_d, like), tol);
    }
    set_device_function_groups(1);
    if (world.rank() == 0) print(failures ? "device groups test FAILED" : "device groups test passed");
    return failures ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    mra::initialize(argc, argv, -1);
    // the device-kernel batch size of MRA-TTG (<= 1 disables batching), as in moldft
    if (const char* bs = std::getenv("MRA_TTG_BATCH_SIZE")) mra::set_batch_size(std::stoul(bs));
    int rc = 0;
    {
        World& world = World::get_default();
        startup(world, argc, argv, true);
        rc = run(world, parse_args(argc, argv));
        world.gop.fence();
    }
    mra::finalize();
    return rc;
}
