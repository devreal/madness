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

/// \file device/guess.cc
/// \brief The atomic initial guess on MRA-TTG: the AO basis projected on the device, and the
/// matrices of the guess Fock operator and the guess orbitals made from it.

#include "graph_impl.h"
#include <madness/chem/molecularbasis.h>
#include <madness/chem/molecular_functors.h>

namespace madness {

namespace {

    using AOFunctor = mra::CartesianGaussian<double>;

    /// the powers (lx, ly, lz) of the Cartesian function ibf of a shell of angular momentum l,
    /// in the order of ContractedGaussianShell::eval
    std::array<int, 3> cartesian_powers(int l, int ibf) {
        int n = 0;
        for (int lx = l; lx >= 0; --lx) {
            for (int ly = l - lx; ly >= 0; --ly) {
                if (n++ == ibf) return {lx, ly, l - lx - ly};
            }
        }
        MADNESS_EXCEPTION("cartesian_powers: no such function in the shell", ibf);
    }

    /// the basis functions of aobasis for molecule as MRA-TTG functors, in the order of
    /// AtomicBasisSet::get_atomic_basis_function, refined as MADNESS projects an
    /// AtomicBasisFunctor: from the initial level (device_initial_level), and around the function's
    /// center (its special point) down to the deeper of FunctionDefaults' special level and the
    /// functor's (FunctionImpl's constructor takes the maximum; the functor's default is 6)
    std::vector<AOFunctor> ao_functors(const AtomicBasisSet& aobasis, const Molecule& molecule) {
        const int nbf = aobasis.nbf(molecule);
        const mra::Level initial_level = device_initial_level();
        std::vector<AOFunctor> f;
        f.reserve(nbf);
        for (int i = 0; i < nbf; ++i) {
            const AtomicBasisFunction abf = aobasis.get_atomic_basis_function(molecule, i);
            const mra::Level special_level =
                std::max<mra::Level>(FunctionDefaults<3>::get_special_level(), madchem::AtomicBasisFunctor(abf).special_level());
            const ContractedGaussianShell& shell = abf.get_shell();
            const auto l = cartesian_powers(shell.angular_momentum(), abf.get_index());
            const auto c = abf.get_coords_vec();
            MADNESS_CHECK_THROW(shell.nprim() <= AOFunctor::max_primitives,
                                "device AO basis: too many primitives in a contraction");
            f.emplace_back(mra::Coordinate<double, 3>{c[0], c[1], c[2]}, l[0], l[1], l[2], shell.nprim(),
                           shell.get_expnt().data(), shell.get_coeff().data(), shell.rangesq(),
                           initial_level, special_level);
        }
        return f;
    }

    /// the diagonal matrix of 1/n_i
    Tensor<double> inverse_diagonal(const Tensor<double>& n) {
        Tensor<double> D(n.dim(0), n.dim(0));
        for (long i = 0; i < n.dim(0); ++i) D(i, i) = 1.0 / n(i);
        return D;
    }

} // namespace

DeviceGraph::Functions DeviceGraph::project_ao_basis(const AtomicBasisSet& aobasis, const Molecule& molecule,
                                                     double tol) {
    const std::vector<AOFunctor> f = ao_functors(aobasis, molecule);
    const mra::size_type N = f.size();
    MADNESS_CHECK_THROW(N > 0, "DeviceGraph::project_ao_basis: no basis functions");
    // in one group on all processes: the graphs start at the root of group 0 only
    const DeviceLayout layout = one_group(N);
    auto aofns = mra::make_functionset<AOFunctor>(std::const_pointer_cast<mra::FunctionGroupLayout>(layout));
    auto view = aofns->current_view();
    for (mra::size_type i = 0; i < N; ++i) view[i] = f[i];
    pimpl->operators.push_back(aofns);

    // projected as SCF::project_ao_basis_only: thresh and truncate mode 1, truncated on projection
    NodeEdge compressed = project_compressed(*pimpl, aofns, layout, FunctionDefaults<3>::get_thresh(),
                                             /*truncate_mode=*/1, tol, "project_ao");
    // normalized: scaled by 1/||ao_i|| while the functions wait in the graph
    Functions ao = pimpl->add_functions(compressed, layout);
    Matrix scale = decide(norms(ao), inverse_diagonal);
    return transform(ao, scale, N, 0.0, /*block_diagonal=*/true);
}

vecfuncT device_project_ao_basis(World& world, const AtomicBasisSet& aobasis, const Molecule& molecule,
                                 DeviceFunctions& ao_d, const functionT& like) {
    {
        DeviceGraph g(world, "project_ao");
        g.store(g.project_ao_basis(aobasis, molecule, FunctionDefaults<3>::get_thresh()), ao_d);
        g.execute();
    }
    check_device_tree(ao_d, "device_project_ao_basis");
    return device_download(world, ao_d, like);
}

void device_guess_matrices(World& world, DeviceFunctions& ao, const functionT& vlocal, double vtol,
                           Tensor<double>& overlap, Tensor<double>& kinetic, Tensor<double>& potential) {
    DeviceGraph g(world, "guess_fock");
    auto a = g.feed(ao, true);
    auto S = g.matrix_inner(a, a);
    auto T = g.kinetic_matrix(a);
    // v ao_i as mul_sparse(vlocal, ao, vtol), truncated (cf. SCF::initial_guess)
    auto Va = g.apply_local_potential(vlocal, a, FunctionDefaults<3>::get_thresh(), vtol);
    auto P = g.matrix_inner(Va, a);
    g.execute();
    overlap = g.get(S);
    kinetic = g.get(T);
    potential = g.get(P);
}

void device_guess_matrices(World& world, DeviceFunctions& ao, DeviceFunctions& vnuc, DeviceFunctions& vcoul,
                           double coul_scale, const functionT& vxc, double vtol, Tensor<double>& overlap,
                           Tensor<double>& kinetic, Tensor<double>& potential) {
    DeviceGraph g(world, "guess_fock");
    const double thresh = FunctionDefaults<3>::get_thresh();
    auto a = g.feed(ao, true);
    auto S = g.matrix_inner(a, a);
    auto T = g.kinetic_matrix(a);
    // vlocal = vnuc + coul_scale vcoul + vxc, truncated (cf. SCF::initial_guess). vnuc is copied
    // in the graph: the gaxpy passes on the nodes of vnuc where vcoul has none, into the
    // truncation of the second, which modifies them, while the feed with keep also hands them
    // back to vnuc (TTG allows a non-copyable node only one such consumer; cf. device_coulomb)
    Tensor<double> one(1, 1);
    one(0, 0) = 1.0;
    auto vn = g.transform(g.feed(vnuc, true), one, 0.0);
    auto vnc = g.gaxpy(1.0, vn, coul_scale, g.feed(vcoul, true), 0.0);
    auto vlocal = g.gaxpy(1.0, vnc, 1.0, g.load(vxc), thresh);
    // v ao_i as mul_sparse(vlocal, ao, vtol), truncated
    auto Va = g.apply_local_potential(vlocal, a, thresh, vtol);
    auto P = g.matrix_inner(Va, a);
    g.execute();
    overlap = g.get(S);
    kinetic = g.get(T);
    potential = g.get(P);
}

DeviceFunctions device_guess_orbitals(World& world, DeviceFunctions& ao, const Tensor<double>& C, double vtol) {
    MADNESS_CHECK_THROW(C.dim(0) == long(ao.size()), "device_guess_orbitals: C must have ao.size() rows");
    DeviceGraph g(world, "guess_orbitals");
    DeviceFunctions mo;
    // transform(ao, C, vtol), truncated, normalized (cf. SCF::initial_guess)
    auto m = g.transform(g.feed(ao, true), C, FunctionDefaults<3>::get_thresh(), "guess_transform", vtol);
    auto scale = g.decide(g.norms(m), inverse_diagonal);
    g.store(g.transform(m, scale, C.dim(1), 0.0, /*block_diagonal=*/true), mo);
    g.execute();
    check_device_tree(mo, "device_guess_orbitals");
    return mo;
}

} // namespace madness
