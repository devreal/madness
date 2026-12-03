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

/// \file device/guess_density.cc
/// \brief The atomic guess density and its Coulomb potential on MRA-TTG.


#include "graph_impl.h"
#include <map>
#include <madness/chem/molecularbasis.h>
#include <madness/chem/molecular_functors.h>
#include <madness/chem/molecule.h>

namespace madness {

DeviceGraph::Functions DeviceGraph::project_guess_density(const AtomicBasisSet& aobasis, const Molecule& molecule) {
    using Functor = mra::GuessDensity<double>;
    const std::size_t natoms = molecule.natom();
    MADNESS_CHECK_THROW(natoms > 0, "DeviceGraph::project_guess_density: no atoms");

    // the data of mra::GuessDensity: the atoms, then the basis of each atomic number once
    std::vector<double> data(natoms * Functor::atom_record);
    std::map<int, std::size_t> basis_offset;
    for (std::size_t i = 0; i < natoms; ++i) {
        const Atom& atom = molecule.get_atom(i);
        MADNESS_CHECK_THROW(!atom.pseudo_atom, "DeviceGraph::project_guess_density: all-electron atoms only");
        const int atn = atom.atomic_number;
        const AtomicBasis& basis = aobasis.get_atomic_basis(atn);
        MADNESS_CHECK_THROW(basis.has_guess_info(), "DeviceGraph::project_guess_density: no guess density matrix");
        MADNESS_CHECK_THROW(basis.nbf() <= Functor::max_nbf, "DeviceGraph::project_guess_density: basis too large");
        auto [it, added] = basis_offset.try_emplace(atn, data.size());
        if (added) {
            data.push_back(basis.nbf());
            data.push_back(basis.nshell());
            for (const ContractedGaussianShell& sh : basis.get_shells()) {
                data.push_back(sh.angular_momentum());
                data.push_back(sh.nprim());
                data.push_back(sh.rangesq());
                data.insert(data.end(), sh.get_expnt().begin(), sh.get_expnt().end());
                data.insert(data.end(), sh.get_coeff().begin(), sh.get_coeff().end());
            }
            const Tensor<double> dmat = copy(basis.get_dmat()); // contiguous, row major
            data.insert(data.end(), dmat.ptr(), dmat.ptr() + dmat.size());
        }
        double* at = &data[i * Functor::atom_record];
        at[0] = atom.x;
        at[1] = atom.y;
        at[2] = atom.z;
        at[3] = basis.rangesq();
        at[4] = double(it->second);
    }
    auto buffer = std::make_shared<mra::DenseTensor<double, 1>>(mra::size_type(data.size()), ttg::scope::SyncIn);
    std::copy(data.begin(), data.end(), buffer->buffer().host_ptr());

    // refined as FunctionImpl projects a MolecularGuessDensityFunctor: its special points are the
    // nuclei, its special level the larger of FunctionDefaults' and the functor's
    const mra::Level special_level = std::max<mra::Level>(
        FunctionDefaults<3>::get_special_level(), madchem::MolecularGuessDensityFunctor(molecule, aobasis).special_level());
    const DeviceLayout layout = one_group(1);
    auto fns = mra::make_functionset<Functor>(std::const_pointer_cast<mra::FunctionGroupLayout>(layout));
    auto view = fns->current_view();
    view[0] = Functor(int(natoms), device_initial_level(), special_level);
    pimpl->operators.push_back(fns);
    pimpl->operators.push_back(buffer);

    // as SCF::initial_guess: FunctionDefaults' thresh and truncate mode, truncated on projection
    // (which MRA-TTG's projection always is), not truncated afterwards
    NodeEdge compressed = project_compressed(*pimpl, fns, layout, FunctionDefaults<3>::get_thresh(),
                                             FunctionDefaults<3>::get_truncate_mode(), /*tol=*/0.0, "project_rho",
                                             std::shared_ptr<const mra::DenseTensor<double, 1>>(buffer));
    return pimpl->add_functions(compressed, layout);
}

void device_guess_density(World& world, const AtomicBasisSet& aobasis, const Molecule& molecule,
                          const poperatorT& coulop, DeviceOperatorCache* cache, const functionT& like,
                          functionT& rho, DeviceFunctions& vcoul) {
    {
        DeviceGraph g(world, "guess_density");
        auto rho_f = g.project_guess_density(aobasis, molecule);
        g.store(rho_f, rho, like);
        // as apply(*coulop, rho): not truncated
        g.store(g.convolution(coulop, rho_f, 0.0, cache), vcoul);
        g.execute();
    }
    check_device_tree(vcoul, "device_guess_density");
    rho.reconstruct();
}

} // namespace madness
