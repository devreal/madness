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

/// \file device/vnuclear.cc
/// \brief The nuclear attraction potential projected on MRA-TTG.

#include "graph_impl.h"
#include <madness/chem/molecule.h>
#include <madness/chem/potentialmanager.h>

namespace madness {

DeviceGraph::Functions DeviceGraph::project_vnuclear(const Molecule& molecule, double thresh) {
    using Functor = mra::MolecularPotential<double>;
    auto& g = pimpl->g;

    // the atoms, as Molecule::nuclear_attraction_potential sums them (pseudo-atoms do not count)
    const std::vector<double> rcut = molecule.get_rcut();
    std::vector<double> atoms;
    for (std::size_t i = 0; i < molecule.natom(); ++i) {
        const Atom& a = molecule.get_atom(i);
        if (a.pseudo_atom) continue;
        atoms.insert(atoms.end(), {a.x, a.y, a.z, a.q, rcut[i]});
    }
    const int natoms = int(atoms.size()) / Functor::atom_record;
    MADNESS_CHECK_THROW(natoms > 0, "DeviceGraph::project_vnuclear: no atoms");
    auto data = std::make_shared<mra::DenseTensor<double, 1>>(mra::size_type(atoms.size()), ttg::scope::SyncIn);
    std::copy(atoms.begin(), atoms.end(), data->buffer().host_ptr());

    // refined as FunctionImpl projects a MolecularPotentialFunctor: its special points are the
    // nuclei, its special level the larger of FunctionDefaults' and the functor's
    const Tensor<double> field = molecule.get_field();
    const double f[3] = {field(0L), field(1L), field(2L)};
    const mra::Level special_level =
        std::max<mra::Level>(FunctionDefaults<3>::get_special_level(), MolecularPotentialFunctor(molecule).special_level());
    const DeviceLayout layout = one_group(1);
    auto fns = mra::make_functionset<Functor>(std::const_pointer_cast<mra::FunctionGroupLayout>(layout));
    auto view = fns->current_view();
    view[0] = Functor(natoms, f, device_initial_level(), special_level);
    pimpl->operators.push_back(fns);
    pimpl->operators.push_back(data);

    RecEdge projected;
    NodeEdge compressed;
    g.add(mra::make_project(pimpl->domain(), fns, g.K, /*max_level=*/0, g.functiondata, thresh,
                            FunctionDefaults<3>::get_truncate_mode(), FunctionDefaults<3>::get_cell_min_width(),
                            g.control, projected, "project_vnuc", device_procmap(layout), device_devicemap(layout),
                            std::shared_ptr<const mra::DenseTensor<double, 1>>(data)));
    // not truncated (as PotentialManager::make_nuclear_potential)
    add_compress(g.tts, make_mrattg_functionset(layout), g.K, g.functiondata, projected, compressed, 0.0,
                 "compress_vnuc");
    return pimpl->add_functions(compressed, layout);
}

real_function_3d device_project_vnuclear(World& world, const Molecule& molecule, DeviceFunctions& vnuc_d,
                                         const functionT& like) {
    // as PotentialManager::make_nuclear_potential: projected with 0.1 thresh, kept with thresh
    const double thresh = FunctionDefaults<3>::get_thresh();
    {
        DeviceGraph g(world, "project_vnuc");
        g.store(g.project_vnuclear(molecule, 0.1 * thresh), vnuc_d);
        g.execute();
    }
    check_device_tree(vnuc_d, "device_project_vnuclear");
    real_function_3d vnuc = device_download(world, vnuc_d, like).front();
    vnuc.set_thresh(thresh);
    vnuc.reconstruct();
    return vnuc;
}

} // namespace madness
