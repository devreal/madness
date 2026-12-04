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

/// \file SCF.cc
/// \brief Molecular HF and DFT code
/// \defgroup moldft The molecular density functional and Hartree-Fock code



#include "funcdefaults.h"
#include "tensor_json.hpp"
#include <algorithm>
#include <numeric>
#include <madness/world/worldmem.h>
#include <madness/world/ranks_and_hosts.h>
#include <madness/mra/memory_measurement.h>
#include <madness.h>
#include <madness/chem/SCF.h>
#include <madness/chem/Restart.h>
#include <madness/chem/population.h>
#include <madchem.h>

#ifdef HAVE_MRA_TTG
#include "device/scf_device.h"   // the MRA-TTG graphs are compiled in device/
#endif // HAVE_MRA_TTG

#if defined(__has_include)
#  if __has_include(<filesystem>)
#    define MADCHEM_HAS_STD_FILESYSTEM
// <filesystem> is not reliably usable on Linux with gcc < 9
#    if defined(__GNUC__)
#      if __GNUC__ >= 7 && __GNUC__ < 9
#        undef MADCHEM_HAS_STD_FILESYSTEM
#      endif
#    endif
#    if defined(MADCHEM_HAS_STD_FILESYSTEM)

#      include <filesystem>

#    endif
#  endif
#endif

using namespace madchem;
namespace madness {



//    // moved to vmra.h
//    template <typename T, std::size_t NDIM>
//    DistributedMatrix<T> matrix_inner(const DistributedMatrixDistribution& d,
//                                      const std::vector< Function<T,NDIM> >& f,
//                                      const std::vector< Function<T,NDIM> >& g,
//                                      bool sym=false)


template<typename T, std::size_t NDIM>
static void verify_tree(World& world, const std::vector<Function<T, NDIM> >& v) {
    for (unsigned int i = 0; i < v.size(); i++) {
        v[i].verify_tree();
    }
}

template<int NDIM>
struct unaryexp {
    void operator()(const Key<NDIM>& key, Tensor<double_complex>& t) const {
        //vzExp(t.size, t.ptr(), t.ptr());
        UNARY_OPTIMIZED_ITERATOR(double_complex, t, *_p0 = exp(*_p0););
    }

    template<typename Archive>
    void serialize(Archive& ar) {}
};


static double rsquared(const coordT& r) {
    return r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
}

// // Returns exp(-I*t*V)
// static Function<double_complex, 3> make_exp(double t, const Function<double, 3>& v) {
//     v.reconstruct();
//     Function<double_complex, 3> expV = double_complex(0.0, -t) * v;
//     expV.unaryop(unaryexp<3>());
//     //expV.truncate(); expV.reconstruct();
//     return expV;
// }

// Timer modified to correctly nest
static bool print_timings = false;
static std::vector<double> ttt, sss;

static void START_TIMER(World& world) {
    world.gop.fence();
    ttt.push_back(wall_time());
    sss.push_back(cpu_time());
}

static double pop(std::vector<double>& v) {
    MADNESS_ASSERT(v.size());
    double x = v.back();
    v.pop_back();
    return x;
}

static void END_TIMER(World& world, const char *msg) {
    double wall = wall_time() - pop(ttt), cpu = cpu_time() - pop(sss);
    if (world.rank() == 0 and print_timings) printf("timer: %20.20s %8.2fs %8.2fs\n", msg, cpu, wall);
}

#ifdef HAVE_MRA_TTG
// the timers above, for the MRA-TTG operations in device/
void scf_start_timer(World& world) { START_TIMER(world); }
void scf_end_timer(World& world, const char* msg) { END_TIMER(world, msg); }
#endif // HAVE_MRA_TTG


/// Given overlap matrix, return rotation with 3rd order error to orthonormalize the vectors
tensorT Q3(const tensorT& s) {
    tensorT Q = inner(s, s);
    Q.gaxpy(0.2, s, -2.0 / 3.0);
    for (int i = 0; i < s.dim(0); ++i) Q(i, i) += 1.0;
    return Q.scale(15.0 / 8.0);
}

/// Given overlap matrix, return rotation with 2nd order error to orthonormalize the vectors
tensorT Q2(const tensorT& s) {
    tensorT Q = -0.5 * s;
    for (int i = 0; i < s.dim(0); ++i) Q(i, i) += 1.5;
    return Q;
}

void SCF::output_scf_info_schema(const std::map<std::string, double> &vals,
                                 const tensorT &dipole_T) const {
    nlohmann::json j = {};
    // if it exists figure out the size.  pushback for each protocol
    const double thresh = FunctionDefaults<3>::get_thresh();
    const int k = FunctionDefaults<3>::get_k();
    j["scf_threshold"] = thresh;
    j["scf_k"] = k;
    for (auto const &[key, val]: vals) {
        j[key] = val;
    }
    j["scf_dipole_moment"] = tensor_to_json(dipole_T);
    update_schema(param.prefix()+".scf_info", j);
}

void SCF::output_calc_info_schema() const {
    nlohmann::json j = {};
        vec_pair_ints int_vals;
        vec_pair_T<double> double_vals;
        vec_pair_tensor_T<double> double_tensor_vals;


        int_vals.emplace_back("calcinfo_nmo", param.nmo_alpha() + param.nmo_beta());
        int_vals.emplace_back("calcinfo_nalpha", param.nalpha());
        int_vals.emplace_back("calcinfo_nbeta", param.nbeta());
        int_vals.emplace_back("calcinfo_natom", molecule.natom());
        int_vals.emplace_back("k", FunctionDefaults<3>::get_k());

        to_json(j, int_vals);
        //    double_vals.push_back({"return_energy", value(molecule.get_all_coords().flat())});
        double_vals.emplace_back("return_energy", current_energy);
        to_json(j, double_vals);
        double_tensor_vals.emplace_back("scf_eigenvalues_a", aeps);
        if (param.nbeta() != 0 && !param.spin_restricted()) {
            double_tensor_vals.emplace_back("scf_eigenvalues_b", beps);
        }

        to_json(j, double_tensor_vals);
        param.to_json(j);
        j["molecule"]= molecule.to_json();
        e_data.to_json(j);

        //    output_schema(param.prefix()+".calc_info", j);
        update_schema(param.prefix()+".calc_info", j);
}

void scf_data::add_data(std::map<std::string, double> values) {
    //print("ADDING DATA");

    iter++;
    std::for_each(e_data.begin(), e_data.end(), [&values](auto &v) {
    //    print(v.first, " : ", values[v.first]);
        v.second.push_back(values[v.first]);
    });
}

scf_data::scf_data() : iter(0) {

    e_data.insert({"e_kinetic", std::vector<double>(0)});
    e_data.insert({"e_local", std::vector<double>(0)});
    e_data.insert({"e_nuclear", std::vector<double>(0)});
    e_data.insert({"e_coulomb", std::vector<double>(0)});
    e_data.insert({"e_pcm", std::vector<double>(0)});
    e_data.insert({"e_disp", std::vector<double>(0)});
    e_data.insert({"e_xc", std::vector<double>(0)});
    e_data.insert({"e_nrep", std::vector<double>(0)});
    e_data.insert({"e_tot", std::vector<double>(0)});
}


void scf_data::to_json(json &j) const {
    madness::print("SCF DATA TO JSON");

    j["scf_e_data"] = json();
    j["scf_e_data"]["iterations"] = iter;
    j["scf_e_data"]["data"] = {};

    for (const auto &e: e_data) {
        //::print(e.second);
        j["scf_e_data"]["data"][e.first]= e.second;
    }
}

void scf_data::print_data() {
    for (const auto &[key, value]: e_data) { print(key, " : ", value); }
}

void scf_data::add_gradient(const Tensor<double> &grad) {
    gradient = tensor_to_json(grad);
}

SCF::SCF(World& world, const CalculationParameters& param1, const Molecule& molecule,
         const PCMParameters& pcm_param1)
    : molecule(molecule), param(param1), pcm_param(pcm_param1) {
    PROFILE_MEMBER_FUNC(SCF);

    if (world.rank() == 0) {
        //account for nwchem aobasis generation
        if (param.nwfile() == "none") reset_aobasis(param.aobasis());
        else aobasis.read_nw_file(param.nwfile());
        this->param.set_derived_values(molecule);
    }
    world.gop.broadcast_serializable(param, 0);
    world.gop.broadcast_serializable(aobasis, 0);

    // after the broadcast, so every rank derives the solvent from the same pcm_data;
    // pure computation, so no second broadcast is needed
    this->pcm_param.set_derived_values(param);

    if (param.print_level() > 2) print_timings = true;

    xc.initialize(param.xc(), !param.spin_restricted(), world, param.print_level() >= 10);
    //xc.plot();

    // Constructed here, next to the functional it belongs to, and not lazily at
    // the first energy evaluation: an unusable functional name for the D3
    // parameter tables must abort before any work is done, and the ctor throws
    // collectively (every rank runs it, none of it touches MPI).
    dispersion = DispersionCorrection(param.dispersion(), param.xc(),
                                      param.dispersion_functional(),
                                      param.dispersion_atm());

    // Ensure we have enough basis functions to guess the requested
    // number of states ... a minimal basis for a closed-shell atom
    // might not have any functions for virtuals.
    int nbf = aobasis.nbf(molecule);
    if ((this->param.nmo_alpha()>nbf) or (this->param.nmo_beta()>nbf)) error("too few basis functions?", nbf);

    FunctionDefaults<3>::set_cubic_cell(-param.L(), param.L());
    //set_protocol < 3 > (world, param.econv());
    FunctionDefaults<3>::set_truncate_mode(1);
    FunctionDefaults<3>::set_debug(param.print_level() >= 10);

}

void SCF::set_print_timings(const bool value) {
    print_timings=value;
}

void SCF::copy_data(World& world, const SCF& other) {
    aeps = copy(other.aeps);
    beps = copy(other.beps);
    aocc = copy(other.aocc);
    bocc = copy(other.bocc);
    amo = copy(world, other.amo);
    bmo = copy(world, other.bmo);
    aset = other.aset;
    bset = other.bset;
    ao = copy(world, other.ao);
    at_to_bf = other.at_to_bf;
    at_nbf = other.at_nbf;
}

void SCF::save_mos(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    auto archivename=param.prefix()+".restartdata";
    archive::ParallelOutputArchive<archive::BinaryFstreamOutputArchive> ar(world, archivename.c_str(), param.get<int>("nio"));

    // The header layout lives in RestartMetadata (chem/Restart.h) -- do not
    // open-code it here. Adding a field there is enough; this call and
    // load_mos() below both follow.
    RestartMetadata meta;
    meta.current_energy = current_energy;
    meta.spin_restricted = param.spin_restricted();
    meta.L = param.L();
    meta.k = FunctionDefaults<3>::get_k();
    meta.molecule = molecule;
    meta.xc = param.xc();
    meta.localize = param.localize_method();
    meta.converged_for_thresh = converged_for_thresh;
    meta.converged_for_dconv = converged_for_dconv;
    meta.representation = restart_representation;
    meta.ncf = restart_ncf;
    meta.eprec = molecule.parameters.eprec();
    meta.madness_version = MADNESS_PACKAGE_VERSION;
    meta.write(ar);

    ar & (unsigned int) (amo.size());
    ar & aeps & aocc & aset;
    for (unsigned int i = 0; i < amo.size(); ++i) ar & amo[i];
    if (!param.spin_restricted()) {
        ar & (unsigned int) (bmo.size());
        ar & beps & bocc & bset;
        for (unsigned int i = 0; i < bmo.size(); ++i) ar & bmo[i];
    }

    // Do not make a restartaodata file if nwchem orbitals used,
    // as no aoamo/aobmo overlap matrix can be computed
    if (param.nwfile() == "none") {
        tensorT Saoamo = matrix_inner(world, ao, amo);
        // no beta orbitals (nbeta == 0): matrix_inner refuses an empty vector, and load_mos expects ao.size() x 0
        tensorT Saobmo = param.spin_restricted() ? tensorT()
                       : bmo.empty()             ? tensorT(long(ao.size()), 0l)
                                                 : matrix_inner(world, ao, bmo);
        if (world.rank() == 0) {
            archive::BinaryFstreamOutputArchive arao(param.prefix()+".restartaodata");
            arao << Saoamo << aeps << aocc << aset;
            if (!param.spin_restricted()) arao << Saobmo << beps << bocc << bset;
        }
    }
}

void SCF::load_mos(World& world, const bool allow_fewer) {
    PROFILE_MEMBER_FUNC(SCF);
    //        const double trantol = vtol / std::min(30.0, double(param.nalpha));

    bool needs_redo=false; // if we need to redo the orbitals, e.g. because of a change in k or thresh

    amo.clear();
    bmo.clear();

    archive::ParallelInputArchive<archive::BinaryFstreamInputArchive> ar(world, param.prefix()+".restartdata");

    // The header, then one block of orbitals per spin. RestartMetadata::read
    // accepts version 4 and 5, so archives written before the header carried a
    // representation tag or converged_for_dconv still load; the fields they lack
    // come back as "unknown"/1e10 rather than as a claim the archive never made.
    RestartMetadata meta;
    meta.read(ar);

    // NOTE: xc and localize are deliberately NOT copied back into param. The old
    // code appeared to do so with `ar & param.xc()`, but those getters return by
    // value and the input operator& takes const T&, so every one of those reads
    // landed in a temporary and was discarded. Making it look intentional here
    // rather than reviving a behaviour nobody has depended on.
    if (not meta.representation_matches(restart_representation)) {
        // Print before throwing: MadnessException keeps the char* it is handed
        // without copying (world/madness_exception.h), so a c_str() from a local
        // string dangles by the time anything prints it -- the message comes out
        // empty. The detail is the whole value of this check, so emit it here.
        if (world.rank() == 0) {
            print("ERROR: restartdata holds '"+madness::to_string(meta.representation)+
                  "' functions, but this calculation wants '"+madness::to_string(restart_representation)+
                  "'. moldft orbitals (psi) and nemo orbitals (F = psi/R) are not");
            print("interchangeable; point the run at the right archive, or set a");
            print("different prefix so the two engines stop sharing a filename.");
        }
        MADNESS_EXCEPTION("restartdata representation does not match this calculation", 1);
    }

    // more basic checks. Print before throwing: MadnessException stores the bare
    // `const char*` without copying it (madness_exception.h), so a c_str() from a
    // local std::string dangles and the message comes out empty -- which is what
    // this check did until now.
    if (meta.L!=param.L()) {
        if (world.rank() == 0)
            print("inconsistent box size in restartdata file:", meta.L,
                  "vs. input parameter:", param.L());
        MADNESS_EXCEPTION("inconsistent box size in restartdata file", 1);
    }

    // compare_geometry, not Molecule::operator==: the latter also compares rcut
    // and the whole MolecularParameters object, including each parameter's
    // precedence, so a deserialized molecule differs from a freshly parsed one
    // even when every atom sits at the same place -- and this warning fired on
    // every restart. What matters here is the atoms, in order.
    const Molecule& mol = meta.molecule;
    if (compare_geometry(mol, molecule) != GeometryMatch::same) {
        if (world.rank() == 0) {
            print("Warning: molecule in archive does not match the requested molecule");
            print("using the orbitals as a guess for the requested geometry; the");
            print("geometry stored in the archive was");
            mol.print();
        }
    }

    auto check_and_set_thresh = [&world, &needs_redo](std::vector<real_function_3d>& mo) {
        if (mo[0].thresh() *0.999 > FunctionDefaults<3>::get_thresh()) {
            if (world.rank() == 0) print("Warning: thresh in archive does not match the current thresh: ",
                                         mo[0].thresh(), " vs. ", FunctionDefaults<3>::get_thresh());
            set_thresh(world, mo, FunctionDefaults<3>::get_thresh());
            needs_redo=true;
        }
    };

    auto check_and_project_k = [&world, &needs_redo](std::vector<real_function_3d>& mo) {
        auto k=FunctionDefaults<3>::get_k();
        if (mo[0].k() != k) {
            if (world.rank() == 0) print("Warning: k in archive does not match the current k");
            for (unsigned int i = 0; i < mo.size(); ++i)
                mo[i] = madness::project(mo[i], k, FunctionDefaults<3>::get_thresh(), false);
            needs_redo=true;
        }
    };


    // load orbitals
    MolecularOrbitals<double,3> amos, bmos;
    amos.load_mos(ar, molecule, param.nmo_alpha(), allow_fewer);
    amo= amos.get_mos();
    aocc=amos.get_occ();
    aeps=amos.get_eps();
    aset=amos.get_localize_sets();
    if (world.rank()==0) {
        print("loaded ", amo.size(), " alpha MOs from restartdata with thresh and k: ",amo[0].thresh(), amo[0].k());
    }

    check_and_project_k(amo);
    check_and_set_thresh(amo);

    if (param.have_beta()) {
        bmos.load_mos(ar, molecule, param.nmo_beta(), allow_fewer);
        bmo= bmos.get_mos();
        bocc=bmos.get_occ();
        beps=bmos.get_eps();
        bset=bmos.get_localize_sets();
        check_and_project_k(bmo);
        check_and_set_thresh(bmo);
    }

    // virtuals the archive lacks start from the atomic guess, so the stored
    // convergence claim no longer describes what we hold; the energy still does,
    // it belongs to the occupied orbitals alone
    const bool padded = pad_virtuals_from_guess(world);

    // if everything worked out, set convergence parameters
    refined_for_thresh = meta.converged_for_thresh;
    if (needs_redo) {
        // reprojected in k or re-truncated, so the stored convergence no longer
        // describes the orbitals we now hold
        converged_for_thresh=1.e10;
        converged_for_dconv=1.e10;
        current_energy=1.e10;
    } else {
        converged_for_thresh= padded ? 1.e10 : meta.converged_for_thresh;
        converged_for_dconv= padded ? 1.e10 : meta.converged_for_dconv;
        current_energy=meta.current_energy;
    }
    // NB: the requested geometry wins. Restarting must never silently move the
    // molecule to the one stored in the archive -- during a geometry
    // optimization that would compute the energy at a geometry the optimizer
    // did not ask for.
}


/// get the initial orbitals for a calculation, from the source the plan names

/// The precedence ladder that used to live here is gone: which source to use is
/// decided once, up front, by plan_restart() (RestartPlan.h), from the archive's
/// header rather than from file existence plus a handful of booleans. All this
/// does is carry the decision out.
///
/// The one thing that cannot be decided from a header is whether the orbitals
/// themselves load. If they do not, an automatic plan falls back to the initial
/// guess -- loudly, since a header that parsed and a body that did not is a
/// damaged archive -- while an explicitly requested source throws, because a
/// silent fresh start is exactly what someone asking to resume a long run does
/// not want.
void SCF::get_initial_orbitals(World& world, RestartPlan& plan) {

    if (plan.iterate) {
        converged_for_thresh = 1.e10;
        converged_for_dconv = 1.e10;
        current_energy = 1.e10;
    }

    auto from_initial_guess=[&](World& world) {
        if (world.rank()==0) print("starting from the atomic initial guess");
        reset_aobasis(param.aobasis());
        ao = project_ao_basis(world, aobasis);
        make_nuclear_potential(world);
        initial_guess(world);
    };

    auto load_from=[&](World& world, const RestartSource source) {
        if (world.rank()==0) print("reading initial orbitals from "+madness::to_string(source));
        if (source==RestartSource::restartdata) {
            // pad a short archive only when the run iterates
            load_mos(world, plan.iterate);
            // load_mos reads nmo_alpha orbitals (occupied + virtuals), so this
            // must compare against nmo_alpha -- comparing against nalpha made
            // every restart with nvalpha>0 throw.
            MADNESS_CHECK_THROW(amo.size()==size_t(param.nmo_alpha()),"inconsistent restart data");

        } else if (source==RestartSource::restartao) {
            reset_aobasis("sto-3g");
            ao = project_ao_basis(world, aobasis);
            if (not restart_aos(world))
                MADNESS_EXCEPTION("could not read the AO projections from restartaodata",1);

        } else if (source==RestartSource::nwchem) {
            initial_guess_from_nwchem(world);   // throws if it does not work

        } else {
            MADNESS_EXCEPTION("unhandled restart source",1);
        }
    };

    if (not plan.needs_load()) {
        from_initial_guess(world);
        return;
    }

    if (plan.mode!=RestartMode::automatic) {
        load_from(world,plan.source);        // no fallback: the user was explicit
        return;
    }

    std::string errmsg;
    int loaded=1;
    try {
        load_from(world,plan.source);
    } catch (const std::exception& e) {
        loaded=0;
        errmsg=(e.what()!=nullptr) ? e.what() : "no message";
    }

    // Agree across ranks before doing anything else. A rank that loaded while
    // another fell back would build a different set of Functions from here on and
    // the two would diverge on the next collective -- a hang, which is worse than
    // a wrong answer because it leaves nothing to debug. This cannot rescue a
    // failure that happened *inside* a collective (the ranks are already out of
    // step by then), but it does keep an asymmetric read failure from spreading.
    world.gop.min(loaded);

    if (loaded==0) {
        if (world.rank()==0) {
            print("WARNING: could not read the initial orbitals from",
                  madness::to_string(plan.source));
            if (not errmsg.empty()) print("WARNING:", errmsg);
            print("WARNING: falling back to the atomic initial guess. If this archive"
                  " should be readable, that is a bug or a damaged file.");
        }
        // The plan was built on the assumption that those orbitals would load. They
        // did not, so the rungs it wanted to skip are not covered by anything: an
        // atomic guess dropped straight onto the finest rung is both wasteful and a
        // poor starting point. Start over at rung 0.
        plan.source=RestartSource::initial_guess;
        plan.iterate=true;
        plan.protocol_start=0;
        // and put FunctionDefaults back on rung 0 before building the guess, so the
        // orbitals and k agree: the caller set the protocol to the rung the plan
        // wanted to resume at, and nothing reprojects the first rung it runs.
        set_protocol<3>(world,param.protocol()[0]);
        from_initial_guess(world);
    }
}


void SCF::do_plots(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);

    std::vector<long> npt(3, static_cast<long>(param.get<int>("npt_plot")));
    const bool cube      = param.get<bool>("plotcube");
    const int  npt_cube  = param.get<int>("npt_plot");
    const auto cube_hdr  = molecule.cubefile_header();

    // plot_cell() returns a COPY (empty when the knob is unset). Assigning to
    // it would modify a discarded temporary, leaving plotdx with an empty cell
    // and a null-pointer deref (mraimpl.h plotdx, cell(d,0)). Build a local
    // cell and pass it to every plot below.
    Tensor<double> cell = param.plot_cell();
    if (cell.size() == 0)
        cell = copy(FunctionDefaults<3>::get_cell());

    if (param.get<bool>("plotdens") || param.get<bool>("plotcoul")) {
        functionT rho;
        rho = make_density(world, aocc, amo);

        if (param.spin_restricted()) {
            rho.scale(2.0);
        } else {
            functionT rhob = make_density(world, bocc, bmo);
            functionT rho_spin = rho - rhob;
            rho += rhob;
            plotdx(rho_spin, "spin_density.dx", cell, npt, true);
            if (cube) plot_cubefile<3>(world, rho_spin, "spin_density.cube", cube_hdr, npt_cube);

        }
        plotdx(rho, "total_density.dx", cell, npt, true);
        if (cube) plot_cubefile<3>(world, rho, "total_density.cube", cube_hdr, npt_cube);
        if (param.get<bool>("plotcoul")) {
            real_function_3d vnuc = potentialmanager->vnuclear();
            functionT vlocl = vnuc + apply(*coulop, rho);
            vlocl.truncate();
            vlocl.reconstruct();
            plotdx(vlocl, "coulomb.dx", cell, npt, true);
            if (cube) plot_cubefile<3>(world, vlocl, "coulomb.cube", cube_hdr, npt_cube);
        }
    }

    for (int i = param.get<int>("plotlo"); i <= param.get<int>("plothi"); ++i) {
        const std::size_t bufsize=256;
        char fname[bufsize];
        if (i < param.nalpha()) {
            snprintf(fname,bufsize, "amo-%5.5d.dx", i);
            plotdx(amo[i], fname, cell, npt, true);
            if (cube) {
                snprintf(fname,bufsize, "amo-%5.5d.cube", i);
                plot_cubefile<3>(world, amo[i], fname, cube_hdr, npt_cube);
            }
        }
        if (!param.spin_restricted() && i < param.nbeta()) {
            snprintf(fname,bufsize, "bmo-%5.5d.dx", i);
            plotdx(bmo[i], fname, cell, npt, true);
            if (cube) {
                snprintf(fname,bufsize, "bmo-%5.5d.cube", i);
                plot_cubefile<3>(world, bmo[i], fname, cube_hdr, npt_cube);
            }
        }
    }
    END_TIMER(world, "plotting");
}

void SCF::project(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    reconstruct(world, amo);
    for (unsigned int i = 0; i < amo.size(); ++i) {
        amo[i] = madness::project(amo[i], FunctionDefaults<3>::get_k(),
                                  FunctionDefaults<3>::get_thresh(), false);
    }
    world.gop.fence();
    truncate(world, amo);
    normalize(world, amo);
    if (param.nbeta() && !param.spin_restricted()) {
        reconstruct(world, bmo);
        for (unsigned int i = 0; i < bmo.size(); ++i) {
            bmo[i] = madness::project(bmo[i], FunctionDefaults<3>::get_k(),
                                      FunctionDefaults<3>::get_thresh(), false);
        }
        world.gop.fence();
        truncate(world, bmo);
        normalize(world, bmo);
    }
}

/// what the nuclear and pseudopotentials depend on: the atoms (with their charges and
/// smoothing radii), the pseudopotential settings, and FunctionDefaults<3>'s k, thresh and cell
static std::vector<double> nuclear_potential_fingerprint(const Molecule& molecule) {
    std::vector<double> f{double(FunctionDefaults<3>::get_k()), FunctionDefaults<3>::get_thresh(),
                          double(molecule.parameters.psp_calc()), double(molecule.parameters.pure_ae()),
                          double(molecule.natom())};
    for (size_t i = 0; i < molecule.natom(); ++i) {
        const Atom& atom = molecule.get_atom(i);
        f.insert(f.end(), {double(atom.atomic_number), atom.q, atom.x, atom.y, atom.z, double(atom.pseudo_atom)});
    }
    const std::vector<double> rcut = molecule.get_rcut();
    f.insert(f.end(), rcut.begin(), rcut.end());
    const Tensor<double>& cell = FunctionDefaults<3>::get_cell();
    for (long i = 0; i < cell.size(); ++i) f.push_back(cell.ptr()[i]);
    return f;
}

void SCF::make_nuclear_potential(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);
    potentialmanager = std::shared_ptr<PotentialManager
    >(new PotentialManager(molecule, molecule.parameters.core_type()));
    gthpseudopotential = std::shared_ptr<GTHPseudopotential<double>
    >(new GTHPseudopotential<double>(world, molecule));

    if (!molecule.parameters.pure_ae()) {
        gthpseudopotential->make_pseudo_potential(world);
    }
#ifdef HAVE_MRA_TTG
    vnuc_device.reset();
    vnuc_device_host.clear();
#endif // HAVE_MRA_TTG
    if (!molecule.parameters.psp_calc()) {
#ifdef HAVE_MRA_TTG
        // on the device with the resident solve; MRA_TTG_HOST_VNUC=1 projects it on the host
        static const bool device_vnuc = std::getenv("MRA_TTG_HOST_VNUC") == nullptr;
        const std::string core = molecule.parameters.core_type();
        if (mrattg_resident && device_vnuc && molecule.parameters.pure_ae() && (core.empty() || core == "none")) {
            // the device copy stays there for the solve (see resident_vnuc in solve_simple)
            auto vnuc_d = std::make_shared<DeviceFunctions>();
            const functionT like = factoryT(world);   // the process map of the host functions
            {
                DeviceRange range("Project vnuclear");
                potentialmanager->set_vnuclear(device_project_vnuclear(world, molecule, *vnuc_d, like));
            }
            if (validate_mra_ttg) {
                PotentialManager ref(molecule, core);
                ref.make_nuclear_potential(world);
                validate_device_functions(world, vecfuncT{ref.vnuclear()}, *vnuc_d, like, "vnuclear");
            }
            vnuc_device = vnuc_d;
            vnuc_device_host = potentialmanager->vnuclear();
        } else
#endif // HAVE_MRA_TTG
        potentialmanager->make_nuclear_potential(world);
    }
    nuclear_potential_made_for = nuclear_potential_fingerprint(molecule);
    nuclear_potential_core_type = molecule.parameters.core_type();
    END_TIMER(world, "Project vnuclear");
}

bool SCF::nuclear_potential_is_current() const {
    return potentialmanager and not nuclear_potential_made_for.empty() and
           nuclear_potential_made_for == nuclear_potential_fingerprint(molecule) and
           nuclear_potential_core_type == molecule.parameters.core_type();
}

bool SCF::device_guess() const {
#ifdef HAVE_MRA_TTG
    static const bool host = std::getenv("MRA_TTG_HOST_GUESS") != nullptr;
    return mrattg_resident && !host && molecule.parameters.pure_ae() && param.deriv() == "abgv";
#else
    return false;
#endif
}

vecfuncT SCF::project_ao_basis(World& world, const AtomicBasisSet& aobasis) {
    PROFILE_MEMBER_FUNC(SCF);
    // Make at_to_bf, at_nbf ... map from atom to first bf on atom, and nbf/atom
    aobasis.atoms_to_bfn(molecule, at_to_bf, at_nbf);

#ifdef HAVE_MRA_TTG
    ao_device.reset();
    ao_device_host.clear();
    if (device_guess()) {
        START_TIMER(world);
        auto d = std::make_shared<DeviceFunctions>();
        const functionT like = factoryT(world);   // the process map of the host functions
        vecfuncT result;
        {
            DeviceRange range("Project AO basis");
            result = device_project_ao_basis(world, aobasis, molecule, *d, like);
        }
        END_TIMER(world, "Project AO basis (device)");
        if (validate_mra_ttg) {
            vecfuncT ref = SCF::project_ao_basis_only(world, aobasis, molecule);
            validate_device_functions(world, ref, *d, like, "AO basis");
        }
        ao_device = d;
        ao_device_host = result;
        return result;
    }
#endif // HAVE_MRA_TTG
    return SCF::project_ao_basis_only(world, aobasis, molecule);
}

vecfuncT SCF::project_ao_basis_only(World& world, const AtomicBasisSet& aobasis,
                                    const Molecule& molecule) {
    vecfuncT ao = vecfuncT(aobasis.nbf(molecule));
    for (int i = 0; i < aobasis.nbf(molecule); ++i) {
        functorT aofunc(new AtomicBasisFunctor(
                aobasis.get_atomic_basis_function(molecule, i)));
        ao[i] = factoryT(world).functor(aofunc).truncate_on_project().nofence().truncate_mode(1);
    }
    world.gop.fence();
    truncate(world, ao);
    normalize(world, ao);
    return ao;
}

void SCF::analyze_vectors(World& world, const vecfuncT& mo,
            const vecfuncT& ao, double vtol,
            const Molecule& molecule, const int print_level,
            const AtomicBasisSet& aobasis, const tensorT& occ,
            const tensorT& energy, const std::vector<int>& set) {
    START_TIMER(world);
    PROFILE_MEMBER_FUNC(SCF);
    tensorT Saomo = matrix_inner(world, ao, mo);
    tensorT Saoao = matrix_inner(world, ao, ao, true);
    int nmo1 = mo.size();
    tensorT rsq, dip(3, nmo1);
    {
        functionT frsq = factoryT(world).f(rsquared).initial_level(4);
        rsq = inner(world, mo, mul_sparse(world, frsq, mo, vtol));
        for (int axis = 0; axis < 3; ++axis) {
            functionT fdip = factoryT(world).functor(
                    functorT(new DipoleFunctor(axis))).initial_level(4);
            dip(axis, _) = inner(world, mo, mul_sparse(world, fdip, mo, vtol));
            for (int i = 0; i < nmo1; ++i)
                rsq(i) -= dip(axis, i) * dip(axis, i);

        }
    }
    tensorT C;
    END_TIMER(world, "Analyze vectors");

    START_TIMER(world);
    gesvp(world, Saoao, Saomo, C);
    END_TIMER(world, "Compute eigen gesv analyze vectors");
    C = transpose(C);
    long nmo = mo.size();
    size_t ncoeff = 0;
    for (long i = 0; i < nmo; ++i) {
        size_t ncoeffi = mo[i].size();
        ncoeff += ncoeffi;
        // if (world.rank() == 0 and (param.print_level() > 1)) {
        if (world.rank() == 0 and (print_level > 1)) {
            printf("  MO%4ld : ", i);
            if (set.size())
                printf("set=%d : ", set[i]);

            if (occ.size())
                printf("occ=%.2f : ", occ(i));

            if (energy.size())
                printf("energy=%13.8f : ", energy(i));

            printf("ncoeff=%.2e:", (double) ncoeffi);

            printf("center=(%.2f,%.2f,%.2f) : radius=%.2f\n", dip(0, i),
                   dip(1, i), dip(2, i), sqrt(rsq(i)));
            aobasis.print_anal(molecule, C(i, _));
            printf("total number of coefficients = %.8e\n\n", double(ncoeff));
        }
    }
}

// this version is faster than the previous version on BG/Q
distmatT SCF::kinetic_energy_matrix(World& world, const vecfuncT& v) const {
    PROFILE_MEMBER_FUNC(SCF);
    int n = v.size();
    distmatT r = column_distributed_matrix<double>(world, n, n);
    START_TIMER(world);
    reconstruct(world, v);
    END_TIMER(world, "KEmat reconstruct");
    // these operators serve only this matrix, which is the many-tree case the pool submission helps
    for (int axis = 0; axis < 3; ++axis) gradop[axis]->parallel_submit_ = true;
    START_TIMER(world);
    stage_halo(world, gradop, v);
    vecfuncT dvx = apply(world, *(gradop[0]), v, false);
    vecfuncT dvy = apply(world, *(gradop[1]), v, false);
    vecfuncT dvz = apply(world, *(gradop[2]), v, false);
    world.gop.fence();
    END_TIMER(world, "KEmat differentiate");
    // all three axes' halos are live until here, since all three are applied before the fence above
    clear_halo(v);
    START_TIMER(world);
    compress(world, dvx, false);
    compress(world, dvy, false);
    compress(world, dvz, false);
    world.gop.fence();
    END_TIMER(world, "KEmat compress");
    START_TIMER(world);
    r += matrix_inner(r.distribution(), dvx, dvx, true);
    r += matrix_inner(r.distribution(), dvy, dvy, true);
    r += matrix_inner(r.distribution(), dvz, dvz, true);
    END_TIMER(world, "KEmat inner products");
    r *= 0.5;
    //tensorT p(v.size(),v.size());
    //r.copy_to_replicated(p);
    return r;
}

bool SCF::restart_aos(World& world) {
    tensorT Saoamo, Saobmo;
    bool OK = true;
    if (world.rank() == 0) {
        try {
            archive::BinaryFstreamInputArchive arao(param.prefix()+".restartaodata");
            arao >> Saoamo >> aeps >> aocc >> aset;
            if (Saoamo.dim(0) != int(ao.size()) || Saoamo.dim(1) != param.nmo_alpha()) {
                print(" AO alpha restart data size mismatch --- starting from atomic guess instead", Saoamo.dim(0),
                      ao.size(), Saoamo.dim(1), param.nmo_alpha());
                OK = false;
            }
            if (!param.spin_restricted()) {
                arao >> Saobmo >> beps >> bocc >> bset;
                if (Saobmo.dim(0) != int(ao.size()) || Saobmo.dim(1) != param.nmo_beta()) {
                    print(" AO beta restart data size mismatch --- starting from atomic guess instead", Saobmo.dim(0),
                          ao.size(), Saobmo.dim(1), param.nmo_beta());
                    OK = false;
                }
            }
            print("\nRestarting from AO projections on disk\n");
        }
        catch (...) {
            // Say so. This used to be silent (the print was commented out), which
            // made a wrong prefix or a truncated AO file indistinguishable from
            // "there was nothing to read".
            print("\nreading", param.prefix()+".restartaodata", "failed\n");
            OK = false;
        }
    }
    int fred = OK;
    world.gop.broadcast(fred, 0);
    OK = fred;
    if (!OK) return false;

    world.gop.broadcast_serializable(Saoamo, 0);
    if (!param.spin_restricted()) world.gop.broadcast_serializable(Saobmo, 0);

    tensorT S = matrix_inner(world, ao, ao), c;

    gesvp(world, S, Saoamo, c);
    amo = transform(world, ao, c, vtol, true);
    truncate(world, amo);
    orthonormalize(world, amo, param.nalpha());

    if (!param.spin_restricted()) {
        gesvp(world, S, Saobmo, c);
        bmo = transform(world, ao, c, vtol, true);
        truncate(world, bmo);
        orthonormalize(world, bmo, param.nbeta());
    }

    return true;
}


void SCF::initial_guess_from_nwchem(World& world) {
    START_TIMER(world);
    MADNESS_CHECK_THROW(param.nwfile()!="none","No NWChem file specified for initial guess");
    MADNESS_CHECK_THROW(amo.size()==0, "Initial guess already exists for amo");
    MADNESS_CHECK_THROW(bmo.size()==0, "Initial guess already exists for bmo");

    // Construct interface object from slymer namespace
    slymer::NWChem_Interface nwchem(param.nwfile(), std::cout);

    // For parallel runs, silencing all but 1 slymer instance
    // If print_level is too low, silence all
    if (world.rank() != 0 or param.print_level() < 4) {
        std::ostream dev_null(nullptr);
        nwchem.err = dev_null;
    }

    // Read in basis set
    nwchem.read(slymer::Properties::Basis);

    // Read in the molecular orbital coefficients, energies,
    // and occupancies
    nwchem.read(slymer::Properties::Energies | slymer::Properties::MOs | slymer::Properties::Occupancies);

    // Shift madness atoms to match nwchem atoms
    if (world.rank() == 0 && param.print_level() > 3)
        print("\nAligning atoms by moving MADNESS atoms to match NWChem atoms.");

    // Verify at least same number of atoms first
    MADNESS_ASSERT(nwchem.atoms.size() == size_t(molecule.natom()));

    // Get center of charge for nwchem
    std::vector<double> nw_coc(3, 0);
    double total_charge = 0.0;
    if (world.rank() == 0 && param.print_level() > 3) print("NWChem coordinates:");
    for (auto atom: nwchem.atoms) {
        int charge = symbol_to_atomic_number(atom.symbol);
        total_charge += charge;
        if (world.rank() == 0 && param.print_level() > 3)
            print(atom.symbol, atom.position[0], atom.position[1], atom.position[2]);
        nw_coc[0] += atom.position[0] * charge;
        nw_coc[1] += atom.position[1] * charge;
        nw_coc[2] += atom.position[2] * charge;
    }
    nw_coc[0] = nw_coc[0] / total_charge;
    nw_coc[1] = nw_coc[1] / total_charge;
    nw_coc[2] = nw_coc[2] / total_charge;

    // Get center of charge for madness
    std::vector<double> mad_coc(3, 0);
    for (size_t i = 0; i < molecule.natom(); ++i) {
        const Atom& atom = molecule.get_atom(i);
        int charge = atom.atomic_number;
        mad_coc[0] += atom.x * charge;
        mad_coc[1] += atom.y * charge;
        mad_coc[2] += atom.z * charge;
    }
    mad_coc[0] = mad_coc[0] / total_charge;
    mad_coc[1] = mad_coc[1] / total_charge;
    mad_coc[2] = mad_coc[2] / total_charge;

    // Now translate MADNESS to have same coc as NWChem
    Tensor<double> translation(3);
    for (unsigned int i = 0; i < 3; i++) {
        translation[i] = mad_coc[i] - nw_coc[i];
    }
    if (world.rank()==0) print("norm of translation NWChem -- madness", translation.normf());
    if (translation.normf()>1.e-13) {
        molecule.translate(translation);
    } else {
        if (world.rank()==0) print("no translation needed");
    }

    // Now construct the rotation such that the overlap between NWChem
    // and MADNESS is maximized.
    // First need the locations in a tensor for manipulations
    Tensor<double> nw_coords(nwchem.atoms.size(), 4);
    Tensor<double> mad_coords(molecule.natom(), 4);
    for (unsigned int i = 0; i < nwchem.atoms.size(); i++) {
        nw_coords(i, 0) = nwchem.atoms[i].position[0];
        nw_coords(i, 1) = nwchem.atoms[i].position[1];
        nw_coords(i, 2) = nwchem.atoms[i].position[2];
        nw_coords(i, 3) = symbol_to_atomic_number(nwchem.atoms[i].symbol) * 1000.0;

        const Atom& atom = molecule.get_atom(i);
        mad_coords(i, 0) = atom.x;
        mad_coords(i, 1) = atom.y;
        mad_coords(i, 2) = atom.z;
        mad_coords(i, 3) = atom.atomic_number * 1000.0;
    }

    // Using polar decomp to construct rotation
    Tensor<double> q = inner(transpose(mad_coords), nw_coords);
    Tensor<double> VT(4, 4);
    Tensor<double> U(4, 4);
    Tensor<double> sigma(4);
    svd(q, U, sigma, VT);
    q = inner(U, VT);
    auto rotation = q(Slice(0, 2), Slice(0, 2));

    // check if rotation is the identity matrix
    auto id=copy(rotation);
    for (int i=0; i<3; i++) id(i,i)-=1.0;
    if (world.rank()==0) print("norm of rotation NWChem -- madness", id.normf());
    if (id.normf() < 1.e-13) {
        if (world.rank() == 0) print("no rotation needed");
    } else {
        // Rotate the molecule
        molecule.rotate(rotation);
    }

    // And rotate
    if (world.rank() == 0 && param.print_level() > 3) print("New MADNESS coordinates:");
    for (size_t i = 0; i < molecule.natom(); ++i) {
        const Atom& atom = molecule.get_atom(i);
        if (world.rank() == 0 && param.print_level() > 3)
            print(atomic_number_to_symbol(atom.atomic_number), atom.x, atom.y, atom.z);
    }

    // Construct nuclear potential
    make_nuclear_potential(world);
    real_function_3d vnuc = potentialmanager->vnuclear();

    // Pull out occupation numbers. NWChem orders occupied orbitals first, so
    // the first nmo_alpha MOs are the occupieds followed by the lowest virtuals.
    MADNESS_CHECK_THROW(nwchem.occupancies.size() >= size_t(param.nmo_alpha()) and
                        nwchem.energies.size() >= size_t(param.nmo_alpha()),
                        "NWChem file holds fewer alpha MOs than requested (nalpha + nvalpha)");
    aocc = tensorT(param.nmo_alpha());
    for (int i = 0; i < param.nmo_alpha(); i++) {
        // NWChem stores closed shell calculations as the alpha orbital set with
        // occupation 2; MADNESS stores two identical sets with occupation 1.
        // No fractional occupations, and nothing occupied beyond nalpha.
        if (i < param.nalpha()) {
            MADNESS_CHECK_THROW(nwchem.occupancies[i] == 2.0 or nwchem.occupancies[i] == 1.0,
                                "NWChem alpha occupation is neither 1 nor 2 within nalpha");
            aocc[i] = 1.0;
        } else {
            MADNESS_CHECK_THROW(nwchem.occupancies[i] == 0.0,
                                "NWChem alpha orbital beyond nalpha is occupied");
        }
    }

    // Pull out energies
    aeps = tensorT(param.nmo_alpha());
    for (int i = 0; i < param.nmo_alpha(); i++) {
        aeps[i] = nwchem.energies[i];
    }

    // Create the orbitals as madness functions
    // Just create the vector of atomic orbitals
    // and use the vector of MO coefficients and
    // the transform function, then take the first
    // nmo_alpha orbitals.
    if (world.rank() == 0 && param.print_level() > 3)
        print("\nCreating MADNESS functions from the NWChem orbitals.");

    // Cast the 'basis_set' into a gaussian basis
    // and iterate over it
    vector_real_function_3d temp1;
    int i = 0;
    for (auto basis: slymer::cast_basis<slymer::GaussianFunction>(nwchem.basis_set)) {
        // Get the center of gaussian as its special point
        std::vector<coord_3d> centers;
        coord_3d r;
        r[0] = basis.get().center[0];
        r[1] = basis.get().center[1];
        r[2] = basis.get().center[2];
        centers.push_back(r);

        // Now make the function
        temp1.push_back(factoryT(world).functor(functorT(new slymer::Gaussian_Functor(basis.get(), centers))));
        if (world.rank() == 0 and i % 10 == 0 and i != 0 && param.print_level() > 3)
            print("Created", i, "functions.");
        i++;
    }
    if (world.rank() == 0 && param.print_level() > 3) print("Finished creating", temp1.size(), "functions.");

    // Transform ao's now
    vector_real_function_3d temp = transform(world, temp1, nwchem.MOs, vtol, true);

    // Now save all aos and the first nmo_alpha amo
    MADNESS_CHECK_THROW(temp.size() >= size_t(param.nmo_alpha()),
                        "NWChem file holds fewer alpha MOs than requested (nalpha + nvalpha)");
    for (unsigned int i = 0; i < temp1.size(); i++) {
        // Save all AOs
        ao.push_back(copy(temp1[i]));

        if (i < unsigned(param.nmo_alpha())) {
            amo.push_back(copy(temp[i]));
        }
    }

    // Clean up
    truncate(world, amo);
    normalize(world, amo);

    if (world.rank() == 0 && param.print_level() > 3) print("\ngrouping alpha orbitals into sets");
    aset = group_orbital_sets(world, aeps, aocc, param.nmo_alpha());

    // Now for betas
    if (param.nbeta() && !param.spin_restricted()) {

        // Pull out occupation numbers, as for alpha
        MADNESS_CHECK_THROW(nwchem.beta_occupancies.size() >= size_t(param.nmo_beta()) and
                            nwchem.beta_energies.size() >= size_t(param.nmo_beta()),
                            "NWChem file holds fewer beta MOs than requested (nbeta + nvbeta)");
        bocc = tensorT(param.nmo_beta());
        for (int i = 0; i < param.nmo_beta(); i++) {
            if (i < param.nbeta()) {
                MADNESS_CHECK_THROW(nwchem.beta_occupancies[i] == 1.0,
                                    "NWChem beta occupation is not 1 within nbeta");
                bocc[i] = 1.0;
            } else {
                MADNESS_CHECK_THROW(nwchem.beta_occupancies[i] == 0.0,
                                    "NWChem beta orbital beyond nbeta is occupied");
            }
        }

        // Pull out energies
        beps = tensorT(param.nmo_beta());
        for (int i = 0; i < param.nmo_beta(); i++) {
            beps[i] = nwchem.beta_energies[i];
        }

        // Transform ao's now
        temp = transform(world, temp1, nwchem.beta_MOs, vtol, true);

        // Now take the first nmo_beta bmo
        MADNESS_CHECK_THROW(temp.size() >= size_t(param.nmo_beta()),
                            "NWChem file holds fewer beta MOs than requested (nbeta + nvbeta)");
        for (unsigned int i = 0; i < std::min(temp1.size(), size_t(param.nmo_beta())); i++) {
            bmo.push_back(copy(temp[i]));
        }

        // Clean up
        truncate(world, bmo);
        normalize(world, bmo);

        if (world.rank() == 0 && param.print_level() > 3) print("\ngrouping beta orbitals into sets");
        bset = group_orbital_sets(world, beps, bocc, param.nmo_beta());
    }

    END_TIMER(world, "read nwchem file");


}


void SCF::initial_guess_ao_eigenvectors(World& world, tensorT& c, tensorT& e) {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);
    // No guard on `restart` any more: reaching the atomic guess is a legitimate
    // outcome of any restart mode except the explicit ones, which throw rather
    // than fall back (see SCF::get_initial_orbitals). The nwchem guard stays --
    // with an nwfile named, `aobasis` was read from that file (SCF.cc, the ctor),
    // so an atomic guess here would be built in the wrong basis.
    MADNESS_CHECK_THROW(param.nwfile()=="none","no nwchem in SCF::initial_guess");

    // recalculate initial guess density matrix without core orbitals
    if (!molecule.parameters.pure_ae()) {
        for (size_t iatom = 0; iatom < molecule.natom(); iatom++) {
            if (molecule.get_pseudo_atom(iatom)) {
                double zeff = molecule.get_atom_charge(iatom);
                int atn = molecule.get_atomic_number(iatom);
                aobasis.modify_dmat_psp(atn, zeff);
            }
        }
    }

    // Use the initial density and potential to generate a better process map
    auto host_guess_density = [&]() {
        return factoryT(world).functor(functorT(new MolecularGuessDensityFunctor(molecule, aobasis)))
                .truncate_on_project();
    };
    functionT rho;
#ifdef HAVE_MRA_TTG
    DeviceFunctions vcoul_d; // made with rho on MRA-TTG: the Coulomb potential of the unscaled rho
#endif // HAVE_MRA_TTG
#ifdef HAVE_MRA_TTG
    static const bool host_guess_density_env = std::getenv("MRA_TTG_HOST_GUESS_DENSITY") != nullptr;
    const std::string guess_core = molecule.parameters.core_type();
    if (device_guess() && !host_guess_density_env && (guess_core.empty() || guess_core == "none")) {
        {
            DeviceRange range("Guess density");
            device_guess_density(world, aobasis, molecule, coulop, &device_operator_cache(), factoryT(world), rho,
                                 vcoul_d);
        }
        if (validate_mra_ttg) {
            functionT ref = host_guess_density();
            functionT vref = apply(*coulop, ref);
            const functionT vcoul = device_download(world, vcoul_d, factoryT(world)).front();
            const double drho = (ref - rho).norm2(), dv = (vref - vcoul).norm2();
            const double nrho = ref.norm2(), nv = vref.norm2();
            if (world.rank() == 0) {
                print("mra-ttg guess density : max ||mra-ttg - madness||", drho, " max ||madness||", nrho);
                print("mra-ttg guess Coulomb potential : max ||mra-ttg - madness||", dv, " max ||madness||", nv);
            }
        }
    } else
#endif // HAVE_MRA_TTG
    rho = host_guess_density();
    double nel = rho.trace();
    if (world.rank() == 0 and param.print_level() > 3)
        print("guess dens trace", nel);
    END_TIMER(world, "guess density");
    const double rho_scale = std::round(nel) / nel;
    rho.scale(rho_scale);

    if (world.size() > 1) {
        START_TIMER(world);
        LoadBalanceDeux<3> lb(world);
        real_function_3d vnuc;
        if (molecule.parameters.psp_calc()) {
            vnuc = gthpseudopotential->vlocalpot();
        } else if (molecule.parameters.pure_ae()) {
            vnuc = potentialmanager->vnuclear();
        } else {
            vnuc = potentialmanager->vnuclear();
            vnuc = vnuc + gthpseudopotential->vlocalpot();
        }

        lb.add_tree(vnuc,
                    lbcost<double, 3>(param.vnucextra() * 1.0, param.vnucextra() * 8.0), false);
        lb.add_tree(rho, lbcost<double, 3>(1.0, 8.0), true);

        FunctionDefaults<3>::redistribute(world, lb.load_balance(param.get<int>("loadbalparts")));
        END_TIMER(world, "guess loadbal");
    }

    // the matrices of the guess Fock operator on MRA-TTG, with the AOs projected there (device_guess)
#ifdef HAVE_MRA_TTG
    const bool guess_on_device = device_guess() && ao_device && ao_device_host.size() == ao.size()
                                 && ao.size() > 0 && ao_device_host.front().get_impl() == ao.front().get_impl();
    // and vlocal = vnuc + J[rho] + vxc formed there, from the nuclear potential projected there
    // and the Coulomb potential made with rho: only vxc is made on the host
    const bool vlocal_on_device = guess_on_device && vcoul_d.size() == 1 && vnuc_device
                                  && vnuc_device_host.get_impl() == potentialmanager->vnuclear().get_impl()
                                  && param.nalpha() + param.nbeta() > 1;
#else
    const bool guess_on_device = false;
    const bool vlocal_on_device = false;
#endif
    // the Coulomb potential of rho on the host: made from rho, or from the device's
    auto host_coulomb = [&]() -> functionT {
#ifdef HAVE_MRA_TTG
        if (vcoul_d.size() == 1) {
            functionT v = device_download(world, vcoul_d, factoryT(world)).front();
            v.scale(rho_scale);
            return v;
        }
#endif // HAVE_MRA_TTG
        return apply(*coulop, rho);
    };

    // Diag approximate fock matrix to get initial mos
    functionT vlocal, vxc;
    if (vlocal_on_device) {
        START_TIMER(world);
        vxc = make_lda_potential(world, rho);
        END_TIMER(world, "guess lda potn");
    } else if (param.nalpha() + param.nbeta() > 1) {
        START_TIMER(world);
        real_function_3d vnuc;
        if (molecule.parameters.psp_calc()) {
            vnuc = gthpseudopotential->vlocalpot();
        } else if (molecule.parameters.pure_ae()) {
            vnuc = potentialmanager->vnuclear();
        } else {
            vnuc = potentialmanager->vnuclear();
            vnuc = vnuc + gthpseudopotential->vlocalpot();
        }
        vlocal = vnuc + host_coulomb();
        END_TIMER(world, "guess Coulomb potn");
        START_TIMER(world);
        vlocal = vlocal + make_lda_potential(world, rho);
        vlocal.truncate();
        END_TIMER(world, "guess lda potn");
    } else {
        real_function_3d vnuc;
        if (molecule.parameters.psp_calc()) {
            vnuc = gthpseudopotential->vlocalpot();
        } else if (molecule.parameters.pure_ae()) {
            vnuc = potentialmanager->vnuclear();
        } else {
            vnuc = potentialmanager->vnuclear();
            vnuc = vnuc + gthpseudopotential->vlocalpot();
        }
        vlocal = vnuc;
    }
    rho.clear();
    if (vlocal.is_initialized()) vlocal.reconstruct();
    if (world.size() > 1) {
        START_TIMER(world);
        LoadBalanceDeux<3> lb(world);
        real_function_3d vnuc;
        if (molecule.parameters.psp_calc()) {
            vnuc = gthpseudopotential->vlocalpot();
        } else if (molecule.parameters.pure_ae()) {
            vnuc = potentialmanager->vnuclear();
        } else {
            vnuc = potentialmanager->vnuclear();
            vnuc = vnuc + gthpseudopotential->vlocalpot();
        }
        lb.add_tree(vnuc,
                    lbcost<double, 3>(param.vnucextra() * 1.0, param.vnucextra() * 8.0), false);
        for (unsigned int i = 0; i < ao.size(); ++i) {
            lb.add_tree(ao[i], lbcost<double, 3>(1.0, 8.0), false);
        }
        FunctionDefaults<3>::redistribute(world, lb.load_balance(param.get<int>("loadbalparts")));
        END_TIMER(world, "guess loadbal");
    }
    // the matrices of the guess Fock operator: on MRA-TTG with the AOs projected there
    // (device_guess), else on the host
    tensorT overlap, kinetic, potential;
    auto host_matrices = [&](tensorT& S, tensorT& T, tensorT& P) {
        START_TIMER(world);
        S = matrix_inner(world, ao, ao, true);
        END_TIMER(world, "guess overlap");
        START_TIMER(world);

        T = tensorT(ao.size(), ao.size());
        {
            distmatT dkinetic = kinetic_energy_matrix(world, ao);
            dkinetic.copy_to_replicated(T);
        }
        END_TIMER(world, "guess Kinet potn");

        START_TIMER(world);
        reconstruct(world, ao);
        vlocal.reconstruct();
        vecfuncT vpsi;

        //debug plots:
        /*{
                int npt=1001;
                functionT rhotmp =
                    factoryT(world).functor(
                                            functorT(
                                                     new MolecularGuessDensityFunctor(molecule,
                                                                                      aobasis))).truncate_on_project();
                functionT vlda=make_lda_potential(world, rhotmp);
                functionT coul=apply(*coulop, rhotmp);
                plot_line("vlocal.dat",npt, {0.0,0.0,-50.0}, {0.0,0.0,50.0}, vlocal);
                plot_line("vcoul.dat",npt, {0.0,0.0,-50.0}, {0.0,0.0,50.0}, vcoul);
                plot_line("vlda.dat",npt, {0.0,0.0,-50.0}, {0.0,0.0,50.0}, vlda);
                plot_line("dens.dat",npt, {0.0,0.0,-50.0}, {0.0,0.0,50.0}, rhotmp);

                if (!param.pure_ae && !param.psp_calc){
                    real_function_3d vloc_ae;
                    vloc_ae = potentialmanager->vnuclear();
                    vloc_ae.reconstruct();
                    plot_line("vlocal_ae.dat",npt, {0.0,0.0,-50.0}, {0.0,0.0,50.0}, vloc_ae);
                    real_function_3d vloc_psp;
                    vloc_psp = gthpseudopotential->vlocalpot();
                    vloc_psp.reconstruct();
                    plot_line("vlocal_psp.dat",npt, {0.0,0.0,-50.0}, {0.0,0.0,50.0}, vloc_psp);
                }
            }*/

        //vlocal treated in psp includes psp and ae contribution so don't need separate clause for mixed psp/AE
        if (!molecule.parameters.pure_ae()) {
            double enl;
            tensorT occ = tensorT(ao.size());
            for (int i = 0; i < param.nalpha(); ++i) {
                occ[i] = 1.0;
            }
            for (int i = param.nalpha(); size_t(i) < ao.size(); ++i) {
                occ[i] = 0.0;
            }
            vpsi = gthpseudopotential->apply_potential(world, vlocal, ao, occ, enl);
        } else {
            vpsi = mul_sparse(world, vlocal, ao, vtol);
        }

        compress(world, vpsi);
        truncate(world, vpsi);
        compress(world, ao);
        P = matrix_inner(world, vpsi, ao, true);
        vpsi.clear();
        END_TIMER(world, "guess fock");
    };
    if (guess_on_device) {
#ifdef HAVE_MRA_TTG
        START_TIMER(world);
        {
            DeviceRange range("Guess Fock matrix");
            if (vlocal_on_device) {
                vxc.reconstruct();
                device_guess_matrices(world, *ao_device, *vnuc_device, vcoul_d, rho_scale, vxc, vtol, overlap,
                                      kinetic, potential);
            } else {
                vlocal.reconstruct();
                device_guess_matrices(world, *ao_device, vlocal, vtol, overlap, kinetic, potential);
            }
        }
        END_TIMER(world, "guess fock (device)");
        if (validate_mra_ttg) {
            if (vlocal_on_device) {
                // the host's vlocal, as made above without the device
                vlocal = potentialmanager->vnuclear() + host_coulomb();
                vlocal = vlocal + vxc;
                vlocal.truncate();
                vlocal.reconstruct();
            }
            tensorT S, T, P;
            host_matrices(S, T, P);
            validate_device_values(world, S, overlap, "guess overlap");
            validate_device_values(world, T, kinetic, "guess kinetic matrix");
            validate_device_values(world, P, potential, "guess potential matrix");
        }
#endif // HAVE_MRA_TTG
    } else {
        host_matrices(overlap, kinetic, potential);
    }
    tensorT fock = kinetic + potential;
    fock = 0.5 * (fock + transpose(fock));

    //debug printing
    /*double ep = 0.0;
        double ek = 0.0;
        for(int i = 0;i < ao.size();++i){
            ep += potential(i, i);
            ek += kinetic(i, i);
            std::cout << "pot/kin " << i << "  " << potential(i,i) << "  "<< kinetic(i,i) << std::endl;
        }

        if(world.rank() == 0){
            printf("\n              epot, ekin, efock %16.8f  %16.8f  %16.8f\n", ek, ep, ek+ep);
     */

    START_TIMER(world);
    sygvp(world, fock, overlap, 1, c, e);
    END_TIMER(world, "guess eigen sol");
    print_meminfo(world.rank(), "guess eigen sol");

    // NAR 7/5/2013
    // commented out because it generated a lot of output
    // if(world.rank() == 0 && 0){
    //   print("initial eigenvalues");
    //   print(e);
    //   print("\n\nWSTHORNTON: initial eigenvectors");
    //   print(c);
    // }

}


void SCF::initial_guess(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    tensorT c, e;
    initial_guess_ao_eigenvectors(world, c, e);

    START_TIMER(world);
    compress(world, ao);

    unsigned int ncore = 0;
    if (molecule.parameters.core_type() != "none") {
        ncore = molecule.n_core_orb_all();
    }

    // The constructor checked the basis size against the input nmo; the virtual
    // step-down may have raised nmo since.
    MADNESS_CHECK_THROW(size_t(ncore + std::max(param.nmo_alpha(), param.nmo_beta())) <= ao.size(),
                        "too few AO basis functions for the requested number of orbitals");
    // mo_j = sum_i ao_i C(i,j), truncated and normalized: on MRA-TTG with the AOs there
    // (projected there by initial_guess_ao_eigenvectors under device_guess)
#ifdef HAVE_MRA_TTG
    const bool guess_on_device = device_guess() && ao_device && ao_device_host.size() == ao.size()
                                 && ao.size() > 0 && ao_device_host.front().get_impl() == ao.front().get_impl();
#endif
    auto guess_orbitals = [&](const tensorT& C, const std::string& what) {
#ifdef HAVE_MRA_TTG
        if (guess_on_device) {
            DeviceRange range("Guess orbitals");
            DeviceFunctions mo_d = device_guess_orbitals(world, *ao_device, C, vtol);
            vecfuncT mo = device_download(world, mo_d, ao.front());
            if (validate_mra_ttg) {
                // A difference of the order of thresh is expected here, not a bug: the host
                // transform drops each term |C(i,j)| ||ao_i|| below the tolerance at a node alone,
                // the device only an orbital whose whole sum is (mra::TransformScreening), so the
                // device orbitals are the closer ones to the exact transform. The truncation that
                // follows is the same on both sides.
                vecfuncT ref = transform(world, ao, C, vtol, true);
                truncate(world, ref);
                normalize(world, ref);
                validate_device_functions(world, ref, mo_d, ao.front(), what);
            }
            return mo;
        }
#endif // HAVE_MRA_TTG
        vecfuncT mo = transform(world, ao, C, vtol, true);
        truncate(world, mo);
        normalize(world, mo);
        return mo;
    };

    amo = guess_orbitals(copy(c(_, Slice(ncore, ncore + param.nmo_alpha() - 1))), "guess alpha orbitals");
    aeps = e(Slice(ncore, ncore + param.nmo_alpha() - 1));

    aocc = tensorT(param.nmo_alpha());
    for (int i = 0; i < param.nalpha(); ++i)
        aocc[i] = 1.0;

    if (world.rank() == 0 and param.print_level() > 3) print("grouping alpha orbitals into sets");
    aset = group_orbital_sets(world, aeps, aocc, param.nmo_alpha());

    if (param.nbeta() && !param.spin_restricted()) {
        bmo = guess_orbitals(copy(c(_, Slice(ncore, ncore + param.nmo_beta() - 1))), "guess beta orbitals");
        beps = e(Slice(ncore, ncore + param.nmo_beta() - 1));
        bocc = tensorT(param.nmo_beta());
        for (int i = 0; i < param.nbeta(); ++i)
            bocc[i] = 1.0;

        if (world.rank() == 0 and param.print_level() > 3) print("grouping beta orbitals into sets");
        bset = group_orbital_sets(world, beps, bocc, param.nmo_beta());

    }
    END_TIMER(world, "guess orbital grouping");
}

bool SCF::pad_virtuals_from_guess(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    const size_t na = amo.size(), nb = bmo.size();
    const bool pad_a = na < size_t(param.nmo_alpha());
    const bool pad_b = param.have_beta() && nb < size_t(param.nmo_beta());
    if (!pad_a && !pad_b) return false;
    MADNESS_CHECK_THROW(na >= size_t(param.nalpha()) && (!param.have_beta() || nb >= size_t(param.nbeta())),
                        "restart archive holds fewer orbitals than are occupied");
    if (world.rank() == 0 && param.print_level() > 1)
        printf("padding %ld alpha and %ld beta virtuals from the atomic guess\n",
               pad_a ? long(param.nmo_alpha() - na) : 0L, pad_b ? long(param.nmo_beta() - nb) : 0L);

    reset_aobasis(param.aobasis());
    ao = project_ao_basis(world, aobasis);
    make_nuclear_potential(world);
    tensorT c, e;
    initial_guess_ao_eigenvectors(world, c, e);
    const size_t ncore = (molecule.parameters.core_type() != "none") ? molecule.n_core_orb_all() : 0;

    // Append the guess eigenvectors above the loaded block and orthogonalize them
    // against the loaded orbitals, which orthonormalize(nocc) leaves untouched.
    auto pad = [&](vecfuncT& mo, tensorT& eps, tensorT& occ, std::vector<int>& set, const size_t nmo) {
        const size_t nload = mo.size();
        if (nload >= nmo) return;
        MADNESS_CHECK_THROW(ncore + nmo <= ao.size(), "too few AO basis functions for the requested number of orbitals");
        MADNESS_CHECK_THROW(size_t(eps.size()) >= nload && size_t(occ.size()) >= nload, "restart archive eps/occ shorter than its orbitals");
        vecfuncT guess = transform(world, ao, c(_, Slice(ncore + nload, ncore + nmo - 1)), vtol, true);
        mo.insert(mo.end(), guess.begin(), guess.end());
        orthonormalize(world, mo, int(nload));
        const long n = long(nmo);
        tensorT eps_new(n), occ_new(n);
        for (size_t j = 0; j < nload; ++j) { eps_new[j] = eps[j]; occ_new[j] = occ[j]; }
        for (size_t j = nload; j < nmo; ++j) eps_new[j] = e[ncore + j];
        eps = eps_new;
        occ = occ_new;
        set = group_orbital_sets(world, eps, occ, int(nmo));
    };
    pad(amo, aeps, aocc, aset, param.nmo_alpha());
    if (pad_b) pad(bmo, beps, bocc, bset, param.nmo_beta());
    return true;
}


/// group orbitals into sets of similar orbital energies for localization

/// @param[in]	eps	orbital energies
/// @param[in]	occ	occupation numbers
/// @param[in]	nmo number of MOs for the given spin
/// @return		vector of length nmo with the set index for each MO
std::vector<int> SCF::group_orbital_sets(World& world, const tensorT& eps,
                                         const tensorT& occ, const int nmo) const {
    PROFILE_MEMBER_FUNC(SCF);

    std::vector<int> set = std::vector<int>(static_cast<size_t>(nmo), 0);
    for (int i = 1; i < nmo; ++i) {
        set[i] = set[i - 1];
        // Only the new/boys localizers can tolerate not separating out the core orbitals
        if (param.localize_pm() && (eps[i] - eps[i - 1] > 1.5 || occ[i] != 1.0)) ++(set[i]);
    }

    // pretty print out
    int lo = 0;
    int iset = 0;
    for (size_t i = 0; i < set.size(); ++i) {
        if (iset != set[i]) {
            if (world.rank() == 0 and (param.print_level() > 3)) print("set ", iset++, "  ", lo, " - ", i - 1);
            lo = i;
        }
    }
    if (world.rank() == 0 and (param.print_level() > 3)) print("set ", iset, "  ", lo, " - ", nmo - 1);
    return set;
}


void SCF::apply_explicit_occupations(World& world) {
    auto apply = [&](tensorT& occ, const std::vector<double>& input, const char* label) {
        if (input.empty()) return;
        MADNESS_CHECK_THROW(long(input.size()) <= occ.size(), "explicit occupations exceed the number of orbitals");
        for (size_t i = 0; i < input.size(); ++i) occ[i] = input[i];
        if (world.rank() == 0 && param.print_level() > 1) {
            printf("  explicit %s occupations:", label);
            for (long i = 0; i < occ.size(); ++i) printf(" %.0f", occ[i]);
            printf("\n");
        }
    };
    apply(aocc, param.aocc(), "alpha");
    if (param.have_beta()) apply(bocc, param.bocc(), "beta");
}


void SCF::initial_load_bal(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    LoadBalanceDeux<3> lb(world);
    real_function_3d vnuc;
    if (molecule.parameters.psp_calc()) {
        vnuc = gthpseudopotential->vlocalpot();
    } else if (molecule.parameters.pure_ae()) {
        vnuc = potentialmanager->vnuclear();
    } else {
        vnuc = potentialmanager->vnuclear();
        vnuc = vnuc + gthpseudopotential->vlocalpot();
    }
    lb.add_tree(vnuc, lbcost<double, 3>(param.vnucextra() * 1.0, param.vnucextra() * 8.0));

    FunctionDefaults<3>::redistribute(world, lb.load_balance(param.loadbalparts()));
}

functionT SCF::make_density(World& world, const tensorT& occ,
                            const vecfuncT& v) const {
    PROFILE_MEMBER_FUNC(SCF);
    vecfuncT vsq = square(world, v);
    compress(world, vsq);
    functionT rho = factoryT(world);
    rho.compress();
    for (unsigned int i = 0; i < vsq.size(); ++i) {
        if (occ[i]) rho.gaxpy(1.0, vsq[i], occ[i], false);
    }
    world.gop.fence();
    vsq.clear();
    return rho;
}

functionT SCF::make_density(World& world, const tensorT& occ,
                            const cvecfuncT& v) {
    PROFILE_MEMBER_FUNC(SCF);
    reconstruct(world, v); // For max parallelism
    std::vector<functionT> vsq(v.size());
    for (unsigned int i = 0; i < v.size(); i++) {
        vsq[i] = abssq(v[i], false);
    }
    world.gop.fence();

    compress(world, vsq); // since will be using gaxpy for accumulation
    functionT rho = factoryT(world);
    rho.compress();

    for (unsigned int i = 0; i < vsq.size(); ++i) {
        if (occ[i])
            rho.gaxpy(1.0, vsq[i], occ[i], false);

    }
    world.gop.fence();
    vsq.clear();
    rho.truncate();

    return rho;
}

std::vector<poperatorT> SCF::make_bsh_operators(World& world, const tensorT& evals,
    const CalculationParameters& param) {
    PROFILE_MEMBER_FUNC(SCF);
    int nmo = evals.dim(0);
    std::vector<poperatorT> ops(nmo);
    double tol = FunctionDefaults<3>::get_thresh();
    for (int i = 0; i < nmo; ++i) {
        double eps = evals(i);
        if (eps > 0) {
            if (world.rank() == 0 and (param.print_level() > 3)) {
                print("bsh: warning: positive eigenvalue", i, eps);
            }
            eps = -0.1;
        }

        ops[i] = poperatorT(
                BSHOperatorPtr3D(world, sqrt(-2.0 * eps), param.lo(), tol));
    }

    return ops;
}


// Used only for initial guess that is always spin-restricted LDA
functionT SCF::make_lda_potential(World& world, const functionT& arho) {
    PROFILE_MEMBER_FUNC(SCF);
    functionT vlda = copy(arho);
    vlda.reconstruct();
    vlda.unaryop(xc_lda_potential());
    return vlda;
}

vecfuncT SCF::apply_potential(World& world, const tensorT& occ,
                              const vecfuncT& amo,
                              const functionT& vlocal, double& exc, double& enl, int ispin) {
    PROFILE_MEMBER_FUNC(SCF);
    functionT vloc = copy(vlocal);
    exc = 0.0;
    enl = 0.0;

    vecfuncT Vpsi;
    print_meminfo(world.rank(), "V*psi");
    if (xc.hf_exchange_coefficient()) {
        START_TIMER(world);
        Exchange<double, 3> K(world, this, ispin);

        K.set_algorithm(Exchange<double,3>::string2algorithm(param.hfexalg()));
        // the symmetric tiling needs the bra a common weight of the argument
        // (here bra = ket = the occupied amo); with virtuals present
        // (nvalpha/nvbeta > 0) the argument vector is longer than K's occupied
        // bra/ket and the symmetric pair batching must not be used.
        long nocc_in_k = 0;
        for (long i = 0; i < occ.size(); ++i)
            if (occ(i) > 0.0) ++nocc_in_k;
        K.set_symmetric(size_t(nocc_in_k) == amo.size()).set_printlevel(param.print_level());
        K.set_macro_task_info(MacroTaskInfo::preset("default"));
        K.set_macro_task_info(param.memory());
        K.set_batch_granularity(param.hfex_granularity());
        K.set_accumulation_mode(param.hfex_accumulation());
        K.set_cost_aware_assignment(param.hfex_cost_aware());
        K.set_apply_screen(param.hfex_apply_screen());
        K.set_mo_order(param.hfex_mo_order());

        vecfuncT Kamo = K(amo);
        tensorT excv = inner(world, Kamo, amo);
        double exchf = 0.0;
        for (unsigned long i = 0; i < amo.size(); ++i) {
            exchf -= 0.5 * excv[i] * occ[i];
        }
        if (!xc.is_spin_polarized()) exchf *= 2.0;
        Vpsi=-xc.hf_exchange_coefficient()* Kamo;
        Kamo.clear();
        END_TIMER(world, "HF exchange");
        exc = exchf * xc.hf_exchange_coefficient() + exc;
    }
    else {
      Vpsi = zero_functions<double,3>(world, amo.size());
    }

    // compute the local DFT potential for the MOs
    // the operator has to outlive this block: a meta-gga also contributes a
    // non-multiplicative term, which is applied to the orbitals further down
    std::shared_ptr<XCOperator<double, 3> > xcoperator;
    if (xc.is_dft() && !(xc.hf_exchange_coefficient() == 1.0)) { //??RJH?? Won't this incorrectly exclude hybrid DFT with coeff=1.0?
        START_TIMER(world);

        xcoperator.reset(new XCOperator<double, 3>(world, this, ispin, param.dft_deriv()));
        xcoperator->set_print_level(param.print_level());
        // the kinetic energy density is orbital-dependent, so unlike the density
        // it cannot be recovered from what the ctor is given
        // occupations included on purpose: amo/bmo are sized nmo and carry the
        // virtuals, which must not contribute to tau
        if (xcoperator->has_tau_term())
            xcoperator->set_tau(this->amo, this->aocc, this->bmo, this->bocc);
        // accumulate: for a hybrid, exc already holds the exact-exchange
        // contribution from the block above. compute_xc_energy() returns the
        // spin-summed DFT energy, hence the ispin==0 guard -- it is counted once,
        // while the exchange part is accumulated per spin by the caller.
        if (ispin == 0) exc += xcoperator->compute_xc_energy();
        vloc += xcoperator->make_xc_potential();

        END_TIMER(world, "DFT potential");
    }

    vloc.truncate();

    // need to come back to this for psp - when is this used?
    // RJH commented this out since it seems to never do anything useful ... if pure all-electron there is not a non-local part
    // if (molecule.parameters.pure_ae()) {
    //     potentialmanager->apply_nonlocal_potential(world, amo, Vpsi);
    // }

    // compute Vpsi and truncation
    START_TIMER(world);
    // Tiling bounds the products' transient memory, which only threatens at high precision, and
    // costs nmo/ntile fences plus a truncation of every product. The untiled path was the default
    // for years; take it below the tight protocols.
    const bool tile_Vpsi = FunctionDefaults<3>::get_thresh() < 1.e-7;
    size_t min_tile = 10;
    size_t ntile = std::min(amo.size(), min_tile);
    if (!molecule.parameters.pure_ae()) {
        gaxpy(world, 1.0, Vpsi, 1.0, gthpseudopotential->apply_potential(world, vloc, amo, occ, enl));
    } else {
        if (tile_Vpsi){
            for (size_t ilo=0; ilo<amo.size(); ilo+=ntile) {
                size_t iend = std::min(ilo+ntile,amo.size());
                vecfuncT tmpamo(amo.begin()+ilo,amo.begin()+iend);
                auto tmpVpsi = mul_sparse(world, vloc, tmpamo, vtol);
                truncate(world, tmpVpsi);

                // one gaxpy per tile instead of two fences per orbital, as the untiled branch does
                vecfuncT Vpsi_tile(Vpsi.begin()+ilo, Vpsi.begin()+iend);
                gaxpy(world, 1.0, Vpsi_tile, 1.0, tmpVpsi);
            }
            END_TIMER(world, "V*psi");
        } else {
            gaxpy(world, 1.0, Vpsi, 1.0, mul_sparse(world, vloc, amo, vtol));
            END_TIMER(world, "V*psi");
            START_TIMER(world);
            truncate(world, Vpsi);
            END_TIMER(world, "Truncate Vpsi");
            print_meminfo(world.rank(), "Truncate Vpsi");
        }
    }

    // The meta-gga term -1/2 nabla.(de/dtau nabla psi_i) is an operator on the
    // orbitals, not a local potential, so it belongs in Vpsi alongside K rather
    // than in vloc. It goes in after the tiling block above, which truncates only
    // its own per-tile product and never Vpsi itself.
    if (xcoperator and xcoperator->has_tau_term()) {
        START_TIMER(world);
        gaxpy(world, 1.0, Vpsi, 1.0, xcoperator->apply_tau_term(amo));
        truncate(world, Vpsi);
        END_TIMER(world, "meta-gga tau term");
    }

    world.gop.fence();
    return Vpsi;
}

tensorT SCF::derivatives(World& world, const functionT& rho) const {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);

    vecfuncT dv(molecule.natom() * 3);
    vecfuncT du = zero_functions<double, 3>(world, molecule.natom() * 3);
    tensorT rc(molecule.natom() * 3);
    for (size_t atom = 0; atom < molecule.natom(); ++atom) {
        for (int axis = 0; axis < 3; ++axis) {
            functorT func(new MolecularDerivativeFunctor(molecule, atom, axis));
            dv[atom * 3 + axis] =
                    functionT(
                            factoryT(world).functor(func).nofence().truncate_on_project().truncate_mode(0));
            if (molecule.parameters.core_type() != "none"
                && molecule.is_potential_defined_atom(atom)) {
                // core potential contribution
                func = functorT(
                        new CorePotentialDerivativeFunctor(molecule, atom,
                                                           axis));
                du[atom * 3 + axis] = functionT(
                        factoryT(world).functor(func).truncate_on_project());

                // core projector contribution
                rc[atom * 3 + axis] =
                        potentialmanager->core_projector_derivative(world, amo,
                                                                    aocc, atom, axis);
                if (!param.spin_restricted()) {
                    if (param.nbeta())
                        rc[atom * 3 + axis] +=
                                potentialmanager->core_projector_derivative(
                                        world, bmo, bocc, atom, axis);
                } else {
                    rc[atom * 3 + axis] *= 2 * 2;
                    // because of 2 electrons in each valence orbital bra+ket
                }
            }
        }
    }

    world.gop.fence();
    tensorT r = inner(world, rho, dv);
    world.gop.fence();
    tensorT ru = inner(world, rho, du);
    dv.clear();
    du.clear();
    world.gop.fence();
    tensorT ra(r.size());
    for (size_t atom = 0; atom < molecule.natom(); ++atom) {
        for (int axis = 0; axis < 3; ++axis) {
            ra[atom * 3 + axis] = molecule.nuclear_repulsion_derivative(atom,
                                                                        axis);
        }
    }
    //if (world.rank() == 0) print("derivatives:\n", r, ru, rc, ra);
    // the D3 gradient uses the same [3*atom + axis] layout, in Ha/bohr
    r += ra + ru + rc + dispersion.gradient(world, molecule);
    END_TIMER(world, "derivatives");

    // Not printed while an optimizer is driving: these are the RAW derivatives,
    // carrying a spurious net force and torque that is routinely orders of
    // magnitude larger than the residual the optimizer converges. MolOpt prints
    // the projected gradient it actually uses (MolOpt::print_gradient), and two
    // tables differing by 100x invite the reader to conclude that no projection
    // is happening. A single-point gradient run still prints this, since there
    // it is the answer rather than an intermediate.
    if (world.rank() == 0 and (param.print_level() > 1) and not suppress_raw_gradient_print) {
        print("\n Derivatives (a.u.), raw -- translations/rotations NOT projected out"
              "\n -----------\n");
        print(
                "  atom        x            y            z          dE/dx        dE/dy        dE/dz");
        print(
                " ------ ------------ ------------ ------------ ------------ ------------ ------------");
        for (size_t i = 0; i < molecule.natom(); ++i) {
            const Atom& atom = molecule.get_atom(i);
            printf(" %5d %12.6f %12.6f %12.6f %12.6f %12.6f %12.6f\n", int(i),
                   atom.x, atom.y, atom.z, r[i * 3 + 0], r[i * 3 + 1],
                   r[i * 3 + 2]);
        }
    }
    return r;
}

tensorT SCF::dipole(World& world, const functionT& rho) const {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);
    tensorT mu(3);

    for (unsigned int axis = 0; axis < 3; ++axis) {
        std::vector<int> x(3ul, 0);
        x[axis] = true;
        functionT dipolefunc = factoryT(world)
                .functor(functorT(new MomentFunctor(x)));
        mu[axis] = -dipolefunc.inner(rho);
        mu[axis] += molecule.nuclear_dipole(axis);
    }

    if (world.rank() == 0 and (param.print_level() > 2)) {
        print("\n Dipole Moment (a.u.)\n -----------\n");
        print("     x: ", mu[0]);
        print("     y: ", mu[1]);
        print("     z: ", mu[2]);
        print(" Total Dipole Moment: ", mu.normf(), "\n");
    }
    END_TIMER(world, "dipole");

    return mu;
}

nlohmann::json SCF::population_analysis(World& world) const {
    PROFILE_MEMBER_FUNC(SCF);
    const population::PopulationAnalysis pa(world, molecule, param);
    return param.spin_restricted() ? pa.analyze(amo, aocc) : pa.analyze(amo, aocc, bmo, bocc);
}

void SCF::vector_stats(const std::vector<double>& v, double& rms,
                       double& maxabsval) const {
    PROFILE_MEMBER_FUNC(SCF);
    rms = 0.0;
    maxabsval = v[0];
    for (unsigned int i = 0; i < v.size(); ++i) {
        rms += v[i] * v[i];
        maxabsval = std::max<double>(maxabsval, std::abs(v[i]));
    }
    rms = sqrt(rms / v.size());
}


/// ~10 orbitals per rank in flight; nmo (one chunk) for small systems.
/// Shared by the tiled BSH apply and the residual transform.
static size_t bsh_tile_size(size_t nmo, size_t nranks) {
    const size_t min_tile = 10;
    return std::min(std::max<size_t>(nmo, 1), min_tile * std::max<size_t>(nranks, 1));
}

/// loose/tight divide of the bsh_apply dispatch: at thresh <= this, auto switches to
/// the memory-conservative macrotask configuration (one orbital per task).
static constexpr double BSH_TIGHT_THRESH = 1.0e-7;

vecfuncT SCF::apply_bsh_macrotask(World& world, vecfuncT& Vpsi, const tensorT& eps,
                                  const CalculationParameters& param, long batch,
                                  bool redistribute) {
    class ApplyTask : public MacroTaskOperationBase {
    public:
        ApplyTask() {
            name="apply_bsh";
        }
        typedef std::tuple<const std::vector<real_function_3d> &, const Tensor<double>&,
        const CalculationParameters&> argtupleT;
        using resultT = std::vector<real_function_3d>;

        // Owner-pinned placement (iff the operand was redistributed): owner_[j] is where
        // redistribute_to_batches put Vpsi[j]; running j's task there makes the auto_copy
        // a local fetch. owner_ MUST equal the redistribute assignment and each task must
        // span one function (batch=1). Replicated, so all ranks compute the same slot;
        // nsubworld==nranks under the redistribute. Empty => -1 (dynamic).
        std::vector<ProcessID> owner_;
        long owner_hint(const madness::Batch& batch, const long nsubworld) const override {
            if (owner_.empty() || nsubworld <= 0) return -1;
            const long b = batch.input[0].begin;
            if (b >= 0 && b < static_cast<long>(owner_.size()))
                return static_cast<long>(owner_[b]) % nsubworld;
            return b % nsubworld;   // fallback (not reached once owner_ is populated)
        }

        // called in the universe (full argtuple -> full-size result) and in each subworld
        // (batched argtuple -> batch-size result); sizing from the input vector fits both.
        resultT allocator(World &world, const argtupleT &argtuple) const {
            std::size_t n = std::get<0>(argtuple).size();
            return zero_functions_compressed<double, 3>(world, n);
        }

        resultT operator()(const std::vector<real_function_3d> &Vpsi,
            const Tensor<double>& eps, const CalculationParameters& param) const {
            // the framework deep-copied the batch into the subworld;
            // Vpsi.front().world() IS the subworld
            World& world = Vpsi.front().world();
            MADNESS_CHECK_THROW(eps.ndim()==1,"need a 1D tensor for eps in ApplyTask");
            // slice eps to this task's batch (Slice end inclusive; full-size batch -> -1).
            const long b = batch.input[0].begin;
            const long e = batch.input[0].is_full_size() ? eps.size() : batch.input[0].end;
            Tensor<double> batched_eps=eps(Slice(b, e-1));
            MADNESS_CHECK_THROW(batched_eps.size()==static_cast<long>(Vpsi.size()),
                                "batched eps size mismatch in ApplyTask");
            std::vector<poperatorT> ops = make_bsh_operators(world, batched_eps,param);
            vecfuncT tmp_Vpsi = Vpsi;   // shallow copies; set_thresh mutates impl state
            set_thresh(world, tmp_Vpsi, FunctionDefaults<3>::get_thresh());
            // in-subworld apply+truncate; framework overhead = outer timer - this
            const bool instr = param.print_level() >= 10;
            const double in_gb = instr ? get_size(world, tmp_Vpsi) : 0.0;
            const double w0 = wall_time();
            vecfuncT new_psi = apply(world, ops, tmp_Vpsi);
            const double w1 = wall_time();
            truncate(world, new_psi);   // in-subworld so the universe gaxpy stays small
            const double w2 = wall_time();
            if (instr and world.rank() == 0)
                printf("  [ApplyTask sw nrank=%d nfunc=%zu apply=%.2fs truncate=%.2fs in=%.3fGB out=%.3fGB]\n",
                       world.size(), tmp_Vpsi.size(), w1 - w0, w2 - w1, in_gb,
                       get_size(world, new_psi));
            return new_psi;
        }
    };

    START_TIMER(world);
    ApplyTask apply_task;
    MADNESS_CHECK_THROW(!redistribute || batch == 1,
                        "the BSH operand redistribute requires batch=1 (one owner per task)");
    // cost-balanced assignment, computed UP FRONT from Vpsi's original distribution;
    // it drives BOTH the redistribute and owner_hint -- they MUST share one assignment
    std::vector<ProcessID> bsh_owner;
    if (redistribute) {
        bsh_owner = assign_cost_aware(function_costs(world, Vpsi), world.size());
        apply_task.owner_ = bsh_owner;
    }
    if (batch > 0) {
        apply_task.partitioner->set_max_batch_size(batch);
        apply_task.partitioner->set_min_batch_size(batch);
    }
    auto factory = MacroTaskQFactory(world);
    // small_memory = StoreFunctionViaPointer: pointers in the cloud, coeffs streamed
    factory.set_policy(MacroTaskInfo::preset("small_memory"));
    // owner-pinning needs nworld==nranks (subworld slot == physical rank)
    if (redistribute) factory.set_nworld(world.size());
    // printlevel 5 (not 3) so printtimings_detail fires -> the BSH taskq prints its own
    // "finalize gaxpy (sw->universe)" line; still <10 so no per-task debug flood.
    if (param.print_level() >= 10) factory.set_printlevel(5);
    MacroTask macrotask(world, apply_task, factory);
    const bool instr = param.print_level() >= 10;
    const double vpsi_gb = instr ? get_size(world, Vpsi) : 0.0;
    // localize Vpsi up front -- no convolution running, so the move runs at transport
    // speed; the auto_copy then fetches locally. Streams, no 2x transient.
    if (redistribute) {
        const double t0 = wall_time();
        redistribute_to_batches(world, Vpsi, bsh_owner);
        if (instr) {
            double rss = madness::get_rss_usage_in_GB();
            world.gop.max(rss);
            if (world.rank() == 0)
                printf("  [BSH redistribute: Vpsi -> single-owner (%zu funcs) in %.2fs | peakRSS max=%.2fGB/rank]\n",
                       Vpsi.size(), wall_time() - t0, rss);
        }
    }
    vecfuncT new_psi = macrotask(Vpsi, eps, param);
    Vpsi.clear();
    world.gop.fence();
    if (instr) {
        const double newpsi_gb = get_size(world, new_psi);
        // fence-free getrusage high-water; rss_max = worst rank, rss_tot = sum
        double rss_max = madness::get_rss_usage_in_GB();
        double rss_tot = rss_max;
        world.gop.max(rss_max); world.gop.sum(rss_tot);
        if (world.rank() == 0) {
            auto cs = macrotask.get_taskq()->get_cloud_statistics();
            printf("  [BSH macrotask: held Vpsi=%.2fGB (%.3f/rank) result=%.2fGB | "
                   "comm deep-copy max=%.2fs av=%.2fs | cloud-read max=%.2fs | write=%.2fs | tgt-repl=%.2fs"
                   " | peakRSS max=%.2fGB/rank tot=%.2fGB]\n",
                   vpsi_gb, vpsi_gb/std::max<int>(1,world.size()), newpsi_gb,
                   cs.value("copy_time_max_s",-1.0), cs.value("copy_time_av_s",-1.0),
                   cs.value("reading_time_max_s",-1.0), cs.value("writing_time_s",-1.0),
                   cs.value("target_replication_time_s",-1.0),
                   rss_max, rss_tot);
        }
    }
    END_TIMER(world, "Apply BSH (macrotask)");
    return new_psi;
}

/// Tiled apply: bounds the nonstandard working set to ~10 orbitals/rank (bsh_tile_size);
/// the untiled apply converts every orbital at once and OOMs large systems. Consumes Vpsi.
vecfuncT SCF::apply_bsh_tiled(World& world, vecfuncT& Vpsi, const tensorT& eps,
                              const CalculationParameters& param) {
    START_TIMER(world);
    const size_t nfunc = Vpsi.size();
    const size_t ntile = bsh_tile_size(nfunc, world.size());
    vecfuncT new_psi(nfunc);
    for (size_t ilo=0; ilo<nfunc; ilo+=ntile) {
        size_t iend = std::min(ilo+ntile,nfunc);
        vecfuncT tmp_Vpsi(Vpsi.begin()+ilo,Vpsi.begin()+iend);
        // eps(i) == min(-0.05, fock(i,i)) for the whole vector; slice it for this tile.
        tensorT tmp_eps = eps(Slice(long(ilo), long(iend)-1));
        std::vector<poperatorT> ops = make_bsh_operators(world, tmp_eps, param);
        set_thresh(world, tmp_Vpsi, FunctionDefaults<3>::get_thresh());
        vecfuncT tmp_new_psi = apply(world, ops, tmp_Vpsi);
        truncate(world, tmp_new_psi);
        // results home, inputs freed as the loop advances
        for (size_t i = ilo; i<iend; ++i){
            new_psi[i] = std::move(tmp_new_psi[i-ilo]);
            Vpsi[i].clear(false);
        }
        ops.clear();
    }
    Vpsi.clear();
    world.gop.fence();
    if (param.print_level() >= 10) {   // peak RSS, comparable to the macrotask print
        double rss_max = madness::get_rss_usage_in_GB(), rss_tot = rss_max;
        world.gop.max(rss_max); world.gop.sum(rss_tot);
        if (world.rank() == 0)
            printf("  [BSH tile: peakRSS max=%.2fGB/rank tot=%.2fGB]\n", rss_max, rss_tot);
    }
    END_TIMER(world, "Apply BSH");
    return new_psi;
}

/// Single un-tiled apply (small systems / debugging). Consumes Vpsi.
vecfuncT SCF::apply_bsh_plain(World& world, vecfuncT& Vpsi, const tensorT& eps,
                              const CalculationParameters& param) {
    START_TIMER(world);
    std::vector<poperatorT> ops = make_bsh_operators(world, eps, param);
    set_thresh(world, Vpsi, FunctionDefaults<3>::get_thresh());
    vecfuncT new_psi = apply(world, ops, Vpsi);
    ops.clear();
    Vpsi.clear();
    world.gop.fence();
    if (param.print_level() >= 10) {
        double rss_max = madness::get_rss_usage_in_GB(), rss_tot = rss_max;
        world.gop.max(rss_max); world.gop.sum(rss_tot);
        if (world.rank() == 0)
            printf("  [BSH plain: peakRSS max=%.2fGB/rank tot=%.2fGB]\n", rss_max, rss_tot);
    }
    END_TIMER(world, "Apply BSH");
    START_TIMER(world);
    truncate(world, new_psi);
    END_TIMER(world, "Truncate new psi");
    return new_psi;
}

vecfuncT SCF::apply_bsh(World& world, vecfuncT& Vpsi, const tensorT& eps,
                        const CalculationParameters& param) {
    // bsh_apply selects the backend (executors above; eps fed identically to all).
    // auto: macrotask when multinode (rank-local apply, no inter-node convolution comm)
    // or at tight protocol (one orbital per task bounds the working set where memory
    // binds); tile on a single node at loose/medium (no gather, no subworld copy).
    std::string bsh_apply_mode = param.bsh_apply();
    const bool tight = FunctionDefaults<3>::get_thresh() <= BSH_TIGHT_THRESH;
    long batch = 0;   // 0 = partitioner default
    if (bsh_apply_mode == "auto") {
        const long n_nodes = long(ranks_per_host(world).size());   // collective
        bsh_apply_mode = (n_nodes >= 2 or tight) ? "macrotask" : "tile";
        // tight: one orbital per task (memory, and required by the redistribute
        // below); loose/medium: a modest batch amortizes per-task overhead
        if (bsh_apply_mode == "macrotask") batch = tight ? 1 : 4;
        if (param.print_level() >= 2 and world.rank() == 0)
            print("BSH apply [auto]:", bsh_apply_mode, "(nodes:", n_nodes,
                  tight ? ", tight protocol)" : ")");
    }
    // pre-localize ONLY at tight protocol: the per-task gather serve-starves there and
    // the redistribute + local fetch collapse it; at loose/medium the move is a net
    // loss. Applies to auto and to explicit bsh_apply=macrotask.
    bool redistribute = (bsh_apply_mode == "macrotask") and tight;
    if (redistribute) batch = 1;   // one owner per task (explicit macrotask mode included)
    if (redistribute and param.print_level() >= 2 and world.rank() == 0)
        print("BSH apply: redistribute operand to single-owner batches (tight protocol)");
    if (bsh_apply_mode == "macrotask") return apply_bsh_macrotask(world, Vpsi, eps, param, batch, redistribute);
    if (bsh_apply_mode == "plain")     return apply_bsh_plain(world, Vpsi, eps, param);
    return apply_bsh_tiled(world, Vpsi, eps, param);
}

vecfuncT SCF::compute_residual(World& world, tensorT& occ, tensorT& fock,
                               const vecfuncT& psi, vecfuncT& Vpsi, double& err) {

    START_TIMER(world);
    PROFILE_MEMBER_FUNC(SCF);
    double trantol = vtol / std::min(30.0, double(psi.size()));
    int nmo = psi.size();

    tensorT eps(nmo);
    for (int i = 0; i < nmo; ++i) {
        eps(i) = std::min(-0.05, fock(i, i));
        fock(i, i) -= eps(i);
    }

    // Vpsi -= psi*fock, tiled over output columns: untiled transform() materializes all
    // nmo fpsi next to psi+Vpsi, ~3x orbital memory at tight thresh -- an OOM upstream
    // of the (memory-frugal) BSH apply. ntile fpsi live at once -> ~2x + one chunk;
    // a single chunk (identical path) for small systems. fock keeps the -eps shift
    // across chunks (restored after the loop).
    {
        const size_t ntile = bsh_tile_size(nmo, world.size());
        for (size_t ilo = 0; ilo < size_t(nmo); ilo += ntile) {
            size_t iend = std::min(ilo + ntile, size_t(nmo));
            vecfuncT fpsi = transform(world, psi,
                                      fock(_, Slice(long(ilo), long(iend) - 1)), trantol, true);
            for (size_t i = ilo; i < iend; ++i)
                Vpsi[i].gaxpy(-2.0, fpsi[i - ilo], 2.0, false);
            world.gop.fence();
            fpsi.clear();   // free this chunk before building the next
        }
    }

    for (int i = 0; i < nmo; ++i) { // Undo the damage (after all chunks used the shift)
        fock(i, i) += eps(i);
    }

    //std::vector<double> fac(nmo, -2.0);
    //scale(world, Vpsi, fac);
    END_TIMER(world, "Compute residual stuff");

    vecfuncT r;
    std::vector<double> rnorm;
#ifdef HAVE_MRA_TTG
    // BSH apply, r = psi - new_psi and the residual norms in one MRA-TTG graph
    {
        DeviceRange range("BSH apply (device)");
        r = apply_bsh_mrattg(world, Vpsi, eps, param, &psi, &rnorm);
    }
    START_TIMER(world);
#else  // HAVE_MRA_TTG
    vecfuncT new_psi = apply_bsh(world, Vpsi, eps, param);

    // Thought it was a bad idea to truncate *before* computing the residual
    // but simple tests suggest otherwise ... no more iterations and
    // reduced iteration time from truncating.

    START_TIMER(world);
    r = sub(world, psi, new_psi);
    rnorm = norm2s(world, r);
#endif // HAVE_MRA_TTG
    if (world.rank() == 0 and (param.print_level() > 1))
        print("residuals", rnorm);
    double rms, maxval;
    vector_stats(rnorm, rms, maxval);
    err = maxval;
    if (world.rank() == 0 and (param.print_level() > 1))
        print("BSH residual: rms", rms, "   max", maxval);
    END_TIMER(world, "BSH residual");
    return r;
}

tensorT SCF::make_fock_matrix(World& world, const vecfuncT& psi,
                              const vecfuncT& Vpsi, const tensorT& occ, double& ekinetic) const {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);
    tensorT pe = matrix_inner(world, Vpsi, psi, true);
    END_TIMER(world, "PE matrix");

    std::shared_ptr<WorldDCPmapInterface<Key<3> > > oldpmap = FunctionDefaults<3>::get_pmap();
    vecfuncT psicopy = psi; // Functions are shallow copy so this is lightweight
    if (world.size() > 1) {
        START_TIMER(world);
        LoadBalanceDeux<3> lb(world);
        for (unsigned int i = 0; i < psi.size(); ++i) {
            lb.add_tree(psi[i], lbcost<double, 3>(1.0, 8.0), false);
        }
        world.gop.fence();
        END_TIMER(world, "KE compute loadbal");

        START_TIMER(world);
        std::shared_ptr<WorldDCPmapInterface<Key<3> > > newpmap = lb.load_balance(param.loadbalparts());
        FunctionDefaults<3>::set_pmap(newpmap);

        world.gop.fence();
        for (unsigned int i = 0; i < psi.size(); ++i) psicopy[i] = copy(psi[i], newpmap, false);
        world.gop.fence();
        END_TIMER(world, "KE redist");
    }

    START_TIMER(world);
    tensorT ke(psi.size(), psi.size());
    {
        distmatT k = kinetic_energy_matrix(world, psicopy);
        k.copy_to_replicated(ke); // !!!!!!!! ugh
    }
    END_TIMER(world, "KE matrix");

    psicopy.clear();
    if (world.size() > 1) {
        FunctionDefaults<3>::set_pmap(oldpmap); // ! DON'T FORGET !
    }

    START_TIMER(world);
    int nocc = occ.size();
    ekinetic = 0.0;
    for (int i = 0; i < nocc; ++i) {
        ekinetic += occ[i] * ke(i, i);
    }
    ke += pe;
    pe = tensorT();
    ke.gaxpy(0.5, transpose(ke), 0.5);
    END_TIMER(world, "Make fock matrix rest");
    return ke;
}

/// Compute the two-electron integrals over the provided set of orbitals

/// Returned is a *replicated* tensor of \f$(ij|kl)\f$ with \f$i>=j\f$
/// and \f$k>=l\f$.  The symmetry \f$(ij|kl)=(kl|ij)\f$ is enforced.
Tensor<double> SCF::twoint(World& world, const vecfuncT& psi) const {
    PROFILE_MEMBER_FUNC(SCF);
    double tol = FunctionDefaults<3>::get_thresh(); /// Important this is consistent with Coulomb
    reconstruct(world, psi);
    norm_tree(world, psi);

    // Efficient version would use mul_sparse vector interface
    vecfuncT pairs;
    for (unsigned int i = 0; i < psi.size(); ++i) {
        for (unsigned int j = 0; j <= i; ++j) {
            pairs.push_back(mul_sparse(psi[i], psi[j], tol, false));
        }
    }

    world.gop.fence();
    truncate(world, pairs);
    vecfuncT Vpairs = apply(world, *coulop, pairs);

    return matrix_inner(world, pairs, Vpairs, true);
}

/// compute the unitary transformation that diagonalizes the fock matrix

/// @param[in]  world   the world
/// @param[in]  overlap the overlap matrix of the orbitals
/// @param[inout]       fock    the fock matrix; diagonal upon exit
/// @param[out] evals   the orbital energies
/// @param[in]  occ     the occupation numbers
/// @param[in]  thresh_degenerate       threshold for orbitals being degenerate
/// @return             the unitary matrix U: U^T F U = evals
tensorT SCF::get_fock_transformation(World& world, const tensorT& overlap,
                                     tensorT& fock, tensorT& evals, const tensorT& occ,
                                     const double thresh_degenerate) const {
    PROFILE_MEMBER_FUNC(SCF);

    tensorT U;
    sygvp(world, fock, overlap, 1, U, evals);

    Localizer::undo_reordering(U, occ, evals);
    Localizer::undo_degenerate_rotations(U, evals, thresh_degenerate);

    world.gop.broadcast(U.ptr(), U.size(), 0);
    world.gop.broadcast(evals.ptr(), evals.size(), 0);

    fock = 0;
    for (unsigned int i = 0; i < evals.size(); ++i)
        fock(i, i) = evals(i);
    return U;
}

/// diagonalize the fock matrix, taking care of degenerate states

/// Vpsi is passed in to make sure orbitals and Vpsi are in phase
/// @param[in]  world   the world
/// @param[inout]       fock    the fock matrix (diagonal upon exit)
/// @param[inout]       psi             the orbitals
/// @param[inout]       Vpsi    the orbital times the potential
/// @param[out] evals   the orbital energies
/// @param[in]  occ             occupation numbers
/// @param[in]  thresh  threshold for rotation and truncation
/// @return             the unitary matrix U: U^T F U = evals
tensorT SCF::diag_fock_matrix(World& world, tensorT& fock, vecfuncT& psi,
                              vecfuncT& Vpsi, tensorT& evals, const tensorT& occ,
                              const double thresh) const {
    PROFILE_MEMBER_FUNC(SCF);

    START_TIMER(world);
    // compute the unitary transformation matrix U that diagonalizes
    // the fock matrix
    tensorT overlap = matrix_inner(world, psi, psi, true);
    tensorT U = get_fock_transformation(world, overlap, fock, evals, occ,
                                        thresh);

    //eliminate mixing between occ and unocc
    int nmo = U.dim(0);
    for (int i = 0; i < param.nalpha(); ++i) {
        //make virt orthog to occ without changing occ states
        for (int j = param.nalpha(); j < nmo; ++j) {
            U(j, i) = 0.0;
        }
    }

    // transform the orbitals and the orbitals times the potential
    Vpsi = transform(world, Vpsi, U, vtol / std::min(30.0, double(psi.size())), false);
    psi = transform(world, psi, U, FunctionDefaults<3>::get_thresh() / std::min(30.0, double(psi.size())),
                    true);
    truncate(world, Vpsi, vtol, false);
    truncate(world, psi);
    normalize(world, psi);

    END_TIMER(world, "Diagonalization rest");
    return U;
}

bool SCF::canonicalize_virtuals(World& world, tensorT& fock, vecfuncT& psi,
                                vecfuncT& Vpsi, const int nocc, const bool force) const {
    PROFILE_MEMBER_FUNC(SCF);
    const int nmo = psi.size();
    const int nv = nmo - nocc;
    if (nv <= 0) return false;

    const Slice v(nocc, nmo - 1);
    vecfuncT vmo(psi.begin() + nocc, psi.end());
    tensorT F_vv = copy(fock(v, v));
    tensorT S_vv = matrix_inner(world, vmo, vmo, true);

    tensorT U, evals;
    sygvp(world, F_vv, S_vv, 1, U, evals);
    world.gop.broadcast(U.ptr(), U.size(), 0);
    world.gop.broadcast(evals.ptr(), evals.size(), 0);

    // Fix each column's sign (largest element positive): sygvp's signs are
    // arbitrary, and a sign-flipped virtual is inconsistent with the KAIN history.
    for (int k = 0; k < nv; ++k) {
        int imax = 0;
        for (int i = 1; i < nv; ++i)
            if (std::abs(U(i, k)) > std::abs(U(imax, k))) imax = i;
        if (U(imax, k) < 0.0)
            for (int i = 0; i < nv; ++i) U(i, k) = -U(i, k);
    }

    // A near-identity rotation would only churn the KAIN history; the residual
    // off-diagonal F_vv is carried as Lagrange coupling in the residual, as for
    // the localized occupieds.
    double offdiag = 0.0;
    for (int i = 0; i < nv; ++i)
        for (int j = 0; j < nv; ++j)
            if (i != j) offdiag = std::max(offdiag, std::abs(U(i, j)));
    if (offdiag <= 0.01 and not force) {
        if (world.rank() == 0 && param.print_level() >= 3)
            printf("  canonicalize virtuals: skipped (max offdiag %.1e)\n", offdiag);
        return false;
    }
    if (world.rank() == 0 && param.print_level() >= 3)
        printf("  canonicalize virtuals: rotated (max offdiag %.1e)\n", offdiag);

    // Rotating Vpsi with the same U is exact only because the exchange operator
    // sums over occupied orbitals: a rotation within the virtual space leaves it
    // unchanged.
    vecfuncT vVpsi(Vpsi.begin() + nocc, Vpsi.end());
    const double scale = std::min(30.0, double(nmo));
    vVpsi = transform(world, vVpsi, U, vtol / scale, false);
    vmo = transform(world, vmo, U, FunctionDefaults<3>::get_thresh() / scale, true);
    truncate(world, vVpsi, vtol, false);
    truncate(world, vmo);
    normalize(world, vmo);
    for (int k = 0; k < nv; ++k) {
        psi[nocc + k] = vmo[k];
        Vpsi[nocc + k] = vVpsi[k];
    }

    // rotate the occupied-virtual coupling along: the final diagonalization
    // in solve() reads it
    if (nocc > 0) {
        const Slice o(0, nocc - 1);
        const tensorT F_ov = inner(copy(fock(o, v)), U);
        fock(o, v) = F_ov;
        fock(v, o) = transpose(F_ov);
    }
    for (int i = 0; i < nv; ++i)
        for (int j = 0; j < nv; ++j)
            fock(nocc + i, nocc + j) = (i == j) ? evals(i) : 0.0;

    return true;
}

void SCF::loadbal(World& world, functionT& arho, functionT& brho,
                  functionT& arho_old, functionT& brho_old, subspaceT& subspace,
                  DeviceFunctions* device_mo) {
    // with MRA-TTG resident orbitals: a two-level map, processes and their devices
    int ndevice = 1;
#ifdef HAVE_MRA_TTG
    const bool sfc = mrattg_resident;
    if (sfc) ndevice = device_count(world);
#else
    const bool sfc = false;
    MADNESS_CHECK_THROW(device_mo == nullptr, "SCF::loadbal: device orbitals need MRA-TTG");
#endif // HAVE_MRA_TTG
    if (world.size() == 1 && ndevice == 1)
        return;

    LoadBalanceDeux<3> lb(world);
    real_function_3d vnuc;
    if (molecule.parameters.psp_calc()) {
        vnuc = gthpseudopotential->vlocalpot();
    } else if (molecule.parameters.pure_ae()) {
        vnuc = potentialmanager->vnuclear();
    } else {
        vnuc = potentialmanager->vnuclear();
        vnuc = vnuc + gthpseudopotential->vlocalpot();
    }
    lb.add_tree(vnuc, lbcost<double, 3>(param.vnucextra() * 1.0, param.vnucextra() * 8.0),
                false);
    lb.add_tree(arho, lbcost<double, 3>(1.0, 8.0), false);
    double exchange_cost = 0.0;   // of the device orbitals' pairs (device_add_exchange_lb_cost)
#ifdef HAVE_MRA_TTG
    if (device_mo) {
        world.gop.fence();   // MRA-TTG is idle between graphs
        if (validate_mra_ttg) validate_device_lb_cost(world, amo, *device_mo);
        device_add_lb_cost(lb, *device_mo);
        // the exchange's work grows with the pairs of orbitals present at a node, not with the
        // orbitals: with HF exchange, weigh the nodes by their pairs as well
        if (xc.hf_exchange_coefficient() != 0.0)
            exchange_cost = device_add_exchange_lb_cost(lb, *device_mo, device_lb_pair_weight());
    } else
#endif // HAVE_MRA_TTG
    for (unsigned int i = 0; i < amo.size(); ++i) {
        lb.add_tree(amo[i], lbcost<double, 3>(1.0, 8.0), false);
    }
    if (param.nbeta() && !param.spin_restricted()) {
        lb.add_tree(brho, lbcost<double, 3>(1.0, 8.0), false);
        for (unsigned int i = 0; i < bmo.size(); ++i) {
            lb.add_tree(bmo[i], lbcost<double, 3>(1.0, 8.0), false);
        }
    }
    world.gop.fence();
    world.gop.sum(exchange_cost);

    if (sfc) {
        // at least 8 subtrees per part: with the exchange's pair costs (concentrated at coarse
        // nodes) the default of 2 left cuts at max/mean 1.18 (water20 on 4 A100s, 7 pieces); 8
        // cut at 1.01-1.06 and took 184 s instead of 199 (the exchange 94 s instead of 108)
        constexpr int device_min_loadbalparts = 8;
        const int parts = std::max(param.loadbalparts(), device_min_loadbalparts);
        std::shared_ptr<SFCPmap<3>> pmap = lb.load_balance_sfc(ndevice, parts);
        if (world.rank() == 0 and param.print_level() > 2) {
            const std::vector<double>& cost = pmap->costs();
            const double total = std::accumulate(cost.begin(), cost.end(), 0.0);
            const double mean = total/cost.size();
            const double max = *std::max_element(cost.begin(), cost.end());
            print("load balance:", world.size(), "processes,", ndevice, "devices each,", pmap->num_pieces(),
                  "pieces of the curve, max/mean cost", max/mean);
            if (exchange_cost > 0.0)
                print("load balance: total cost", total, "of which exchange pairs", exchange_cost,
                      "(weight", device_lb_pair_weight(), ")");
        }
        FunctionDefaults<3>::redistribute(world, pmap);
    } else {
        FunctionDefaults<3>::redistribute(world, lb.load_balance(
                param.loadbalparts())); // 6.0 needs retuning after param.vnucextra
    }

    world.gop.fence();
}

void SCF::rotate_subspace(World& world, const tensorT& U, subspaceT& subspace,
                          int lo, int nfunc, double trantol) const {
    PROFILE_MEMBER_FUNC(SCF);
    for (unsigned int iter = 0; iter < subspace.size(); ++iter) {
        vecfuncT& v = subspace[iter].first;
        vecfuncT& r = subspace[iter].second;
        vecfuncT vnew = transform(world, vecfuncT(&v[lo], &v[lo + nfunc]), U, trantol, false);
        vecfuncT rnew = transform(world, vecfuncT(&r[lo], &r[lo + nfunc]), U, trantol, false);
        world.gop.fence();
        for (int i = 0; i < nfunc; i++) {
            v[i] = vnew[i];
            r[i] = rnew[i];
        }
    }
    world.gop.fence();
}

void SCF::rotate_subspace(World& world, const distmatT& dUT, subspaceT& subspace,
                          int lo, int nfunc, double trantol) const {
    PROFILE_MEMBER_FUNC(SCF);
    for (unsigned int iter = 0; iter < subspace.size(); ++iter) {
        vecfuncT& v = subspace[iter].first;
        vecfuncT& r = subspace[iter].second;
        vecfuncT vnew = transform(world, vecfuncT(&v[lo], &v[lo + nfunc]), dUT, false);
        vecfuncT rnew = transform(world, vecfuncT(&r[lo], &r[lo + nfunc]), dUT, false);
        world.gop.fence();
        for (int i = 0; i < nfunc; i++) {
            v[i] = vnew[i];
            r[i] = rnew[i];
        }
    }
    world.gop.fence();
}

void SCF::solve_virtuals(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
    const double dconv = std::max(FunctionDefaults<3>::get_thresh(), param.dconv());
    const int nocca = param.nalpha(), noccb = param.nbeta();
    const int nva = int(amo.size()) - nocca;
    const int nvb = param.have_beta() ? int(bmo.size()) - noccb : 0;
    MADNESS_CHECK_THROW(nva >= 0 and nvb >= 0, "freeze_occupied: fewer orbitals than occupied");
    MADNESS_CHECK_THROW(nva > 0 or nvb > 0, "freeze_occupied: no virtuals to iterate");
    if (world.rank() == 0 and param.print_level() > 1)
        printf("\nfreeze_occupied: iterating %d alpha and %d beta virtuals in the fixed mean field\n", nva, nvb);

    // the input occupations override the archive's, as in solve()
    apply_explicit_occupations(world);

    // Nuclear and Coulomb potentials of the occupied density, once. XC and
    // exchange are added per call by apply_potential, which takes the occupied
    // orbitals from this object rather than from its argument.
    START_TIMER(world);
    functionT arho = make_density(world, aocc, amo), brho;
    if (param.nbeta()) brho = param.spin_restricted() ? arho : make_density(world, bocc, bmo);
    else brho = functionT(world);
    functionT rho = arho + brho;
    rho.truncate();
    real_function_3d vnuc;
    if (molecule.parameters.psp_calc()) {
        vnuc = gthpseudopotential->vlocalpot();
    } else if (molecule.parameters.pure_ae()) {
        vnuc = potentialmanager->vnuclear();
    } else {
        vnuc = potentialmanager->vnuclear() + gthpseudopotential->vlocalpot();
    }
    functionT vcoul = apply(*coulop, rho);
    functionT vlocal = vcoul + vnuc;
    if (param.pcm_data() != "none") vlocal += pcm.compute_pcm_potential(vcoul);
    vcoul.clear(false);
    rho.clear(false);
    vlocal.truncate();
    END_TIMER(world, "frozen potential");

    bool converged_all = true;
    auto iterate_block = [&](vecfuncT& mo, tensorT& eps, const int nocc, const int nv,
                             const int ispin, const char* spin) {
        if (nv <= 0) return;
        subspaceT subspace;
        tensorT Q;
        tensorT occ_v(nv);   // spectators: zero occupation
        bool converged = false;
        for (int iter = 0; iter < param.maxiter(); ++iter) {
            vecfuncT vmo(mo.begin() + nocc, mo.end());
            double exc = 0.0, enl = 0.0, ekin = 0.0, err = 0.0;
            vecfuncT Vv = apply_potential(world, occ_v, vmo, vlocal, exc, enl, ispin);
            tensorT fock = make_fock_matrix(world, vmo, Vv, occ_v, ekin);
            canonicalize_virtuals(world, fock, vmo, Vv, 0);
            for (int i = 0; i < nv; ++i) {
                mo[nocc + i] = vmo[i];
                eps[nocc + i] = fock(i, i);
            }
            vecfuncT rv = compute_residual(world, occ_v, fock, vmo, Vv, err);
            world.gop.broadcast(err, 0);
            if (world.rank() == 0 and param.print_level() > 1)
                printf("  %s virtuals iteration %d: max residual %.2e\n", spin, iter, err);
            if (err < 5.0 * dconv) {
                converged = true;
                break;
            }
            // no update after the last evaluation, as in solve()
            if (iter == param.maxiter() - 1) break;
            compress(world, vmo, false);
            compress(world, rv, false);
            world.gop.fence();
            const tensorT c = kain_solve(world, vmo, rv, subspace, Q);
            vecfuncT vnew = kain_combine(world, subspace, c, 0, nv);
            kain_trim(subspace, Q);
            do_step_restriction(world, vmo, vnew, spin);
            // orthogonal to the fixed occupieds, which orthonormalize(nocc) leaves untouched
            vecfuncT all(mo.begin(), mo.begin() + nocc);
            all.insert(all.end(), vnew.begin(), vnew.end());
            orthonormalize(world, all, nocc);
            for (int i = 0; i < nv; ++i) mo[nocc + i] = all[nocc + i];
        }
        converged_all = converged_all and converged;
    };
    iterate_block(amo, aeps, nocca, nva, 0, "alpha");
    if (param.have_beta()) iterate_block(bmo, beps, noccb, nvb, 1, "beta");
    else if (param.nbeta() > 0) bmo = amo;

    if (converged_all) {
        converged_for_thresh = FunctionDefaults<3>::get_thresh();
        converged_for_dconv = dconv;
    }
    if (world.rank() == 0 and param.print_level() > 1) {
        if (converged_all) print("\nConverged!\n");
        // the occupied entries of aeps/beps are the archive's, in its gauge
        if (nva > 0) {
            print("alpha virtual eigenvalues");
            print(aeps(Slice(nocca, -1)));
        }
        if (nvb > 0) {
            print("beta virtual eigenvalues");
            print(beps(Slice(noccb, -1)));
        }
        if (current_energy < 1.e9) printf("\ntotal energy of the occupied orbitals (from the archive) %20.12f\n", current_energy);
    }
}


tensorT SCF::kain_solve(World& world, const vecfuncT& vm, const vecfuncT& rm,
                        subspaceT& subspace, tensorT& Q) const {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);
    tensorT c;
    while (true) {
        subspace.push_back(pairvecfuncT(vm, rm));
        const int m = subspace.size();
        tensorT ms(m);
        tensorT sm(m);
        for (int s = 0; s < m; ++s) {
            const vecfuncT& vs = subspace[s].first;
            const vecfuncT& rs = subspace[s].second;
            for (unsigned int i = 0; i < vm.size(); ++i) {
                ms[s] += vm[i].inner_local(rs[i]);
                sm[s] += vs[i].inner_local(rm[i]);
            }
        }
        world.gop.sum(ms.ptr(), m);
        world.gop.sum(sm.ptr(), m);
        tensorT newQ(m, m);
        if (m > 1)
            newQ(Slice(0, -2), Slice(0, -2)) = Q;
        newQ(m - 1, _) = ms;
        newQ(_, m - 1) = sm;
        Q = newQ;

        double rcond = 1e-12;
        bool restart = false;
        while (true) {
            c = KAIN(Q, rcond);
            if (world.rank() == 0 and (param.print_level() > 3)) print("kain c:", c);
            if (c.absmax() < 3.0) {
                break;
            } else if (rcond < 0.01) {
                if (world.rank() == 0 and (param.print_level() > 3))
                    print("Increasing subspace singular value threshold ", c[m - 1], rcond);
                rcond *= 100;
            } else {
                if (world.rank() == 0 and (param.print_level() > 3)) print("Restarting KAIN due to subspace malfunction");
                Q = tensorT();
                subspace.clear();
                restart = true;
                break;
            }
        }
        if (not restart) break;
    }
    END_TIMER(world, "Update subspace stuff");
    world.gop.broadcast_serializable(c, 0); // make sure everyone has same data
    if (world.rank() == 0 and (param.print_level() > 3)) {
        print("Subspace solution", c);
    }
    return c;
}


vecfuncT SCF::kain_combine(World& world, const subspaceT& subspace, const tensorT& c,
                           const size_t lo, const size_t n) const {
    PROFILE_MEMBER_FUNC(SCF);
    vecfuncT mo_new = zero_functions_compressed<double, 3>(world, n, false);
    world.gop.fence();
    for (size_t m = 0; m < subspace.size(); ++m) {
        const vecfuncT& vm = subspace[m].first;
        const vecfuncT& rm = subspace[m].second;
        const vecfuncT vms(vm.begin() + lo, vm.begin() + lo + n);
        const vecfuncT rms(rm.begin() + lo, rm.begin() + lo + n);
        gaxpy(world, 1.0, mo_new, c(m), vms, false);
        gaxpy(world, 1.0, mo_new, -c(m), rms, false);
    }
    world.gop.fence();
    return mo_new;
}


void SCF::kain_trim(subspaceT& subspace, tensorT& Q) const {
    if (param.maxsub() <= 1) {
        subspace.clear();
    } else if (subspace.size() == size_t(param.maxsub())) {
        subspace.erase(subspace.begin());
        Q = Q(Slice(1, -1), Slice(1, -1));
    }
}


void SCF::update_subspace(World& world, vecfuncT& Vpsia, vecfuncT& Vpsib,
                          tensorT& focka, tensorT& fockb, subspaceT& subspace, tensorT& Q,
                          double& bsh_residual, double& update_residual) {
    PROFILE_MEMBER_FUNC(SCF);
    double aerr = 0.0, berr = 0.0;

    // Canonicalize the virtuals before the KAIN snapshot below, so the stored
    // orbitals and their residual share one gauge.
    if (param.do_localize()) {
        canonicalize_virtuals(world, focka, amo, Vpsia, param.nalpha());
        if (param.nbeta() != 0 && !param.spin_restricted())
            canonicalize_virtuals(world, fockb, bmo, Vpsib, param.nbeta());
    }

    vecfuncT vm = amo;

    // Decouple the occupied and non-occupied blocks: zero the Fock coupling
    // between orbitals of different occupation, but KEEP the off-diagonal
    // Lagrange terms inside each block. Occupieds converge in a localized
    // (non-eigen) gauge precisely because those terms stay in the residual;
    // a virtual needs the same treatment, or once it drifts into a mixture of
    // eigenstates with different eigenvalues it has no BSH fixed point and
    // its residual floors at the mixing scale.
    for (int i = 0; i < param.nmo_alpha(); i++) {
        for (int j = 0; j < i; j++) {
            if ((aocc[i] == 1.0) != (aocc[j] == 1.0)) {
                focka(i, j) = 0.0;
                focka(j, i) = 0.0;
            }
        }
    }

    vecfuncT rm = compute_residual(world, aocc, focka, amo, Vpsia, aerr);
    if (param.nbeta() != 0 && !param.spin_restricted()) {
        for (int i = 0; i < param.nmo_beta(); i++) {
            for (int j = 0; j < i; j++) {
                if ((bocc[i] == 1.0) != (bocc[j] == 1.0)) {
                    fockb(i, j) = 0.0;
                    fockb(j, i) = 0.0;
                }
            }
        }

        vecfuncT br = compute_residual(world, bocc, fockb, bmo, Vpsib, berr);
        vm.insert(vm.end(), bmo.begin(), bmo.end());
        rm.insert(rm.end(), br.begin(), br.end());
    }

    START_TIMER(world);
    bsh_residual = std::max(aerr, berr);
    world.gop.broadcast(bsh_residual, 0);
    compress(world, vm, false);
    compress(world, rm, false);
    world.gop.fence();
    END_TIMER(world, "Update subspace compress");

    const tensorT c = kain_solve(world, vm, rm, subspace, Q);

    START_TIMER(world);
    vecfuncT amo_new = kain_combine(world, subspace, c, 0, amo.size());
    vecfuncT bmo_new;   // in a spin-restricted run bmo mirrors amo and is not in the subspace
    if (param.have_beta()) bmo_new = kain_combine(world, subspace, c, amo.size(), bmo.size());
    END_TIMER(world, "Subspace transform");
    kain_trim(subspace, Q);

    do_step_restriction(world, amo, amo_new, "alpha");
    orthonormalize(world, amo_new, param.nalpha());
    amo = amo_new;

    if (!param.spin_restricted() && param.nbeta() != 0) {
        do_step_restriction(world, bmo, bmo_new, "beta");
        orthonormalize(world, bmo_new, param.nbeta());
        bmo = bmo_new;
    } else if (param.nbeta()>0) {
        bmo = amo;
    }
}

/// perform step restriction following the KAIN solver

/// Limit maximum step size to make convergence more robust
/// @param[in]          world   the world
/// @param[in]          mo              vector of orbitals from previous iteration
/// @param[inout]       new_mo  vector of orbitals from the KAIN solver
/// @param[in]          spin    "alpha" or "beta" for user information
/// @return                     max residual
double SCF::do_step_restriction(World& world, const vecfuncT& mo, vecfuncT& mo_new,
                                std::string spin) const {
    PROFILE_MEMBER_FUNC(SCF);
    std::vector<double> anorm = norm2s(world, sub(world, mo, mo_new));
    int nres = 0;
    for (unsigned int i = 0; i < mo.size(); ++i) {
        if (anorm[i] > param.maxrotn()) {
            double s = param.maxrotn() / anorm[i];
            ++nres;
            if (world.rank() == 0) {
                if (nres == 1 and (param.print_level() > 2))
                    printf("  restricting step for %s orbitals:", spin.c_str());
                printf(" %d", i);
            }
            mo_new[i].gaxpy(s, mo[i], 1.0 - s, false);
        }
    }
    if (nres > 0 && world.rank() == 0 and (param.print_level() > 1))
        printf("\n");

    world.gop.fence();
    double rms, maxval;
    vector_stats(anorm, rms, maxval);
    if (world.rank() == 0 and (param.print_level() > 2))
        print("Norm of vector changes", spin, ": rms", rms, "   max", maxval);
    return maxval;
}

/// orthonormalize the vectors (symmetric in occupied spaced, gramm-schmidt for virt to occ)

/// @param[in]          world   the world
/// @param[inout]       amo_new the vectors to be orthonormalized
void SCF::orthonormalize(World& world, vecfuncT& amo_new, int nocc) const {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);
    double trantol = vtol / std::min(30.0, double(amo_new.size()));
    normalize(world, amo_new);
    double maxq;
    do {
        tensorT Q = Q2(matrix_inner(world, amo_new, amo_new)); // Q3(matrix_inner(world, amo_new, amo_new))
        maxq = 0.0;
        for (int j = 1; j < Q.dim(0); j++)
            for (int i = 0; i < j; i++)
                maxq = std::max(std::abs(Q(j, i)), maxq);

        Q.screen(trantol); // Is this really needed? Just for speed.

        //make virt orthog to occ without changing occ states --- ASSUMES symmetric form for Q2
        for (int j = nocc; j < Q.dim(0); ++j) {
            for (int i = 0; i < nocc; ++i) {
                Q(j, i) = 0.0;
                Q(i, j) *= 2.0;
            }
        }

        amo_new = transform(world, amo_new,
                            Q, trantol, true);
        truncate(world, amo_new);
        if (world.rank() == 0 and (param.print_level() > 3)) print("ORTHOG2a: maxq trantol", maxq, trantol);
        //print(Q);

    } while (maxq > 0.01);
    normalize(world, amo_new);

    END_TIMER(world, "Orthonormalize");

}

/// orthonormalize the vectors ignoring occupied/virtual distinctions

/// @param[in]          world   the world
/// @param[inout]       amo_new the vectors to be orthonormalized
void SCF::orthonormalize(World& world, vecfuncT& amo_new) const {
    PROFILE_MEMBER_FUNC(SCF);
    START_TIMER(world);
    double trantol = vtol / std::min(30.0, double(amo.size()));
    normalize(world, amo_new);
    double maxq;
    do {
        tensorT Q = Q2(matrix_inner(world, amo_new, amo_new)); // Q3(matrix_inner(world, amo_new, amo_new))
        maxq = 0.0;
        for (int j = 1; j < Q.dim(0); j++)
            for (int i = 0; i < j; i++)
                maxq = std::max(std::abs(Q(j, i)), maxq);

        //Q.screen(trantol); // ???? Is this really needed?
        amo_new = transform(world, amo_new,
                            Q, trantol, true);
        truncate(world, amo_new);
        if (world.rank() == 0 and (param.print_level() > 3)) print("ORTHOG2b: maxq trantol", maxq, trantol);
        //print(Q);

    } while (maxq > 0.01);
    normalize(world, amo_new);
    END_TIMER(world, "Orthonormalize");
}


// For given protocol, solve the DFT/HF/response equations
void SCF::solve(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
#ifdef HAVE_MRA_TTG
    if (!mrattg_dot_dir.empty()) set_device_dot_dir(mrattg_dot_dir);
#endif // HAVE_MRA_TTG
    functionT arho_old, brho_old;
    const double dconv = std::max(FunctionDefaults<3>::get_thresh(),
                                  param.dconv());
    const double trantol = vtol / std::min(30.0, double(amo.size()));
    //const double tolloc = 1e-6; // was std::min(1e-6,0.01*dconv) but now trying to avoid unnecessary change // moved to localizer.h
    double update_residual = 0.0, bsh_residual = 0.0;
    subspaceT subspace;
    tensorT Q;
    bool do_this_iter = true;
    bool converged = false;

    // Every orbital source (guess, restart, NWChem, the virtual step-down) rebuilds
    // aocc/bocc as 1 below nalpha/nbeta and 0 above; the input list overrides that here.
    apply_explicit_occupations(world);

    // Shrink subspace until stop localizing/canonicalizing--- probably not a good idea
    // int maxsub_save = param.maxsub;
    // param.maxsub = 2;


    // Fock matrix for storing the results
    tensorT focka_json(param.nmo_alpha(), param.nmo_alpha());
    tensorT fockb_json(param.nmo_beta(), param.nmo_beta());

    for (int iter = 0; iter < param.maxiter(); ++iter) {
        if (world.rank() == 0 and (param.print_level() > 1))
            printf("\nIteration %d at time %.1fs\n\n", iter, wall_time());

        // if (iter > 0 && update_residual < 0.1) {
        //     //do_this_iter = false;
        //     param.maxsub = maxsub_save;
        // }
        // Tiling the transform bounds the transient memory of the rotated orbitals, which only
        // threatens at high precision. Below that it only buys an extra truncation per tile.
        // Take the untiled path except at the tight protocols.
        const bool tile_localize = FunctionDefaults<3>::get_thresh() < 1.e-7;

        // Rotate one spin's orbitals by its localization matrix. When tiled it rotates min_tile
        // orbitals at a time, bounding the transient to that many functions rather than all of them.
        auto rotate_orbitals = [&world, tile_localize](vecfuncT& v, const tensorT& UT) {
            if (tile_localize) {
                const size_t min_tile = 10;
                const size_t ntile = std::min(v.size(), min_tile);
                vecfuncT rotated(v.size());
                for (size_t ilo = 0; ilo < v.size(); ilo += ntile) {
                    const size_t iend = std::min(ilo + ntile, v.size());
                    auto U_slice = copy(transpose(UT)(_, Slice(ilo, iend - 1)));
                    auto tmp = transform(world, v, U_slice);
                    truncate(world, tmp);
                    for (size_t i = ilo; i < iend; ++i) rotated[i] = tmp[i - ilo];
                }
                v = rotated;
            } else {
                v = transform(world, v, transpose(UT));
                truncate(world, v);
            }
            normalize(world, v);
        };

        // Applying a near-identity localization rotation churns the trees and de-syncs
        // the KAIN history (the stored subspace is never rotated), so skip the transform
        // when the localizer barely moved anything: accumulated drift re-engages it by
        // growing past the threshold on a later iteration.
        auto max_offdiag = [](const tensorT& U) {
            double m = 0.0;
            for (long i = 0; i < U.dim(0); ++i)
                for (long j = 0; j < U.dim(1); ++j)
                    if (i != j) m = std::max(m, std::abs(U(i, j)));
            return m;
        };
        const double localize_skip_tol = 0.01;

        if (param.do_localize() && do_this_iter) {
            START_TIMER(world);
            Localizer localizer(world, aobasis, molecule, ao);
            localizer.set_method(param.localize_method());
            double t_matrix = 0.0, t_transform = 0.0;
            {
                // Localize the occupied orbitals only. Virtuals (nvalpha > 0) must not
                // enter: a set spanning the occupation boundary licenses
                // determinant-changing rotations, and even fenced virtuals are wanted
                // canonical for eigenvalue analysis, not gauge-churned every iteration.
                const size_t nocc = param.nalpha();
                vecfuncT amo_occ(amo.begin(), amo.begin() + nocc);
                MolecularOrbitals<double, 3> mo(amo_occ, copy(aeps(Slice(0, long(nocc) - 1))), {},
                                                copy(aocc(Slice(0, long(nocc) - 1))),
                                                std::vector<int>(aset.begin(), aset.begin() + nocc));
                localizer.set_pivot_state(&localize_pivot_state_a);
                const double t_loc0 = wall_time();
                tensorT UT = localizer.compute_localization_matrix(world, mo, iter == 0);
                const double t_loc1 = wall_time();
                const double offdiag = max_offdiag(UT);
                if (offdiag > localize_skip_tol) {
                    UT.screen(trantol);
                    rotate_orbitals(amo_occ, UT);
                    for (size_t i = 0; i < nocc; ++i) amo[i] = amo_occ[i];
                } else if (world.rank() == 0 && param.print_level() >= 3) {
                    printf("  localize: rotation skipped (max offdiag %.1e)\n", offdiag);
                }
                t_matrix += t_loc1 - t_loc0;
                t_transform += wall_time() - t_loc1;
            }
            if (!param.spin_restricted() && param.nbeta() != 0) {
                const size_t noccb = param.nbeta();
                vecfuncT bmo_occ(bmo.begin(), bmo.begin() + noccb);
                MolecularOrbitals<double, 3> mo(bmo_occ, copy(beps(Slice(0, long(noccb) - 1))), {},
                                                copy(bocc(Slice(0, long(noccb) - 1))),
                                                std::vector<int>(bset.begin(), bset.begin() + noccb));
                localizer.set_pivot_state(&localize_pivot_state_b);
                const double t_loc0 = wall_time();
                tensorT UT = localizer.compute_localization_matrix(world, mo, iter == 0);
                const double t_loc1 = wall_time();
                if (max_offdiag(UT) > localize_skip_tol) {
                    UT.screen(trantol);
                    rotate_orbitals(bmo_occ, UT);
                    for (size_t i = 0; i < noccb; ++i) bmo[i] = bmo_occ[i];
                }
                t_matrix += t_loc1 - t_loc0;
                t_transform += wall_time() - t_loc1;
            }
            // split the localize timer: matrix = the localizer optimization (incl. U
            // replication); transform = screen + the nmo^2 orbital rotation
            if (world.rank() == 0 && param.print_level() >= 3)
                printf("  localize phases: matrix %.2fs transform %.2fs\n", t_matrix, t_transform);
            END_TIMER(world, "localize");
        }

        START_TIMER(world);
        functionT arho = make_density(world, aocc, amo), brho;

        if (param.nbeta()) {
            if (param.spin_restricted()) {
                brho = arho;
            } else {
                brho = make_density(world, bocc, bmo);
            }
        } else {
            brho = functionT(world); // zero
        }
        END_TIMER(world, "Make densities");
        print_meminfo(world.rank(), "Make densities");

        if (iter < 2 || (iter % 10) == 0) {
            START_TIMER(world);
            loadbal(world, arho, brho, arho_old, brho_old, subspace);
            END_TIMER(world, "Load balancing");
            print_meminfo(world.rank(), "Load balancing");
        }
        double da = 0.0, db = 0.0;
        if (iter > 0) {
            da = (arho - arho_old).norm2();
            db = (brho - brho_old).norm2();
            if (world.rank() == 0 and (param.print_level() > 2))
                print("delta rho", da, db, "residuals", bsh_residual,
                      update_residual);

        }

        START_TIMER(world);
        arho_old = arho;
        brho_old = brho;
        functionT rho = arho + brho;
        rho.truncate();

        real_function_3d vnuc;
        if (molecule.parameters.psp_calc()) {
            vnuc = gthpseudopotential->vlocalpot();
        } else if (molecule.parameters.pure_ae()) {
            vnuc = potentialmanager->vnuclear();
        } else {
            vnuc = potentialmanager->vnuclear();
            vnuc = vnuc + gthpseudopotential->vlocalpot();
        }
        double enuclear = inner(rho, vnuc);
        END_TIMER(world, "Nuclear energy");

        START_TIMER(world);
        functionT vcoul = apply(*coulop, rho);
        functionT vlocal;
        END_TIMER(world, "Coulomb");
        print_meminfo(world.rank(), "Coulomb");

        double ecoulomb = 0.5 * inner(rho, vcoul);
        rho.clear(false);
        vlocal = vcoul + vnuc;

        // compute the contribution of the solvent to the local potential
        double epcm = 0.0;
        if (param.pcm_data() != "none") {
            START_TIMER(world);
            functionT vpcm = pcm.compute_pcm_potential(vcoul);
            vlocal += vpcm;
            epcm = pcm.compute_pcm_energy();
            END_TIMER(world, "PCM");
            print_meminfo(world.rank(), "PCM");
        }

        vcoul.clear(false);
        vlocal.truncate();
        double exca = 0.0, excb = 0.0;

        double enla = 0.0, enlb = 0.0;
        vecfuncT Vpsia = apply_potential(world, aocc, amo, vlocal, exca, enla, 0);
        vecfuncT Vpsib;
        if (!param.spin_restricted() && param.nbeta()) {
            Vpsib = apply_potential(world, bocc, bmo, vlocal, excb, enlb, 1);
        } else if (param.nbeta() != 0) {
            enlb = enla;
        }

        double ekina = 0.0, ekinb = 0.0;
        tensorT focka = make_fock_matrix(world, amo, Vpsia, aocc, ekina);
        tensorT fockb = focka;

        if (!param.spin_restricted() && param.nbeta() != 0)
            fockb = make_fock_matrix(world, bmo, Vpsib, bocc, ekinb);
        else if (param.nbeta() != 0) {
            ekinb = ekina;
        }

        if (!param.do_localize() && do_this_iter) {
            tensorT U = diag_fock_matrix(world, focka, amo, Vpsia, aeps, aocc,
                                         FunctionDefaults<3>::get_thresh());
            //rotate_subspace(world, U, subspace, 0, amo.size(), trantol); ??
            if (!param.spin_restricted() && param.nbeta() != 0) {
                U = diag_fock_matrix(world, fockb, bmo, Vpsib, beps, bocc,
                                     FunctionDefaults<3>::get_thresh());
                //rotate_subspace(world, U, subspace, amo.size(), bmo.size(),trantol);
            }
        }

        double enrep = molecule.nuclear_repulsion_energy();
        double edisp = dispersion.energy(world, molecule);
        double ekinetic = ekina + ekinb;
        double enonlocal = enla + enlb;
        double exc = exca + excb;
        double etot = ekinetic + enuclear + ecoulomb + exc + enrep + enonlocal + epcm + edisp;
        current_energy = etot;
        //esol = etot;

        if (world.rank() == 0 and (param.print_level() > 1)) {
            //lots of dps for testing Exc stuff
            /*printf("\n              kinetic %32.24f\n", ekinetic);
                printf("         nonlocal psp %32.24f\n", enonlocal);
                printf("   nuclear attraction %32.24f\n", enuclear);
                printf("              coulomb %32.24f\n", ecoulomb);
                printf(" exchange-correlation %32.24f\n", exc);
                printf("    nuclear-repulsion %32.24f\n", enrep);
                printf("                total %32.24f\n\n", etot);*/

            printf("\n              kinetic %16.8f\n", ekinetic);
            printf("         nonlocal psp %16.8f\n", enonlocal);
            printf("   nuclear attraction %16.8f\n", enuclear);
            printf("              coulomb %16.8f\n", ecoulomb);
            printf("                  PCM %16.8f\n", epcm);
            printf(" exchange-correlation %16.8f\n", exc);
            printf("    nuclear-repulsion %16.8f\n", enrep);
            if (dispersion.active())
                printf("      dispersion (D3) %16.8f\n", edisp);
            printf("                total %16.8f\n\n", etot);
        }
        e_data.add_data({{"e_kinetic", ekinetic},
                         {"e_local",   enonlocal},
                         {"e_nuclear", enuclear},
                         {"e_coulomb", ecoulomb},
                         {"e_pcm",     epcm},
                         {"e_disp",    edisp},
                         {"e_xc",      exc},
                         {"e_nrep",    enrep},
                         {"e_tot",     etot}});
        focka_json = focka;
        if (!param.spin_restricted() && param.nbeta() != 0) {
            fockb_json = fockb;
        }


        if (iter > 0) {
            //print("##convergence criteria: density delta=", da < dconv * molecule.natom() && db < dconv * molecule.natom(), ", bsh_residual=", (param.conv_only_dens || bsh_residual < 5.0*dconv));
            if (da < dconv * std::max(size_t(5), molecule.natom()) && db < dconv * std::max(size_t(5), molecule.natom())
                && (param.get<bool>("conv_only_dens") || bsh_residual < 5.0 * dconv))
                converged = true;
            // previous conv was too tight for small systems
            // if (da < dconv * molecule.natom() && db < dconv * molecule.natom()
            //     && (param.conv_only_dens || bsh_residual < 5.0 * dconv)) converged=true;

            // do diagonalization etc if this is the last iteration, even if the calculation didn't converge
            if (converged || iter == param.maxiter() - 1) {
                // record what we converged *to*, on every rank and independent of
                // the print level: the restart logic keys off these two fields.
                // The values are the thresholds of this protocol level, not
                // param.econv()/param.dconv() -- at a loose level the latter
                // over-claims, at the final level it under-claims.
                if (converged) {
                    converged_for_thresh=FunctionDefaults<3>::get_thresh();
                    refined_for_thresh=converged_for_thresh;
                    converged_for_dconv=dconv;
                }
                if (world.rank() == 0 && converged and (param.print_level() > 1)) {
                    print("\nConverged!\n");
                }

                // the virtuals were last canonicalized before the previous
                // update; rotate them once more for the published vectors
                if (param.do_localize()) {
                    canonicalize_virtuals(world, focka, amo, Vpsia, param.nalpha(), true);
                    if (param.nbeta() != 0 && !param.spin_restricted())
                        canonicalize_virtuals(world, fockb, bmo, Vpsib, param.nbeta(), true);
                }

                // Diagonalize to get the eigenvalues and if desired the final eigenvectors
                tensorT U;
                START_TIMER(world);
                tensorT overlap = matrix_inner(world, amo, amo, true);
                END_TIMER(world, "Overlap");

                START_TIMER(world);
                sygvp(world, focka, overlap, 1, U, aeps);
                END_TIMER(world, "focka eigen sol");

                if (!param.do_localize()) {
                    START_TIMER(world);
                    amo = transform(world, amo, U, trantol, true);
                    truncate(world, amo);
                    normalize(world, amo);
                    END_TIMER(world, "Transform MOs");
                }
                if (param.nbeta() != 0 && !param.spin_restricted()) {

                    START_TIMER(world);
                    overlap = matrix_inner(world, bmo, bmo, true);
                    END_TIMER(world, "Overlap");

                    START_TIMER(world);
                    sygvp(world, fockb, overlap, 1, U, beps);
                    END_TIMER(world, "fockb eigen sol");

                    if (!param.do_localize()) {
                        START_TIMER(world);
                        bmo = transform(world, bmo, U, trantol, true);
                        truncate(world, bmo);
                        normalize(world, bmo);
                        END_TIMER(world, "Transform MOs");
                    }
                }

                if (world.rank() == 0 and (param.print_level() > 1)) {
                    print(" ");
                    print("alpha eigenvalues");
                    print(aeps);
                    if (param.nbeta() != 0 && !param.spin_restricted()) {
                        print("beta eigenvalues");
                        print(beps);
                    }


                    // write eigenvalues etc to a file at the same time for plotting DOS etc.
                    FILE *f = 0;
                    if (param.nbeta() != 0 && !param.spin_restricted()) {
                        std::string name=std::string(param.prefix()+".energies_alpha.dat");
                        f = fopen(name.c_str(), "w");
                    } else {
                        std::string name=param.prefix()+".energies.dat";
                        f = fopen(name.c_str(), "w");
                    }

                    long nmo = amo.size();
                    fprintf(f, "# %8li\n", nmo);
                    for (long i = 0; i < nmo; ++i) {
                        fprintf(f, "%13.8f\n", aeps(i));
                    }
                    fclose(f);

                    if (param.nbeta() != 0 && !param.spin_restricted()) {
                        long nmo = bmo.size();
                        FILE *f = 0;
                        std::string name=param.prefix()+".energies_beta.dat";
                        f = fopen(name.c_str(), "w");

                        fprintf(f, "# %8li\n", nmo);
                        for (long i = 0; i < nmo; ++i) {
                            fprintf(f, "%13.8f\t", beps(i));
                        }
                        fclose(f);
                    }

                }

                if (param.do_localize()) {
                    // Restore the diagonal elements for the analysis
                    for (unsigned int i = 0; i < amo.size(); ++i)
                        aeps[i] = focka(i, i);
                    if (param.nbeta() != 0 && !param.spin_restricted())
                        for (unsigned int i = 0; i < bmo.size(); ++i)
                            beps[i] = fockb(i, i);
                }

                break;
            }

        }

        update_subspace(world, Vpsia, Vpsib, focka, fockb, subspace, Q,
                        bsh_residual, update_residual);

    }
    // save the converged fock matix
    //
    json fock_data;


    // write the fock matrix to a file
    if(world.rank() == 0) {
        auto protocol = std::string("thresh: ") + std::to_string(FunctionDefaults<3>::get_thresh());
    protocol += std::string(" k: ")+std::to_string(FunctionDefaults<3>::get_k());
    fock_data[protocol] = json::object();
    fock_data[protocol]["focka"] = tensor_to_json(focka_json);
    if (!param.spin_restricted() && param.nbeta() != 0) {
        fock_data[protocol]["fockb"] = tensor_to_json(fockb_json);
    }
        std::string name=param.prefix()+".fock.json";
        // Read in the existing data if it exists
        json fock_json;
        std::ifstream fock_file(name);
    if (fock_file) {
        fock_file >> fock_json;
        }
    fock_file.close();
    // Merge the new data with the existing data
    fock_json.merge_patch(fock_data);
    // Write the merged data back to the file
    std::ofstream fock_out(name);
    fock_out << std::setw(4) << fock_json << std::endl;
    fock_out.close();
    }

    // compute the dipole moment
    functionT rho = make_density(world, aocc, amo);
    if (!param.spin_restricted()) {
        if (param.nbeta())
            rho += make_density(world, bocc, bmo);
    } else {
        rho.scale(2.0);
    }
    dipole(world, rho);

    if (world.rank() == 0 and (param.print_level() > 1)) {
        if (param.do_localize())
            print(
                    "Orbitals are localized - energies are diagonal Fock matrix elements\n");
        else
            print("Orbitals are eigenvectors - energies are eigenvalues\n");
        if (param.nwfile() == "none") print("Analysis of alpha MO vectors");
    }

    if (param.nwfile() == "none") {
        analyze_vectors(world, amo, ao, vtol, molecule, param.print_level(), aobasis, aocc, aeps);
        if (param.nbeta() != 0 && !param.spin_restricted()) {
            if (world.rank() == 0 and (param.print_level() > 1))
                print("Analysis of beta MO vectors");

            analyze_vectors(world, bmo, ao, vtol, molecule, param.print_level(), aobasis, bocc, beps);
        }
    }

}        // end solve function

/// Reduced SCF loop used as the target for porting the iteration to MRA-TTG.

/// Closed-shell only (alpha orbitals, bmo aliases amo), canonical orbitals (the
/// Fock matrix is diagonalized every iteration, localization is ignored), and a
/// plain BSH update new = psi - r with step restriction instead of KAIN. Tags of
/// the form [ttg: ...] note which MRA-TTG building block each step maps onto.
void SCF::solve_simple(World& world) {
    PROFILE_MEMBER_FUNC(SCF);
#ifdef HAVE_MRA_TTG
    if (!mrattg_dot_dir.empty()) set_device_dot_dir(mrattg_dot_dir);
    // one NVTX range per protocol step, e.g. for nsys --capture-range=nvtx --nvtx-capture="solve k=8@MRA-TTG SCF"
    const std::string solve_range_name = "solve k=" + std::to_string(FunctionDefaults<3>::get_k());
    DeviceRange solve_range(solve_range_name.c_str());
#endif // HAVE_MRA_TTG
    MADNESS_CHECK_THROW(param.spin_restricted() && param.nalpha() == param.nbeta(),
                        "solve_simple supports closed-shell (spin-restricted, nalpha==nbeta) only");
    MADNESS_CHECK_THROW(param.pcm_data() == "none", "solve_simple does not support PCM");
    // localized orbitals (cf. solve): rotated at the start of each iteration, the Fock matrix is
    // then not diagonalized and the residual couples the orbitals through its off-diagonal part
    const bool localize = param.do_localize();
    // a near-identity rotation only churns the trees: skipped below this largest off-diagonal
    // element of U (as solve)
    const double localize_skip_tol = 0.01;
    auto max_offdiag = [](const tensorT& U) {
        double m = 0.0;
        for (long i = 0; i < U.dim(0); ++i)
            for (long j = 0; j < U.dim(1); ++j)
                if (i != j) m = std::max(m, std::abs(U(i, j)));
        return m;
    };

    const double dconv = std::max(FunctionDefaults<3>::get_thresh(), param.dconv());
    functionT arho_old;
    double bsh_residual = 0.0;
    bool converged = false;
    // closed shell: rho and the kinetic and nonlocal energies are twice the alpha part
    const double spinfac = 2.0;
#ifdef HAVE_MRA_TTG
    // keep the orbitals in device memory. With a potential the device applies (all-electron,
    // no meta-GGA tau term; exact exchange is applied on the device too, unless
    // MRA_TTG_HOST_EXCHANGE is set) and the abgv derivative the whole iteration runs on
    // MRA-TTG and only the density and the potential pass through the host; otherwise the
    // orbitals go to the host once per iteration to apply the potential there.
    const bool resident = mrattg_resident;
    const double hf_coeff = xc.hf_exchange_coefficient();
    const bool host_exchange = std::getenv("MRA_TTG_HOST_EXCHANGE") != nullptr;
    // local_potential: the device applies the potential (the local part and the exchange)
    const bool local_potential = molecule.parameters.pure_ae() && !xc.is_meta()
                                 && (hf_coeff == 0.0 || !host_exchange);
    // pairs of orbitals per exchange graph, orbitals per BSH residual and V*psi graph (0: all in
    // one); by default estimated to fit device memory
    const std::size_t exchange_tile = std::getenv("MRA_TTG_EXCHANGE_TILE")
                                      ? std::stoul(std::getenv("MRA_TTG_EXCHANGE_TILE")) : device_exchange_auto_tile;
    const std::size_t bsh_tile = std::getenv("MRA_TTG_BSH_TILE")
                                 ? std::stoul(std::getenv("MRA_TTG_BSH_TILE")) : device_bsh_auto_tile;
    const std::size_t vpsi_tile = std::getenv("MRA_TTG_VPSI_TILE")
                                  ? std::stoul(std::getenv("MRA_TTG_VPSI_TILE")) : device_vpsi_auto_tile;
    // orbitals converged for a looser threshold (of the protocol, or of a restart; not an initial
    // guess) are not yet refined for this one, and their products far less: the exchange tiles of
    // this protocol are sized for orbitals device_exchange_unrefined_growth times the size of those
    // it starts from (set at the first exchange; < 0: not yet). The BSH tiles need no such guess:
    // they are sized from Vpsi, which is already refined (see device_bsh_tile)
    const bool device_unrefined = refined_for_thresh < 1.e9
                                  && refined_for_thresh > FunctionDefaults<3>::get_thresh();
    double device_min_nodes = -1.0;
    const auto tile_min_nodes = [&](DeviceFunctions& psi) {
        if (device_min_nodes < 0.0)
            device_min_nodes = device_unrefined
                               ? device_exchange_unrefined_growth * device_nodes_per_orbital(world, psi)
                               : 0.0;
        return device_min_nodes;
    };
    const bool device_only = resident && local_potential && param.deriv() == "abgv";
    if (resident) {
        if (mrattg_function_groups > 0) set_device_function_groups(mrattg_function_groups);
        if (world.rank() == 0)
            print("MRA-TTG: the orbitals in", std::min<int>(device_function_groups(), amo.size()), "function group(s)");
    }
    DeviceFunctions amo_d;
    // KAIN (maxsub > 1): the history of iterates psi^(s) and negated residuals -r^(s), oldest
    // first, a device vector each with the orbitals' layout: KAIN only combines the history of
    // the same orbital, so it is elementwise in the orbitals but for kain_Q, the KAIN matrix of
    // the pairs, a sum over them
    const bool kain = param.maxsub() > 1;
    std::vector<DeviceFunctions> hist_psi, hist_rneg;
    tensorT kain_Q;
    // validation: the history as MADNESS functions [psi^(0), -r^(0), psi^(1), -r^(1), ...], and
    // the comparison of the device's with such a list
    auto download_history = [&]() {
        vecfuncT ref;
        for (std::size_t t = 0; t < hist_psi.size(); ++t) {
            for (auto& f : device_download(world, hist_psi[t], amo.front())) ref.push_back(f);
            for (auto& f : device_download(world, hist_rneg[t], amo.front())) ref.push_back(f);
        }
        return ref;
    };
    auto validate_history = [&](const vecfuncT& ref, const std::string& what) {
        for (std::size_t t = 0; t < hist_psi.size(); ++t) {
            const long n = hist_psi[t].size();
            const auto first = ref.begin() + 2 * t * n;
            validate_device_functions(world, vecfuncT(first, first + n), hist_psi[t], amo.front(), what + " psi");
            validate_device_functions(world, vecfuncT(first + n, first + 2 * n), hist_rneg[t], amo.front(),
                                      what + " -r");
        }
    };
    // the nuclear potential on the device, uploaded once: vnuc_h is the host function it was
    // made from (held, so that a new function cannot reuse its impl's address)
    DeviceFunctions vnuc_d;
    functionT vnuc_h;
    // the AO basis on the device for the localization, uploaded once per protocol: ao_h is the host
    // set it was made from (held, as vnuc_h)
    DeviceFunctions ao_d;
    vecfuncT ao_h;
    auto resident_ao = [&]() -> DeviceFunctions& {
        // the AOs projected on the device (project_ao_basis) are used as they are, instead of a
        // second copy, while the orbitals are in one group (they are in one group, see
        // DeviceGraph::project_ao_basis)
        if (ao_device && device_function_groups() == 1 && ao_device_host.size() == ao.size() && !ao.empty()
            && ao_device_host.front().get_impl() == ao.front().get_impl()) {
            ao_d = DeviceFunctions();
            ao_h.clear();
            return *ao_device;
        }
        if (ao_d.size() == 0 || ao_h.size() != ao.size() || ao_h.front().get_impl() != ao.front().get_impl()) {
            DeviceRange range("AO basis to device");
            ao_d = device_upload(world, ao);
            ao_h = ao;
        }
        return ao_d;
    };
#endif // HAVE_MRA_TTG

    for (int iter = 0; iter < param.maxiter(); ++iter) {
        if (world.rank() == 0 and (param.print_level() > 1))
            printf("\nIteration %d at time %.1fs\n\n", iter, wall_time());
#ifdef HAVE_MRA_TTG
        if (const char* r = std::getenv("MRA_TTG_MEMORY_REPORT"); r != nullptr) {
            device_memory_report(world, "iteration " + std::to_string(iter));
            // 2: also the host functions of MADNESS (FunctionImpls), per host. Collective.
            if (std::atoi(r) >= 2) MemoryMeasurer::measure_and_print(world);
        }
        if (resident && iter == 0) {
            START_TIMER(world);
            {
                DeviceRange range("Orbitals to device");
                amo_d = device_upload(world, amo);
            }
            END_TIMER(world, "Orbitals to device");
        }
#endif // HAVE_MRA_TTG

        // localize the orbitals (cf. solve). The localizer works on matrices of the orbitals
        // (<psi|ao>, or the dipole matrix for boys), which come from where the orbitals are.
        bool rotated = false;
        if (localize) {
            START_TIMER(world);
            Localizer localizer(world, aobasis, molecule, ao);
            localizer.set_method(param.localize_method());
            localizer.set_pivot_state(&localize_pivot_state_a);
            const double trantol = vtol / std::min(30.0, double(amo.size()));
#ifdef HAVE_MRA_TTG
            if (resident) {
                // the optimization of the "new" method on the GPU (MRA_TTG_HOST_LOCALIZE=1: host)
                static const bool host_localize = std::getenv("MRA_TTG_HOST_LOCALIZE") != nullptr;
                localizer.set_use_device(!host_localize);
                // [ttg: matrix_inner with the AO basis, or multiply x3 + matrix_inner; the optimization
                //  on the host (collective); transform + truncate + norm + transform, with the KAIN
                //  history rotated along]
                const long n = amo_d.size();
                tensorT mo_ao, dip;
                {
                    DeviceRange range("Localization matrix (device)");
                    std::vector<functionT> fdip;
                    if (localizer.needs_dipole_matrix()) fdip = Localizer::dipole_functions<3>(world);
                    // uploaded before the graph is built, as that runs a graph
                    DeviceFunctions* aod = localizer.needs_dipole_matrix() ? nullptr : &resident_ao();
                    DeviceGraph g(world, "localize_matrix");
                    auto psi = g.feed(amo_d, true);
                    std::vector<DeviceGraph::Result> r;
                    if (localizer.needs_dipole_matrix()) {
                        for (const auto& f : fdip) r.push_back(g.matrix_inner(psi, g.multiply(g.load(f), psi, 0.0, "dipole")));
                    } else {
                        r.push_back(g.matrix_inner(psi, g.feed(*aod, true)));
                    }
                    g.execute();
                    if (localizer.needs_dipole_matrix()) {
                        dip = tensorT(n, n, 3);
                        for (int axis = 0; axis < 3; ++axis) dip(_, _, axis) = g.get(r[axis]);
                    } else {
                        mo_ao = g.get(r[0]);
                    }
                }
                vecfuncT psi_ref;   // validation: the orbitals before the rotation
                if (validate_mra_ttg) {
                    psi_ref = device_download(world, amo_d, amo.front());
                    if (localizer.needs_dipole_matrix())
                        validate_device_values(world, Localizer::dipole_matrix(world, psi_ref), dip, "dipole matrix");
                    else
                        validate_device_values(world, matrix_inner(world, psi_ref, ao), mo_ao, "<psi|ao>");
                }
                tensorT UT = localizer.compute_localization_matrix(world, mo_ao, dip, aset, iter == 0);
                const double offdiag = max_offdiag(UT);
                if (offdiag > localize_skip_tol) {
                    UT.screen(trantol);
                    const tensorT U = transpose(UT);
                    const double thresh = FunctionDefaults<3>::get_thresh();
                    {
                        DeviceRange range("Localization rotation (device)");
                        DeviceGraph g(world, "localize_rotate");
                        auto psi_rot = g.transform(g.feed(amo_d, false), U, thresh);
                        auto scale = g.decide(g.norms(psi_rot), [](const Tensor<double>& norms) {
                            Tensor<double> D(norms.dim(0), norms.dim(0));
                            for (long i = 0; i < norms.dim(0); ++i) D(i, i) = 1.0 / norms(i);
                            return D;
                        });
                        g.store(g.transform(psi_rot, scale, n, 0.0, /*block_diagonal=*/true), amo_d);
                        if (kain) {   // the history along, as in the diagonalization: KAIN is per orbital
                            // not truncated, but screened with trantol (cf. madness::transform): a dense U
                            // would otherwise make every entry non-zero (allocated) wherever any orbital is
                            for (auto* hist : {&hist_psi, &hist_rneg}) {
                                for (auto& h : *hist)
                                    g.store(g.transform(g.feed(h, false), U, 0.0, "transform", trantol), h);
                            }
                        }
                        g.execute();
                    }
                    rotated = true;
                    if (validate_mra_ttg) {
                        vecfuncT ref = transform(world, psi_ref, U);
                        truncate(world, ref, thresh);
                        normalize(world, ref);
                        validate_device_functions(world, ref, amo_d, amo.front(), "localized psi");
                    }
                } else if (world.rank() == 0 && param.print_level() >= 3) {
                    printf("  localize: rotation skipped (max offdiag %.1e)\n", offdiag);
                }
            } else
#endif // HAVE_MRA_TTG
            {
                MolecularOrbitals<double, 3> mo(amo, aeps, {}, aocc, aset);
                tensorT UT = localizer.compute_localization_matrix(world, mo, iter == 0);
                const double offdiag = max_offdiag(UT);
                if (offdiag > localize_skip_tol) {
                    UT.screen(trantol);
                    amo = transform(world, amo, transpose(UT));
                    truncate(world, amo);
                    normalize(world, amo);
                    bmo = amo;
                    rotated = true;
                } else if (world.rank() == 0 && param.print_level() >= 3) {
                    printf("  localize: rotation skipped (max offdiag %.1e)\n", offdiag);
                }
            }
            END_TIMER(world, "localize");
        }

#ifdef HAVE_MRA_TTG
        if (resident && (iter > 0 || rotated) && (!device_only || validate_mra_ttg)) {
            START_TIMER(world);
            {
                DeviceRange range("Orbitals to host");
                amo = device_download(world, amo_d, amo.front());
                bmo = amo;
            }
            END_TIMER(world, "Orbitals to host");
        }
#endif // HAVE_MRA_TTG

        functionT arho, vlocal;
        // load balancing and the change of the density, once arho is there
        double da = 0.0;
        auto balance_and_delta = [&]() {
            // [ttg: device vectors move to the new process map when they are next fed]
            if (iter < 2 || (iter % 10) == 0) {
                START_TIMER(world);
                functionT brho = arho;
                functionT brho_old = arho_old;
                subspaceT nosubspace;
                loadbal(world, arho, brho, arho_old, brho_old, nosubspace,
#ifdef HAVE_MRA_TTG
                        device_only ? &amo_d : nullptr
#else
                        nullptr
#endif // HAVE_MRA_TTG
                        );
                END_TIMER(world, "Load balancing");
            }
            // [ttg: gaxpy + norm]
            if (iter > 0) {
                da = (arho - arho_old).norm2();
                if (world.rank() == 0 and (param.print_level() > 2))
                    print("delta rho", da, "residual", bsh_residual);
            }
            arho_old = arho;
        };

        real_function_3d vnuc;            // static per protocol: kept resident on the device
        if (molecule.parameters.psp_calc()) {
            vnuc = gthpseudopotential->vlocalpot();
        } else if (molecule.parameters.pure_ae()) {
            vnuc = potentialmanager->vnuclear();
        } else {
            vnuc = potentialmanager->vnuclear();
            vnuc = vnuc + gthpseudopotential->vlocalpot();
        }

        // rho = 2 arho, the nuclear and Coulomb energies, and the local potential vnuc + J[rho]
        double enuclear = 0.0, ecoulomb = 0.0;
        auto host_coulomb = [&](functionT& vloc, double& enuc, double& ecoul) {
            functionT rho = spinfac * arho;
            rho.truncate();
            enuc = inner(rho, vnuc);
            functionT vcoul = apply(*coulop, rho);
            ecoul = 0.5 * inner(rho, vcoul);
            rho.clear(false);
            vloc = vcoul + vnuc;
            vcoul.clear(false);
            vloc.truncate();
        };
#ifdef HAVE_MRA_TTG
        // with the potential applied on the device, vlocal stays there (vlocal_d) and only the
        // XC potential is added from the host; vlocal is then set only for validation
        DeviceFunctions vlocal_d;
        // the nuclear potential on the device; uploaded before a graph is built, as that runs a graph
        auto resident_vnuc = [&]() -> DeviceFunctions& {
            // the potential projected on the device (make_nuclear_potential) is used as it is,
            // instead of uploading the host copy of it again
            if (vnuc_device && vnuc_device_host.get_impl() == vnuc.get_impl()) {
                vnuc_d = DeviceFunctions();
                vnuc_h.clear();
                return *vnuc_device;
            }
            if (vnuc_d.size() == 0 || vnuc_h.get_impl() != vnuc.get_impl()) {
                DeviceRange range("Nuclear potential to device");
                vnuc_d = device_upload(world, vecfuncT{vnuc});
                vnuc_h = vnuc;
            }
            return vnuc_d;
        };
        // [ttg: transform(scale) + truncate + convolution + gaxpy + truncate + matrix_inner x2]
        auto device_coulomb = [&](DeviceGraph& g, DeviceGraph::Functions arho_f, DeviceFunctions& vn_d) {
            const double thresh = FunctionDefaults<3>::get_thresh();
            tensorT scale(1, 1);
            scale(0, 0) = spinfac;
            auto rho = g.transform(arho_f, scale, thresh);
            // a copy of vn_d made in the graph: gaxpy passes the nodes of vnuc on where J has
            // none, into its truncation, which modifies them, while the feed with keep also hands
            // them back to vn_d, and TTG allows a (non-copyable) node only one such consumer
            tensorT one(1, 1);
            one(0, 0) = 1.0;
            auto vn = g.transform(g.feed(vn_d, true), one, 0.0);
            auto enuc_r = g.matrix_inner(rho, vn);
            auto vcoul = g.convolution(coulop, rho, 0.0, &device_operator_cache());
            auto ecoul_r = g.matrix_inner(rho, vcoul);
            auto vloc = g.gaxpy(1.0, vcoul, 1.0, vn, thresh);
            if (local_potential) g.store(vloc, vlocal_d);
            else g.store(vloc, vlocal, arho);
            return std::make_pair(enuc_r, ecoul_r);
        };
        // device_only: the kinetic matrix, made with the density and the Coulomb potential
        tensorT kin;
        if (device_only) {
            // [ttg: square + compress + transform with the occupations as one column, then Coulomb;
            //  derivative x3 + compress + matrix_inner]
            // one graph from one feed of psi: arho goes to the host (XC, load balancing, delta rho)
            // while the Coulomb potential is formed from it on the device. The kinetic matrix does
            // not depend on the potential: its derivatives fill the device while the convolution
            // of the single density waits on the levels of its tree.
            // experiment: MRA_TTG_KE_SEPARATE=1 builds the kinetic matrix in its own graph after
            // the Coulomb potential, to measure the critical path density -> Coulomb alone
            static const bool ke_separate = [] {
                const char* e = std::getenv("MRA_TTG_KE_SEPARATE");
                return e && std::atoi(e) != 0;
            }();
            START_TIMER(world);
            {
                DeviceRange range("Density, Coulomb potential, KE (device)");
                DeviceFunctions& vn_d = resident_vnuc();
                DeviceGraph g(world, "density_coulomb_kinetic");
                auto psi = g.feed(amo_d, true);
                auto arho_f = g.density(psi, aocc);
                g.store(arho_f, arho, amo.front());
                auto [enuc_r, ecoul_r] = device_coulomb(g, arho_f, vn_d);
                DeviceGraph::Result kin_r;
                if (!ke_separate) kin_r = g.kinetic_matrix(psi);
                g.execute();
                enuclear = g.get(enuc_r)(0, 0);
                ecoulomb = 0.5 * g.get(ecoul_r)(0, 0);
                if (!ke_separate) kin = g.get(kin_r);
            }
            END_TIMER(world, ke_separate ? "Density, Coulomb (device)" : "Density, Coulomb, KE (device)");
            if (ke_separate) {
                START_TIMER(world);
                {
                    DeviceRange range("KE (device)");
                    DeviceGraph g(world, "kinetic");
                    auto kin_r = g.kinetic_matrix(g.feed(amo_d, true));
                    g.execute();
                    kin = g.get(kin_r);
                }
                END_TIMER(world, "KE (device)");
            }
            if (validate_mra_ttg) {
                functionT ref = make_density(world, aocc, amo);
                const double d = (ref - arho).norm2(), n = ref.norm2();
                if (world.rank() == 0) print("mra-ttg density : ||mra-ttg - madness||", d, " ||madness||", n);
            }
            // the device holds its own copies of everything the iteration needs
            balance_and_delta();
        } else
#endif // HAVE_MRA_TTG
        {
            START_TIMER(world);
            arho = make_density(world, aocc, amo);
            END_TIMER(world, "Make densities");
            balance_and_delta();
#ifdef HAVE_MRA_TTG
            if (resident) {
                START_TIMER(world);
                {
                    DeviceRange range("Coulomb potential (device)");
                    DeviceFunctions& vn_d = resident_vnuc();
                    DeviceGraph g(world, "coulomb");
                    auto [enuc_r, ecoul_r] = device_coulomb(g, g.load(arho), vn_d);
                    g.execute();
                    enuclear = g.get(enuc_r)(0, 0);
                    ecoulomb = 0.5 * g.get(ecoul_r)(0, 0);
                }
                END_TIMER(world, "Coulomb potential (device)");
            } else
#endif // HAVE_MRA_TTG
            {
                START_TIMER(world);
                host_coulomb(vlocal, enuclear, ecoulomb);
                END_TIMER(world, "Coulomb potential");
            }
        }
#ifdef HAVE_MRA_TTG
        if (resident && validate_mra_ttg) {
            // the device result is kept in vlocal, for the validation of V*psi
            if (local_potential) vlocal = device_download(world, vlocal_d, amo.front())[0];
            functionT vloc_ref;
            double enuc_ref, ecoul_ref;
            host_coulomb(vloc_ref, enuc_ref, ecoul_ref);
            const double d = (vloc_ref - vlocal).norm2(), n = vloc_ref.norm2();
            if (world.rank() == 0) print("mra-ttg local potential : ||mra-ttg - madness||", d, " ||madness||", n);
            validate_device_values(world, std::vector<double>{enuc_ref, ecoul_ref},
                                   std::vector<double>{enuclear, ecoulomb}, "nuclear and Coulomb energies");
        }
#endif // HAVE_MRA_TTG

        // [ttg: XC potential (pointwise unaryop on rho) -- missing, computed on the host from rho;
        //  HF exchange -- on the device with the resident orbitals (device_exchange), on the host
        //  without them or with MRA_TTG_HOST_EXCHANGE]
        double exc = 0.0, enl = 0.0, ekin = 0.0;
        vecfuncT Vpsi;
        tensorT fock;
#ifdef HAVE_MRA_TTG
        DeviceFunctions Vpsi_d;
        // a local potential is applied on the device; anything else is applied on the host and
        // the result moved to the device
        if (resident && local_potential) {
            // vnuc + J[rho] is on the device (vlocal_d): only the XC potential comes from the host
            START_TIMER(world);
            functionT vxc;
            // as apply_potential: no DFT part for pure exact exchange
            if (xc.is_dft() && hf_coeff != 1.0) {
                // closed shell: the beta density is the alpha density
                XCOperator<double, 3> xcop(world, this, arho, arho, 0, param.dft_deriv());
                xcop.set_print_level(param.print_level());
                exc = xcop.compute_xc_energy();
                vxc = xcop.make_xc_potential();
            }
            END_TIMER(world, "DFT potential");

            // [ttg: per block of pairs of batches: transform + multiply + truncate + convolution +
            //  multiply + transform; contributions summed into their batches]
            DeviceFunctions Kpsi_d;
            vecfuncT Kref;   // the host exchange, for validation
            if (hf_coeff != 0.0) {
                START_TIMER(world);
                {
                    DeviceRange range("HF exchange (device)");
                    Kpsi_d = device_exchange(world, amo_d, param.lo(), device_operator_cache(), exchange_tile,
                                             tile_min_nodes(amo_d), param.hfex_apply_screen());
                }
                END_TIMER(world, "HF exchange (device)");
                if (validate_mra_ttg) {
                    // as apply_potential
                    Exchange<double, 3> K(world, this, 0);
                    K.set_algorithm(Exchange<double, 3>::string2algorithm(param.hfexalg()));
                    K.set_symmetric(true).set_printlevel(param.print_level());
                    K.set_macro_task_info(MacroTaskInfo::preset("default"));
                    K.set_macro_task_info(param.memory());
                    K.set_batch_granularity(param.hfex_granularity());
                    K.set_accumulation_mode(param.hfex_accumulation());
                    K.set_cost_aware_assignment(param.hfex_cost_aware());
                    K.set_apply_screen(param.hfex_apply_screen());
                    K.set_mo_order(param.hfex_mo_order());
                    Kref = K(amo);
                    validate_device_functions(world, Kref, Kpsi_d, amo.front(), "exchange K psi");
                }
            }

            // V*psi, stored for the residual, and the potential-energy matrix <V psi|psi> (the
            // kinetic matrix came with the density): the products screened with vtol as
            // apply_potential's mul_sparse, in tiles of the orbitals that bound their device
            // memory, as the host tiles V*psi at tight thresholds
            // [ttg: per tile: norm trees + multiply_compressed + compress + gaxpy + truncate + matrix_inner]
            START_TIMER(world);
            const long nmo = amo_d.size();
            tensorT pe;
            {
                DeviceRange range("V*psi, PE (device)");
                std::vector<double> kx;
                pe = device_potential(world, amo_d, vlocal_d, vxc, Kpsi_d, hf_coeff, vtol, Vpsi_d, kx, vpsi_tile,
                                      tile_min_nodes(amo_d));
                if (hf_coeff != 0.0) {
                    // the exchange energy, as apply_potential (closed shell: twice the alpha part)
                    double exchf = 0.0;
                    for (long i = 0; i < nmo; ++i) exchf -= 0.5 * kx[i] * aocc[i];
                    if (!xc.is_spin_polarized()) exchf *= 2.0;
                    exc += exchf * hf_coeff;
                }
            }
            END_TIMER(world, "V*psi, PE (device)");
            if (validate_mra_ttg) {
                // vlocal is the device result here (see the validation of the local potential)
                functionT vloc = copy(vlocal);
                if (vxc.is_initialized()) vloc += vxc;
                vloc.truncate();
                vecfuncT ref = mul(world, vloc, amo);
                if (hf_coeff != 0.0) gaxpy(world, 1.0, ref, -hf_coeff, Kref);
                truncate(world, ref);
                vecfuncT dev = device_download(world, Vpsi_d, amo.front());
                std::vector<double> dnorm = norm2s(world, sub(world, ref, dev));
                std::vector<double> rnorm = norm2s(world, ref);
                if (world.rank() == 0)
                    print("mra-ttg V*psi : max ||mra-ttg - madness||", *std::max_element(dnorm.begin(), dnorm.end()),
                          " max ||madness||", *std::max_element(rnorm.begin(), rnorm.end()));
            }

            START_TIMER(world);
            fock = tensorT(nmo, nmo);
            if (device_only) {
                fock = kin;
                if (validate_mra_ttg) {
                    tensorT ref(nmo, nmo);
                    distmatT k = kinetic_energy_matrix(world, amo);
                    k.copy_to_replicated(ref);
                    if (world.rank() == 0)
                        print("mra-ttg kinetic matrix : max |mra-ttg - madness|", (ref - fock).absmax(),
                              " max |madness|", ref.absmax());
                }
            } else {
                distmatT k = kinetic_energy_matrix(world, amo);
                k.copy_to_replicated(fock);
            }
            for (long i = 0; i < nmo; ++i) ekin += aocc[i] * fock(i, i);
            fock += pe;
            fock.gaxpy(0.5, transpose(fock), 0.5);
            END_TIMER(world, "Fock matrix");
        } else
#endif // HAVE_MRA_TTG
        {
            Vpsi = apply_potential(world, aocc, amo, vlocal, exc, enl, 0);
            // [ttg: derivative x3 + matrix_inner (Gram matrix of two sets)]
            fock = make_fock_matrix(world, amo, Vpsi, aocc, ekin);
        }
        vlocal.clear(false);

        // [ttg: matrix_inner + transform + truncate + norm; sygv stays on host (nmo x nmo)]
#ifdef HAVE_MRA_TTG
        if (resident && !Vpsi.empty()) {
            START_TIMER(world);
            DeviceRange range("Vpsi to device");
            Vpsi_d = device_upload(world, Vpsi);
            Vpsi.clear();
            END_TIMER(world, "Vpsi to device");
        }
#endif // HAVE_MRA_TTG
        if (localize) {
            // localized orbitals stay as they are: the orbital energies are the diagonal of the
            // Fock matrix, whose off-diagonal part enters the residual (cf. solve)
            if (aeps.size() != fock.dim(0)) aeps = tensorT(fock.dim(0));
            for (long i = 0; i < fock.dim(0); ++i) aeps(i) = fock(i, i);
        } else
#ifdef HAVE_MRA_TTG
        if (resident) {
            // one graph, psi and Vpsi fed and stored once: the overlap, from it U (computed on the
            // host while the graph runs, cf. get_fock_transformation), the rotation of psi, Vpsi and
            // the KAIN history, and the normalization of psi
            // [ttg: matrix_inner + transform + truncate + norm + transform]
            START_TIMER(world);
            const long n = amo_d.size();
            const double thresh = FunctionDefaults<3>::get_thresh();
            const long nalpha = param.nalpha();
            const tensorT fock_h = copy(fock);
            tensorT evals(n);
            // validation: the inputs, and the overlap and U the graph decided on
            vecfuncT psi_ref, Vpsi_ref, hist_ref;
            tensorT overlap_dev(n, n), U_dev(n, n);
            if (validate_mra_ttg) {
                psi_ref = device_download(world, amo_d, amo.front());
                Vpsi_ref = device_download(world, Vpsi_d, amo.front());
                if (kain) hist_ref = download_history();
            }
            {
                DeviceRange range("Diagonalization (device)");
                DeviceGraph g(world, "diagonalization");
                auto psi = g.feed(amo_d, false);
                auto vpsi = g.feed(Vpsi_d, false);
                // runs in a task on one process: no collectives (sygv, not sygvp)
                auto U = g.decide(g.matrix_inner(psi, psi), [&](const Tensor<double>& overlap) {
                    tensorT u, e;
                    sygv(fock_h, overlap, 1, u, e);
                    Localizer::undo_reordering(u, aocc, e);
                    Localizer::undo_degenerate_rotations(u, e, thresh);
                    for (long i = 0; i < nalpha; ++i)   // no occupied-virtual mixing
                        for (long j = nalpha; j < u.dim(0); ++j) u(j, i) = 0.0;
                    evals = e;
                    if (validate_mra_ttg) {
                        overlap_dev = copy(overlap);
                        U_dev = copy(u);
                    }
                    return u;
                });
                g.store(g.transform(vpsi, U, n, vtol), Vpsi_d);
                auto psi_rot = g.transform(psi, U, n, thresh);
                auto scale = g.decide(g.norms(psi_rot), [](const Tensor<double>& norms) {
                    Tensor<double> D(norms.dim(0), norms.dim(0));
                    for (long i = 0; i < norms.dim(0); ++i) D(i, i) = 1.0 / norms(i);
                    return D;
                });
                g.store(g.transform(psi_rot, scale, n, 0.0, /*block_diagonal=*/true), amo_d);
                if (kain) {   // rotate the KAIN history along (cf. rotate_subspace), each entry as psi,
                              // not truncated, but screened (see the localization rotation)
                    const double trantol = vtol / std::min(30.0, double(n));
                    for (auto* hist : {&hist_psi, &hist_rneg}) {
                        for (auto& h : *hist)
                            g.store(g.transform(g.feed(h, false), U, n, 0.0, false, trantol), h);
                    }
                }
                g.execute();
            }
            world.gop.sum(evals.ptr(), evals.size());   // only the process owning the root computed them
            if (validate_mra_ttg) {
                world.gop.sum(overlap_dev.ptr(), overlap_dev.size());
                world.gop.sum(U_dev.ptr(), U_dev.size());
                const tensorT overlap_ref = matrix_inner(world, psi_ref, psi_ref);
                validate_device_values(world, overlap_ref, overlap_dev, "overlap");
                tensorT u, e;
                sygv(fock_h, overlap_ref, 1, u, e);
                Localizer::undo_reordering(u, aocc, e);
                validate_device_values(world, e, evals, "eigenvalues");
                // the rotations with the U the device used: U is only defined up to signs and
                // rotations among degenerate eigenvectors
                vecfuncT Vpsi_rot = transform(world, Vpsi_ref, U_dev, 0.0, true);
                truncate(world, Vpsi_rot, vtol);
                validate_device_functions(world, Vpsi_rot, Vpsi_d, amo.front(), "rotated Vpsi");
                vecfuncT psi_rot = transform(world, psi_ref, U_dev, 0.0, true);
                truncate(world, psi_rot, thresh);
                normalize(world, psi_rot);
                validate_device_functions(world, psi_rot, amo_d, amo.front(), "rotated psi");
                if (kain && !hist_psi.empty()) {
                    vecfuncT rotated;
                    for (std::size_t k = 0; k < hist_ref.size(); k += n) {
                        for (auto& f : transform(world, vecfuncT(hist_ref.begin() + k, hist_ref.begin() + k + n), U_dev,
                                                 0.0, true))
                            rotated.push_back(f);
                    }
                    validate_history(rotated, "rotated KAIN history");
                }
            }
            aeps = evals;
            fock = 0.0;
            for (long i = 0; i < n; ++i) fock(i, i) = evals(i);
            END_TIMER(world, "Diagonalization (device)");
        } else
#endif // HAVE_MRA_TTG
        diag_fock_matrix(world, fock, amo, Vpsi, aeps, aocc, FunctionDefaults<3>::get_thresh());

        const double enrep = molecule.nuclear_repulsion_energy();
        const double edisp = dispersion.energy(world, molecule);
        const double ekinetic = spinfac * ekin;
        const double enonlocal = spinfac * enl;
        const double etot = ekinetic + enuclear + ecoulomb + exc + enrep + enonlocal + edisp;
        current_energy = etot;

        if (world.rank() == 0 and (param.print_level() > 1)) {
            printf("\n              kinetic %16.8f\n", ekinetic);
            printf("         nonlocal psp %16.8f\n", enonlocal);
            printf("   nuclear attraction %16.8f\n", enuclear);
            printf("              coulomb %16.8f\n", ecoulomb);
            printf(" exchange-correlation %16.8f\n", exc);
            printf("    nuclear-repulsion %16.8f\n", enrep);
            if (dispersion.active())
                printf("      dispersion (D3) %16.8f\n", edisp);
            printf("                total %16.8f\n\n", etot);
        }
        e_data.add_data({{"e_kinetic", ekinetic},
                         {"e_local",   enonlocal},
                         {"e_nuclear", enuclear},
                         {"e_coulomb", ecoulomb},
                         {"e_pcm",     0.0},
                         {"e_disp",    edisp},
                         {"e_xc",      exc},
                         {"e_nrep",    enrep},
                         {"e_tot",     etot}});

        if (iter > 0) {
            if (da < dconv * std::max(size_t(5), molecule.natom())
                && (param.get<bool>("conv_only_dens") || bsh_residual < 5.0 * dconv))
                converged = true;

            if (converged || iter == param.maxiter() - 1) {
                if (converged) {
                    converged_for_thresh = FunctionDefaults<3>::get_thresh();
                    refined_for_thresh = converged_for_thresh;
                    converged_for_dconv = dconv;
                }
                tensorT evals = aeps;
                if (localize) {
                    // the eigenvalues of the Fock matrix in the localized orbitals (cf. solve); aeps
                    // stays its diagonal
                    tensorT overlap;
#ifdef HAVE_MRA_TTG
                    if (resident) overlap = device_matrix_inner(world, amo_d, amo_d);
                    else
#endif // HAVE_MRA_TTG
                    overlap = matrix_inner(world, amo, amo, true);
                    tensorT u;
                    sygv(fock, overlap, 1, u, evals);
                }
                if (world.rank() == 0 and (param.print_level() > 1)) {
                    if (converged) print("\nConverged!\n");
                    print("alpha eigenvalues");
                    print(evals);
                }
#ifdef HAVE_MRA_TTG
                if (resident) {   // the final orbitals
                    DeviceRange range("Orbitals to host");
                    amo = device_download(world, amo_d, amo.front());
                    bmo = amo;
                }
#endif // HAVE_MRA_TTG
                break;
            }
        }

        // orbitals with fractional occupation must be eigenfunctions
        for (int i = 0; i < param.nmo_alpha(); i++) {
            if (aocc[i] != 1.0) {
                double tmp = fock(i, i);
                fock(i, _) = 0.0;
                fock(_, i) = 0.0;
                fock(i, i) = tmp;
            }
        }

#ifdef HAVE_MRA_TTG
        if (resident) {
            // [ttg: transform + gaxpy + BSH apply + gaxpy + norm, in tiles of orbitals]
            START_TIMER(world);
            const long nmo = amo_d.size();
            tensorT eps(nmo), fockp = copy(fock);
            for (long i = 0; i < nmo; ++i) {
                eps(i) = std::min(-0.05, fock(i, i));
                fockp(i, i) -= eps(i);
            }
            std::vector<double> rnorm;
            DeviceFunctions rneg_d;
            // the inputs of the reference, taken before Vpsi_d is consumed
            vecfuncT psi_ref, Vpsi_ref;
            if (validate_mra_ttg) {
                psi_ref = device_download(world, amo_d, amo.front());
                Vpsi_ref = device_download(world, Vpsi_d, amo.front());
            }
            {
                DeviceRange range("BSH residual (device)");
                rneg_d = device_bsh_residual(world, amo_d, Vpsi_d, fockp, eps, param, rnorm,
                                             &device_operator_cache(), bsh_tile);
            }
            if (validate_mra_ttg) {
                // rneg = G(-2 (Vpsi - psi fockp)) - psi, as in device_bsh_residual
                vecfuncT fpsi = transform(world, psi_ref, fockp, 0.0, true);
                gaxpy(world, -2.0, Vpsi_ref, 2.0, fpsi);
                fpsi.clear();
                std::vector<poperatorT> ops = make_bsh_operators(world, eps, param);
                vecfuncT ref = apply(world, ops, Vpsi_ref);
                madness::compress(world, ref);
                truncate(world, ref);
                gaxpy(world, 1.0, ref, -1.0, psi_ref);
                validate_device_functions(world, ref, rneg_d, amo.front(), "BSH residual");
                const std::vector<double> mnorm = norm2s(world, ref);
                validate_device_values(world, mnorm, rnorm, "BSH residual norms");
            }
            double rms, maxval;
            vector_stats(rnorm, rms, maxval);
            bsh_residual = maxval;
            if (world.rank() == 0 and (param.print_level() > 1)) {
                print("residuals", rnorm);
                print("BSH residual: rms", rms, "   max", maxval);
            }
            END_TIMER(world, "BSH residual (device)");

            if (kain) {
                // KAIN (cf. update_subspace). The history holds each orbital's own iterates and
                // residuals: all but the KAIN matrix, a sum over the orbitals, is elementwise in them.
                START_TIMER(world);
                const long n = nmo;
                // append the current pair: the orbitals move into the history (the update makes new
                // ones), with the negated residual
                hist_psi.push_back(std::move(amo_d));
                hist_rneg.push_back(std::move(rneg_d));
                long m = long(hist_psi.size());
                // validation: the history as MADNESS functions, followed through every change below
                vecfuncT hist_ref;
                if (validate_mra_ttg) hist_ref = download_history();

                // new row and column of the KAIN matrix: sum_i <psi_i|r^(t)_i>, sum_i <psi^(t)_i|r_i>
                // [ttg: inner, 2m of them in one graph]
                tensorT ms(m), sm(m);
                {
                    DeviceRange range("KAIN matrix (device)");
                    DeviceGraph g(world, "kain_matrix");
                    std::vector<DeviceGraph::Functions> p(m), r(m);
                    for (long t = 0; t < m; ++t) {
                        p[t] = g.feed(hist_psi[t], true);
                        r[t] = g.feed(hist_rneg[t], true);
                    }
                    std::vector<DeviceGraph::Result> pr(m), rp(m);
                    for (long t = 0; t < m; ++t) {
                        pr[t] = g.inner(p[m - 1], r[t]);
                        rp[t] = g.inner(r[m - 1], p[t]);
                    }
                    g.execute();
                    for (long t = 0; t < m; ++t) {
                        ms[t] = -g.get(pr[t]).sum();
                        sm[t] = -g.get(rp[t]).sum();
                    }
                }
                if (validate_mra_ttg) {
                    tensorT ms_ref(m), sm_ref(m);
                    for (long t = 0; t < m; ++t) {
                        for (long i = 0; i < n; ++i) {
                            ms_ref[t] -= inner(hist_ref[2 * (m - 1) * n + i], hist_ref[2 * t * n + n + i]);
                            sm_ref[t] -= inner(hist_ref[2 * (m - 1) * n + n + i], hist_ref[2 * t * n + i]);
                        }
                    }
                    validate_device_values(world, ms_ref, ms, "KAIN matrix row");
                    validate_device_values(world, sm_ref, sm, "KAIN matrix column");
                }
                tensorT newQ(m, m);
                if (m > 1) newQ(Slice(0, -2), Slice(0, -2)) = kain_Q;
                newQ(m - 1, _) = ms;
                newQ(_, m - 1) = sm;
                kain_Q = newQ;

                tensorT kc;
                double rcond = 1e-12;
                while (true) {
                    if (m == 1) {   // a single pair: the plain update
                        kc = tensorT(1);
                        kc[0] = 1.0;
                        break;
                    }
                    kc = KAIN(kain_Q, rcond);
                    if (world.rank() == 0 and (param.print_level() > 3)) print("kain c:", kc);
                    if (kc.absmax() < 3.0) break;
                    if (rcond < 0.01) {
                        if (world.rank() == 0 and (param.print_level() > 3))
                            print("Increasing subspace singular value threshold ", kc[m - 1], rcond);
                        rcond *= 100;
                        continue;
                    }
                    // subspace malfunction: keep only the current pair
                    if (world.rank() == 0 and (param.print_level() > 3)) print("Restarting KAIN due to subspace malfunction");
                    hist_psi.erase(hist_psi.begin(), hist_psi.end() - 1);
                    hist_rneg.erase(hist_rneg.begin(), hist_rneg.end() - 1);
                    if (validate_mra_ttg) hist_ref = vecfuncT(hist_ref.end() - 2 * n, hist_ref.end());
                    const double q = kain_Q(m - 1, m - 1);
                    m = 1;
                    kain_Q = tensorT(1, 1);
                    kain_Q(0, 0) = q;
                    rcond = 1e-12;
                }
                world.gop.broadcast_serializable(kc, 0);
                if (world.rank() == 0 and (param.print_level() > 3)) print("Subspace solution", kc);

                // new orbitals sum_t c_t (psi^(t) - r^(t)), as the step D from the current psi (the
                // last pair), restricted to ||D_i|| <= maxrotn (cf. do_step_restriction). One graph:
                // D = sum_t (c_t - [t == m-1]) psi^(t) + c_t (-r^(t)), its norms, the restriction
                // decided from them, and psi^(m-1) + step_i D_i
                // [ttg: gaxpy chain + norm + transform + gaxpy]
                std::vector<double> dnorm;
                {
                    DeviceRange range("KAIN update orbitals (device)");
                    DeviceGraph g(world, "kain_update");
                    std::vector<double> c;
                    std::vector<DeviceGraph::Functions> f;
                    for (long t = 0; t < m; ++t) {
                        c.push_back(kc[t] - (t == m - 1 ? 1.0 : 0.0));
                        f.push_back(g.feed(hist_psi[t], true));
                        c.push_back(kc[t]);
                        f.push_back(g.feed(hist_rneg[t], true));
                    }
                    auto D = g.combine(c, f);
                    auto Dnorm = g.norms(D);
                    const double maxrotn = param.maxrotn();
                    auto step = g.decide(Dnorm, [maxrotn](const Tensor<double>& norms) {
                        Tensor<double> S(norms.dim(0), norms.dim(0));
                        for (long i = 0; i < norms.dim(0); ++i) S(i, i) = (norms(i) > maxrotn) ? maxrotn / norms(i) : 1.0;
                        return S;
                    });
                    // the history is kept: combine, as it never passes on a node of psi^(m-1)
                    g.store(g.combine({1.0, 1.0}, {f[2 * (m - 1)], g.transform(D, step, n, 0.0, /*block_diagonal=*/true)}),
                            amo_d);
                    g.execute();
                    const Tensor<double> dn = g.get(Dnorm);
                    dnorm.assign(dn.ptr(), dn.ptr() + dn.size());
                }
                if (validate_mra_ttg) {
                    tensorT D(2 * m * n, n);
                    for (long t = 0; t < m; ++t) {
                        for (long i = 0; i < n; ++i) {
                            D(2 * t * n + i, i) = kc[t];
                            D(2 * t * n + n + i, i) = kc[t];
                        }
                    }
                    for (long i = 0; i < n; ++i) D(2 * (m - 1) * n + i, i) -= 1.0;
                    const std::vector<double> ref = norm2s(world, transform(world, hist_ref, D, 0.0, true));
                    validate_device_values(world, ref, dnorm, "KAIN step norms");
                    tensorT Unew(2 * m * n, n);
                    for (long i = 0; i < n; ++i) {
                        const double step = (dnorm[i] > param.maxrotn()) ? param.maxrotn() / dnorm[i] : 1.0;
                        Unew(_, i) = step * D(_, i);
                        Unew(2 * (m - 1) * n + i, i) += 1.0;
                    }
                    validate_device_functions(world, transform(world, hist_ref, Unew, 0.0, true), amo_d, amo.front(),
                                              "KAIN orbitals");
                }
                double drms, dmax;
                vector_stats(dnorm, drms, dmax);
                if (world.rank() == 0 and (param.print_level() > 2))
                    print("Norm of vector changes alpha : rms", drms, "   max", dmax);

                // drop the oldest pair once the history is full
                if (long(hist_psi.size()) == param.maxsub()) {
                    hist_psi.erase(hist_psi.begin());
                    hist_rneg.erase(hist_rneg.begin());
                    kain_Q = copy(kain_Q(Slice(1, -1), Slice(1, -1)));
                }
                END_TIMER(world, "KAIN update (device)");
            } else {
            // step restriction: amo - c r = amo + c rneg with ||c r|| <= maxrotn  [ttg: transform + gaxpy]
            START_TIMER(world);
            std::vector<double> c(nmo, -1.0);
            for (long i = 0; i < nmo; ++i)
                if (rnorm[i] > param.maxrotn()) c[i] = -param.maxrotn() / rnorm[i];
            if (world.rank() == 0 and (param.print_level() > 2))
                print("Norm of vector changes alpha : rms", rms, "   max", maxval);
            vecfuncT update_ref;   // a - c r, from rneg before it is consumed
            if (validate_mra_ttg) {
                update_ref = device_download(world, amo_d, amo.front());
                vecfuncT rneg = device_download(world, rneg_d, amo.front());
                for (long i = 0; i < nmo; ++i) update_ref[i].gaxpy(1.0, rneg[i], -c[i], false);
                world.gop.fence();
            }
            {
                DeviceRange range("Update orbitals (device)");
                device_update(world, amo_d, rneg_d, c);
            }
            if (validate_mra_ttg) validate_device_functions(world, update_ref, amo_d, amo.front(), "update orbitals");
            END_TIMER(world, "Update orbitals (device)");
            }

            // [ttg: matrix_inner + transform + truncate + norm]
            START_TIMER(world);
            const double trantol = vtol / std::min(30.0, double(nmo));
            DeviceRange orth_range("Orthonormalize (device)");   // until the continue below
            // validation: each step against MADNESS from the device's input to it
            auto normalize_validated = [&](const char* what) {
                vecfuncT ref;
                if (validate_mra_ttg) ref = device_download(world, amo_d, amo.front());
                device_normalize(world, amo_d);
                if (validate_mra_ttg) {
                    normalize(world, ref);
                    validate_device_functions(world, ref, amo_d, amo.front(), what);
                }
            };
            normalize_validated("normalize");
            double maxq;
            do {
                vecfuncT orth_ref;
                if (validate_mra_ttg) orth_ref = device_download(world, amo_d, amo.front());
                const tensorT S = device_matrix_inner(world, amo_d, amo_d);
                if (validate_mra_ttg) validate_device_values(world, matrix_inner(world, orth_ref, orth_ref), S, "orthonormalize overlap");
                tensorT Q = Q2(S);
                maxq = 0.0;
                for (int j = 1; j < Q.dim(0); j++)
                    for (int i = 0; i < j; i++) maxq = std::max(std::abs(Q(j, i)), maxq);
                Q.screen(trantol);
                for (int j = param.nalpha(); j < Q.dim(0); ++j) {   // virtuals orthogonal to occupied
                    for (int i = 0; i < param.nalpha(); ++i) {
                        Q(j, i) = 0.0;
                        Q(i, j) *= 2.0;
                    }
                }
                device_transform(world, amo_d, Q, FunctionDefaults<3>::get_thresh());
                if (validate_mra_ttg) {
                    orth_ref = transform(world, orth_ref, Q, 0.0, true);
                    truncate(world, orth_ref, FunctionDefaults<3>::get_thresh());
                    validate_device_functions(world, orth_ref, amo_d, amo.front(), "orthonormalize transform");
                }
                if (world.rank() == 0 and (param.print_level() > 3)) print("ORTHOG2a: maxq trantol", maxq, trantol);
            } while (maxq > 0.01);
            normalize_validated("final normalize");
            END_TIMER(world, "Orthonormalize (device)");
            continue;
        }
        if (validate_mra_ttg) validate_mrattg_linalg(world, amo, Vpsi);
#endif // HAVE_MRA_TTG
        vecfuncT r = compute_residual(world, aocc, fock, amo, Vpsi, bsh_residual);
        world.gop.broadcast(bsh_residual, 0);

        // [ttg: gaxpy, norm, gaxpy with per-function scalars]
        START_TIMER(world);
        vecfuncT amo_new = sub(world, amo, r);
        r.clear();
        END_TIMER(world, "Update orbitals");
        do_step_restriction(world, amo, amo_new, "alpha");
        // [ttg: matrix_inner + transform + truncate + norm/scale -- transform/inner missing]
        orthonormalize(world, amo_new, param.nalpha());
        amo = amo_new;
        bmo = amo;
    }

    functionT rho = make_density(world, aocc, amo);
    rho.scale(spinfac);
    dipole(world, rho);

    if (param.nwfile() == "none") {
        if (world.rank() == 0 and (param.print_level() > 1)) {
            if (localize)
                print("Orbitals are localized - energies are diagonal Fock matrix elements\nAnalysis of alpha MO vectors");
            else
                print("Orbitals are eigenvectors - energies are eigenvalues\nAnalysis of alpha MO vectors");
        }
        analyze_vectors(world, amo, ao, vtol, molecule, param.print_level(), aobasis, aocc, aeps);
    }
}

} // namespace madness
