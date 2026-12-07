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

#ifndef MADNESS_CHEM_DEVICE_SCF_DEVICE_H__INCLUDED
#define MADNESS_CHEM_DEVICE_SCF_DEVICE_H__INCLUDED

/// \file device/scf_device.h
/// \brief MRA-TTG operations of the SCF, compiled in device/ separately from SCF.cc.
///
/// This header does not include TTG or MRA-TTG so that SCF.cc compiles as plain C++;
/// the graphs are built in device/*.cc (as CUDA/HIP sources in device builds).

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <madness/chem/SCF.h>
#include <madness/mra/lbdeux.h>

namespace mra { class FunctionGroupLayout; }

namespace madness {

    /// Functions held by MRA-TTG between graphs (an mra::FunctionVector), with their
    /// coefficients in device memory. A handle: movable, not copyable.
    class DeviceFunctions {
    public:
        struct Impl;   // device/common.h

        DeviceFunctions();
        ~DeviceFunctions();
        DeviceFunctions(DeviceFunctions&&) noexcept;
        DeviceFunctions& operator=(DeviceFunctions&&) noexcept;
        DeviceFunctions(const DeviceFunctions&) = delete;
        DeviceFunctions& operator=(const DeviceFunctions&) = delete;

        /// number of functions
        std::size_t size() const;

        Impl& impl();

    private:
        std::unique_ptr<Impl> pimpl;
    };

    /// A destination screen of a device convolution (cf. apply_screen_t, madness/mra/applyscreen.h):
    /// for the box `key` and the n functions of a group there, the first of which is function
    /// `offset` of the set, writes into `factors` a bound on what each function's result will be
    /// multiplied with in the box, capped at one, and returns true; or returns false to apply the
    /// box unscreened. Called on the host, concurrently, by the tasks that apply to the box.
    using DeviceConvolutionScreen =
        std::function<bool(const Key<3>& key, std::size_t offset, std::size_t n, double* factors)>;

    /**
     * One MRA-TTG graph built from several operations that pass sets of functions
     * along edges, instead of storing them into DeviceFunctions after each graph and
     * feeding them into the next. The caller decides which sets to persist (store()).
     *
     * Reductions (matrix_inner, norms, kinetic_matrix) yield results on the host after
     * execute(). A reduction can also feed decide(), which computes a matrix from it
     * on the host while the graph runs; transform() then applies that matrix, its input
     * nodes waiting in the graph until the matrix is there. decide() runs inside a
     * task on the process owning the root of the tree: the callback must not use
     * MADNESS collectives (world.gop), and host state it writes is set on that process
     * only.
     *
     * Handles are only valid for the graph that made them, until it is executed.
     */
    class DeviceGraph {
    public:
        struct Impl;
        /// a set of functions flowing through the graph (compressed nodes)
        struct Functions { int id = -1; std::size_t size = 0; };
        /// a reduction, available on the host (all processes) after execute()
        struct Result { int id = -1; };
        /// a matrix computed while the graph executes
        struct Matrix { int id = -1; };
        /// the squared norms of a set summed over the subtree of every node (mra::make_norm_tree),
        /// computed once for the screened multiplies of selections of the set (see multiply)
        struct NormTree { int id = -1; std::size_t size = 0; };
        /// the norm tree of a selection of the set of a norm tree: function p is cols[p] of the set
        struct NormSelection { NormTree tree; std::vector<long> cols; };
        using Decision = std::function<Tensor<double>(const Tensor<double>&)>;

        /// name: of the graph's dot file (set_device_dot_dir)
        explicit DeviceGraph(World& world, const std::string& name = "graph");
        ~DeviceGraph();
        DeviceGraph(const DeviceGraph&) = delete;
        DeviceGraph& operator=(const DeviceGraph&) = delete;

        /// the functions of v; without keep, v is empty afterwards and can be stored into
        Functions feed(DeviceFunctions& v, bool keep);
        /// persist f into v, which must be empty (or fed without keep in this graph)
        void store(Functions f, DeviceFunctions& v);
        /// one host function, compressed in the graph unless it is already
        Functions load(const functionT& f);
        /// persist one function f into the host function out, compressed, with the process map
        /// of `like`; out is set by execute()
        void store(Functions f, functionT& out, const functionT& like);

        /// v psi_i for one (host) function v, truncated with tol unless tol == 0; the products
        /// screened with screen_tol as madness::mul_sparse(v, psi, screen_tol) (see multiply)
        Functions apply_local_potential(const functionT& v, Functions psi, double tol, double screen_tol = 0.0);
        /// the same for one function v of this graph
        Functions apply_local_potential(Functions v, Functions psi, double tol, double screen_tol = 0.0);
        /// sum_i occ_i psi_i^2 (cf. SCF::make_density): one function
        Functions density(Functions psi, const tensorT& occ);
        /// the basis functions of aobasis for molecule, projected on the device as
        /// SCF::project_ao_basis_only does on the host, truncated with tol unless tol == 0, and
        /// normalized; in one group
        Functions project_ao_basis(const AtomicBasisSet& aobasis, const Molecule& molecule, double tol);
        /// the nuclear attraction potential of molecule (all-electron), projected on the device
        /// as PotentialManager::make_nuclear_potential does on the host, with thresh; not
        /// truncated; one function
        Functions project_vnuclear(const Molecule& molecule, double thresh);
        /// the atomic guess density of molecule (all-electron atoms) in aobasis, projected with
        /// FunctionDefaults' thresh and truncate mode, not truncated
        Functions project_guess_density(const AtomicBasisSet& aobasis, const Molecule& molecule);
        /// a_i b_i (a and b of the same size) or a_0 b_i (a of size 1), compressed, truncated
        /// with tol unless tol == 0. With screen_tol > 0, screened as madness::mul_sparse(a, b,
        /// screen_tol): a product ends where the terms refining it further would add are estimated
        /// below the truncation tolerance of screen_tol * MUL_SCREENING_SAFETY there
        /// (mra::MultiplyScreening; always one tree level per task, see MRA_TTG_MULTIPLY_LEVELS).
        /// MRA_TTG_MULTIPLY_SCREEN=0 turns the screening off.
        /// With screening, the norm trees of a and b are computed for this multiply, unless given as
        /// a_norms or b_norms: then that factor must be the selection they describe, e.g. made by a
        /// transform with one 1 per column (column p selecting cols[p]); its own norm tree is not
        /// computed, only selected per node on the host (mra::make_norm_tree_select).
        Functions multiply(Functions a, Functions b, double tol, const std::string& name = "multiply",
                           double screen_tol = 0.0, const NormSelection* a_norms = nullptr,
                           const NormSelection* b_norms = nullptr);
        /// out_p = a_{ia[p]} b_{ib[p]} for p < ia.size(): products of functions taken from a and b
        /// by index, without forming those selections (mra::make_multiply_compressed_indexed: each
        /// function is read in place, and unfiltered and passed down once per node however many
        /// products use it); a and b in one group, the result in one group of ia.size(). tol and
        /// screen_tol as for multiply; the screening uses the norm trees a_tree and b_tree of a
        /// and b (computed for this multiply if not given). With after, the products start once
        /// that matrix is decided (the nodes of a and b wait in the graph until then).
        Functions multiply_indexed(Functions a, const std::vector<long>& ia, Functions b, const std::vector<long>& ib,
                                   double tol, const std::string& name, double screen_tol,
                                   std::optional<NormTree> a_tree = {}, std::optional<NormTree> b_tree = {},
                                   std::optional<Matrix> after = {});
        /// op(in_i) for one convolution operator (e.g., Coulomb), compressed and truncated with
        /// tol unless tol == 0. With a cache, the MRA-TTG operator made for op is kept there and
        /// reused, with every level of 1D matrices it generated, while op stays the same. With a
        /// screen, the result of function i in a box is computed only to the accuracy the screen's
        /// factor there leaves (DeviceConvolutionScreen). With compact, result nodes that hold many
        /// blocks that came out zero are copied into nodes allocated for their non-zero functions
        /// as soon as they are final (less memory, one more task per such node; MRA_CONV_COMPACT
        /// overrides it, MRA_CONV_COMPACT_MIN_ZERO sets the share of zero blocks, default 50%).
        Functions convolution(const poperatorT& op, Functions in, double tol, DeviceOperatorCache* cache = nullptr,
                              DeviceConvolutionScreen screen = {}, bool compact = false);
        /// ops[i](in_i), one operator per function (e.g., the BSH operators of the orbitals), compressed
        /// and truncated with tol unless tol == 0. With a cache, the MRA-TTG operator reuses the 1D
        /// matrices of the term tables kept there (DeviceOperatorCache::bsh_tables) if they hold all of
        /// its terms, and keeps its own tables there.
        Functions convolution(const std::vector<poperatorT>& ops, Functions in, double tol,
                              DeviceOperatorCache* cache = nullptr);
        /// a x_i + b y_i, truncated with tol unless tol == 0
        Functions gaxpy(double a, Functions x, double b, Functions y, double tol);
        /// out_j = a x_{ix[j]} + b y_{iy[j]} for j < ix.size() (== iy.size()), a negative index
        /// leaving that term out: operands taken from x and y by index, without forming the
        /// selections (mra::make_gaxpy_indexed), e.g., a selection of x added to y, or y placed into
        /// x. Every function of x or every function of y must be taken by some output; x, y and the
        /// result are in one group each. Not truncated. An operand whose map is the identity, with
        /// scalar 1, has its nodes passed on where the other has none, so it must not be fed with
        /// keep (see mra::FunctionVector). With norms, also ||out_j|| into *norms (as norms(out)),
        /// computed by the kernel that forms the result (MRA_TTG_GAXPY_FUSED_NORMS=0: by norms());
        /// no node is passed on unchanged then.
        Functions gaxpy_indexed(double a, Functions x, const std::vector<long>& ix, double b, Functions y,
                                const std::vector<long>& iy, const std::string& name = "gaxpy_indexed",
                                Result* norms = nullptr);
        /// sum_k c[k] f[k]_i for two or more sets f[k] of the same size, not truncated. Every node of the
        /// result is new, so the sets may be fed with keep (see mra::FunctionVector).
        Functions combine(const std::vector<double>& c, const std::vector<Functions>& f);
        /// out_j = sum_i in_i U(i,j), truncated with tol unless tol == 0. Screened with screen_tol
        /// (by default tol): out_j is left zero at a node where sum_i |U(i,j)| ||in_i|| is at most
        /// its truncation tolerance there (mra::TransformScreening); 0 does not screen.
        Functions transform(Functions in, const Tensor<double>& U, double tol, const std::string& name = "transform",
                            double screen_tol = -1.0);
        /// the same with U computed in the graph; M is the number of columns of U. With the
        /// functions in several groups, block_diagonal declares that U does not couple them
        /// (e.g., a scaling): each group then transforms its own, without communication.
        Functions transform(Functions in, Matrix U, std::size_t M, double tol, bool block_diagonal = false,
                            double screen_tol = -1.0);
        /// [a, b]: the functions of a followed by those of b
        Functions concat(Functions a, Functions b);

        /// the groups of a set: their sizes and process groups
        using Layout = std::shared_ptr<const mra::FunctionGroupLayout>;
        /// the groups of f
        Layout layout(Functions f);
        /// a set in the groups of `out`, group t holding the functions of the group b of in with
        /// t in targets(b) (each t in the targets of one b, of b's size): b's nodes are sent to the
        /// group of t. in is only read (it may be used again).
        Functions regroup(Functions in, Layout out, std::function<std::vector<int>(int)> targets,
                          const std::string& name = "regroup");
        /// group c of a set in the groups of `out`: the sum of the groups b of the sets
        /// sources[k].first with sources[k].second(b) == c (-1: not summed); every group of out
        /// receives at least one, of its size. The sets are only read.
        Functions sum_into(const std::vector<std::pair<Functions, std::function<int(int)>>>& sources, Layout out,
                           const std::string& name = "sum");
        /// out_j = sum_i in_i U_b(i,j) within each group b, from the groups of in to those of
        /// `out` (as many): blocks[b] has b's sizes in in and out, truncated with tol unless tol == 0
        Functions transform(Functions in, const std::vector<Tensor<double>>& blocks, Layout out, double tol,
                            const std::string& name = "transform");

        /// <a_i|b_j>; a and b may be the same
        Result matrix_inner(Functions a, Functions b);
        /// <a_i|b_i> for a and b of the same size
        Result inner(Functions a, Functions b);
        /// ||a_i||
        Result norms(Functions a);
        /// the norm tree of a (for multiply's a_norms and b_norms of selections of a); with norms,
        /// also ||a_i|| (as norms(a), from the same norm computations) into *norms
        NormTree norm_tree(Functions a, Result* norms = nullptr);
        /// 1/2 sum_axis <d psi_i|d psi_j> (abgv derivative)
        Result kinetic_matrix(Functions psi);

        /// a matrix computed from a reduction (matrix_inner or norms) while the graph runs
        Matrix decide(Result r, Decision f);
        /// a matrix computed from another one
        Matrix decide(Matrix m, Decision f);

        /// build and run the graph (collective)
        void execute();
        /// a reduction's value, after execute()
        Tensor<double> get(Result r) const;

    private:
        std::unique_ptr<Impl> pimpl;
    };

    /// start and end a timer of the SCF (SCF.cc), printed with the SCF timings
    void scf_start_timer(World& world);
    void scf_end_timer(World& world, const char* msg);

    /// Marks a device-offloaded region of the SCF for the profiler: an NVTX range in the
    /// "MRA-TTG SCF" domain from construction to destruction (CUDA builds; a no-op otherwise).
    /// Must be destroyed on the thread that created it.
    class DeviceRange {
    public:
        explicit DeviceRange(const char* name);
        ~DeviceRange();
        DeviceRange(const DeviceRange&) = delete;
        DeviceRange& operator=(const DeviceRange&) = delete;
    private:
        const char* name_;   ///< for the memory report at its end (MRA_TTG_MEMORY_REPORT)
    };

    /// the number of devices MRA-TTG uses per process: the largest of all processes (collective)
    int device_count(World& world);

    /// The number of groups the orbitals are split into on the device (device_upload of a set of
    /// orbitals or of functions of them): each group is held and processed by its own group of
    /// processes. Process-wide; set it on all processes before uploading orbitals. Default 1, or
    /// MRA_TTG_FUNCTION_GROUPS.
    void set_device_function_groups(int ngroup);
    /// Debugging aid: write the dot (GraphViz) description of every MRA-TTG graph into dir right
    /// before it executes, one file per graph (empty: none; the default is MRA_TTG_DOT)
    void set_device_dot_dir(const std::string& dir);
    int device_function_groups();

    /// Adds the cost of the nodes of a device vector on this process to the load balancer:
    /// per function, 8 for a node with children and 1 for a leaf (lbcost(1, 8)). A function's
    /// leafs are not nodes of the vector; they are added as the children marked leaf.
    /// Not while a graph executes.
    void device_add_lb_cost(LoadBalanceDeux<3>& lb, DeviceFunctions& v);

    /// default of device_lb_pair_weight: a pair's node against 8 for a function's interior node
    /// (device_add_lb_cost). An estimate, to be calibrated with the totals SCF::loadbal prints.
    inline constexpr double device_lb_pair_weight_default = 1.0;

    /// the weight of device_add_exchange_lb_cost: MRA_TTG_LB_PAIR_WEIGHT, else
    /// device_lb_pair_weight_default (0: no exchange cost)
    double device_lb_pair_weight();

    /// Adds the cost of the exchange to the load balancer: weight * n(n+1)/2 at a node where n
    /// functions of v are present, the pairs whose products the exchange forms, convolves and
    /// multiplies there (and likewise for the functions' leafs). Node counts alone cut the space
    /// into pieces of equal orbital nodes, which for the exchange are not equal work: where many
    /// orbitals overlap (coarse levels, the middle of the molecule) the pairs grow quadratically.
    /// Counts the pairs within each group of v's nodes only. Returns the cost added on this
    /// process. Not while a graph executes.
    double device_add_exchange_lb_cost(LoadBalanceDeux<3>& lb, DeviceFunctions& v, double weight);

    /// copy MADNESS functions into a device vector: a set of orbitals (or of functions of them) in
    /// the orbitals' groups (set_device_function_groups), a single function on all processes
    DeviceFunctions device_upload(World& world, const vecfuncT& f);

    /// copy a device vector into (compressed) MADNESS functions with the process map of `like`
    vecfuncT device_download(World& world, DeviceFunctions& d, const functionT& like);

    /// the nuclear attraction potential projected on the device into vnuc_d (device/vnuclear.cc;
    /// cf. PotentialManager::make_nuclear_potential), and returned as a reconstructed MADNESS
    /// function with the process map of `like`
    real_function_3d device_project_vnuclear(World& world, const Molecule& molecule, DeviceFunctions& vnuc_d,
                                             const functionT& like);

    /// The atomic initial guess on the device (device/guess.cc; cf. SCF::project_ao_basis and
    /// SCF::initial_guess).
    /// The AO basis projected on the device into ao_d (truncated, normalized), and returned as
    /// MADNESS functions with the process map of `like`
    vecfuncT device_project_ao_basis(World& world, const AtomicBasisSet& aobasis, const Molecule& molecule,
                                     DeviceFunctions& ao_d, const functionT& like);
    /// the matrices of the guess Fock operator in the AO basis: <ao_i|ao_j>, the kinetic matrix
    /// (abgv derivative) and <ao_i|vlocal|ao_j>, with vlocal ao_j screened with vtol (as
    /// mul_sparse) and truncated; ao is kept
    void device_guess_matrices(World& world, DeviceFunctions& ao, const functionT& vlocal, double vtol,
                               Tensor<double>& overlap, Tensor<double>& kinetic, Tensor<double>& potential);
    /// the same with vlocal = vnuc + coul_scale vcoul + vxc formed on the device and truncated (as
    /// SCF::initial_guess forms it on the host): vnuc and vcoul are kept, vxc comes from the host
    void device_guess_matrices(World& world, DeviceFunctions& ao, DeviceFunctions& vnuc, DeviceFunctions& vcoul,
                               double coul_scale, const functionT& vxc, double vtol, Tensor<double>& overlap,
                               Tensor<double>& kinetic, Tensor<double>& potential);
    /// the atomic guess density (as MolecularGuessDensityFunctor, all-electron atoms), projected
    /// on MRA-TTG and returned to the host with the process map of like, and its Coulomb
    /// potential coulop*rho, which stays on the device
    void device_guess_density(World& world, const AtomicBasisSet& aobasis, const Molecule& molecule,
                              const poperatorT& coulop, DeviceOperatorCache* cache, const functionT& like,
                              functionT& rho, DeviceFunctions& vcoul);
    /// the guess orbitals mo_j = sum_i ao_i C(i,j), screened with vtol, truncated and normalized;
    /// ao is kept. The screening bounds each orbital's whole sum at a node (mra::TransformScreening),
    /// MADNESS's transform drops each term alone, so the orbitals differ slightly from the host
    /// guess (water10 at thresh 1e-4: 2.7e-4) and are the closer ones to the exact transform
    DeviceFunctions device_guess_orbitals(World& world, DeviceFunctions& ao, const Tensor<double>& C, double vtol);

    /// <a_i|b_j>; a and b may be the same vector
    Tensor<double> device_matrix_inner(World& world, DeviceFunctions& a, DeviceFunctions& b);

    /// ||a_i||
    std::vector<double> device_norms(World& world, DeviceFunctions& a);

    /// v_j <- sum_i v_i U(i,j), truncated with tol unless tol == 0 (cf. madness::transform)
    void device_transform(World& world, DeviceFunctions& v, const Tensor<double>& U, double tol);

    /// [a, b]: the functions of a followed by those of b, in a new vector; a and b are kept or consumed
    DeviceFunctions device_concat(World& world, DeviceFunctions& a, bool keep_a, DeviceFunctions& b, bool keep_b);

    /// out_j = sum_i v_i U(i,j) in a new vector, truncated with tol unless tol == 0; v is kept
    DeviceFunctions device_transformed(World& world, DeviceFunctions& v, const Tensor<double>& U, double tol);

    /// ||sum_i v_i U(i,j)|| for every column j of U; v is kept
    std::vector<double> device_transform_norms(World& world, DeviceFunctions& v, const Tensor<double>& U);

    /// v_i <- c_i v_i
    void device_scale(World& world, DeviceFunctions& v, const std::vector<double>& c);

    /// v_i <- v_i / ||v_i||
    void device_normalize(World& world, DeviceFunctions& v);

    /// a_i <- a_i - c_i r_i; consumes r
    void device_update(World& world, DeviceFunctions& a, DeviceFunctions& r, const std::vector<double>& c);

    /// whether the tiles of the BSH residual take every ntiles-th orbital of a group instead of a
    /// contiguous range (MRA_TTG_SPREAD_TILES, default 1). The device map is cut for all orbitals
    /// together; consecutive localized orbitals are near each other, so a contiguous tile's work
    /// lies on a few devices, a strided one's on all of them (water20, k=8: BSH 9.4 -> 8.2 s).
    bool device_spread_tiles();

    /// tile of device_bsh_residual: chosen by device_bsh_tile
    inline constexpr std::size_t device_bsh_auto_tile = std::size_t(-1);

    /// the number of orbitals per BSH residual graph whose data fits in device memory (0: all of
    /// them), estimated from the size of Vpsi (already refined for the threshold, unlike psi at
    /// the start of a protocol step). Collective.
    std::size_t device_bsh_tile(World& world, DeviceFunctions& Vpsi);

    /// rneg = G(-2 (Vpsi - psi fockp)) - psi and its norms; psi is kept, Vpsi is consumed. With a
    /// cache, the BSH operators reuse the 1D matrices of earlier ones (see DeviceOperatorCache).
    /// The orbitals are processed in tiles of about `tile` orbitals, one graph each (0: all in one;
    /// device_bsh_auto_tile: see device_bsh_tile); with the orbitals in
    /// several groups, a tile is a part of every group.
    DeviceFunctions device_bsh_residual(World& world, DeviceFunctions& psi, DeviceFunctions& Vpsi,
                                        const Tensor<double>& fockp, const tensorT& eps,
                                        const CalculationParameters& param, std::vector<double>& rnorm,
                                        DeviceOperatorCache* cache = nullptr,
                                        std::size_t tile = device_bsh_auto_tile);

    /// tile of device_potential: chosen by device_vpsi_tile
    inline constexpr std::size_t device_vpsi_auto_tile = std::size_t(-1);

    /// the number of orbitals per V*psi graph whose data fits in device memory (0: all of them),
    /// estimated from the size of the orbitals (their nonzero nodes, at least min_nodes_per_orbital
    /// on average: for orbitals not yet refined for the threshold), k and the device memory pools of
    /// all processes. Collective.
    std::size_t device_vpsi_tile(World& world, DeviceFunctions& psi, double min_nodes_per_orbital = 0.0);

    /// Vpsi = v psi - hf_coeff K psi with v = vlocal + vxc (vxc may be empty), truncated once as in
    /// SCF::apply_potential, the products v psi screened as mul_sparse(v, psi, vtol) there (see
    /// DeviceGraph::multiply), and the potential-energy matrix pe(i, j) = <Vpsi_i|psi_j>; with
    /// hf_coeff != 0 also kx_i = <K psi_i|psi_i>. psi is kept, vlocal and Kpsi are consumed, Vpsi
    /// (empty) receives the result. The orbitals are processed in tiles of about `tile` orbitals,
    /// one graph each, which bounds the device memory of the (untruncated) products (0: all in one;
    /// device_vpsi_auto_tile: see device_vpsi_tile, with min_nodes_per_orbital); with the orbitals
    /// in several groups, a tile is a part of every group.
    Tensor<double> device_potential(World& world, DeviceFunctions& psi, DeviceFunctions& vlocal,
                                    const functionT& vxc, DeviceFunctions& Kpsi, double hf_coeff, double vtol,
                                    DeviceFunctions& Vpsi, std::vector<double>& kx,
                                    std::size_t tile = device_vpsi_auto_tile, double min_nodes_per_orbital = 0.0);

    /// Vpsi_i = v psi_i for one (host) function v, truncated with tol unless tol == 0; psi is kept
    void device_apply_local_potential(World& world, const functionT& v, DeviceFunctions& psi,
                                      DeviceFunctions& Vpsi, double tol);

    /// tile of device_exchange: chosen by device_exchange_tile
    inline constexpr std::size_t device_exchange_auto_tile = std::size_t(-1);

    /// Bounds on the largest magnitude of device functions inside every box (madness/mra/supbound.h),
    /// from device_sup_bounds, held on every process.
    class DeviceSupBounds {
    public:
        /// the answer for a box no bound is known for
        static constexpr double unbounded() { return 1e300; }
        /// the number of functions
        std::size_t size() const { return nfunctions_; }
        /// the bound of every function in the box `key` (out holds size() values): its own, or that of
        /// the leaf of the function above the box; unbounded() where neither is known
        void bounds(const Key<3>& key, double* out) const;
        /// the boxes held, over all groups
        std::size_t num_boxes() const;

    private:
        friend DeviceSupBounds device_sup_bounds(World& world, DeviceFunctions& f);
        struct Group {
            std::size_t offset = 0, size = 0;   // the functions of the group in the set
            /// per box of the group's tree, the bounds of its functions (negative: below the leaf)
            std::unordered_map<Key<3>, std::vector<double>, Hash<Key<3>>> box;
        };
        std::vector<Group> groups_;
        std::size_t nfunctions_ = 0;
    };

    /// The sup bounds of the functions f in every box of their trees: the device reconstructs f,
    /// bounds each leaf by its scaling coefficients (SupBoundMap::leaf_bound) and takes the max up
    /// the tree; the bounds are then gathered on every process. f is kept. Collective.
    DeviceSupBounds device_sup_bounds(World& world, DeviceFunctions& f);

    /// The growth of the orbitals (nodes per orbital) from those converged for a threshold to those
    /// converged for the next one of the protocol: their first iterations at the tighter threshold
    /// refine them (water10 HF, k=6 at 1e-4 to k=8 at 1e-6: 92 to 253 nodes, water20: 100 to 319
    /// over two iterations). Unscreened, their products refined far beyond them right away, and an
    /// exchange tile sized for the unrefined orbitals evicted, one sized for orbitals 4 times larger
    /// did not. Screened as mul_sparse (MRA_TTG_MULTIPLY_SCREEN, on by default) the products follow
    /// the orbitals: on water47 HF at the start of k=8 the tiles sized for 4 times the orbitals
    /// were 16 times smaller than what fits, so the tiles are sized for the orbitals as they are.
    inline constexpr double device_exchange_unrefined_growth = 1.0;

    /// the average number of nonzero nodes of the orbitals. Collective.
    double device_nodes_per_orbital(World& world, DeviceFunctions& psi);

    /// with MRA_TTG_MEMORY_REPORT set: prints, on every process, the host memory of the process
    /// (resident set: anonymous and shared), glibc's heap (in use, free) and the Umpire allocators
    /// (in use, held from upstream, high-water mark), among them TTG's pinned pool, which holds the
    /// host side of every MRA-TTG buffer. Not collective.
    void device_memory_report(World& world, const std::string& where);

    /// the number of orbital pairs per exchange graph whose data fits in device memory (0: all of
    /// them), estimated from the size of the orbitals (their nonzero nodes, at least
    /// min_nodes_per_orbital on average: for orbitals not yet refined for the threshold), k and the
    /// device memory pools of all processes. Collective.
    std::size_t device_exchange_tile(World& world, DeviceFunctions& psi, double min_nodes_per_orbital = 0.0);

    /// the Hartree-Fock exchange K psi_i = sum_j psi_j G(psi_j psi_i) with the Poisson operator G
    /// (lo, thresh) of the host Exchange, in tiles of `tile` pairs i <= j (0: all in one graph;
    /// device_exchange_auto_tile: see device_exchange_tile, with min_nodes_per_orbital); psi is
    /// kept. G is kept in the cache. With apply_screen, G P_ij is computed only where psi_i or
    /// psi_j is significant (the host Exchange's hfex_apply_screen; device_sup_bounds).
    DeviceFunctions device_exchange(World& world, DeviceFunctions& psi, double lo, DeviceOperatorCache& cache,
                                    std::size_t tile = device_exchange_auto_tile,
                                    double min_nodes_per_orbital = 0.0, bool apply_screen = false);

    /// The exchange with separate bra, ket and argument (cf. the host Exchange's set_bra_and_ket and
    /// set_symmetric): K arg_i = sum_k ket_k G(bra_k arg_i), summed over all kets (the occupied
    /// orbitals, weight one each), e.g. bra = R^2 nemo, ket = nemo for nemo. bra and ket must be of
    /// one size and in the same groups (as uploaded); arg may be any set (e.g., response functions).
    ///
    /// With symmetric, arg must be ket (the same object, checked) and bra_k ket_i = bra_i ket_k (not
    /// checked; true for bra = R^2 ket): the pairs k <= i are formed once and each contributes to
    /// both K ket_i and K ket_k, half the work. Without it, every ket is paired with every argument.
    /// With apply_screen, the screen uses the kets' sup bounds (each potential is multiplied by
    /// ket_k, and with symmetric also by ket_i). tile, min_nodes_per_orbital as above (pairs of
    /// either kind; sized for the larger of the kets and the arguments). bra, ket and arg are kept;
    /// K is in arg's groups.
    DeviceFunctions device_exchange(World& world, DeviceFunctions& bra, DeviceFunctions& ket, DeviceFunctions& arg,
                                    bool symmetric, double lo, DeviceOperatorCache& cache,
                                    std::size_t tile = device_exchange_auto_tile,
                                    double min_nodes_per_orbital = 0.0, bool apply_screen = false);

    /// sum_i occ_i psi_i^2, compressed, with the process map of `like`; psi is kept
    functionT device_density(World& world, DeviceFunctions& psi, const tensorT& occ, const functionT& like);

    /// 1/2 sum_axis <d psi_i|d psi_j> (abgv derivative); psi is kept
    Tensor<double> device_kinetic_matrix(World& world, DeviceFunctions& psi);

    /// compare the MRA-TTG inner products and transform against MADNESS on f and g (same size)
    void validate_mrattg_linalg(World& world, const vecfuncT& f, const vecfuncT& g);

    /// print max ||ref_i - d_i|| and max ||ref_i||, d downloaded with the process map of `like`; d is kept
    void validate_device_functions(World& world, const vecfuncT& ref, DeviceFunctions& d, const functionT& like,
                                   const std::string& what);

    /// compare the load-balancing cost of device vector d (device_add_lb_cost) with that of the
    /// same functions ref on the host
    void validate_device_lb_cost(World& world, const vecfuncT& ref, DeviceFunctions& d);

    /// print max |ref - d| and max |ref|
    void validate_device_values(World& world, const Tensor<double>& ref, const Tensor<double>& d,
                                const std::string& what);
    void validate_device_values(World& world, const std::vector<double>& ref, const std::vector<double>& d,
                                const std::string& what);

} // namespace madness

#endif // MADNESS_CHEM_DEVICE_SCF_DEVICE_H__INCLUDED
