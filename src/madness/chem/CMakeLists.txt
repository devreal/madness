# src/apps/chem

# MRA-TTG: activate here so that MADworld/MADtensor/MADmra are already defined
# and MRA-TTG's FindOrFetchMADNESS guard fires correctly (does not re-fetch MADNESS).
if (ENABLE_MRA_TTG)
  if (NOT TARGET mra::base)
    FetchContent_MakeAvailable(MRATTG)
  endif()
  if (TARGET mra::base)
    set(HAVE_MRA_TTG TRUE)
  else()
    message(WARNING "ENABLE_MRA_TTG=ON but mra::base target unavailable after fetch")
  endif()
endif()

add_definitions(-DMRA_CHEMDATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\")

set(MADCHEM_SCF_SOURCES SCF.cc)

# The MRA-TTG graphs of the SCF live in device/, in several translation units that
# compile in parallel; SCF.cc itself does not include TTG and stays plain C++.
if (HAVE_MRA_TTG)
  set(MADCHEM_SCF_DEVICE_SOURCES
      device/functions.cc
      device/bsh.cc
      device/bsh_resident.cc
      device/potential.cc
      device/validate.cc
      device/graph.cc
      device/graph_ops.cc
      device/graph_reduce.cc
      device/graph_conv.cc
      device/exchange.cc
      device/guess.cc
      device/vnuclear.cc
      device/guess_density.cc
      device/sup_bound.cc
      # the MRA-TTG operators the TUs above share, instantiated once (device_ops in device/common.h)
      device/ops_compress.cc
      device/ops_convolution.cc
      device/ops_elementwise.cc
      device/ops_io.cc
    )
  if (TARGET mra::cuda)
    # Plain C++: the kernels these TUs launch are explicitly instantiated in mra::cuda
    # (MRA-TTG's src/kernels), so nvcc is not needed here. Compiling the TTG/MADNESS
    # headers for the device would cost cicc far more memory than the host compiler.
    get_target_property(_mra_defs mra::base INTERFACE_COMPILE_DEFINITIONS)
    if (NOT "MRA_ENABLE_EXPLICIT_INSTANTIATION=1" IN_LIST _mra_defs)
      message(FATAL_ERROR "The SCF device code needs MRA-TTG's kernel instantiations: "
                          "build MRA-TTG with MRA_ENABLE_EXPLICIT_INSTANTIATION=ON")
    endif()
    # Full debug info on these TTG-heavy TUs more than doubles their compile time
    # and makes each object 300-850 MB, almost all .debug_str.
    option(MADNESS_DEVICE_DEBUG_LINE_TABLES_ONLY
           "RelWithDebInfo: limit debug info of the TTG TUs in src/madness/chem/device to line tables (-g1)" ON)
    if (MADNESS_DEVICE_DEBUG_LINE_TABLES_ONLY)
      set_source_files_properties(${MADCHEM_SCF_DEVICE_SOURCES} PROPERTIES
                                  COMPILE_OPTIONS "$<$<CONFIG:RelWithDebInfo>:-g1>")
    endif()
  elseif (TARGET mra::hip)
    mra_generate_gpu_wrappers(
        SOURCES ${MADCHEM_SCF_DEVICE_SOURCES}
        HIP_OUTPUT_VAR  _scf_device_hip
      )
    set(MADCHEM_SCF_DEVICE_SOURCES ${_scf_device_hip})
  endif()
  list(APPEND MADCHEM_SCF_SOURCES ${MADCHEM_SCF_DEVICE_SOURCES})
endif()

# Set the CHEM sources and header files
set(MADCHEM_HEADERS
    AC.h
    atomutil.h
    basis.h
    BSHApply.h
    CalculationParameters.h
    CC2.h
    mp3.h
    ccpairfunction.h
    CCPotentials.h
    CCStructures.h
    CCParameters.h
    corepotential.h
    correlationfactor.h
    diamagneticpotentialfactor.h
    dispersion.h
    distpm.h
    electronic_correlation_factor.h
    ESInterface.h
    exchange_commutator.h
    operator_diagnostics.h
    exchangeoperator.h
    gaussian.h
    gth_pseudopotential.h
    GuessFactory.h
    IntegratorXX.h
    localizer.h
    lowrankfunction.h
    masks_and_boxes.h
    molecularbasis.h
    molecular_functors.h
    molecular_optimizer.h
    MolecularOrbitals.h
    molecule.h
    molopt.h
    mp2.h
    nemo.h
    NWChem.h
    oep.h
    pcm.h
    PNOF12Potentials.h
    PNOGuessFunctions.h
    PNO.h
    PNOParameters.h
    PNOStructures.h
    PNOTensors.h
    pointgroupoperator.h
    pointgroupsymmetry.h
    polynomial.h
    population.h
    potentialmanager.h
    ParameterManager.hpp
    ResponseParameters.hpp
    Restart.h
    RestartPlan.h
    PathManager.hpp
    Applications.hpp
    Drivers.hpp
    ResultsSummary.hpp
    VizManifest.hpp
    SCFTargetAdapter.hpp
    InputWriter.hpp
    CCLib.hpp
    projector.h
    Results.h
    QCPropertyInterface.h
    SAP.h
    SCF.h
    SCFOperators.h
    SCFProtocol.h
    TDHF.h
    vibanal.h
    write_test_input.h
    xcfunctional.h
    zcis.h
    znemo.h
)
set(MADCHEM_SOURCES
    AC.cc
    atomutil.cc
    CC2.cc
    mp3.cc
    ccpairfunction.cc
    CCPotentials.cc
    CCStructures.cc
    corepotential.cc
    correlationfactor.cc
    diamagneticpotentialfactor.cc
    dispersion.cc
    distpm.cc
    electronic_correlation_factor.cc
    exchange_commutator.cc
    operator_diagnostics.cc
    exchangeoperator.cc
    gaussian.cc
    gth_pseudopotential.cc
    GuessFactory.cc
    lda.cc
    localizer.cc
    molecularbasis.cc
    MolecularOrbitals.cc
    molecule.cc
    mp2.cc
    nemo.cc
    NWChem.cc
    InputWriter.cpp
    oep.cc
    pcm.cc
    pointgroupsymmetry.cc
    potentialmanager.cc
    polynomial.cc
    population.cc
    SAP.cc
    ${MADCHEM_SCF_SOURCES}
    SCFOperators.cc
    TDHF.cc
    vibanal.cc
    zcis.cc
    znemo.cc
    PNO.cpp  PNOF12Potentials.cpp  PNOGuessFunctions.cpp  PNOParameters.cpp  PNOStructures.cpp
)
if(TARGET Libxc::xc)
  list(APPEND MADCHEM_SOURCES xcfunctional_libxc.cc)
else()
  list(APPEND MADCHEM_SOURCES xcfunctional_ldaonly.cc)
endif()

# Create the MADchem library
add_mad_library(chem MADCHEM_SOURCES MADCHEM_HEADERS "mra" "madness/chem/")

  # N.B. MADchem too flaky for unity builds
  set_target_properties(MADchem-obj PROPERTIES UNITY_BUILD FALSE)

  set(targetname MADchem)

  # Add dependencies for MADchem
  target_include_directories(${targetname} PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/apps/>)
  if (TARGET Libxc::xc)
    target_link_libraries(${targetname} PUBLIC Libxc::xc)
  endif ()

  if (PCM_FOUND)
    target_include_directories(${targetname} PUBLIC ${PCM_INCLUDE_DIRS})
    target_link_libraries(${targetname} PUBLIC ${PCM_LIBRARIES})
  endif ()

  if (INTEGRATORXX_FOUND)
    target_include_directories(${targetname} PUBLIC ${INTEGRATORXX_INCLUDE_DIRS})
    target_link_libraries(${targetname} PUBLIC ${INTEGRATORXX_LIBRARIES})
  endif ()

  # simple-dftd3 contributes a library to link and one header, used by exactly
  # one translation unit (dispersion.h deliberately does not include it).
  #
  # The header is reached by absolute path rather than by adding -I, the same
  # way MADNESS_MPI_HEADER reaches mpi.h. Its usual install prefix is a conda
  # environment whose include/ also carries a copy of nlohmann/json.hpp, and an
  # -I -- target-wide or source-scoped, the latter being placed ahead of the
  # target's -- would shadow the nlohmann_json MADNESS actually builds against.
  # One TU disagreeing with the rest about a header-only library's version is an
  # ODR violation, so the -I is avoided entirely rather than ordered around.
  if (TARGET s-dftd3::s-dftd3)
    target_link_libraries(${targetname} PUBLIC s-dftd3::s-dftd3)
  elseif (DFTD3_FOUND)
    target_link_libraries(${targetname} PUBLIC ${DFTD3_LIBRARIES})
  endif ()
  if (DFTD3_HEADER)
    set_source_files_properties(dispersion.cc PROPERTIES COMPILE_DEFINITIONS
        "MADNESS_DFTD3_HEADER=\"${DFTD3_HEADER}\"")
  endif ()

  if (BOOST_FOUND)
    target_link_libraries(${targetname} PUBLIC Boost::headers)
  endif ()

  if (HAVE_MRA_TTG)
    if (TARGET mra::cuda)
      target_link_libraries(${targetname} PUBLIC mra::cuda)
    elseif (TARGET mra::hip)
      target_link_libraries(${targetname} PUBLIC mra::hip)
    elseif (TARGET mra::host)
      target_link_libraries(${targetname} PUBLIC mra::host)
    endif ()
    target_compile_definitions(${targetname} PUBLIC -DHAVE_MRA_TTG=1)
  endif()

# Add executables
if (NOT MADNESS_BUILD_LIBRARIES_ONLY)
  add_mad_executable(plotxc "plotxc.cc;xcfunctional.h" "MADchem")
endif()

# Install files
install(FILES sto-3g sto-6g 6-31g coredata/mcp coredata/mcp2 coredata/mcp_guess structure_library
    DESTINATION "${MADNESS_INSTALL_DATADIR}"
    COMPONENT chem)

# Add unit tests    
if(BUILD_TESTING)
  
  SET(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
  # The list of unit test source files
  set(CHEM_TEST_SOURCES_SHORT test_pointgroupsymmetry.cc test_masks_and_boxes.cc
      test_exchange_asymmetric.cc
  test_qc.cc test_MolecularOrbitals.cc test_BSHApply.cc test_projector.cc
  test_results_summary.cc test_nuclear_charge_density.cc
  test_exchange_owner_assign.cc test_exchange_batch_cache.cc test_restart.cc
  test_population.cc test_nuclear_density_functor.cc test_molopt.cc)
  set(CHEM_TEST_SOURCES_LONG test_localizer.cc test_ccpairfunction.cc test_low_rank_function.cc
  test_operator_diagnostics.cc)
  if (TARGET Libxc::xc)
    list(APPEND CHEM_TEST_SOURCES_SHORT test_dft.cc )
    list(APPEND CHEM_TEST_SOURCES_LONG test_SCFOperators.cc)
  endif(TARGET Libxc::xc)
  if (INTEGRATORXX_FOUND)
    list(APPEND CHEM_TEST_SOURCES_SHORT test_IntegratorXX.cc )
  endif(INTEGRATORXX_FOUND)
  if (MADNESS_HAS_DFTD3)
    list(APPEND CHEM_TEST_SOURCES_SHORT test_dispersion.cc )
  endif(MADNESS_HAS_DFTD3)

  add_unittests(chem "${CHEM_TEST_SOURCES_SHORT}" "MADchem;MADgtest" "unittests;short")
  # the rotating operand only moves between ranks, so the distributed path needs more than one
  add_mpi_tests(chem test_exchange_asymmetric "2" "MADchem;MADgtest" "unittests;short")
  add_unittests(chem "${CHEM_TEST_SOURCES_LONG}" "MADchem;MADgtest" "unittests;long")

  # Create other test executables not included in the unit tests ... consider these executables (unlike unit tests)
  if (NOT MADNESS_BUILD_LIBRARIES_ONLY)
    set(CHEM_OTHER_TESTS testxc benchmark_exchange_operator benchmark_exchange_commutator)
    if (HAVE_MRA_TTG)
      # stress test of the MRA-TTG convolution of many functions (run under device memory pressure)
      list(APPEND CHEM_OTHER_TESTS test_device_convolution)
      list(APPEND CHEM_OTHER_TESTS test_device_function_groups)
    endif()
    foreach(_test ${CHEM_OTHER_TESTS})
      add_mad_executable(${_test} "${_test}.cc" "MADchem")
    endforeach()
  endif()

endif()
