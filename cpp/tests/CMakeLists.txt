include(Catch)

add_library(test_main OBJECT main.cpp)
target_link_libraries(test_main PUBLIC fvkokkos Catch2::Catch2)

# One executable per header, tests/test_<module>.cpp.
foreach(module IN ITEMS runtime mesh shallow_water reconstruction riemann boundary decomposition rhs time initial output simulation)
  add_executable(test_${module} test_${module}.cpp)
  target_link_libraries(test_${module} PRIVATE test_main)
  catch_discover_tests(test_${module})
endforeach()

# Distributed tests, tests/test_<module>_mpi.cpp, run as real processes on each rank count
# given. A test case is tagged with the rank count it needs, or [ranks=any].
function(mpi_test module)
  add_executable(test_${module}_mpi test_${module}_mpi.cpp)
  target_link_libraries(test_${module}_mpi PRIVATE test_main)
  foreach(ranks IN LISTS ARGN)
    add_test(NAME ${module}_mpi_n${ranks}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                     $<TARGET_FILE:test_${module}_mpi>)
    # A rank that skips a collective deadlocks the others; fail instead of hanging.
    set_tests_properties(${module}_mpi_n${ranks} PROPERTIES TIMEOUT 60)
  endforeach()
endfunction()

mpi_test(runtime 2 4)
mpi_test(decomposition 2 4)
mpi_test(rhs 2)
mpi_test(output 2 4)
mpi_test(simulation 2)
