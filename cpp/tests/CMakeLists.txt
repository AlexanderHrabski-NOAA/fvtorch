include(Catch)

add_library(test_main OBJECT main.cpp)
target_link_libraries(test_main PUBLIC fvkokkos Catch2::Catch2)

# One executable per header, tests/test_<module>.cpp.
foreach(module IN ITEMS mesh shallow_water reconstruction riemann)
  add_executable(test_${module} test_${module}.cpp)
  target_link_libraries(test_${module} PRIVATE test_main)
  catch_discover_tests(test_${module})
endforeach()
