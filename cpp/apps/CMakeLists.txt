# The driver, mirroring run.py.
add_executable(run run.cpp)
target_link_libraries(run PRIVATE fvkokkos)
