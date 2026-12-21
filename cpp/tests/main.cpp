/// @file
/// @brief Catch2 entry point for the serial tests: Kokkos lives for the whole session.
#include <Kokkos_Core.hpp>
#include <catch2/catch_session.hpp>

int main(int argc, char *argv[]) {
  const Kokkos::ScopeGuard guard(argc, argv);
  return Catch::Session().run(argc, argv);
}
