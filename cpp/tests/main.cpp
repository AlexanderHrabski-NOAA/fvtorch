/// @file
/// @brief Catch2 entry point for every test: one `Runtime`, so MPI and Kokkos, for the
/// whole session.
///
/// Under several ranks every rank runs the test cases in declaration order, and only those
/// tagged for that many ranks, `[ranks=<world size>]`, or `[ranks=any]`, unless the
/// command line names the tests.
#include <string>

#include <catch2/catch_session.hpp>
#include <catch2/interfaces/catch_interfaces_config.hpp>

#include "fvkokkos/runtime.hpp"
#include "runtime.hpp"

namespace {

// Set once by main, before any test runs.
const fvkokkos::Runtime *&session_runtime() {
  static const fvkokkos::Runtime *runtime = nullptr;
  return runtime;
}

} // namespace

const fvkokkos::Runtime &fvkokkos::testing::runtime() { return *session_runtime(); }

int main(int argc, char *argv[]) {
  const fvkokkos::Runtime runtime(argc, argv);
  session_runtime() = &runtime;
  Catch::Session session;
  int status = session.applyCommandLine(argc, argv);
  auto &config = session.configData();
  if (status == 0 && runtime.world_size() > 1) {
    // Every rank must reach the same collectives in the same order.
    config.runOrder = Catch::TestRunOrder::Declared;
    if (config.testsOrTags.empty()) {
      // A comma between tags means "or".
      config.testsOrTags.push_back("[ranks=" + std::to_string(runtime.world_size()) +
                                   "],[ranks=any]");
    }
  }
  if (status == 0) {
    status = session.run();
  }
  session_runtime() = nullptr;
  return status;
}
