/// @file
/// @brief Catch2 entry point for every test: one `Runtime`, so MPI and Kokkos, for the
/// whole session.
///
/// Under several ranks every rank runs the test cases in declaration order, and only those
/// tagged for that many ranks, `[ranks=<world size>]`, or `[ranks=any]`, unless the
/// command line names the tests.
#include <filesystem>
#include <string>

#include <mpi.h>
#include <unistd.h>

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

// Scratch space of this session, named after rank 0's process so concurrent runs differ.
std::filesystem::path &scratch_root() {
  static std::filesystem::path root;
  return root;
}

} // namespace

const fvkokkos::Runtime &fvkokkos::testing::runtime() { return *session_runtime(); }

std::filesystem::path fvkokkos::testing::scratch_directory(const std::string &name) {
  const std::filesystem::path path = scratch_root() / name;
  if (runtime().rank() == 0) {
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  MPI_Barrier(runtime().comm());
  return path;
}

int main(int argc, char *argv[]) {
  const fvkokkos::Runtime runtime(argc, argv);
  session_runtime() = &runtime;
  int pid = static_cast<int>(getpid());
  MPI_Bcast(&pid, 1, MPI_INT, 0, runtime.comm());
  scratch_root() =
      std::filesystem::temp_directory_path() / ("fvkokkos-tests-" + std::to_string(pid));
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
  MPI_Barrier(runtime.comm());
  if (runtime.rank() == 0) {
    std::filesystem::remove_all(scratch_root());
  }
  session_runtime() = nullptr;
  return status;
}
