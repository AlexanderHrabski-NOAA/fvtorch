/// @file
/// @brief The `Runtime` constructor and destructor.
#include "fvkokkos/runtime.hpp"

#include <stdexcept>

#include <Kokkos_Core.hpp>
#include <mpi.h>

namespace fvkokkos {

Runtime::Runtime(int &argc, char **&argv) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  if (provided < MPI_THREAD_FUNNELED) {
    MPI_Finalize();
    throw std::runtime_error("MPI does not provide MPI_THREAD_FUNNELED");
  }
  MPI_Comm_dup(MPI_COMM_WORLD, &comm_);
  MPI_Comm_rank(comm_, &rank_);
  MPI_Comm_size(comm_, &world_size_);

  // The processes sharing memory with this one are the ones on its node.
  MPI_Comm node = MPI_COMM_NULL;
  MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &local_rank_);
  MPI_Comm_free(&node);

  // One device per process on the node.
  Kokkos::InitializationSettings settings;
  settings.set_device_id(local_rank_);
  Kokkos::initialize(settings);
}

Runtime::~Runtime() {
  Kokkos::finalize();
  MPI_Comm_free(&comm_);
  MPI_Finalize();
}

} // namespace fvkokkos
