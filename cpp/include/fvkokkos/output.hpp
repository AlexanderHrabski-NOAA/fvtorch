/// @file
/// @brief Output: snapshots of the simulation at fixed simulated-time intervals.
///
/// A snapshot is written collectively by every rank, each contributing its own block, and read
/// back in a single process as global arrays by `cpp/tools/read.py`.
#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"

namespace fvkokkos {

/// @brief A field on this rank's block, extents (k, *spatial), named in the snapshot.
template <int N, class Real> struct BlockField {
  /// @brief Name of the field.
  std::string name;
  /// @brief Values on the block's cells.
  ConstStateView<N, Real> view;
};

/// @brief A value that is the same on every rank, such as the time, named in the snapshot.
template <class Real> struct ScalarField {
  /// @brief Name of the field.
  std::string name;
  /// @brief The value.
  Real value;
};

/// @brief The named fields of one snapshot. Replaces the Python mapping of names to tensors.
template <int N, class Real> struct Snapshot {
  /// @brief Fields on the block's cells.
  std::vector<BlockField<N, Real>> blocks;
  /// @brief Values that are the same on every rank.
  std::vector<ScalarField<Real>> scalars;
};

/// @brief Destination of snapshots taken at the simulated times `start + k * interval`. The
/// shared part of the Python `Output` ABC.
///
/// Frame `k` is the snapshot at `time(k)`. The grid, written once, holds the fields that do
/// not change in time.
class OutputBase {
public:
  /// @brief Simulated time between frames.
  [[nodiscard]] double interval() const { return interval_; }

  /// @brief Time of frame 0.
  [[nodiscard]] double start() const { return start_; }

  /// @brief Simulated time of `frame`.
  [[nodiscard]] double time(int frame) const { return start_ + (frame * interval_); }

protected:
  /// @param interval Simulated time between frames, positive.
  /// @param start Time of frame 0.
  /// @throws std::invalid_argument if `interval` is not positive.
  OutputBase(double interval, double start) : interval_(interval), start_(start) {
    if (!(interval > 0)) {
      throw std::invalid_argument("the output interval must be positive");
    }
  }

private:
  double interval_;
  double start_;
};

namespace detail {

/// RAII owner of an open `MPI_File`.
class MpiFile final {
public:
  MpiFile(MPI_Comm comm, const std::string &path) {
    MPI_File_open(comm, path.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &handle_);
  }
  MpiFile(const MpiFile &) = delete;
  MpiFile(MpiFile &&) = delete;
  MpiFile &operator=(const MpiFile &) = delete;
  MpiFile &operator=(MpiFile &&) = delete;
  ~MpiFile() { MPI_File_close(&handle_); }

  [[nodiscard]] MPI_File get() const { return handle_; }

private:
  MPI_File handle_ = MPI_FILE_NULL;
};

/// RAII owner of a committed `MPI_Datatype`: one block's place in a global C-order array.
class MpiSubarray final {
public:
  MpiSubarray(const std::vector<int> &sizes, const std::vector<int> &subsizes,
              const std::vector<int> &starts, MPI_Datatype element) {
    MPI_Type_create_subarray(static_cast<int>(sizes.size()), sizes.data(), subsizes.data(),
                             starts.data(), MPI_ORDER_C, element, &handle_);
    MPI_Type_commit(&handle_);
  }
  MpiSubarray(const MpiSubarray &) = delete;
  MpiSubarray(MpiSubarray &&) = delete;
  MpiSubarray &operator=(const MpiSubarray &) = delete;
  MpiSubarray &operator=(MpiSubarray &&) = delete;
  ~MpiSubarray() { MPI_Type_free(&handle_); }

  [[nodiscard]] MPI_Datatype get() const { return handle_; }

private:
  MPI_Datatype handle_ = MPI_DATATYPE_NULL;
};

/// The numpy name of `Real`.
template <class Real> constexpr const char *dtype_name() {
  static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>);
  return std::is_same_v<Real, float> ? "float32" : "float64";
}

} // namespace detail

/// @brief MPI-IO snapshots, one directory per frame. Mirrors the Python `Checkpoints`.
///
/// The grid goes to `directory/grid` and frame `k` to `directory/frame_<k>`, with `k`
/// zero-padded to five digits. In a snapshot directory, each block field is one raw
/// C-order file `<name>.bin` of the global array, to which every rank writes its own block
/// with `MPI_File_write_all` through a subarray type placed by `MeshBase::placement`. Rank 0
/// writes each scalar to its own `.bin` and lists every field in `metadata.json`, with its
/// file, numpy dtype and global shape. Writes are collective over the runtime's
/// communicator and synchronous: every file is complete on return, on every rank.
class Checkpoints final : public OutputBase {
public:
  /// @param runtime Supplies the communicator and this process's rank.
  /// @param directory Where the snapshots go. It is created if missing.
  /// @param interval Simulated time between frames, positive.
  /// @param start Time of frame 0.
  /// @throws std::invalid_argument if `interval` is not positive.
  Checkpoints(const Runtime &runtime, std::filesystem::path directory, double interval,
              double start = 0.0)
      : OutputBase(interval, start), directory_(std::move(directory)), comm_(runtime.comm()),
        rank_(runtime.rank()) {}

  /// @brief Where the snapshots go.
  [[nodiscard]] const std::filesystem::path &directory() const { return directory_; }

  /// @brief Write the fields that do not change in time to `directory/grid`.
  /// @param mesh This rank's block.
  /// @param fields Fields on the block's cells, such as coordinates and static fields.
  template <Mesh M, class Real>
  void write_grid(const M &mesh, const Snapshot<M::ndim, Real> &fields) const {
    save(directory_ / "grid", mesh, fields);
  }

  /// @brief Write one snapshot to `directory/frame_<frame>`.
  /// @param frame Index of the snapshot.
  /// @param mesh This rank's block.
  /// @param fields Fields on the block's cells, and values the same on every rank such as
  /// the time.
  template <Mesh M, class Real>
  void write_frame(int frame, const M &mesh, const Snapshot<M::ndim, Real> &fields) const {
    std::ostringstream name;
    name << "frame_" << std::setw(5) << std::setfill('0') << frame;
    save(directory_ / name.str(), mesh, fields);
  }

private:
  /// Writes `fields` collectively to the snapshot directory `path`.
  template <Mesh M, class Real>
  void save(const std::filesystem::path &path, const M &mesh,
            const Snapshot<M::ndim, Real> &fields) const {
    if (rank_ == 0) {
      std::filesystem::create_directories(path);
    }
    MPI_Barrier(comm_);
    std::ostringstream metadata;
    metadata << R"({"fields": {)";
    const char *separator = "";
    for (const auto &field : fields.blocks) {
      const auto [shape, offset] = mesh.placement(static_cast<int>(field.view.extent(0)));
      write_block(path / (field.name + ".bin"), field.view, shape, offset);
      metadata << separator << entry<Real>(field.name, {shape.begin(), shape.end()});
      separator = ", ";
    }
    for (const auto &field : fields.scalars) {
      if (rank_ == 0) {
        write_scalar(path / (field.name + ".bin"), field.value);
      }
      metadata << separator << entry<Real>(field.name, {});
      separator = ", ";
    }
    metadata << "}}\n";
    if (rank_ == 0) {
      std::ofstream(path / "metadata.json") << metadata.str();
    }
    // The snapshot is complete on every rank when the write returns.
    MPI_Barrier(comm_);
  }

  /// Writes this rank's block of one field into the global array in `file`.
  template <class View, std::size_t Rank>
  void write_block(const std::filesystem::path &file, const View &view,
                   const std::array<int, Rank> &shape, const std::array<int, Rank> &offset) const {
    using Real = typename View::non_const_value_type;
    const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    std::vector<int> subsizes(Rank);
    for (std::size_t k = 0; k < Rank; ++k) {
      subsizes[k] = static_cast<int>(host.extent(k));
    }
    MPI_Datatype element = mpi_datatype<Real>();
    const detail::MpiSubarray block({shape.begin(), shape.end()}, subsizes,
                                    {offset.begin(), offset.end()}, element);
    const detail::MpiFile out(comm_, file.string());
    // Truncate what an earlier run left in the file.
    MPI_File_set_size(out.get(), 0);
    MPI_File_set_view(out.get(), 0, element, block.get(), "native", MPI_INFO_NULL);
    MPI_File_write_all(out.get(), host.data(), static_cast<int>(host.size()), element,
                       MPI_STATUS_IGNORE);
  }

  /// Writes one value, from this process alone.
  template <class Real> static void write_scalar(const std::filesystem::path &file, Real value) {
    const detail::MpiFile out(MPI_COMM_SELF, file.string());
    MPI_File_set_size(out.get(), 0);
    MPI_File_write(out.get(), &value, 1, mpi_datatype<Real>(), MPI_STATUS_IGNORE);
  }

  /// One field's entry in `metadata.json`.
  template <class Real>
  static std::string entry(const std::string &name, const std::vector<int> &shape) {
    std::ostringstream text;
    text << '"' << name << R"(": {"file": ")" << name << R"(.bin", "dtype": ")"
         << detail::dtype_name<Real>() << R"(", "shape": [)";
    for (std::size_t k = 0; k < shape.size(); ++k) {
      text << (k == 0 ? "" : ", ") << shape[k];
    }
    text << "]}";
    return text.str();
  }

  std::filesystem::path directory_;
  MPI_Comm comm_;
  int rank_;
};

/// @brief Destination of snapshots at fixed simulated-time intervals. Mirrors the Python
/// `Output` ABC.
template <class O>
concept Output =
    std::derived_from<O, OutputBase> &&
    requires(const O &o, const CartesianMesh<1> &mesh, const Snapshot<1, float> &fields, int k) {
      o.write_grid(mesh, fields);
      o.write_frame(k, mesh, fields);
    };

static_assert(Output<Checkpoints>);

} // namespace fvkokkos
