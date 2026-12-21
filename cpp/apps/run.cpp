/// @file
/// @brief Run a 2D circular shallow-water dam break and time the time loop. Mirrors `run.py`.
///
/// Serial:       build/release/apps/run
/// Distributed:  mpiexec -n 4 build/release/apps/run
/// With output:  build/release/apps/run --output out --output-interval 0.01
#include <array>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/initial.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/output.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/simulation.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "fvkokkos/time.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char *usage =
    R"(usage: run [-h] [--n N] [--t-end T_END] [--warmup WARMUP] [--steps STEPS]
           [--profile] [--float64] [--output OUTPUT] [--output-interval OUTPUT_INTERVAL]

Run a 2D circular shallow-water dam break and time the time loop.

options:
  -h, --help            show this help message and exit
  --n N                 cells per direction
  --t-end T_END         end time of the run
  --warmup WARMUP       untimed steps before timing
  --steps STEPS         timed steps
  --profile             break the step into regions
  --float64             use double precision
  --output OUTPUT       snapshot directory; none: off
  --output-interval OUTPUT_INTERVAL
                        time between snapshots; t_end/10
)";

/// The command-line options of `run.py`.
struct Options {
  int n = 256;
  double t_end = 0.1;
  int warmup = 5;
  int steps = 50;
  bool profile = false;
  bool float64 = false;
  std::optional<std::filesystem::path> output;
  std::optional<double> output_interval;
  bool help = false;
};

/// Parses `--name value`, `--name=value` and the flags; throws on anything else.
Options parse(int argc, char **argv) {
  Options options;
  const std::vector<std::string_view> args(argv + 1, argv + argc);
  for (std::size_t k = 0; k < args.size(); ++k) {
    std::string_view name = args[k];
    std::optional<std::string> inline_value;
    if (const auto equals = name.find('='); equals != std::string_view::npos) {
      inline_value = std::string(name.substr(equals + 1));
      name = name.substr(0, equals);
    }
    const auto value = [&]() -> std::string {
      if (inline_value) {
        return *inline_value;
      }
      if (k + 1 >= args.size()) {
        throw std::invalid_argument("argument " + std::string(name) + ": expected one argument");
      }
      return std::string(args[++k]);
    };
    if (name == "-h" || name == "--help") {
      options.help = true;
    } else if (name == "--n") {
      options.n = std::stoi(value());
    } else if (name == "--t-end") {
      options.t_end = std::stod(value());
    } else if (name == "--warmup") {
      options.warmup = std::stoi(value());
    } else if (name == "--steps") {
      options.steps = std::stoi(value());
    } else if (name == "--profile") {
      options.profile = true;
    } else if (name == "--float64") {
      options.float64 = true;
    } else if (name == "--output") {
      options.output = value();
    } else if (name == "--output-interval") {
      options.output_interval = std::stod(value());
    } else {
      throw std::invalid_argument("unrecognized arguments: " + std::string(args[k]));
    }
  }
  return options;
}

/// Wall time per profiling region of this process, filled by the Kokkos Tools callbacks.
struct RegionTimes {
  std::map<std::string, double> totals;
  std::vector<std::pair<std::string, Clock::time_point>> open;
};

RegionTimes &region_times() {
  static RegionTimes times;
  return times;
}

// Kernel launches may be asynchronous on a GPU; fence so the clock sees the compute.
void push_region(const char *name) {
  Kokkos::fence("run::push_region");
  region_times().open.emplace_back(name, Clock::now());
}

void pop_region() {
  Kokkos::fence("run::pop_region");
  auto &times = region_times();
  const auto [name, start] = times.open.back();
  times.open.pop_back();
  times.totals[name] += std::chrono::duration<double>(Clock::now() - start).count();
}

/// `value` in fixed notation with `precision` digits, right-aligned in `width` columns.
std::string fixed(double value, int width, int precision) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(precision) << std::setw(width) << value;
  return text.str();
}

/// `text` left-aligned in `width` columns.
std::string left(const std::string &text, int width) {
  std::ostringstream padded;
  padded << std::left << std::setw(width) << text;
  return padded.str();
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

/// Time the communication and the core of each step, per rank, as `run.py --profile` does.
///
/// The halo exchange is split into posting the messages and waiting for them; the wait
/// includes any skew between ranks.
template <class Sim, class Sync>
void profile_regions(Sim &simulation, const fvkokkos::Runtime &runtime, int steps,
                     const Sync &sync) {
  // Library region name and report label, in report order.
  const std::array<std::pair<const char *, const char *>, 4> regions{{
      {"fvkokkos::halo_post", "halo post"},
      {"fvkokkos::halo_wait", "halo wait"},
      {"fvkokkos::max", "dt reduction"},
      {"fvkokkos::tendency", "tendency"},
  }};
  region_times() = {};
  Kokkos::Tools::Experimental::set_push_region_callback(push_region);
  Kokkos::Tools::Experimental::set_pop_region_callback(pop_region);
  sync();
  const auto start = Clock::now();
  for (int k = 0; k < steps; ++k) {
    simulation.step();
  }
  sync();
  const double total = seconds_since(start);
  Kokkos::Tools::Experimental::set_push_region_callback(nullptr);
  Kokkos::Tools::Experimental::set_pop_region_callback(nullptr);

  // Per-step milliseconds of each region, averaged over ranks and for the slowest rank.
  std::vector<double> local{total};
  double regions_total = 0;
  for (const auto &[name, label] : regions) {
    local.push_back(region_times().totals[name]);
    regions_total += local.back();
  }
  local.push_back(total - regions_total);
  for (double &value : local) {
    value *= 1e3 / steps;
  }
  std::vector<double> mean(local.size());
  std::vector<double> worst(local.size());
  const int count = static_cast<int>(local.size());
  MPI_Allreduce(local.data(), mean.data(), count, MPI_DOUBLE, MPI_SUM, runtime.comm());
  MPI_Allreduce(local.data(), worst.data(), count, MPI_DOUBLE, MPI_MAX, runtime.comm());
  for (double &value : mean) {
    value /= runtime.world_size();
  }
  if (runtime.rank() == 0) {
    std::vector<std::string> labels{"step"};
    for (const auto &[name, label] : regions) {
      labels.emplace_back(label);
    }
    labels.emplace_back("other");
    std::cout << left("region", 14) << std::right << std::setw(10) << "mean ms" << std::setw(10)
              << "max ms" << std::setw(11) << "% of step" << '\n';
    for (std::size_t k = 0; k < labels.size(); ++k) {
      std::cout << left(labels[k], 14) << fixed(mean[k], 10, 3) << fixed(worst[k], 10, 3)
                << fixed(100 * mean[k] / mean[0], 10, 1) << "%\n";
    }
  }
}

/// The run of `run.py`, with this rank's decomposition of the domain.
template <class Real, class Dc>
void run(const fvkokkos::Runtime &runtime, const Options &args,
         const fvkokkos::CartesianMesh<2> &mesh, const Dc &decomposition) {
  using System = fvkokkos::ShallowWater<2, Real>;
  const auto sync = [&] {
    Kokkos::fence("run::sync");
    MPI_Barrier(runtime.comm());
  };
  const auto make = [&](std::optional<fvkokkos::Checkpoints> output = {}) {
    return fvkokkos::create_simulation(
        decomposition, System(), fvkokkos::MUSCL<>{}, fvkokkos::Rusanov{},
        fvkokkos::Boundaries<System>::uniform(fvkokkos::Reflective{}, mesh), fvkokkos::SSPRK2{},
        fvkokkos::RadialDamBreak<2>({0.5, 0.5}, 0.2, 2.0, 1.0), 0.4, 0.0, std::move(output));
  };

  auto simulation = make();

  // Timing: warm-up, then fixed-count steps.
  sync();
  auto start = Clock::now();
  for (int k = 0; k < args.warmup; ++k) {
    simulation.step();
  }
  sync();
  const double warmup = seconds_since(start);
  start = Clock::now();
  for (int k = 0; k < args.steps; ++k) {
    simulation.step();
  }
  sync();
  const double elapsed = seconds_since(start);

  if (args.profile) {
    profile_regions(simulation, runtime, args.steps, sync);
  }

  // A fresh run to the end time, for the physics result, the step count and the output.
  std::optional<fvkokkos::Checkpoints> output;
  if (args.output) {
    output.emplace(runtime, *args.output, args.output_interval.value_or(args.t_end / 10));
  }
  auto final_run = make(std::move(output));
  const int steps = final_run.advance(args.t_end);
  sync();

  if (runtime.rank() == 0) {
    const double n = args.n;
    const double rate = n * n * args.steps / elapsed / 1e6;
    std::cout << "ranks=" << runtime.world_size() << " device=" << fvkokkos::ExecutionSpace::name()
              << " dtype=" << (args.float64 ? "float64" : "float32") << " grid=" << args.n << 'x'
              << args.n << '\n';
    std::cout << "warm-up of " << args.warmup << " steps: " << fixed(warmup, 0, 2) << " s\n";
    std::cout << fixed(elapsed / args.steps * 1e3, 0, 2) << " ms/step, " << fixed(rate, 0, 1)
              << " Mcell-updates/s\n";
    std::cout << "advanced to t=" << fixed(static_cast<double>(final_run.t()), 0, 4) << " in "
              << steps << " steps\n";
  }
}

/// Dispatches the serial or Cartesian decomposition, a runtime choice, to a type.
template <class Real> void run(const fvkokkos::Runtime &runtime, const Options &args) {
  const int n = args.n;
  const auto mesh =
      fvkokkos::CartesianMesh<2>::whole({n, n}, {1.0 / n, 1.0 / n}, {0.0, 0.0}, {false, false});
  if (runtime.world_size() == 1) {
    run<Real>(runtime, args, mesh, fvkokkos::SerialDecomposition<2, Real>(mesh));
  } else {
    run<Real>(runtime, args, mesh,
              fvkokkos::CartesianDecomposition<2, Real>::create(runtime, mesh));
  }
}

} // namespace

int main(int argc, char *argv[]) {
  const fvkokkos::Runtime runtime(argc, argv);
  try {
    const Options args = parse(argc, argv);
    if (args.help) {
      if (runtime.rank() == 0) {
        std::cout << usage;
      }
      return 0;
    }
    if (args.float64) {
      run<double>(runtime, args);
    } else {
      run<float>(runtime, args);
    }
  } catch (const std::exception &error) {
    if (runtime.rank() == 0) {
      std::cerr << "run: error: " << error.what() << '\n';
    }
    return 2;
  }
  return 0;
}
