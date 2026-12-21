/// @file
/// @brief Test helpers that read files written by the output.
#pragma once

#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <vector>

namespace fvkokkos::testing {

/// The whole contents of `file`.
inline std::string text(const std::filesystem::path &file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// The floats stored raw in `file`.
inline std::vector<float> floats(const std::filesystem::path &file) {
  const std::string bytes = text(file);
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  return values;
}

} // namespace fvkokkos::testing
