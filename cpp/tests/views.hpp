/// @file
/// @brief Test helpers that move View contents to and from host vectors, x fastest.
#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "fvkokkos/runtime.hpp"

namespace fvkokkos::testing {

/// Contiguous device copy of a View, which may be a strided subview.
template <class View, std::size_t... K> auto contiguous(const View &v, std::index_sequence<K...>) {
  using Contiguous =
      Kokkos::View<typename View::non_const_data_type, Kokkos::LayoutRight, MemorySpace>;
  Contiguous c("contiguous", v.extent(K)...);
  Kokkos::deep_copy(c, v);
  return c;
}

/// Host copy of a View's values, x fastest, whether or not the View is a strided subview.
template <class View> std::vector<typename View::non_const_value_type> values(const View &v) {
  const auto h = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, contiguous(v, std::make_index_sequence<View::rank()>{}));
  return {h.data(), h.data() + h.size()};
}

/// Host copy of an optional View's values, such as a halo, empty if the View is.
template <class View>
std::optional<std::vector<typename View::non_const_value_type>>
values(const std::optional<View> &v) {
  if (!v) {
    return std::nullopt;
  }
  return values(*v);
}

/// The values of a `Kokkos::Array`, such as one point's state.
template <class T, std::size_t N> std::vector<T> values(const Kokkos::Array<T, N> &a) {
  return {a.data(), a.data() + N};
}

/// `v` filled with `literal`, x fastest.
template <class View>
View filled(View v, const std::vector<typename View::non_const_value_type> &literal) {
  auto h = Kokkos::create_mirror_view(v);
  std::copy(literal.begin(), literal.end(), h.data());
  Kokkos::deep_copy(v, h);
  return v;
}

} // namespace fvkokkos::testing
