/// @file
/// @brief Physical systems: the conservation laws the solver integrates.
#pragma once

#include <array>
#include <concepts>

#include <Kokkos_Core.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"

namespace fvkokkos {

/// @brief Fields that the system needs and that do not change in time, such as bathymetry.
/// Mirrors the Python `StaticFields`.
///
/// Each field is known on the block's own cells and faces only. `Fields` is the system's
/// struct of named Views, each with extents (*spatial); `at(i)` gathers their values at one
/// point, `row(start)[i]` does so along a row, and `for_each_named(f)` calls `f(name, view)` for
/// each field.
///
/// @tparam Fields The system's named static fields.
/// @tparam N Number of spatial dimensions.
template <class Fields, int N> struct StaticFields {
  /// @brief Fields at the cell centers.
  Fields cells;
  /// @brief `faces[d]` holds the fields at the faces normal to direction `d`, which number
  /// `n + 1` along `d`.
  std::array<Fields, N> faces;
};

/// @brief Hyperbolic conservation law `dU/dt + sum_d dF_d(U)/dx_d = S`. Mirrors the Python
/// `System` ABC.
///
/// A system defines the conservative and primitive variables, the physical flux and its
/// fastest wave speed in each direction, and a source term. It is immutable static
/// configuration, captured by value in kernels. Its pointwise members act on one `State`
/// of `nvar` values, so the same call works on cells and on faces. Members templated on a
/// direction are checked at `D = 0`.
template <class S>
concept System =
    requires {
      { S::ndim } -> std::convertible_to<int>;
      { S::nvar } -> std::convertible_to<int>;
      typename S::RealType;
      typename S::State;
      typename S::StaticPoint;
      typename S::Fields;
      typename S::StaticFields;
    } && std::same_as<typename S::State, Kokkos::Array<typename S::RealType, S::nvar>> &&
    std::same_as<typename S::StaticFields, StaticFields<typename S::Fields, S::ndim>> &&
    requires(const S &s, const typename S::State &U, const typename S::StaticPoint &p,
             const typename S::Fields &fields, const Index<S::ndim> &i, typename S::RealType dx,
             int var, const CartesianMesh<S::ndim> &mesh) {
      { s.to_primitive(U, p) } -> std::same_as<typename S::State>;
      { s.to_conservative(U, p) } -> std::same_as<typename S::State>;
      { s.template flux<0>(U) } -> std::same_as<typename S::State>;
      { s.template max_wave_speed<0>(U) } -> std::same_as<typename S::RealType>;
      { S::template reflection_sign<0>(var) } -> std::same_as<typename S::RealType>;
      { s.template source<0>(U, U, p, p, dx) } -> std::same_as<typename S::State>;
      { fields.at(i) } -> std::same_as<typename S::StaticPoint>;
      { fields.row(i)[var] } -> std::same_as<typename S::StaticPoint>;
      { s.static_fields(mesh) } -> std::same_as<typename S::StaticFields>;
    };

} // namespace fvkokkos
