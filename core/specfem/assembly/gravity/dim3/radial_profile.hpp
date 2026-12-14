#pragma once

#include "specfem/globe/model_evaluator.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace specfem::assembly::gravity_impl {

using vector_type = std::array<double, 3>;

struct RadialProfile {
  const specfem::globe::ModelEvaluator::GravityTables &radial;
  double planet_radius;
  const specfem::globe::ModelEvaluator::EllipticitySpline *spline;

  double spherical_radius(double radius, double cos_theta) const {
    if (!spline) {
      return radius;
    }
    // Same cubic and endpoint extrapolation as Globe's
    // revert_ellipticity_rtheta.
    const auto &radii = spline->radii;
    const auto upper =
        std::upper_bound(radii.begin() + 1, radii.end() - 1, radius);
    const auto upper_index = upper - radii.begin();
    const auto lower_index = upper_index - 1;
    const double width = radii[upper_index] - radii[lower_index];
    const double lower_weight = (radii[upper_index] - radius) / width;
    const double upper_weight = (radius - radii[lower_index]) / width;
    const double ell =
        lower_weight * spline->values[lower_index] +
        upper_weight * spline->values[upper_index] +
        ((lower_weight * lower_weight * lower_weight - lower_weight) *
             spline->second_derivatives[lower_index] +
         (upper_weight * upper_weight * upper_weight - upper_weight) *
             spline->second_derivatives[upper_index]) *
            (width * width) / 6.0;
    const double p20 = 0.5 * (3.0 * cos_theta * cos_theta - 1.0);
    return radius / (1.0 - (2.0 / 3.0) * ell * p20);
  }

  int table_sample(double radius, double cos_theta) const {
    const double r_table = spherical_radius(radius, cos_theta);
    const int table_size = static_cast<int>(radial.density.size());
    // Globe uses one-based NINT, then clamps to [1, NRAD_GRAVITY].
    return std::clamp(std::lround(r_table / planet_radius / radial.range_max *
                                  table_size),
                      1L, static_cast<long>(table_size)) -
           1;
  }
};

inline vector_type radial_direction(const vector_type &position,
                                    double radius) {
  if (radius == 0.0) {
    return {};
  }
  return { position[0] / radius, position[1] / radius, position[2] / radius };
}

/**
 * @brief Radial coefficients of the solid gravity terms at a point.
 *
 * With position \f$ \mathbf{x} \f$, \f$ \rho\mathbf{g} = b\,\mathbf{x} \f$
 * and \f$ \rho\nabla\mathbf{g} = b\,\mathbf{I} + d\,\mathbf{x}\mathbf{x}^T
 * \f$, with \f$ b = \rho g/r \f$ and \f$ d = \rho (g' - g/r)/r^2 \f$.
 * Below 100 m the linear central field is used rather than Globe's 100 m
 * radius clamp: @c b is constant and @c d is zero.
 *
 * @param profile Radial tables.
 * @param position Cartesian position, m.
 * @return {b, d}.
 */
inline std::array<double, 2>
solid_radial_coefficients(const RadialProfile &profile,
                          const vector_type &position) {
  constexpr double center_threshold_m = 100.0;
  const auto &radial = profile.radial;
  const double radius = std::hypot(position[0], position[1], position[2]);
  if (radius < center_threshold_m) {
    return { radial.center_density * radial.center_gradient, 0.0 };
  }
  const auto direction = radial_direction(position, radius);
  const int sample = profile.table_sample(radius, direction[2]);
  const double rho = radial.density[sample];
  const double g_over_r = radial.minus_gravity[sample] / radius;
  const double slope = radial.minus_deriv_gravity[sample] - g_over_r;
  return { rho * g_over_r, rho * slope / (radius * radius) };
}

/**
 * @brief Radial coefficient of the fluid gravity vector at a point.
 *
 * The fluid gravity vector is the returned value times the position.
 *
 * @param profile Radial tables.
 * @param position Cartesian position, m (non-zero in the fluid).
 * @return \f$ -\rho g/(\kappa r) \f$, 1/m^2.
 */
inline std::array<double, 1>
fluid_radial_coefficient(const RadialProfile &profile,
                         const vector_type &position) {
  const double radius = std::hypot(position[0], position[1], position[2]);
  const auto direction = radial_direction(position, radius);
  const int sample = profile.table_sample(radius, direction[2]);
  return { profile.radial.minus_rho_g_over_kappa_fluid[sample] / radius };
}

/**
 * @brief Throw if the reference density jumps inside the outer core.
 *
 * The fluid Cowling terms assume a smooth, neutrally stratified fluid.
 *
 * @param radial Gravity tables in SI units.
 * @param planet_radius Planet radius in m.
 * @throws std::runtime_error if adjacent fluid samples differ by more than
 * 0.1%, or if the table carries no valid outer-core radii.
 */
void check_smooth_fluid_density(
    const specfem::globe::ModelEvaluator::GravityTables &radial,
    double planet_radius);

} // namespace specfem::assembly::gravity_impl
