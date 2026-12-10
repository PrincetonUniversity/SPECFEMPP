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

inline void fill_solid_point(const RadialProfile &profile, int point,
                             const vector_type &position, double radius,
                             const auto &vector, const auto &tensor) {
  // Use the linear central field rather than Globe's 100 m radius clamp.
  constexpr double center_threshold_m = 100.0;
  const auto &radial = profile.radial;
  if (radius < center_threshold_m) {
    const double center_weight = radial.center_density * radial.center_gradient;
    for (int component = 0; component < 3; ++component) {
      vector(point, component) = center_weight * position[component];
      tensor(point, component) = center_weight;
      tensor(point, component + 3) = 0.0;
    }
    return;
  }

  const auto direction = radial_direction(position, radius);
  const int sample = profile.table_sample(radius, direction[2]);
  const double rho = radial.density[sample];
  const double minus_gravity = radial.minus_gravity[sample];
  const double minus_gravity_derivative = radial.minus_deriv_gravity[sample];
  const double g_over_r = minus_gravity / radius;
  const double slope = minus_gravity_derivative - g_over_r;
  for (int component = 0; component < 3; ++component) {
    vector(point, component) = rho * minus_gravity * direction[component];
    tensor(point, component) =
        rho * (g_over_r + slope * direction[component] * direction[component]);
  }
  tensor(point, 3) = rho * slope * direction[0] * direction[1];
  tensor(point, 4) = rho * slope * direction[0] * direction[2];
  tensor(point, 5) = rho * slope * direction[1] * direction[2];
}

inline void fill_fluid_point(const RadialProfile &profile, int point,
                             const vector_type &position, double radius,
                             const auto &vector, const auto &scalar) {
  const auto direction = radial_direction(position, radius);
  const int sample = profile.table_sample(radius, direction[2]);
  const double factor = profile.radial.minus_rho_g_over_kappa_fluid[sample];
  for (int component = 0; component < 3; ++component) {
    vector(point, component) = factor * direction[component];
  }
  if (scalar.extent(0) != 0) {
    scalar(point) = factor;
  }
}

/**
 * @brief Throw if the reference density jumps inside the outer core.
 *
 * The fluid Cowling terms assume a smooth, neutrally stratified fluid.
 *
 * @param radial Gravity tables in SI units.
 * @param planet_radius Planet radius in m (for the error message).
 * @throws std::runtime_error if adjacent fluid samples differ by more than
 * 0.1%, or if the table has no outer-core span.
 */
void check_smooth_fluid_density(
    const specfem::globe::ModelEvaluator::GravityTables &radial,
    double planet_radius);

} // namespace specfem::assembly::gravity_impl
