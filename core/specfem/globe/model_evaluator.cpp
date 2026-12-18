#include "specfem/globe/model_evaluator.hpp"

#include "globe_model_evaluator.h"
#include "specfem/mpi.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace specfem::globe::evaluator_impl {

constexpr int status_ok = 0;
constexpr int status_already_initialized = 1;
constexpr int status_not_initialized = 2;
constexpr int status_unsupported_model = 3;
constexpr int status_imain_open_failed = 4;
constexpr int status_bad_argument = 5;
constexpr int status_unsupported_planet = 6;
constexpr int status_fluid_range_invalid = 7;
constexpr std::size_t model_code_count = 5;
constexpr std::size_t model_flag_count = 16;

// Every catalog call is serialized because upstream model routines retain
// module and SAVE scratch state and are not reentrant. Recursive locking lets
// construction use the same guarded public accessors for its cross-checks.
std::recursive_mutex catalog_mutex;

std::string describe_status(const int status) {
  switch (status) {
  case status_ok:
    return "success";
  case status_already_initialized:
    return "the globe model catalog is already configured; only one "
           "specfem::globe::ModelEvaluator may own its Fortran module state";
  case status_not_initialized:
    return "the globe model catalog has not been configured";
  case status_unsupported_model:
    return "this model requires per-GLL indexing into the mesher's own "
           "discretization and cannot be evaluated from position alone";
  case status_imain_open_failed:
    return "could not open the log file for the globe model catalog";
  case status_bad_argument:
    return "the globe model catalog rejected an argument as out of range";
  case status_unsupported_planet:
    return "the configured planet has no reference model for this query";
  case status_fluid_range_invalid:
    return "the outer-core sample range of the gravity table is empty or "
           "outside the table";
  default:
    return "unrecognized status code " + std::to_string(status);
  }
}

void require_ok(const int status, const std::string &operation) {
  if (status != status_ok) {
    throw std::runtime_error("specfem::globe::ModelEvaluator::" + operation +
                             ": " + describe_status(status));
  }
}

bool is_data_independent_model(const ModelConfig &config) {
  std::string model_name = config.model_name;
  std::transform(model_name.begin(), model_name.end(), model_name.begin(),
                 [](const unsigned char value) {
                   return static_cast<char>(std::tolower(value));
                 });
  // Bare analytic Sohl models read no DATA/ files.
  if (!config.topography &&
      (model_name == "1d_sohl" || model_name == "1d_sohl_b")) {
    return true;
  }
  const auto option = model_name.find_first_of("+, ");
  if (option != std::string::npos) {
    model_name.resize(option);
  }
  // ACM selects full stiffness storage for the same analytic 1-D model;
  // it does not introduce an external model-data dependency.
  if (model_name.ends_with("_acm")) {
    model_name.resize(model_name.size() - 4);
  }
  return model_name == "prem" || model_name == "1d_isotropic_prem" ||
         model_name == "1d_transversely_isotropic_prem" ||
         model_name == "1d_isotropic_prem2" ||
         model_name == "1d_transversely_isotropic_prem2";
}

void preflight_model_data(const ModelConfig &config) {
  if (is_data_independent_model(config)) {
    return;
  }
  const std::filesystem::path expected =
      std::filesystem::current_path() / "DATA";
  if (!std::filesystem::is_directory(expected)) {
    throw std::runtime_error(
        "specfem::globe::ModelEvaluator: model '" + config.model_name +
        "' may require runtime model files, but the expected DATA/ directory "
        "does not exist at '" +
        expected.string() +
        "'; run SPECFEM++ from a globe model directory containing DATA/");
  }
}

void check_model_config(const std::vector<int> &catalog_codes,
                        const std::vector<bool> &catalog_flags) {
  if (catalog_codes.empty() && catalog_flags.empty()) {
    return;
  }
  if (catalog_codes.size() != model_code_count ||
      catalog_flags.size() != model_flag_count) {
    throw std::invalid_argument(
        "Globe database model verification must contain exactly 5 codes and "
        "16 flags");
  }

  std::array<int, model_code_count> codes{};
  std::array<int, model_flag_count> flags{};
  const int status = globe_evaluator_model_config(codes.data(), flags.data());
  require_ok(status, "check_model_config");

  if (!std::equal(codes.begin(), codes.end(), catalog_codes.begin()) ||
      !std::equal(flags.begin(), flags.end(), catalog_flags.begin())) {
    throw std::runtime_error(
        "Globe database model verification disagrees with the model catalog "
        "linked into SPECFEM++; regenerate the database and executable from "
        "matching SPECFEM3D_GLOBE sources");
  }
}
} // namespace specfem::globe::evaluator_impl

std::atomic_bool specfem::globe::ModelEvaluator::is_active_ = false;

specfem::globe::ModelEvaluator::Dimensions
specfem::globe::ModelEvaluator::dimensions() {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  Dimensions result;
  globe_evaluator_dims(&result.ngllx, &result.nglly, &result.ngllz,
                       &result.n_sls);
  return result;
}

bool specfem::globe::ModelEvaluator::is_active() noexcept {
  return is_active_.load();
}

specfem::globe::ModelEvaluator::Scales
specfem::globe::ModelEvaluator::query_scales() {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  Scales result;
  const int status =
      globe_evaluator_scales(&result.length, &result.density, &result.velocity);
  specfem::globe::evaluator_impl::require_ok(status, "query_scales");
  return result;
}

specfem::globe::ModelEvaluator::ModelEvaluator(
    const specfem::globe::ModelConfig &config, const std::string &log_path) {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  if (is_active_.load()) {
    throw std::runtime_error(
        "specfem::globe::ModelEvaluator: " +
        specfem::globe::evaluator_impl::describe_status(
            specfem::globe::evaluator_impl::status_already_initialized));
  }

  config.validate();
  specfem::globe::evaluator_impl::preflight_model_data(config);
  planet_ = specfem::globe::planet_from_type(config.planet_type);
  model_name_ = config.model_name;

#ifdef SPECFEM_ENABLE_MPI
  const int comm_f =
      static_cast<int>(MPI_Comm_c2f(specfem::MPI::communicator()));
#else
  constexpr int comm_f = 0;
#endif

  const int status = globe_evaluator_init(
      config.model_name.data(), static_cast<int>(config.model_name.size()),
      log_path.data(), static_cast<int>(log_path.size()), config.planet_type,
      config.nchunks, config.nex_xi, config.nex_eta, config.ellipticity ? 1 : 0,
      config.topography ? 1 : 0, config.oceans ? 1 : 0,
      config.attenuation ? 1 : 0, config.gravity ? 1 : 0,
      config.rotation ? 1 : 0, config.min_attenuation_period,
      config.max_attenuation_period, comm_f);

  if (status != specfem::globe::evaluator_impl::status_ok) {
    throw std::runtime_error(
        "specfem::globe::ModelEvaluator: failed to configure model '" +
        config.model_name +
        "': " + specfem::globe::evaluator_impl::describe_status(status));
  }

  owns_state_ = true;
  is_active_.store(true);
  try {
    scales_ = query_scales();
    if (!std::isfinite(scales_.length) || scales_.length <= 0.0 ||
        !std::isfinite(scales_.density) || scales_.density <= 0.0 ||
        !std::isfinite(scales_.velocity) || scales_.velocity <= 0.0) {
      throw std::runtime_error(
          "Globe model evaluator returned invalid dimensional scales");
    }
    validate_radii();
  } catch (...) {
    release();
    throw;
  }
}

void specfem::globe::ModelEvaluator::validate_database_constants(
    const specfem::globe::PlanetConstants &planet_constants,
    const std::vector<int> &catalog_codes,
    const std::vector<bool> &catalog_flags) const {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  if (planet_ != planet_constants.planet()) {
    throw std::invalid_argument(
        "specfem::globe::ModelEvaluator: MODEL_CONFIG PLANET_TYPE disagrees "
        "with the supplied PlanetConstants selection");
  }

  constexpr double relative_tolerance = 1.0e-12;
  const auto require_close = [&](const char *name, const double database_value,
                                 const double catalog_value) {
    if (!std::isfinite(catalog_value) ||
        std::abs(database_value - catalog_value) >
            relative_tolerance * std::max(1.0, std::abs(database_value))) {
      std::ostringstream message;
      message << "specfem::globe::ModelEvaluator: database " << name << '='
              << database_value << " disagrees with model catalog value "
              << catalog_value;
      throw std::runtime_error(message.str());
    }
  };
  require_close("R_PLANET", planet_constants.r_planet(), scales_.length);
  require_close("RHOAV", planet_constants.rhoav(), scales_.density);
  specfem::globe::evaluator_impl::check_model_config(catalog_codes,
                                                     catalog_flags);
}

specfem::globe::ModelEvaluator::~ModelEvaluator() { release(); }

specfem::globe::ModelEvaluator::ModelEvaluator(ModelEvaluator &&other) noexcept
    : scales_(other.scales_), model_name_(std::move(other.model_name_)),
      planet_(other.planet_),
      owns_state_(std::exchange(other.owns_state_, false)) {}

specfem::globe::ModelEvaluator &
specfem::globe::ModelEvaluator::operator=(ModelEvaluator &&other) noexcept {
  if (this != &other) {
    release();
    scales_ = other.scales_;
    model_name_ = std::move(other.model_name_);
    planet_ = other.planet_;
    owns_state_ = std::exchange(other.owns_state_, false);
  }
  return *this;
}

void specfem::globe::ModelEvaluator::release() noexcept {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  if (owns_state_) {
    globe_evaluator_finalize();
    owns_state_ = false;
    is_active_.store(false);
  }
}

void specfem::globe::ModelEvaluator::validate_radii() const {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  std::array<double, 9> radii{};
  const int status = globe_evaluator_radii(&radii[0], &radii[1], &radii[2],
                                           &radii[3], &radii[4], &radii[5],
                                           &radii[6], &radii[7], &radii[8]);
  specfem::globe::evaluator_impl::require_ok(status, "validate_radii");

  if (!std::all_of(radii.begin(), radii.end(), [](const double radius) {
        return std::isfinite(radius) && radius > 0.0;
      })) {
    throw std::runtime_error(
        "Globe model evaluator returned invalid discontinuity radii");
  }
  if (!(radii[0] < radii[1] && radii[1] < radii[2] &&
        radii[2] < scales_.length)) {
    std::ostringstream message;
    message << "Invalid globe radius ordering: RICB=" << radii[0]
            << ", RCMB=" << radii[1] << ", RMOHO=" << radii[2]
            << ", R_PLANET=" << scales_.length;
    throw std::runtime_error(message.str());
  }
}

double
specfem::globe::ModelEvaluator::reference_density(const double r_si) const {
  if (!std::isfinite(r_si)) {
    throw std::invalid_argument(
        "specfem::globe::ModelEvaluator::reference_density: radius must be "
        "finite");
  }
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  const double r = scales_.to_catalog_length(r_si);
  double rho = 0.0;
  const int status = globe_evaluator_reference_density(r, &rho);
  if (status == specfem::globe::evaluator_impl::status_unsupported_model) {
    throw std::runtime_error(
        "specfem::globe::ModelEvaluator::reference_density: reference density "
        "is unsupported for model '" +
        model_name_ + "'");
  }
  specfem::globe::evaluator_impl::require_ok(status, "reference_density");
  return scales_.to_si_density(rho);
}

specfem::globe::ModelEvaluator::GravityTables
specfem::globe::ModelEvaluator::gravity_tables() const {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  if (!owns_state_) {
    throw std::logic_error("Gravity tables require an active model evaluator");
  }
  int size = 0;
  globe_evaluator_gravity_size(&size);
  GravityTables result;
  result.minus_gravity.resize(size);
  result.minus_deriv_gravity.resize(size);
  result.density.resize(size);
  result.minus_rho_g_over_kappa_fluid.resize(size);
  const int status = globe_evaluator_gravity_tables_extended(
      size, &result.range_max, &result.minus_g_cmb, &result.minus_g_icb,
      &result.rho_top_oc, &result.rho_bottom_oc, &result.density_r_icb,
      &result.density_r_cmb, result.minus_gravity.data(),
      result.minus_deriv_gravity.data(), result.density.data(),
      result.minus_rho_g_over_kappa_fluid.data());
  if (status == specfem::globe::evaluator_impl::status_unsupported_model) {
    throw std::runtime_error("specfem::globe::ModelEvaluator::gravity_tables: "
                             "gravity tables are unsupported for model '" +
                             model_name_ + "'");
  }
  specfem::globe::evaluator_impl::require_ok(status, "gravity_tables");

  const double velocity_squared = scales_.velocity * scales_.velocity;
  const double acceleration = velocity_squared / scales_.length;
  const double inverse_time_squared = acceleration / scales_.length;
  const double gravity_source_density = reference_density(0.0);
  result.center_gradient = -(4.0 / 3.0) *
                           (gravity_source_density / scales_.density) *
                           inverse_time_squared;
  result.minus_g_cmb *= acceleration;
  result.minus_g_icb *= acceleration;
  result.rho_top_oc *= scales_.density;
  result.rho_bottom_oc *= scales_.density;
  for (int i = 0; i < size; ++i) {
    result.minus_gravity[i] *= acceleration;
    result.minus_deriv_gravity[i] *= inverse_time_squared;
    result.density[i] *= scales_.density;

    result.minus_rho_g_over_kappa_fluid[i] /= scales_.length;
  }
  // Clamp the solid weight to the innermost material sample, not the
  // density integrated by make_gravity (the two differ for Sohl A).
  result.center_density = result.density.front();
  return result;
}

specfem::globe::ModelEvaluator::EllipticitySpline
specfem::globe::ModelEvaluator::ellipticity_spline() const {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  int capacity = 0;
  globe_evaluator_reference_size(&capacity);
  if (capacity <= 0) {
    throw std::runtime_error(
        "specfem::globe::ModelEvaluator::ellipticity_spline: catalog returned "
        "an invalid reference-profile capacity");
  }

  EllipticitySpline result;
  result.radii.resize(static_cast<std::size_t>(capacity));
  result.values.resize(static_cast<std::size_t>(capacity));
  result.second_derivatives.resize(static_cast<std::size_t>(capacity));
  int size = 0;
  const int status = globe_evaluator_ellipticity_spline(
      capacity, &size, result.radii.data(), result.values.data(),
      result.second_derivatives.data());
  specfem::globe::evaluator_impl::require_ok(status, "ellipticity_spline");
  if (size <= 0 || size > capacity) {
    throw std::runtime_error(
        "specfem::globe::ModelEvaluator::ellipticity_spline: catalog returned "
        "an invalid spline size");
  }

  result.radii.resize(static_cast<std::size_t>(size));
  result.values.resize(static_cast<std::size_t>(size));
  result.second_derivatives.resize(static_cast<std::size_t>(size));
  const double length_scale = scales_.length;
  for (double &radius : result.radii) {
    radius *= length_scale;
  }
  for (double &second_derivative : result.second_derivatives) {
    second_derivative /= length_scale * length_scale;
  }
  return result;
}

specfem::globe::ModelEvaluator::ElementProperties
specfem::globe::ModelEvaluator::evaluate_element(
    const int iregion_code, const int idoubling, const double rmin_si,
    const double rmax_si, const bool elem_in_crust, const bool elem_in_mantle,
    const std::vector<double> &xyz_si) const {
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  const std::size_t npoints = dimensions().points_per_element();
  if (xyz_si.size() != 3 * npoints) {
    std::ostringstream message;
    message << "specfem::globe::ModelEvaluator::evaluate_element: expected "
            << 3 * npoints << " coordinates but received " << xyz_si.size();
    throw std::invalid_argument(message.str());
  }

  const double rmin = scales_.to_catalog_length(rmin_si);
  const double rmax = scales_.to_catalog_length(rmax_si);
  std::vector<double> xyz(xyz_si.size());
  std::transform(xyz_si.begin(), xyz_si.end(), xyz.begin(),
                 [this](const double value_si) {
                   return scales_.to_catalog_length(value_si);
                 });

  ElementProperties properties;
  properties.rho.resize(npoints);
  properties.vpv.resize(npoints);
  properties.vph.resize(npoints);
  properties.vsv.resize(npoints);
  properties.vsh.resize(npoints);
  properties.eta.resize(npoints);
  properties.vp_iso.resize(npoints);
  properties.vs_iso.resize(npoints);
  properties.qmu.resize(npoints);
  properties.qkappa.resize(npoints);
  properties.cij.resize(21 * npoints);
  properties.gc_prime.resize(npoints);
  properties.gs_prime.resize(npoints);

  int is_anisotropic = 0;
  const int status = globe_evaluator_get_element(
      iregion_code, idoubling, rmin, rmax, elem_in_crust ? 1 : 0,
      elem_in_mantle ? 1 : 0, xyz.data(), properties.rho.data(),
      properties.vpv.data(), properties.vph.data(), properties.vsv.data(),
      properties.vsh.data(), properties.eta.data(), properties.vp_iso.data(),
      properties.vs_iso.data(), properties.qmu.data(), properties.qkappa.data(),
      properties.cij.data(), properties.gc_prime.data(),
      properties.gs_prime.data(), &is_anisotropic);
  specfem::globe::evaluator_impl::require_ok(status, "evaluate_element");

  for (double &rho : properties.rho) {
    rho = scales_.to_si_density(rho);
  }
  const auto scale_velocity = [this](double &value) {
    value = scales_.to_si_velocity(value);
  };
  for (auto *values :
       { &properties.vpv, &properties.vph, &properties.vsv, &properties.vsh,
         &properties.vp_iso, &properties.vs_iso }) {
    std::for_each(values->begin(), values->end(), scale_velocity);
  }
  for (double &value : properties.cij) {
    value = scales_.to_si_modulus(value);
  }
  properties.is_anisotropic = (is_anisotropic != 0);
  return properties;
}

specfem::globe::ModelEvaluator::ReferencePoint
specfem::globe::ModelEvaluator::prem_reference(const double r_si,
                                               const int idoubling,
                                               const int iregion_code) const {
  if (!std::isfinite(r_si)) {
    throw std::invalid_argument(
        "specfem::globe::ModelEvaluator::prem_reference: radius must be "
        "finite");
  }
  const std::lock_guard<std::recursive_mutex> lock(
      specfem::globe::evaluator_impl::catalog_mutex);
  ReferencePoint point;
  const double r = scales_.to_catalog_length(r_si);
  const int status = globe_evaluator_prem_reference(
      r, idoubling, iregion_code, &point.rho, &point.vpv, &point.vph,
      &point.vsv, &point.vsh, &point.eta, &point.vp_iso, &point.vs_iso,
      &point.qkappa, &point.qmu);
  specfem::globe::evaluator_impl::require_ok(status, "prem_reference");

  point.rho = scales_.to_si_density(point.rho);
  point.vpv = scales_.to_si_velocity(point.vpv);
  point.vph = scales_.to_si_velocity(point.vph);
  point.vsv = scales_.to_si_velocity(point.vsv);
  point.vsh = scales_.to_si_velocity(point.vsh);
  point.vp_iso = scales_.to_si_velocity(point.vp_iso);
  point.vs_iso = scales_.to_si_velocity(point.vs_iso);
  return point;
}
