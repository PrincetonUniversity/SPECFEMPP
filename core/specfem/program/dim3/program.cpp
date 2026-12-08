#include "program.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/constants.hpp"
#include "specfem/element.hpp"
#include "specfem/io.hpp"
#include "specfem/logger.hpp"
#include "specfem/mesh.hpp"
#include "specfem/periodic_tasks/stability_check.hpp"
#include "specfem/program/abort.hpp"
#include "specfem/program/injection.hpp"
#include "specfem/receivers.hpp"
#include "specfem/solver.hpp"
#include "specfem/source.hpp"
#include "specfem/timescheme.hpp"
#include <algorithm>
#include <optional>

namespace specfem::program {

template <specfem::simulation::model ModelTag>
void run_program_3d(
    const YAML::Node &parameter_dict,
    std::vector<std::shared_ptr<specfem::periodic_tasks::periodic_task<
        specfem::element::dimension_tag::dim3>>>
        tasks,
    const std::optional<specfem::injection::PluginOptions> &injection,
    const specfem::injection::MethodRegistry &registry) {

  // --------------------------------------------------------------
  //                    Read parameter file
  // --------------------------------------------------------------
  auto start_time = std::chrono::system_clock::now();
  specfem::runtime_configuration::setup setup(parameter_dict);
  const auto database_filename = setup.get_databases();

  specfem::Logger::info([&](std::ostringstream &oss) {
    oss << print_header<specfem::element::dimension_tag::dim3>(setup,
                                                               start_time);
  });

  // Injection is checked before the mesh is read, so mistakes fail fast.
  std::optional<specfem::injection::PluginLibrary> injection_plugin;
  if (injection) {
    if (setup.get_simulation_type() != specfem::simulation::type::forward)
      throw std::runtime_error(
          "Wavefield injection is supported for forward simulations only.");
    if (!setup.get_injection())
      throw std::runtime_error("Injection plugin '" + injection->plugin +
                               "' was given, but the parameter file has no "
                               "'injection' section.");
    if (!registry.contains(setup.get_injection()->method()))
      throw std::runtime_error(
          registry.unknown_method_message(setup.get_injection()->method()));
    injection_plugin.emplace(
        specfem::program_impl::load_injection_plugin(*injection));
  }

  // Get simulation parameters
  const type_real dt = setup.get_dt();
  const int nsteps = setup.get_nsteps();
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Read mesh and materials
  // --------------------------------------------------------------
  specfem::Logger::info("Reading the mesh...\n===================");
  auto mesh_start_time = std::chrono::system_clock::now();
  const auto mesh = [&]() {
    if constexpr (ModelTag == specfem::simulation::model::Globe3D) {
      return specfem::io::read_globe_mesh(database_filename,
                                          setup.get_attenuation_setup());
    } else {
      return specfem::io::read_3d_mesh(database_filename,
                                       setup.get_attenuation_setup());
    }
  }();
  const specfem::simulation::type simulation_type =
      setup.get_simulation_type(mesh.materials.has_attenuation());
  const std::chrono::duration<double> mesh_read_time =
      std::chrono::system_clock::now() - mesh_start_time;
  specfem::Logger::info([&](std::ostringstream &oss) {
    oss << "Time to read mesh: " << mesh_read_time.count() << " seconds";
  });
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Instantiate Quadrature
  // --------------------------------------------------------------
  const auto quadrature = setup.instantiate_quadrature();
  specfem::Logger::info([&](std::ostringstream &oss) {
    oss << "Quadrature:\n"
        << "-----------\n"
        << "GLL Quadratures:\n"
        << "- GLL\n"
        << "    alpha = 0\n"
        << "    beta = 0\n"
        << "    Number of GLL points = " << quadrature.mesh.count() << "\n\n";
  });
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Get Sources
  // --------------------------------------------------------------
  auto [sources, t0, starttime] =
      setup.has_sources()
          ? specfem::io::read_sources<specfem::element::dimension_tag::dim3>(
                setup.get_source_entries(), nsteps, setup.get_t0(),
                setup.get_dt(), simulation_type)
          : std::make_tuple(
                std::vector<std::shared_ptr<specfem::sources::source<
                    specfem::element::dimension_tag::dim3>>>(),
                setup.get_t0(), std::optional<specfem::datetime::type>());
  setup.update_t0(t0); // Update t0 in case it was changed
  setup.set_starttime(starttime);
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Get receivers
  // --------------------------------------------------------------
  // A UTM or globe mesh places stations by latitude/longitude and labels
  // channels E/N/Z.
  const auto frame =
      specfem::assembly::mesh_impl::coordinate_projection(mesh).frame();
  auto receivers = specfem::io::read_3d_receivers(
      setup.get_stations(),
      frame == specfem::enums::coordinate_frame::geographic);
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Generate Assembly
  // --------------------------------------------------------------
  specfem::Logger::info("Generating Assembly:");
  specfem::Logger::info("====================");
  specfem::Logger::info("\n");
  const int max_seismogram_time_step = setup.get_max_seismogram_step();
  const int nstep_between_samples = setup.get_nstep_between_samples();
  specfem::assembly::assembly<specfem::element::dimension_tag::dim3> assembly(
      mesh, quadrature, sources, receivers, setup.get_seismogram_types(),
      setup.get_t0(), dt, nsteps, max_seismogram_time_step,
      nstep_between_samples, simulation_type, setup.allocate_boundary_values(),
      setup.instantiate_property_reader(),
      setup.get_flux_scheme_configuration());

  // assembly.print() always called (not wrapped in lambda function)
  // because it requires collective communication
  specfem::Logger::info(assembly.print());

  std::shared_ptr<specfem::injection::InjectionMethod<
      specfem::element::dimension_tag::dim3>>
      injection_method;
  if (injection_plugin)
    injection_method = specfem::program_impl::make_injection_method(
        std::move(*injection_plugin), *injection, *setup.get_injection(),
        assembly, nsteps, registry);

  // Sources and receivers are printed after assembly so that resolved
  // coordinates, the owning partition, and the location error are populated.
  specfem::Logger::info([&](std::ostringstream &oss) {
    oss << "Source Information:\n"
        << "-------------------------\n"
        << "Number of sources : " << sources.size() << "\n";
    for (auto &source : sources) {
      oss << source->print();
    }
    oss << "\n";
  });

  specfem::Logger::info([&](std::ostringstream &oss) {
    oss << "Receiver Information:\n"
        << "---------------------------\n"
        << "Number of receivers : " << receivers.size() << "\n";
    for (auto &receiver : receivers) {
      oss << receiver->print();
    }
    oss << "\n";
  });

  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   CFL Condition Check
  // --------------------------------------------------------------
  // suggested_time_step is the element-wise CFL bound
  // (COURANT_NUMBER_SUGGESTED * min_e h_e / v_e), so dt is checked against it.
  {
    const type_real suggested_dt = assembly.info.suggested_time_step;
    specfem::Logger::info([&](std::ostringstream &oss) {
      oss << "CFL Condition Check:\n"
          << "-------------------------------\n"
          << " DT: ..................... " << dt << "\n"
          << " Suggested DT: ........... " << suggested_dt << "\n";
    });
    if (dt > suggested_dt) {
      std::ostringstream msg;
      msg << "DT = " << dt << " exceeds the suggested DT = " << suggested_dt
          << " (Courant number " << specfem::constants::COURANT_NUMBER_SUGGESTED
          << " in the most restrictive element).\n";
      if (setup.get_override_cfl()) {
        specfem::Logger::warning(msg.str() +
                                 "Continuing because 'override-cfl' is set.");
      } else {
        msg << "Reduce 'dt' in the time-scheme section, or set "
               "'override-cfl: true' to run anyway.";
        specfem_abort(msg.str(), 1);
      }
    }
  }
  // Divergence check — runs ~100 times over the full simulation
  tasks.push_back(
      std::make_shared<specfem::periodic_tasks::stability_check<
          specfem::element::dimension_tag::dim3>>(std::max(10, nsteps / 100)));
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Instantiate Timescheme
  // --------------------------------------------------------------
  const auto time_scheme =
      setup.instantiate_timescheme(assembly.fields, simulation_type);
  specfem::Logger::info(
      [&](std::ostringstream &oss) { oss << time_scheme->to_string(); });
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //               Write properties
  // --------------------------------------------------------------
  const auto property_writer = setup.instantiate_property_writer();
  if (property_writer) {
    specfem::Logger::info(
        "Writing model files:\n-------------------------------");

    property_writer->write(assembly);
    return;
  }
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Read wavefields
  // --------------------------------------------------------------
  const auto wavefield_reader = setup.instantiate_wavefield_reader<
      specfem::element::dimension_tag::dim3>();
  if (wavefield_reader &&
      simulation_type != specfem::simulation::type::combined_undoatt) {
    tasks.push_back(wavefield_reader);
  }
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                  Write Forward Wavefields
  // --------------------------------------------------------------
  const auto wavefield_writer = setup.instantiate_wavefield_writer<
      specfem::element::dimension_tag::dim3>();
  if (wavefield_writer) {
    tasks.push_back(wavefield_writer);
  }
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Instantiate plotter
  // --------------------------------------------------------------
  specfem::Logger::info("(If set) Instantiate wavefield "
                        "plotter\n-------------------------------");
  const auto wavefield_plotter = setup.instantiate_wavefield_plotter(assembly);
  if (wavefield_plotter) {
    tasks.push_back(wavefield_plotter);
  }

  // --------------------------------------------------------------
  //                   Instantiate Solver
  // --------------------------------------------------------------
  specfem::Logger::info("Instantiate solver\n-------------------------------");
  std::shared_ptr<specfem::solver::solver> solver =
      setup.instantiate_solver<5, specfem::element::dimension_tag::dim3>(
          dt, assembly, time_scheme, simulation_type, tasks, wavefield_reader,
          injection_method);
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Execute Solver
  // --------------------------------------------------------------
  // Time the solver
  specfem::Logger::info(
      "Executing time loop:\n-------------------------------");

  const auto solver_start_time = std::chrono::system_clock::now();
  solver->run();
  const auto solver_end_time = std::chrono::system_clock::now();

  std::chrono::duration<double> solver_time =
      solver_end_time - solver_start_time;

  specfem::Logger::info([&](std::ostringstream &oss) {
    oss << "Solver time: " << solver_time.count() << " seconds.";
  });
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Write Seismograms
  // --------------------------------------------------------------
  // A UTM or globe mesh places stations by latitude/longitude and labels
  // channels E/N/Z.
  const auto seismogram_writer =
      setup.instantiate_seismogram_writer(assembly.mesh.projection.frame());
  if (seismogram_writer) {
    specfem::Logger::info("Writing seismogram files.");
    seismogram_writer->write(assembly);
  }
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                Write Kernels
  // --------------------------------------------------------------
  const auto kernel_writer = setup.instantiate_kernel_writer();
  if (kernel_writer) {
    specfem::Logger::info(
        "Writing kernel files:\n-------------------------------");
    kernel_writer->write(assembly);
  }
  // --------------------------------------------------------------

  // --------------------------------------------------------------
  //                   Print End Message
  // --------------------------------------------------------------
  specfem::Logger::info([&](std::ostringstream &oss) {
    oss << print_end_message(start_time, solver_time);
  });
  // --------------------------------------------------------------

  return;
}

void program_3d(
    const YAML::Node &parameter_dict,
    std::vector<std::shared_ptr<specfem::periodic_tasks::periodic_task<
        specfem::element::dimension_tag::dim3>>>
        tasks,
    const bool globe,
    const std::optional<specfem::injection::PluginOptions> &injection,
    const specfem::injection::MethodRegistry &registry) {
  if (globe) {
    run_program_3d<specfem::simulation::model::Globe3D>(parameter_dict, tasks,
                                                        injection, registry);
  } else {
    run_program_3d<specfem::simulation::model::Cartesian3D>(
        parameter_dict, tasks, injection, registry);
  }
}

} // namespace specfem::program
