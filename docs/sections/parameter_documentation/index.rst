.. _parameter_documentation:

SPECFEM++ Parameter Documentation
=================================


On this page, we first show an example of a parameter file for SPECFEM++ and then
provide detailed documentation for each parameter in the file in a collapsible
format since a lot of the parameters are optional and only required if parent
parameters are defined.

Example parameter file
----------------------


.. dropdown:: ``specfem_config.yaml``
    :open:

    .. code-block:: yaml

        parameters:

          header:
            ## Header information is used for logging. It is good practice to give your simulations explicit names
            title: Isotropic Elastic simulation # name for your simulation
            # A detailed description for your simulation
            description: |
              Material systems : Elastic domain (1)
              Interfaces : None
              Sources : Force source (1)
              Boundary conditions : Neumann BCs on all edges

          simulation-setup:
            ## quadrature setup
            quadrature:
              quadrature-type: GLL4

            ## Solver setup
            solver:
              time-marching:
                time-scheme:
                  type: Newmark
                  dt: 1.1e-3
                  nstep: 1600

            simulation-mode:
              forward:
                writer:
                  seismogram:
                    format: "ascii"
                    directory: path/to/output/folder

          receivers:
            stations: path/to/stations_file
            angle: 0.0
            seismogram-type:
              - velocity
            nstep_between_samples: 1

          ## Runtime setup
          run-setup:
            number-of-processors: 1
            number-of-runs: 1

          ## databases
          databases:
            mesh-database: /path/to/mesh_database.bin

          ## sources
          sources: path/to/sources.yaml

          ## attenuation
          attenuation:
            reference-frequency: 1.0 Hz
            attenuation-frequency-band:
                - 0.01 Hz
                - 10.0 Hz



Parameter definitions
---------------------


.. dropdown:: ``parameters``
    :open:

    .. dropdown:: ``header``

        Define header section for your simulation. This section is used for naming
        the run. but has no impact on the simulation itself.

        .. dropdown:: ``title``

            Brief name for this simulation

            :default value: None

            :possible values: [string]

            .. code-block:: yaml
                :caption: Example

                title: Isotropic Elastic simulation

        .. dropdown:: ``description``

            Detailed description for this run.

            :default value: None

            :possible values: [string]

            .. code-block:: yaml
                :caption: Example

                description: |
                  Material systems : Elastic domain (1)
                  Interfaces : None
                  Sources : Force source (1)
                  Boundary conditions : Neumann BCs on all edges


    .. dropdown:: ``simulation-setup``

        Section to define the simulation parameters

        .. dropdown:: ``quadrature`` [optional]

            Type of quadrature used for the simulation. There are 2 ways to
            define the 4th order GLL quadrature

            1. Using predefined quadrature type

                .. code-block:: yaml

                    quadrature:
                      quadrature-type: GLL4

            2. Using individual parameters

                .. code-block:: yaml

                    quadrature:
                      alpha: 0.0
                      beta: 0.0
                      ngllx: 5
                      ngllz: 5

            .. dropdown:: ``quadrature-type`` [optional]

                Predefined quadrature types.

                1. ``GLL4`` defines 4th order GLL quadrature with 5 GLL points.
                2. ``GLL7`` defines 7th order GLL quadrature with 8 GLL points.

                :default value: GLL4

                :possible values: [GLL4, GLL7]


            .. dropdown:: ``alpha``

                Alpha value of the Gauss-Jacobi quadrature. For GLL quadrature alpha
                = 0.0

                :default value: None

                :possible values: [float, double]

                .. code-block:: yaml
                    :caption: Example

                    quadrature:
                      alpha: 0.0


            .. dropdown:: ``beta``

                Beta value of the Gauss-Jacobi quadrature. For GLL quadrature beta =
                0.0, and for GLJ quadrature beta = 1.0

                :default value: None

                :possible values: [float, double]

                .. code-block:: yaml
                    :caption: Example

                    quadrature:
                      beta: 0.0


            .. dropdown:: ``ngllx``

                Number of GLL points in ``X`` dimension.

                :default value: None

                :possible values: [int]

                .. code-block:: yaml
                    :caption: Example

                    quadrature:
                      ngllx: 5


            .. dropdown:: ``ngllz``

                Number of GLL points in ``X`` dimension.

                :default value: None

                :possible values: [int]

                .. code-block:: yaml
                    :caption: Example

                    quadrature:
                        ngllz: 5

        .. dropdown:: ``elastic-wave``

            Parameter to set the system to solve the elastic wave equation for
            in 2D

            :default value: "P_SV"

            :possible values: "P_SV" || "SH"

            .. code-block:: yaml
                :caption: Example

                elastic-wave: "P_SV"

        .. dropdown:: ``solver``

            Section to define the type of solver to use for the simulation.

            .. code-block:: yaml
                :caption: Example solver section

                solver:
                    time-marching:
                        time-scheme:
                            type: Newmark
                            dt: 0.001
                            nstep: 1000
                            t0: 0.0


            .. dropdown:: time-marching

                Select either a time-marching or an explicit solver. Only
                time-marching solver is implemented currently.

                .. dropdown:: ``time-scheme``

                    Section to define the time scheme for the solver.

                    .. dropdown:: ``type``

                        Select time scheme for the solver

                        :default value: None

                        :possible values: [Newmark]

                        .. code-block:: yaml
                            :caption: Example

                            time-scheme:
                                type: Newmark


                    .. dropdown:: ``dt``

                        Value of time step in seconds

                        :default value: None

                        :possible values: [float, double]

                        .. code-block:: yaml
                            :caption: Example

                            time-scheme:
                                dt: 0.001


                    .. dropdown:: ``nstep``

                        Total number of time steps in the simulation.

                        :default value: None

                        :possible values: [int]

                        .. code-block:: yaml
                            :caption: Example

                            time-scheme:
                                nstep: 1000


                    .. dropdown:: ``t0`` [optional]

                        Start time of the simulation.

                        :default value: 0.0

                        :possible values: [float, double]

                        .. code-block:: yaml
                            :caption: Example

                            time-scheme:
                                t0: 0.0


                    .. dropdown:: ``override-cfl`` [optional]

                        By default the run aborts if ``dt`` exceeds the
                        suggested time step, which is the smallest
                        element-wise estimate at Courant number 0.5. Setting
                        this to ``true`` logs a warning instead and runs
                        anyway. The simulation may become unstable.

                        :default value: false

                        :possible values: [true, false]

                        .. code-block:: yaml
                            :caption: Example

                            time-scheme:
                                override-cfl: true

        .. dropdown:: ``simulation-mode``

            Defines the type of simulation to run (e.g. forward, adjoint, combined,
            etc.)

            .. code-block:: yaml
                :caption: Example

                simulation-mode:
                    forward:
                        ...
                    # or
                    combined:
                        ...

            .. note::

                Exactly one of forward or combined simulation nodes should be
                defined.

            .. dropdown:: ``forward``

                Section to define the forward solver simulation parameters.

                .. code-block:: yaml
                    :caption: Example forward simulation node

                    forward:
                        writer:
                            seismogram:
                                format: ASCII
                                directory: /path/to/output/folder

                            wavefield:
                                format: HDF5
                                directory: /path/to/output/folder
                                time-interval: 10

                            display:
                                format: PNG
                                directory: /path/to/output/folder
                                field: displacement
                                simulation-field: forward
                                time-interval: 10

                .. note::

                    At least one writer node should be defined in the forward simulation node.


                .. dropdown:: ``writer``

                    Defines the outputs to be stored to disk during the forward
                    simulation.

                    .. dropdown:: ``seismogram``

                        Seismogram writer parameters.

                        .. code-block:: yaml

                            writer:
                                seismogram:
                                    format: ASCII
                                    directory: /path/to/output/folder

                        .. dropdown:: ``format`` [optional]

                            Output format of the seismogram.

                            :default value: ASCII

                            :possible values: [ASCII]


                        .. dropdown:: ``directory`` [optional]

                            Output folder for the seismogram.

                            :default value: Current working directory

                            :possible values: [string]


                    .. dropdown:: ``wavefield``

                        Forward wavefield writer parameters.

                        .. code-block:: yaml
                            :caption: Example

                            writer:
                              wavefield:
                                format: HDF5
                                directory: /path/to/output/folder


                        .. dropdown:: ``format`` [optional]

                            Output format of the wavefield.

                            :default value: ASCII

                            :possible values: [ASCII, HDF5]


                        .. dropdown:: ``directory`` [optional]

                            Output folder for the wavefield.

                            :default value: Current working directory

                            :possible values: [string]

                        .. dropdown:: ``time-interval`` [optional]

                            Time step interval for writing the wavefield.

                            :default value: 1 (-> every time step)

                            :possible values: [int]

                        .. dropdown:: ``include-last-step`` [optional]

                            Flag to indicate if the last time step should be included
                            when writing the wavefield.

                            :default value: True

                            :possible values: [bool]


                    .. dropdown:: ``display``

                        Plot the wavefield during the forward simulation. Note
                        that plotting the wavefield is only enabled for 2D
                        simulations and requires specfem to be compiled with VTK
                        support, ``-D SPECFEM_ENABLE_VTK=ON`` CMake option. For,
                        3D simulations can write the wavefield to disk in VTKHDF
                        format, for which both VTK and HDF5 support must be
                        enabled, and ``-D SPECFEM_ENABLE_VTK=ON -D
                        SPECFEM_ENABLE_HDF5=ON`` CMake options.

                        .. code-block:: yaml
                            :caption: Example

                            writer:
                              display:
                                format: PNG
                                directory: /path/to/output/folder
                                field: displacement
                                simulation-field: forward
                                time-interval: 10

                        .. dropdown:: ``format`` [optional]

                            Output format for resulting plots. The option
                            ``on_screen`` is only available with a display of
                            course.

                            :default value: PNG

                            :possible values: [PNG, JPG, on_screen, vtkhdf]


                        .. dropdown:: ``directory`` [optional]

                            Output folder for the plots (not applicable for
                            on_screen).

                            :default value: Current working directory

                            :possible values: [string]


                        .. dropdown:: ``component`` [optional]

                            Component of the wavefield to be plotted.

                            :default value: magnitude

                            :possible values: [x, y, z, magnitude]

                            The ``component`` parameter is ignored if the
                            requested field is ``pressure`` (the only scalar
                            field). ``magnitude`` option plots the magnitude of
                            the vector field, and if the domain has acoustic
                            elements the potential is plotted. For
                            ``displacement``, ``velocity``, and
                            ``acceleration``, ``y`` is only available in 2D SH
                            simulations and 3D simulations. ``rotation``,
                            ``intrinsic_rotation``, and ``curl`` are
                            out-of-plane fields in 2D, so only ``y`` (signed
                            value) and ``magnitude`` are valid; in 3D all of
                            ``x``, ``y``, ``z``, and ``magnitude`` are valid.


                        .. dropdown:: ``field``

                            Component of the wavefield to be plotted.
                            ``rotation`` and ``intrinsic_rotation`` are only
                            available for Cosserat media, and ``curl`` is
                            currently only computed for Cosserat media as well.

                            :default value: None

                            :possible values: [displacement, velocity, acceleration, pressure, rotation, intrinsic_rotation, curl]


                        .. dropdown:: ``simulation-field``

                            Type of wavefield to be plotted.

                            :default value: None

                            :possible values: [forward]


                        .. dropdown:: ``time-interval``

                            Time step interval for plotting the wavefield.

                            :default value: None

                            :possible values: [int]


            .. dropdown:: ``combined`` [optional]

                Combined (forward + adjoint) simulation parameters.

                .. code-block:: yaml
                    :caption: Example combined simulation node

                    simulation-mode:
                      combined:
                        reader:
                          wavefield:
                            format: HDF5
                            directory: /path/to/input/folder

                        ## This example avoids writing seismograms
                        writer:
                          kernels:
                            format: HDF5
                            directory: /path/to/output/folder

                        display:
                          format: PNG
                          directory: /path/to/output/folder
                          field: displacement
                          simulation-field: adjoint
                          time-interval: 10

                .. note::

                    Exactly one of forward or combined simulation nodes should
                    be defined.


                .. dropdown:: ``reader`` [optional]

                    Defines the inputs to be read from disk during the combined
                    simulation.

                    .. dropdown:: ``wavefield``

                        Wavefield reader parameters.

                        :default value: None

                        :possible values: [YAML Node]


                        .. dropdown:: ``format`` [optional]

                            Format of the wavefield to be read.

                            :default value: ASCII

                            :possible values: [ASCII, HDF5]


                        .. dropdown:: ``directory`` [optional]

                            Folder containing the wavefield to be read.

                            :default value: Current working directory

                            :possible values: [string]


                .. dropdown:: ``writer`` [optional]

                    Defines the outputs to be stored to disk during the combined
                    simulation.

                    .. dropdown:: ``seismogram`` [optional]

                        Seismogram writer parameters.

                        .. dropdown:: ``format`` [optional]

                            Output format of the seismogram.

                            :default value: ASCII

                            :possible values: [ASCII]


                        .. dropdown:: ``directory`` [optional]

                            Output folder for the seismogram.

                            :default value: Current working directory

                            :possible values: [string]


                    .. dropdown:: ``kernels``

                        Kernel writer parameters.

                        .. dropdown:: ``format`` [optional]

                            Output format of the kernels.

                            :default value: ASCII

                            :possible values: [ASCII, HDF5]


                        .. dropdown:: ``directory`` [optional]

                            Output folder for the kernels.

                            :default value: Current working directory

                            :possible values: [string]

                        .. note::

                            With ``format: HDF5``, a ``Kernels.xmf`` file is
                            written next to ``Kernels.h5``. Open it in ParaView
                            with the "XDMF Reader" (not the "Xdmf3 Reader") to
                            view every element group with its kernels as point
                            data.


                    .. dropdown:: ``display`` [optional]

                        Plot the wavefield during the combined simulation.
                        See forward section for details.

                        .. dropdown:: ``format`` [optional]

                            Output format for resulting plots.

                            :default value: PNG

                            :possible values: [PNG, JPG, on_screen]


                        .. dropdown:: ``directory`` [optional]

                            Output folder for the plots (not applicable for
                            on_screen).

                            :default value: Current working directory

                            :possible values: [string]


                        .. dropdown:: ``field``

                            Component of the wavefield to be plotted.

                            :default value: None

                            :possible values: ``displacement`` | ``velocity`` | ``acceleration`` | ``pressure`` | ``rotation`` | ``intrinsic-rotation`` | ``curl``

                            Note that the ``curl``, ``rotation`` and
                            ``intrinsic-rotation`` fields are only available in
                            Cosserat/micropolar media.

                        .. dropdown:: ``simulation-field``

                            Type of wavefield to be plotted.

                            :default value: None

                            :possible values: [adjoint, backward]


                        .. dropdown:: ``time-interval``

                            Time step interval for plotting the wavefield.

                            :default value: None

                            :possible values: [int]


    .. dropdown:: ``receivers``

        Parameter file section that contains the receiver information required to
        calculate seismograms.

        .. code-block:: yaml
            :caption: Example receivers section

            receivers:
                stations: /path/to/stations_file
                angle: 0.0
                seismogram-type:
                    - velocity
                    - displacement
                nstep_between_samples: 1

        .. note::

            Please note that the ``stations_file`` is generated using SPECFEM2D mesh
            generator i.e. xmeshfem2d

        .. dropdown:: ``stations``

            Path to ``stations_file``.

            :default value: None

            :possible values: [string]

            .. code-block:: yaml
                :caption: Example

                stations: /path/to/stations_file

            On a UTM-projected regional mesh or a globe mesh, the STATIONS rows
            are ``name network latitude longitude elevation burial`` (``burial``
            in metres is the depth; ``elevation`` is ignored) and seismograms
            are written in the local East/North/Up frame with channel letters
            E/N/Z. On a plain Cartesian mesh the columns are read as x/y/z and
            the channels are X/Y/Z.


        .. dropdown:: ``angle``

            Angle to rotate components at receivers (2-D only)

            :default value: None

            :possible values: [float]

            .. code-block:: yaml
                :caption: Example

                angle: 0.0


        .. dropdown:: ``seismogram-type``

            Type of seismograms to be written.

            :default value: None

            :possible values: [YAML list]

            .. code-block:: yaml
                :caption: Example

                seismogram-type:
                    - velocity
                    - displacement

            .. rst-class:: center-table

                +-------------------+---------------------------------------+-------------------------------------+
                |  Seismogram       | SPECFEM Par_file ``seismotype`` value |``receivers.seismogram-type`` value  |
                +===================+=======================================+=====================================+
                | Displacement      |                   1                   | ``displacement``                    |
                +-------------------+---------------------------------------+-------------------------------------+
                | Velocity          |                   2                   | ``velocity``                        |
                +-------------------+---------------------------------------+-------------------------------------+
                | Acceleration      |                   3                   | ``acceleration``                    |
                +-------------------+---------------------------------------+-------------------------------------+
                | Pressure          |                   4                   | ``pressure``                        |
                +-------------------+---------------------------------------+-------------------------------------+
                | Displacement Curl |                   5                   | ``curl`` Cosserat only              |
                +-------------------+---------------------------------------+-------------------------------------+
                | Fluid Potential   |                   6                   | ✘ Unsupported                       |
                +-------------------+---------------------------------------+-------------------------------------+
                | Rotation          |            ✘ Unsupported              | ``rotation`` Cosserat only          |
                +-------------------+---------------------------------------+-------------------------------------+
                | Intrinsic-Rotation|            ✘ Unsupported              | ``intrinsic-rotation`` Cosserat only|
                +-------------------+---------------------------------------+-------------------------------------+

        .. dropdown:: ``nstep_between_samples``

            Number of time steps between sampling the wavefield at station locations
            for writing seismogram.

            :default value: None

            :possible values: [int]

            .. code-block:: yaml
                :caption: Example

                nstep_between_samples: 1



    .. dropdown:: ``run-setup``

        Define run-time configuration for your simulation.

        .. code-block:: yaml
            :caption: Example run-setup section

            run-setup:
                number-of-processors: 1
                number-of-runs: 1

        .. dropdown:: ``number-of-processors``

            Number of MPI processes used in the simulation. MPI version is not
            enabled in this version of the package. number-of-processors == 1

            :default value: 1

            :possible values: [int]

            .. code-block:: yaml
                :caption: Example

                number-of-processors: 1


        .. dropdown:: ``number-of-runs``

            Number of runs in this simulation. Only single run implemented in this
            version of the package. number-of-runs == 1

            :default value: 1

            :possible values: [int]

            .. code-block:: yaml
                :caption: Example

                number-of-runs: 1



    .. dropdown:: ``databases``

        The databases section defines the location of files to be read by the
        solver.

        .. code-block:: yaml
            :caption: Example of databases section

            databases:
                mesh-database: /path/to/mesh_database.bin
                writer:
                  properties:
                    format: HDF5
                    directory: /path/to/output/folder


        .. dropdown:: ``mesh-database``
            :open:

            Location of the fortran binary database file defining the mesh

            A SPECFEM3D_GLOBE thin database (written by ``xmeshfem3D_globe``
            with ``SPECFEMPP_DATABASE = .true.``) is run with ``specfem globe``.
            The mesher's ``Par_file`` determines the gravity mode:

            * For a forward run with Cowling gravity (fixed background gravity),
              set ``GRAVITY = .true.`` and ``FULL_GRAVITY = .false.``.
            * For combined runs, including those with attenuation undo, both
              flags must be ``.false.``. This also runs forward simulations
              without gravity.
            * Databases with ``FULL_GRAVITY = .true.`` are rejected before time
              stepping. The solver does not compute perturbations to the
              gravitational potential.

            With Cowling gravity the outer-core (acoustic) potential follows
            SPECFEM3D_GLOBE: displacement is :math:`\mathbf{u} = \nabla\chi_G`
            rather than :math:`\mathbf{u} = \rho^{-1}\nabla\chi`, so
            :math:`\chi_G = \chi/\rho`. Raw outer-core potential output has
            this meaning; derived displacement and pressure outputs account
            for it. The formulation assumes a smooth, neutrally stratified
            fluid, and setup rejects reference models with a density jump
            inside the outer core.

            :default value: None

            :possible values: [string]

            .. code-block:: yaml
                :caption: Example

                mesh-database: /path/to/mesh_database.bin

        .. dropdown:: ``mesh-parameters``

            Location of the fortran binary database file defining the mesh
            parameters.

            .. note::

                This parameter is only relevant for 3D simulations. For 2D,
                the solver generates the databases in memory.

            :default value: None

            :possible values: [string]

            .. code-block:: yaml
                :caption: Example

                mesh-parameters: /path/to/mesh_parameters.bin

        .. dropdown:: ``writer`` [optional]

            Writes the material properties at every GLL point after the
            assembly is built.

            .. code-block:: yaml
                :caption: Example

                writer:
                  properties:
                    format: HDF5
                    directory: /path/to/output/folder

            .. dropdown:: ``properties``

                Property writer parameters.

                .. dropdown:: ``format`` [optional]

                    Output format of the properties.

                    :default value: NPY

                    :possible values: [ASCII, HDF5, ADIOS2, NPY, NPZ]

                .. dropdown:: ``directory`` [optional]

                    Existing folder receiving the properties.

                    :default value: Current working directory

                    :possible values: [string]

                .. note::

                    With ``format: HDF5``, a ``Properties.xmf`` file is written
                    next to ``Properties.h5``. Open it in ParaView with the
                    "XDMF Reader" (not the "Xdmf3 Reader"): every element group
                    appears as a quadrilateral (2D) or hexahedral (3D) mesh over
                    its GLL points, with the stored properties and the derived
                    quantities below as point data. Coloring by ``vp`` with a
                    categorical colormap separates layers of one medium.

                    .. list-table:: Derived quantities
                        :header-rows: 1

                        * - Medium, property
                          - Derived
                        * - elastic (P-SV, SH, 3D), isotropic; Cosserat
                          - ``vp``, ``vs``
                        * - elastic (P-SV, SH), anisotropic
                          - ``vp``, ``vs`` (vertical, from ``c33``, ``c55``)
                        * - elastic (3D), anisotropic
                          - ``vp``, ``vs`` (Voigt averages)
                        * - acoustic, isotropic
                          - ``vp``, ``rho``
                        * - poroelastic, isotropic
                          - ``vs``, ``rho``


    .. dropdown:: ``sources``

        Define sources. Required, except in a 3D run with an ``injection``
        section, where it may be omitted when the incident field comes
        entirely from the injection plugin.

        :default value: None

        :possible values: [string, YAML Node]

        .. admonition:: Example sources section

            The sources is a path to a YAML file.

            .. code-block:: yaml

                sources: path/to/sources.yaml

            The sources section is a YAML node that contains the source information

            .. code-block:: yaml

                sources:
                  number-of-sources: 1
                  sources:
                    - force:
                        x : 2500.0
                        z : 2500.0
                        source_surf: false
                        angle : 0.0
                        vx : 0.0
                        vz : 0.0
                        Ricker:
                          factor: 1e10
                          tshift: 0.0
                          f0: 10.0

        .. note::

            The parameters below are only relevant if the sources section is
            defined as a YAML node.

        .. dropdown:: ``number-of-sources``

            Number of sources in the simulation

            :default value: None

            :possible values: [int]

            .. code-block:: yaml
                :caption: Example

                number-of-sources: 1


        .. dropdown:: ``sources``

            List of sources

            :default value: None

            :possible values: [YAML Node]

            .. code-block:: yaml
                :caption: Example

                sources:
                  - force:
                      x : 2500.0
                      z : 2500.0
                      source_surf: false
                      angle : 0.0
                      vx : 0.0
                      vz : 0.0
                      Ricker:
                        factor: 1e10
                        tshift: 0.0
                        f0: 10.0


    .. dropdown:: ``attenuation``

        Define attenuation parameters

        :default value: None

        :possible values: [YAML Node]

        .. code-block:: yaml
            :caption: Example attenuation section

            attenuation:
                enabled: false
                reference-frequency: 1.0 Hz
                attenuation-frequency-band:
                    - 0.1 Hz
                    - 10.0 Hz

        .. note::

            The parameters below are only relevant if the attenuation section is
            defined.


        .. dropdown:: ``enabled``

            Flag to indicate whether attenuation should be included in the simulation.

            :default value: False

            :possible values: [bool]

            .. code-block:: yaml
                :caption: Example

                enabled: true

        .. dropdown:: ``reference_frequency``

            Reference frequency for attenuation in Hz. This parameter is used to
            calculate the unrelaxed moduli for the simulation.

            :default value: None

            :possible values: [float, double]

            .. code-block:: yaml
                :caption: Example

                reference_frequency: 1.0 Hz

        .. dropdown:: ``attenuation-frequency-band``

            Frequency band for attenuation in Hz. This parameter is used to
            calculate the unrelaxed moduli for the simulation.

            :default value: None

            :possible values: [YAML list]

            .. code-block:: yaml
                :caption: Example

                attenuation-frequency-band:
                    - 0.1 Hz
                    - 10.0 Hz

    .. dropdown:: ``injection`` [optional]

        Apply an incident wavefield provided by an injection plugin (3D forward
        simulations only). The plugin is selected on the command line with
        ``--injection-plugin`` and receives its own configuration file through
        ``--injection-config``; this section is required exactly when a plugin
        is given.

        This section describes how SPECFEM++ applies and buffers the incident
        field. Everything about the field itself (wave type, incidence, source
        time function, background model, time origin) belongs in the plugin's
        configuration file, so unknown keys are rejected. Plugin step
        :math:`s` is simulation time :math:`t_0 + s\,\Delta t`.

        The mesh must declare injection faces (``STACEY_AS_INJECTION_BOUNDARY``
        or ``INJECTION_XMIN/XMAX/YMIN/YMAX/BOTTOM/TOP`` in the mesher's
        parameter file).

        .. code-block:: yaml
            :caption: Example injection section

            injection:
                method: stacey
                window-steps: 64

        .. dropdown:: ``method``

            Injection method: how the solver applies the incident field.

            :default value: None

            :possible values: [string] Name of a registered method. Built
                in: ``stacey``, which injects through the Stacey absorbing
                boundary at elastic isotropic and anisotropic points; the
                injection faces must be Stacey faces.

        .. dropdown:: ``window-steps`` [optional]

            Number of time steps the plugin fills per call.

            :default value: As many as fit in ``memory-budget``, at most the
                number of time steps.

            :possible values: [int] At least 1.

        .. dropdown:: ``memory-budget`` [optional]

            Memory for the host staging and device buffers of the incident
            field, in MiB. Used to choose ``window-steps`` when it is not set.

            :default value: 256

            :possible values: [int] At least 1.

        .. dropdown:: ``validate`` [optional]

            Reject non-finite values (NaN, Inf) returned by the plugin, naming
            the point, component and step.

            :default value: True in debug builds, false otherwise.

            :possible values: [bool]
