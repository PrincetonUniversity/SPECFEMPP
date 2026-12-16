.. _reference_frequency_example:

Effect of the reference frequency on viscoelastic attenuation
=============================================================

In this example (see :repo-file:`benchmarks/src/dim2/homogeneous-medium-flat-topography-reference-frequency`)
we use the same homogeneous attenuating medium as in :ref:`attenuation_example`
(QKappa = 100, Qmu = 50) but run nine simulations where only the
``reference-frequency`` in the solver configuration changes. The nine values are
logarithmically spaced from F₀/10 to F₀×10 around the central value F₀ = 30 Hz
(3, 5.33, 9.49, 16.9, 30, 53.3, 94.9, 169 and 300 Hz),
giving four frequencies below, the exact center, and four above.
Overlaying all nine seismograms with a rainbow colormap — and the central
frequency in black — reveals how the choice of reference frequency shifts the
apparent velocity and amplitude of the wavefield through velocity dispersion.

.. note::

    All input files of this example can be copy and pasted from the code blocks
    below, or you can download a zip file containing all the files needed to
    run it.

    .. download-folder:: .
        :filename: homogeneous-medium-flat-topography-reference-frequency.zip
        :text: the input files for this example

Setting up your workspace
-------------------------

.. code-block:: bash

    mkdir -p ~/specfempp-examples/reference-frequency
    cd ~/specfempp-examples/reference-frequency

Check that the SPECFEM++ executables are on your ``PATH``:

.. code:: bash

    which specfem

If not, add the bin directory:

.. code:: bash

    export PATH=$PATH:<PATH TO SPECFEM++ DIRECTORY/bin>

Create the mesh output directory and the input files:

.. code:: bash

    mkdir -p OUTPUT_FILES/mesh

    touch Par_File
    touch source.yaml
    touch topography.dat
    touch specfem_config.yaml.in
    touch generate_configs.py
    touch plot_traces.py

Generating the mesh
-------------------

All nine simulations share the same geometry and material properties, so the
mesh is generated only once.

Parameter File
~~~~~~~~~~~~~~

.. literalinclude:: Par_File
    :caption: Par_File
    :language: bash
    :emphasize-lines: 90

The single material layer uses ``QKappa=100 Qmu=50`` (line 90), enabling
viscoelastic attenuation for all runs.

Topography file
~~~~~~~~~~~~~~~

.. literalinclude:: topography.dat
    :caption: topography.dat
    :language: bash

Running ``xmeshfem2D``
~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

    xmeshfem2D -p Par_File

This writes ``OUTPUT_FILES/mesh/database.bin`` and
``OUTPUT_FILES/mesh/STATIONS``, which are shared by all nine solver runs.

Defining the source
-------------------

.. literalinclude:: source.yaml
    :caption: source.yaml
    :language: yaml

A single point force at the domain center, excited with a Ricker wavelet at
12.5 Hz.

Configuring the solver
----------------------

Instead of writing nine separate YAML files by hand, we use a single template
and a short Python script to stamp it out. The template uses Python-style
``{…}`` placeholders for the two values that vary across runs.

.. literalinclude:: specfem_config.yaml.in
    :caption: specfem_config.yaml.in
    :language: yaml
    :emphasize-lines: 24,29,34-39,57

The highlighted lines are the only values that change across runs:

- **directory** (line 24): seismograms are written to
  ``OUTPUT_FILES/freq_<tag>/seismograms`` so each run has its own output folder.
- **attenuation block** (lines 34–39): the ``reference-frequency`` (line 36)
  is the frequency at which the elastic moduli are specified. Changing this
  shifts the velocity dispersion curve relative to the source spectrum.
- **log-file** (line 57): the per-run log path, also stamped with
  ``{freq_tag}``.

The ``display`` writer is commented out. Uncommenting it writes a wavefield
snapshot at every 5th time step into ``OUTPUT_FILES/freq_<tag>/display``
(line 29): 320 PNG files, about 890 MB, per reference frequency.

.. literalinclude:: specfem_config.yaml.in
    :language: yaml
    :caption: specfem_config.yaml.in
    :start-at: # display:
    :end-at: time-interval: 5

Running the solver
------------------

First generate the nine config files from the template:

.. literalinclude:: generate_configs.py
    :caption: generate_configs.py
    :language: python

.. code:: bash

    python generate_configs.py

This writes ``OUTPUT_FILES/freq_00/specfem_config.yaml`` through
``OUTPUT_FILES/freq_08/specfem_config.yaml``, one per reference frequency, and
creates the ``seismograms`` and ``display`` directories of each run.

Then run the solver for each variant:

.. code:: bash

    for config in OUTPUT_FILES/freq_*/specfem_config.yaml; do
        specfem 2d -p "$config"
    done

.. note::

    If you have multiple cores available you can parallelise the runs with
    ``xargs``:

    .. code:: bash

        ls OUTPUT_FILES/freq_*/specfem_config.yaml | xargs -P 4 -I{} specfem 2d -p {}

Visualizing seismograms
-----------------------

The following script reads all nine sets of seismograms and writes comparison
plots of the X and Z components to ``OUTPUT_FILES/figures/traces_X.png`` and
``OUTPUT_FILES/figures/traces_Z.png``. It takes the list of reference
frequencies from ``generate_configs.py``.

.. literalinclude:: plot_traces.py
    :caption: plot_traces.py
    :language: python

.. code:: bash

    python plot_traces.py

Expected results
~~~~~~~~~~~~~~~~

.. figure:: reference/traces_X.png
   :alt: X-component traces — reference-frequency sweep
   :width: 800
   :align: center

   X-component (horizontal) velocity seismograms for all nine reference
   frequencies. The rainbow colormap runs from low (violet) to high (red)
   frequency; the central value 30 Hz is shown in black.

.. figure:: reference/traces_Z.png
   :alt: Z-component traces — reference-frequency sweep
   :width: 800
   :align: center

   Z-component (vertical) velocity seismograms for the same sweep.

In both figures you should observe:

* **Velocity dispersion**: the wavefield arrives slightly earlier or later
  depending on the reference frequency, because the SLS mechanism shifts the
  phase velocity of each frequency component differently.
* **Amplitude variation**: the reference frequency controls the peak of the
  relaxation curve, so runs where the dominant source energy falls above or
  below the reference frequency show different amplitude levels.
* **Convergence at the center**: the black trace (30 Hz) represents the
  "correct" reference for a 12.5 Hz Ricker source and serves as the baseline.

The wavefields of the nine runs differ little, so the snapshot and the video
below show the central run, F₀ = 30 Hz (``freq_04``).

.. figure:: reference/wavefield000500.png
   :alt: Wavefield snapshot for the 30 Hz reference frequency
   :width: 800
   :align: center

   Wavefield snapshot at time step 500 for the 30 Hz reference frequency.

With the display writer enabled, the snapshots of one run can be combined into
a video using ``ffmpeg``. For the 30 Hz run the video is written to
``OUTPUT_FILES/figures/wavefield_freq_04.mp4``.

.. code-block:: bash

    mkdir -p OUTPUT_FILES/figures
    ffmpeg -y -framerate 24 -pattern_type glob \
        -i 'OUTPUT_FILES/freq_04/display/wavefield*.png' \
        -vf scale=1280:-2 -c:v libx264 -pix_fmt yuv420p \
        OUTPUT_FILES/figures/wavefield_freq_04.mp4

In the repository benchmark, ``snakemake -j 1 video`` runs this step for every
reference frequency.

.. video:: reference/wavefield.mp4
   :width: 800
   :alt: Wavefield propagation through the homogeneous attenuating medium
   :align: center

   Wavefield propagation through the homogeneous attenuating medium for the
   30 Hz reference frequency.

About the reference frequency
-----------------------------

SPECFEM++ models viscoelastic attenuation using the standard linear solid
(SLS) mechanism. The ``reference-frequency`` is the frequency at which the
velocity model is specified: at this frequency the phase velocity equals
exactly the input ``Vp`` and ``Vs``. Away from the reference frequency, the
Kramers–Kronig relations impose a corresponding phase-velocity dispersion.

Choosing a reference frequency well within the source bandwidth (i.e. near the
dominant frequency of your Ricker wavelet) minimises the apparent velocity
error. Choosing it outside the band causes a systematic shift of the entire
wavefield. This example makes that effect visible by sweeping the reference
frequency over two decades while keeping everything else fixed.

For full documentation of attenuation parameters refer to
:ref:`parameter_documentation`.
