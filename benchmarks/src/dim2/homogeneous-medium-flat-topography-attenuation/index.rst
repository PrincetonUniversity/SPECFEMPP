.. _attenuation_example:

Elastic & viscoelastic wave propagation comparison
==================================================

In this example (see :repo-file:`benchmarks/src/dim2/homogeneous-medium-flat-topography-attenuation`)
we simulate wave propagation through the same 2-dimensional homogeneous elastic medium as in
:ref:`homogeneous_example`, but run the simulation twice: once without attenuation and once with
viscoelastic attenuation enabled. Comparing the two sets of seismograms reveals the amplitude
decay and velocity dispersion introduced by attenuation.

.. note::

    All input files of this example can be copy and pasted from the code blocks
    below, or you can download a zip file containing all the files needed to
    run it.

    .. download-folder:: .
        :filename: homogeneous-medium-flat-topography-attenuation.zip
        :text: the input files for this example

Setting up your workspace
-------------------------

Let's start by creating a workspace from where we can run this example.

.. code-block:: bash

    mkdir -p ~/specfempp-examples/attenuation
    cd ~/specfempp-examples/attenuation

We also need to check that the SPECFEM++ executable directory is added to the
``PATH``.

.. code:: bash

    which specfem

If the above command returns a path to the ``specfem`` executable, then the
executable directory is added to the ``PATH``. If not, you need to add the executable
directory to the ``PATH`` using the following command.

.. code:: bash

    export PATH=$PATH:<PATH TO SPECFEM++ DIRECTORY/bin>

.. note::

    Make sure to replace ``<PATH TO SPECFEM++ DIRECTORY/bin>`` with the
    actual path to the SPECFEM++ directory on your system.

Now let's create the necessary directories for both simulation variants.

.. code:: bash

    mkdir -p OUTPUT_FILES/attenuation_off
    mkdir -p OUTPUT_FILES/attenuation_on
    mkdir -p OUTPUT_FILES/seismograms_attenuation_off
    mkdir -p OUTPUT_FILES/seismograms_attenuation_on
    mkdir -p OUTPUT_FILES/display_attenuation_off
    mkdir -p OUTPUT_FILES/display_attenuation_on
    mkdir -p OUTPUT_FILES/figures

    touch specfem_config_attenuation_off.yaml
    touch specfem_config_attenuation_on.yaml
    touch source.yaml
    touch Par_File_attenuation_off
    touch Par_File_attenuation_on
    touch topography.dat

Generating the mesh
-------------------

Both simulation variants use the same homogeneous medium and identical mesh, so the
mesh generation steps are the same except for the output directory. We run ``xmeshfem2D``
separately for each variant so that the STATIONS file and database are written to the
correct subdirectory.

Parameter File (without attenuation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: Par_File_attenuation_off
    :caption: Par_File_attenuation_off
    :language: bash
    :emphasize-lines: 90

The key parameter is the material definition on line 90: ``QKappa=9999 Qmu=9999`` — setting
both quality factors to 9999 tells the solver to treat the medium as purely elastic (no
attenuation). The commented-out materials below it are not used (``nbmodels = 1``).

Parameter File (with attenuation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: Par_File_attenuation_on
    :caption: Par_File_attenuation_on
    :language: bash
    :emphasize-lines: 90

Apart from the output directory, the only difference is the material line: ``QKappa=100 Qmu=50`` — these finite quality
factors activate viscoelastic attenuation. Lower Q values mean stronger attenuation, making
the effect clearly visible in the seismograms.

.. note::

    ``Qmu`` is always equal to ``Qs``. ``QKappa`` is in general not equal to ``Qp``; see
    ``doc/Qkappa_Qmu_versus_Qp_Qs_relationship_in_2D_plane_strain.pdf`` for the conversion.

Both parameter files set ``STACEY_ABSORBING_CONDITIONS = .false.``, so all four
edges of the domain are free surfaces and reflect the wavefield.

Topography file
~~~~~~~~~~~~~~~

.. literalinclude:: topography.dat
    :caption: topography.dat
    :language: bash

The topography file defines the mesh interfaces. The model has a single layer of 60
spectral elements in the vertical direction; with ``xmax = 4000`` and ``nx = 80`` in the
parameter files, the domain is 4000 m × 3000 m, discretized into 80 × 60 spectral elements.

Running ``xmeshfem2D``
~~~~~~~~~~~~~~~~~~~~~~

Generate the mesh database for each variant:

.. code:: bash

    xmeshfem2D -p Par_File_attenuation_off
    xmeshfem2D -p Par_File_attenuation_on

The directories ``OUTPUT_FILES/attenuation_off`` and ``OUTPUT_FILES/attenuation_on``
should now each contain ``database.bin`` and ``STATIONS`` files.

Defining sources
----------------

Both runs share the same source, defined in a single YAML file. For a full description
of source parameters refer to :ref:`source_description`.

.. literalinclude:: source.yaml
    :caption: source.yaml
    :language: yaml
    :emphasize-lines: 4-5,10-13

A single point force source is placed at (2500 m, 2500 m), 500 m below the top
surface, and excited with a Ricker wavelet at a peak frequency of 12.5 Hz.

Visualizing the geometry
~~~~~~~~~~~~~~~~~~~~~~~~

The script ``extras/plot_geometry.py`` plots the model domain, source location, and
receiver positions to verify the setup before running the solver. It reads the
``STATIONS`` file the mesher wrote and saves the figure to
``OUTPUT_FILES/figures/geometry.png``.

.. literalinclude:: extras/plot_geometry.py
    :language: python
    :caption: extras/plot_geometry.py

.. code:: bash

    python extras/plot_geometry.py

.. figure:: reference/geometry.png
   :alt: Model geometry — domain, source, and stations
   :width: 800
   :align: center

   Model geometry showing the 4000 m × 3000 m domain bounded by free surfaces,
   the source (red star), and receiver locations (blue triangles).

Configuring the solver
----------------------

Without attenuation
~~~~~~~~~~~~~~~~~~~

.. literalinclude:: specfem_config_attenuation_off.yaml
    :caption: specfem_config_attenuation_off.yaml
    :language: yaml

This configuration uses the Newmark time scheme with ``dt=1.1e-3`` s for 1600 steps
(total simulation time 1.76 s, from :math:`t=-0.096\,\mathrm{s}` to
:math:`t=1.664\,\mathrm{s}`; the start time is set by the Ricker wavelet). There is no ``attenuation`` section, so the solver
treats the medium as purely elastic.

With attenuation
~~~~~~~~~~~~~~~~

.. literalinclude:: specfem_config_attenuation_on.yaml
    :caption: specfem_config_attenuation_on.yaml
    :language: yaml
    :emphasize-lines: 41-46

The attenuation-enabled configuration adds the ``attenuation`` section (lines 41–46):

- **enabled**: Set to ``true`` to activate viscoelastic attenuation.
- **reference-frequency**: The frequency at which the velocity model is specified.
  Set to 30 Hz, within the source frequency band.
- **attenuation-frequency-band**: The band ``[f_min, f_max]`` over which the standard
  linear solid (SLS) mechanism approximates the target Q. Set to ``[3 Hz, 300 Hz]``
  to bracket the 12.5 Hz source peak. Choose this band to cover the dominant
  frequencies of your source.

In both files the ``display`` writer is commented out. Uncommenting it writes a
wavefield snapshot at every 5th time step (320 PNG files, about 800 MB per run) into
``OUTPUT_FILES/display_attenuation_off`` and ``OUTPUT_FILES/display_attenuation_on``.

.. literalinclude:: specfem_config_attenuation_on.yaml
    :language: yaml
    :caption: specfem_config_attenuation_on.yaml
    :start-at: # display:
    :end-at: time-interval: 5

Running the solver
------------------

Run both variants back-to-back (or in parallel if resources allow):

.. code:: bash

    specfem 2d -p specfem_config_attenuation_off.yaml
    specfem 2d -p specfem_config_attenuation_on.yaml

.. note::

    Make sure either you are in the executable directory of SPECFEM++ or the
    executable directory is added to your ``PATH``.

Each run writes seismograms to its own ``OUTPUT_FILES/seismograms_<variant>``
directory.

A snapshot of the attenuating wavefield at time step 500
(:math:`t\approx0.45\,\mathrm{s}`) is shown below, before the wavefield reaches
the side and bottom edges of the domain.

.. figure:: reference/wavefield000500_attenuation_on.png
   :alt: Wavefield snapshot with attenuation
   :width: 800
   :align: center

   Snapshot of the wavefield with attenuation at time step 500
   (:math:`t\approx0.45\,\mathrm{s}`).

With the display writers enabled, the snapshots can be combined into videos
using ``ffmpeg``. The videos are written to
``OUTPUT_FILES/figures/wavefield_attenuation_off.mp4`` and
``OUTPUT_FILES/figures/wavefield_attenuation_on.mp4``.

.. code-block:: bash

    ffmpeg -y -framerate 24 -pattern_type glob \
        -i 'OUTPUT_FILES/display_attenuation_off/wavefield*.png' \
        -vf scale=1280:-2 -c:v libx264 -pix_fmt yuv420p \
        OUTPUT_FILES/figures/wavefield_attenuation_off.mp4
    ffmpeg -y -framerate 24 -pattern_type glob \
        -i 'OUTPUT_FILES/display_attenuation_on/wavefield*.png' \
        -vf scale=1280:-2 -c:v libx264 -pix_fmt yuv420p \
        OUTPUT_FILES/figures/wavefield_attenuation_on.mp4

In the repository benchmark, ``snakemake -j 1 video`` runs this step.

The two videos look nearly the same, because the snapshot colour scale saturates
the main wavefronts; the effect of attenuation is easier to see in the seismograms
below. Only the video with attenuation is shown.

.. video:: reference/wavefield_attenuation_on.mp4
   :width: 800
   :alt: Wavefield propagation through the homogeneous medium with attenuation
   :align: center

   Wavefield propagation through the homogeneous medium with attenuation.

Visualizing seismograms
-----------------------

The following Python script reads both sets of seismograms with ``obspy`` and produces
comparison plots for the X and Z components.

.. literalinclude:: plot_traces.py
    :language: python
    :caption: plot_traces.py

.. code:: bash

    python plot_traces.py

The comparison plots are saved to ``OUTPUT_FILES/figures/traces_X.png`` and
``OUTPUT_FILES/figures/traces_Z.png``.

Expected results
~~~~~~~~~~~~~~~~

.. figure:: reference/traces_X.png
   :alt: X-component traces — attenuation on vs. off
   :width: 800
   :align: center

   X-component (horizontal) velocity seismograms comparing the elastic run (black)
   with the viscoelastic run (red dashed).

.. figure:: reference/traces_Z.png
   :alt: Z-component traces — attenuation on vs. off
   :width: 800
   :align: center

   Z-component (vertical) velocity seismograms comparing the elastic run (black)
   with the viscoelastic run (red dashed).

In both figures you should observe:

* **Amplitude decay**: the attenuating run (red) has lower peak amplitudes, especially
  at later arrival times and higher-frequency content.
* **Phase shift / velocity dispersion**: attenuation is physically linked to dispersion
  (Kramers–Kronig relations), so the attenuating wavefield arrives very slightly earlier
  or later depending on frequency.
* **Waveform broadening**: high-frequency energy is preferentially absorbed, causing
  the waveform to appear smoother in the attenuating run.

About attenuation in SPECFEM++
------------------------------

SPECFEM++ models viscoelastic attenuation using the standard linear solid (SLS)
mechanism, implemented via memory variables (also called internal variables). The
approach closely follows Komatitsch & Tromp (1999). The quality factors ``QKappa``
and ``Qmu`` in the Par_File control compressional and shear attenuation respectively.
Setting either to ``9999`` effectively disables that component of attenuation.

The ``attenuation-frequency-band`` in the solver configuration determines over which
bandwidth the SLS approximation is optimized. For best accuracy, set this band to
encompass the dominant frequency content of your source.

For full documentation of attenuation parameters refer to :ref:`parameter_documentation`.
