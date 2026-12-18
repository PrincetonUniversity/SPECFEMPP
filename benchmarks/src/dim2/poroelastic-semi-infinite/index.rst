Poroelastic semi-infinite medium
================================

In this cookbook (see :repo-file:`benchmarks/src/dim2/poroelastic-semi-infinite`), we simulate wave propagation from a force source through a homogeneous 2-dimensional poroelastic medium with free surfaces on all edges.

A poroelastic medium carries three body waves: a fast P wave, a slow P wave and
an S wave. For the parameters used here, the Biot velocities are approximately
2639 m/s (fast P), 961 m/s (slow P) and 1449 m/s (S).

.. note::

    All input files of this example can be copy and pasted from the code blocks
    below, or you can download a zip file containing all the files needed to
    run it.

    .. download-folder:: .
        :filename: poroelastic-semi-infinite.zip
        :text: the input files for this example

Setting up the workspace
------------------------

Let's start by creating a workspace from where we can run this example.

.. code-block:: bash

    mkdir -p ~/specfempp-examples/poroelastic-semi-infinite
    cd ~/specfempp-examples/poroelastic-semi-infinite

We also need to check that the SPECFEM++ executable directory is added to the ``PATH``.

.. code:: bash

    which specfem

If the above command returns a path to the ``specfem`` executable, then the
build directory is added to the ``PATH``. If not, you need to add the executable
directory to the ``PATH`` using the following command.

.. code:: bash

    export PATH=$PATH:<PATH TO SPECFEM++ DIRECTORY/bin>

.. note::

    Make sure to replace ``<PATH TO SPECFEM++ DIRECTORY/bin>`` with the
    actual path to the SPECFEM++ directory on your system.

Now let's create the necessary directories to store the input files and output
artifacts.

.. code:: bash

    mkdir -p OUTPUT_FILES
    mkdir -p OUTPUT_FILES/seismograms
    mkdir -p OUTPUT_FILES/display
    mkdir -p OUTPUT_FILES/figures

    touch specfem_config.yaml
    touch source.yaml
    touch topography.dat
    touch Par_file


Meshing the domain
------------------

Let's start by defining a mesh with a poroelastic domain using the following
parameter file.

Parameter file
~~~~~~~~~~~~~~

.. literalinclude:: Par_file
    :caption: Par_file
    :language: bash
    :emphasize-lines: 99,110


Note the material string used to define a poroelastic velocity model.

.. literalinclude:: Par_file
    :language: bash
    :start-at: #   poroelastic:
    :end-at: #   poroelastic:
    :lineno-match:

The actual material is then numerically defined in the following line.

.. literalinclude:: Par_file
    :language: bash
    :start-at: 1 3 2650
    :end-at: 1 3 2650
    :lineno-match:

The material string generates a poroelastic medium with the following
properties

- Solid density :math:`\rho_s = 2650.0 \mathrm{kg}/\mathrm{m}^3` (``rhos``)
- Fluid density :math:`\rho_f = 880.0 \mathrm{kg}/\mathrm{m}^3` (``rhof``)
- Porosity :math:`\phi = 0.1` (``phi``)
- ``c`` = 2.0
- Permeabilities ``kxx`` = :math:`10^{-9}`, ``kxz`` = 0, ``kzz`` = :math:`10^{-9}`
- Solid bulk modulus :math:`K_s = 12.2 \cdot 10^{9} \mathrm{Pa}` (``Ks``)
- Fluid bulk modulus :math:`K_f = 1.985 \cdot 10^{9} \mathrm{Pa}` (``Kf``)
- ``Kfr`` = :math:`9.6 \cdot 10^{9} \mathrm{Pa}`
- Fluid viscosity ``etaf`` = 0
- ``mufr`` = :math:`5.1 \cdot 10^{9} \mathrm{Pa}`
- ``Qmu`` = 9999, which switches attenuation off


Defining the topography of the domain
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Next, as in previous examples, we define the topography of the domain in the
``topography.dat`` file. The model is a flat 1000 m by 1000 m square.

.. literalinclude:: topography.dat
    :caption: topography.dat
    :language: bash


Running ``xmeshfem2D``
~~~~~~~~~~~~~~~~~~~~~~

To execute the mesher run

.. code:: bash

    xmeshfem2D -p Par_file

Note the path of the database file and a stations file generated after
successfully running the mesher. The mesher writes the stations to
``OUTPUT_FILES/STATIONS``.

Defining the source
~~~~~~~~~~~~~~~~~~~

We define the source location and the source time function in the source file.

.. literalinclude:: source.yaml
    :caption: source.yaml
    :language: yaml


Running the simulation
----------------------

To run the solver, we first need to define a configuration file
``specfem_config.yaml``.

.. literalinclude:: specfem_config.yaml
    :language: yaml
    :caption: specfem_config.yaml
    :emphasize-lines: 24-27

The solver file is familiar to the previous examples. The time step is
:math:`2.5 \cdot 10^{-4}` s and the simulation runs for 1000 steps. The
``display`` writer is commented out. Uncommenting it writes a wavefield
snapshot of the displacement at every 3rd time step (333 PNG files) into
``OUTPUT_FILES/display``.

.. literalinclude:: specfem_config.yaml
    :language: yaml
    :caption: specfem_config.yaml
    :start-at: # display:
    :end-at: time-interval: 3

Now we can run the solver using the following command.

.. code:: bash

    specfem 2d -p specfem_config.yaml


Visualizing the traces and wavefield
------------------------------------

We can plot the traces stored in the ``OUTPUT_FILES/seismograms`` directory using
the following python code. Run as a script, it reads the displacement
seismograms of station ``S0001`` from ``OUTPUT_FILES/seismograms`` and writes
the figures to ``OUTPUT_FILES/figures/traces_X.png`` and
``OUTPUT_FILES/figures/traces_Z.png``.

.. literalinclude:: plot.py
    :language: python
    :caption: plot.py

.. figure:: reference/traces_X.png
   :alt: X component traces
   :width: 800
   :align: center

   X component traces.

.. figure:: reference/traces_Z.png
   :alt: Z component traces
   :width: 800
   :align: center

   Z component traces.

.. figure:: reference/wavefield000600.png
   :alt: Wavefield
   :width: 800
   :align: center

   Wavefield snapshot at time step 600.

With the display writer enabled, the snapshots can be combined into a video
using ``ffmpeg``. The video is written to ``OUTPUT_FILES/figures/wavefield.mp4``.

.. code-block:: bash

    ffmpeg -y -framerate 24 -pattern_type glob \
        -i 'OUTPUT_FILES/display/wavefield*.png' \
        -vf scale=1280:-2 -c:v libx264 -pix_fmt yuv420p \
        OUTPUT_FILES/figures/wavefield.mp4

In the repository benchmark, ``snakemake -j 1 video`` runs this step.

.. video:: reference/wavefield.mp4
   :width: 800
   :alt: Wavefield propagation through the poroelastic medium
   :align: center

   Wavefield propagation through the poroelastic medium.
