Homogeneous Cosserat medium
===========================

In this cookbook (see :repo-file:`benchmarks/src/dim2/homogeneous-cosserat`), we simulate wave propagation in a 2-dimensional homogeneous Cosserat medium excited by a point force.

A Cosserat (micropolar) medium has rotational degrees of freedom in addition to
the displacement. The rotation of each point is an extra unknown of the problem,
and the medium has a micro-inertia associated with it. In this example we record
four quantities at the stations: the displacement, the rotation, the intrinsic
rotation and the curl of the displacement.

.. note::

    All input files of this example can be copy and pasted from the code blocks
    below, or you can download a zip file containing all the files needed to
    run it.

    .. download-folder:: .
        :filename: homogeneous-cosserat.zip
        :text: the input files for this example

Setting up the workspace
------------------------

Let's start by creating a workspace from where we can run this example.

.. code-block:: bash

    mkdir -p ~/specfempp-examples/homogeneous-cosserat
    cd ~/specfempp-examples/homogeneous-cosserat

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

Let's start by defining a mesh of a homogeneous Cosserat medium using the
following parameter file.

Parameter file
~~~~~~~~~~~~~~

.. literalinclude:: Par_file
    :caption: Par_file
    :language: bash
    :emphasize-lines: 97,107


Note the material string used to define a Cosserat medium.

.. literalinclude:: Par_file
    :language: bash
    :start-at: #   cosserat:
    :end-at: #   cosserat:
    :lineno-match:

The actual material is then numerically defined in the following line.

.. literalinclude:: Par_file
    :language: bash
    :start-at: 1 5 2700.d0
    :end-at: 1 5 2700.d0
    :lineno-match:

Following the material string above, the line defines the following values

- Material number: 1, material type: 5 (Cosserat)
- ``rho`` = 2700.0
- ``kappa`` = 13.5 :math:`\cdot 10^{9}`
- ``mu`` = 8.1 :math:`\cdot 10^{9}`
- ``nu`` = 10.05 :math:`\cdot 10^{8}`
- ``j`` = 2700.0
- ``lambda_c`` = 7.75 :math:`\cdot 10^{8}`
- ``mu_c`` = 1.5 :math:`\cdot 10^{8}`
- ``nu_c`` = 3.0 :math:`\cdot 10^{8}`

The model is a single region of 80 by 80 elements that uses this material.


Defining the topography of the domain
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Next, as in previous examples, we define the topography of the domain in the
``topography.dat`` file. The domain is a flat 4000 m by 4000 m square.

.. literalinclude:: topography.dat
    :caption: topography.dat
    :language: bash


Running ``xmeshfem2D``
~~~~~~~~~~~~~~~~~~~~~~

To execute the mesher run

.. code:: bash

    xmeshfem2D -p Par_file

Note the path of the database file and the stations file generated after
successfully running the mesher. The mesher writes the 8 stations defined in
``Par_file`` to ``OUTPUT_FILES/STATIONS``.

Defining the source
~~~~~~~~~~~~~~~~~~~

We define the source location and the source time function in the source file.
The source is a force at the center of the domain with a Ricker time function.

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
    :emphasize-lines: 45-49

The solver file is familiar to the previous examples. The main difference is the
list of seismogram types: ``displacement``, ``rotation``, ``intrinsic_rotation``
and ``curl``. For each station, they are written to files with the extensions
``.semd``, ``.semr``, ``.semir`` and ``.semc``, respectively, into
``OUTPUT_FILES/seismograms``. The ``display`` writer is commented out.
Uncommenting it writes a snapshot of the rotation field (``y`` component) at
every 3rd time step (333 PNG files, about 208 MB) into ``OUTPUT_FILES/display``.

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

The traces stored in the ``OUTPUT_FILES/seismograms`` directory are plotted with
the following python script. It reads ``OUTPUT_FILES/STATIONS``,
``source.yaml`` and the seismograms (using ``obspy``) from the current
directory, and takes the output file as its only argument.

.. code:: bash

    python plot_seismograms.py OUTPUT_FILES/figures/unified_traces.png

.. literalinclude:: plot_seismograms.py
    :language: python
    :caption: plot_seismograms.py

.. figure:: reference/unified_traces.png
   :alt: Displacement, rotation, curl and intrinsic rotation traces
   :width: 800
   :align: center

   Displacement, rotation, curl and intrinsic rotation seismograms of the 8
   stations.

The following script plots the geometry of the source and the stations. It reads
``OUTPUT_FILES/STATIONS``, ``source.yaml`` and ``topography.dat`` from the
current directory.

.. code:: bash

    python plot_geometry.py OUTPUT_FILES/figures/geometry.png

.. literalinclude:: plot_geometry.py
    :language: python
    :caption: plot_geometry.py

.. figure:: reference/geometry.png
   :alt: Source and station geometry
   :width: 800
   :align: center

   Source and station geometry.

Finally, we compare the displacement and the rotation traces to finite-difference
reference traces, which are stored in ``reference/traces_fd`` of the example
directory. The script reads these reference files, ``OUTPUT_FILES/STATIONS``,
``source.yaml`` and the seismograms from the current directory, so it has to be
run from a directory that contains the ``reference`` folder.

.. code:: bash

    python plot_reference_comparison.py OUTPUT_FILES/figures/reference_comparison.png

.. literalinclude:: plot_reference_comparison.py
    :language: python
    :caption: plot_reference_comparison.py

.. figure:: reference/reference_comparison.png
   :alt: Comparison with the finite-difference reference traces
   :width: 800
   :align: center

   Comparison of the SPECFEM++ traces with the finite-difference reference
   traces.

.. figure:: reference/wavefield000600.png
   :alt: Wavefield
   :width: 800
   :align: center

   Rotation field snapshot at time step 600.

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
   :alt: Rotation field propagation through the Cosserat medium
   :align: center

   Rotation field propagation through the Cosserat medium.
