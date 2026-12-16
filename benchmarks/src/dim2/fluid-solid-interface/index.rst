Fluid-solid interface
=====================

This example (see :repo-file:`benchmarks/src/dim2/fluid-solid-interface`)
simulates the fluid-solid example with flat ocean bottom from `Komatitsch et.
al. <https://doi.org/10.1190/1.1444758>`_. This example demonstrates the use of
the ``xmeshfem2D`` mesher to generate interface between 2 conforming material
systems with free (Neumann) boundaries on all edges.

.. note::

    All input files of this example can be copy and pasted from the code blocks
    below, or you can download a zip file containing all the files needed to
    run it.

    .. download-folder:: .
        :filename: fluid-solid-interface.zip
        :text: the input files for this example

Setting up the workspace
------------------------

Let's start by creating a workspace from where we can run this example.

.. code-block:: bash

    mkdir -p ~/specfempp-examples/fluid-solid-interface
    cd ~/specfempp-examples/fluid-solid-interface

We also need to check that the SPECFEM++ executable directory is added to the
``PATH``.

.. code:: bash

    which specfem

If the above command returns a path to the ``specfem`` executable, then the
executable directory is added to the ``PATH``. If not, you need to add the
executable directory to the ``PATH`` using the following command.

.. code:: bash

    export PATH=$PATH:<PATH TO SPECFEM++ DIRECTORY/bin>

.. note::

    Make sure to replace ``<PATH TO SPECFEM++ DIRECTORY/bin>`` with the actual
    path to the SPECFEM++ directory on your system.

Now let's create the necessary directories to store the input files and output
artifacts.

.. code:: bash

    mkdir -p OUTPUT_FILES
    mkdir -p OUTPUT_FILES/seismograms
    mkdir -p OUTPUT_FILES/figures

    touch specfem_config.yaml
    touch single_source.yaml
    touch topography_file.dat
    touch Par_file


Meshing the domain
------------------

We first start by generating a mesh for our simulation domain using
``xmeshfem2D``. To do this, we first define our simulation domain and the
meshing parmeters in a parameter file.

Parameter file
~~~~~~~~~~~~~~

.. literalinclude:: Par_file
    :language: bash
    :emphasize-lines: 65,72-73,113-119
    :caption: Par_file

- We define the acoustic and elastic velocity models in the `Velocity and
  density models` section of the parameter file.

  .. literalinclude:: Par_file
    :language: bash
    :lineno-match:
    :linenos:
    :start-at: nbmodels
    :end-at: nbmodels

  defines the number of material systems in the simulation domain. We then
  define the isotropic velocity model for each material system using the
  following format: ``model_number 1 rho Vp Vs 0 0 QKappa Qmu 0 0 0 0 0 0``.
  Such model 1 is

  .. literalinclude:: Par_file
      :language: bash
      :lineno-match:
      :linenos:
      :start-at: 1 1
      :end-at: 1 1

  and model 2 is

  .. literalinclude:: Par_file
      :language: bash
      :lineno-match:
      :linenos:
      :start-at: 2 1
      :end-at: 2 1

- We do not use absorbing boundary conditions: the
  ``STACEY_ABSORBING_CONDITIONS``, ``absorbbottom``, ``absorbright``,
  ``absorbtop`` and ``absorbleft`` parameters are all ``.false.``, so all the
  edges of the domain are free (Neumann) boundaries. Setting them to
  ``.true.`` would add Stacey absorbing boundary conditions on the
  corresponding edges.

  .. literalinclude:: Par_file
      :language: bash
      :lineno-match:
      :linenos:
      :start-at: STACEY_ABSORBING_CONDITIONS
      :end-at: absorbleft


Defining the topography of the domain
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We define the topography of the domain using the following topography file

.. literalinclude:: topography_file.dat
    :caption: topography_file.dat
    :language: bash



Running ``xmeshfem2D``
~~~~~~~~~~~~~~~~~~~~~~

To execute the mesher run

.. code:: bash

    xmeshfem2D -p Par_file

.. note::

    Make sure either your are in the build directory of SPECFEM2D kokkos or the
    ``../path/to/specfempp/bin`` directory is added to your ``PATH``.

Note the path of the database file and a stations file generated after
successfully running the mesher.

Defining the source
~~~~~~~~~~~~~~~~~~~

We define the source location and the source time function in the source file.

.. literalinclude:: single_source.yaml
    :caption: single_source.yaml


Running the simulation
----------------------

To run the solver, we first need to define a configuration file ``specfem_config.yaml``.

.. literalinclude:: specfem_config.yaml
    :language: yaml
    :caption: specfem_config.yaml

With the configuration file in place, we can run the solver using the following command

.. code:: bash

    specfem 2d -p specfem_config.yaml


Visualizing the results
-----------------------

The simulation generates seismograms at the stations defined in the
``specfem_config.yaml`` file and are written to ``OUTPUT_FILES/seismograms``. You
can visualize the seismograms using the following python script, which writes
the figures to ``OUTPUT_FILES/figures``.

.. literalinclude:: plot.py
    :language: python
    :caption: plot.py

Run it from the example directory with

.. code:: bash

    python plot.py


.. figure:: reference/seismograms_X.svg
   :alt: X-component seismograms
   :width: 800
   :align: center

   X-component seismograms


.. figure:: reference/seismograms_Z.svg
    :alt: Z-component seismograms
    :width: 800
    :align: center

    Z-component seismograms
