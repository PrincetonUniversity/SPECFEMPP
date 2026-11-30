Fluid-solid non-conforming interface with bathymetry in 3D
##########################################################

This example demonstrates a nonconforming mesh, with an ocean layer over a crustal layer, the latter has half the resolution.

By using a nonconforming mesh to model a fluid-solid interface, we can
rather inexpensively simulate wave propagation between these two media,
despite their vastly different parameters.

Like the :doc:`2D example </sections/cookbooks/dim2/fluid-solid-nonconforming/index>`,
we have provided a ``gmshlayerbuilder`` script to take the interfaces
file (normally read in by ``Par_file``) and generate an "external" mesh
for ``xdecompose_mesh`` to generate a database for.



Setting up the workspace
************************

Let's start by creating a workspace from where we can run this example.

.. code:: bash

   mkdir -p ~/specfempp-examples/fluid-solid-nonconforming-3d
   cd ~/specfempp-examples/fluid-solid-nonconforming-3d

We also need to check that the SPECFEM++ executable directory is added
to the ``PATH``.

.. code:: bash

   which specfem

If the above command returns a path to the ``specfem`` executable,
then the executable directory is added to the ``PATH``. If not, you need
to add the executable directory to the ``PATH`` using the following
command.

.. code:: bash

   export PATH=$PATH:<PATH TO SPECFEM++ DIRECTORY/bin>

.. note::

   Make sure to replace ``<PATH TO SPECFEM++ DIRECTORY/bin>`` with the
   actual path to the SPECFEM++ directory on your system.

Now let's create the necessary directories to store the input files and
output artifacts.


.. code:: bash

   mkdir -p OUTPUT_FILES
   mkdir -p OUTPUT_FILES/seismograms
   mkdir -p OUTPUT_FILES/results
   mkdir -p OUTPUT_FILES/display

   touch specfem_config.yaml
   touch line_source.yaml
   touch interfaces.dat
   touch interface0.dat
   touch interface1.dat
   touch Par_file


Meshing the domain
******************

We first start by generating an external mesh from our topography. As opposed to a 2D topography file, we use an interfaces file, as is used in ``xmeshfem3D``.


.. note::

    All cookbook files can be copy and pasted from the code blocks below, or you
    can download a zip file containing all the files needed to run this example.

    An executable ``run.sh`` was provided that includes all of the commands in this cookbook.

    .. download-folder:: parameter_files
        :filename: fluid-solid-nonconforming-3d.zip
        :text: Fluid-Solid Nonconforming 3D cookbook


   The provided bathymetry was obtained by GEBCO-2024, localized in a 20km box around roughly 12°S, 168°E.

   .. image:: bathysrc.png
      :width: 100%
      :alt: Location of the bathymetry.

The ``gmshlayerbuilder`` script is in ``<SPECFEM++ DIRECTORY>/scripts``.
You will need to either replace ``-m gmshlayerbuilder`` below with the
path to ``gmshlayerbuilder``, or add ``scripts`` to your ``PYTHONPATH``:

.. code:: bash

   export PYTHONPATH="${PYTHONPATH}:<PATH TO SPECFEM++ DIRECTORY/scripts>"

.. note::

   Make sure to replace ``<PATH TO SPECFEM++ DIRECTORY/scripts>`` with
   the actual path to the SPECFEM++ directory on your system.

If you've updated ``PYTHONPATH``, ``python`` can run
``gmshlayerbuilder`` as a module:

.. code:: bash

   python -m gmshlayerbuilder 3d --top acoustic_free_surface --bottom absorbing --left absorbing --right absorbing --front absorbing --back absorbing --depth_block_km -7 interfaces.txt OUTPUT_FILES/MESH

Otherwise, you can drop the ``-m`` flag and reference the script
exactly:

.. code:: bash

   python <SPECFEM++ DIRECTORY>/scripts/gmshlayerbuilder ...

.. note::

   Make sure that you are using the ``scripts`` dependency group. When
   installing with ``pip``, ``uv``, or some other tool, add ``--group
   scripts`` or use all dependency groups with ``--all-groups``.


``gmshlayerbuilder`` takes the ``nz`` parameters of each layer and
chooses the horizontal resolution ``nx`` and ``nx`` that keep the aspect ratio of
each element near one.


Parameter file
==============

We told ``gmshlayerbuilder`` to save the external mesh files into
``OUTPUT_FILES/MESH``. We now read those files into ``xdecompose_mesh``
through the parameter file. Which also requires a material definition.


.. literalinclude:: parameter_files/materials_config_file
   :caption: materials_config_file

.. literalinclude:: parameter_files/xdecompose_par_file
   :emphasize-lines: 17
   :caption: xdecompose_par_file


Running ``xdecompose_mesh``
======================

To execute the mesher run

.. code:: bash

   xdecompose_mesh -p xdecompose_par_file

Note the path of the database file and a stations file generated after
successfully running the mesher.


Defining the source
===================

We use a simple point source for this example.

.. literalinclude:: parameter_files/source.yaml
   :caption: source.yaml
   :language: yaml



Running the simulation
**********************

To run the solver, we need a configuration file. We use a
``specfem_config.yaml`` file similar to the ``fluid-solid-bathymetry``
example.

.. literalinclude:: parameter_files/specfem_config.yaml
   :language: yaml
   :emphasize-lines: 17
   :caption: specfem_config.yaml

The emphasized line ``nonconforming-coupling: {}`` is where we would specify any parameters for the nonconforming interfaces. The brackets ``{}`` imply an empty namespace, so defaults are used for this example.

This configuration also uses stations defined in a ``STATIONS`` file in the same directory:


.. literalinclude:: parameter_files/STATIONS
   :caption: Example STATIONS file

With the configuration file in place, we can run the solver using the
following command:

.. code:: bash

   specfem 3d -p specfem_config.yaml


Appendix: Comparison to conforming simulation
*********************************************

Comparing the seismograms to a conforming simulation, they are mostly in agreement. Differences come from the different mesh resolutions.

.. image:: conforming_seismos_comparison.png
   :width: 100%
   :alt: Conforming seismogram comparison.
   :caption: Seismograms from the simulation compared to a conforming simulation. Relative errors are overlayed in dotted red and scaled according to the right vertical axis, never going above 5%.
