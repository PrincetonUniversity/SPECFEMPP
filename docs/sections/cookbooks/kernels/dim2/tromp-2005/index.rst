.. _Tromp_Tape_Liu_2005:

Adjoint simulations and banana-donut kernels
============================================

This example (see :repo-file:`benchmarks/src/dim2/Tromp_2005`)
demonstrates how to setup forward and adjoint simulations to compute the banana
donut kernels. We will reproduce the results from Fig 9 of `Tromp et al. 2005
<https://doi.org/10.1111/j.1365-246X.2004.02453.x>`_.

.. note::

    All input files of this example can be copy and pasted from the code blocks
    below, or you can download a zip file containing all the files needed to
    run it.

    .. download-folder:: /../benchmarks/src/dim2/Tromp_2005
        :filename: Tromp_2005.zip
        :text: the input files for this example

Setting up the workspace
------------------------

Let's start by creating a workspace from where we can run this example.

.. code-block:: bash

    mkdir -p ~/specfempp-examples/Tromp_2005
    cd ~/specfempp-examples/Tromp_2005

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

    Make sure to replace ``<PATH TO SPECFEM++ DIRECTORY/bin>`` with the
    actual path to the SPECFEM++ directory on your system.

Now let's create the necessary directories to store the input files and output
artifacts.

.. code:: bash

    mkdir -p OUTPUT_FILES
    mkdir -p OUTPUT_FILES/seismograms
    mkdir -p OUTPUT_FILES/kernels
    mkdir -p OUTPUT_FILES/adjoint_sources
    mkdir -p OUTPUT_FILES/figures

    touch forward_config.yaml
    touch forward_sources.yaml
    touch adjoint_config.yaml
    touch adjoint_sources.yaml
    touch topography_file.dat
    touch Par_file

Setting up the forward simulation
---------------------------------

Lets start by setting up a forward simulation as we did in the previous
notebooks. As before, we will need to generate a mesh where we define a
velocity, and then run the forward simulation.


Setting up the Mesh
~~~~~~~~~~~~~~~~~~~

.. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/Par_file
    :caption: Par_file
    :language: bash


.. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/topography_file.dat
    :caption: topography_file.dat
    :language: bash


With the above input files, we can run the mesher to generate the mesh database.

.. code:: bash

    xmeshfem2D -p Par_file


Running the forward simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now that we have the mesh database, we can run the forward simulation. Lets set
up the runtime behaviour of the solver using the following input file.

.. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/forward_config.yaml
    :language: yaml
    :caption: forward_config.yaml
    :emphasize-lines: 27-37,39-44


There are several few critical parameters within the input file that we need to
pay attention to:

#. Saving the forward wavefield: Computing frechet derivatives at time
   :math:`\tau` requires the adjoint wavefield at time :math:`\tau` and the
   forward wavefield at time :math:`T-\tau`. This would require saving the
   forward wavefield at every time step during the forward run. However, this
   can be memory intensive and slow down the simulation. To avoid this, we
   reconstruct the forward wavefield during the adjoint simulation. This is done
   by saving the wavefield at the last time step of the forward simulation and
   running the solver in reverse during the adjoint simulation. The combination
   of forward and adjoint simulations is called combined simulation within
   SPECFEM++.

   To store the wavefield at the last time step, we need to set the following
   parameters in the input file:

   .. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/forward_config.yaml
       :language: yaml
       :caption: forward_config.yaml
       :linenos:
       :lineno-match:
       :start-at: writer:
       :end-at: for-adjoint-simulations

#. Saving the synthetics: We need to save the synthetics at the receiver
   locations. It is import that we save the synthetics in ASCII format for
   displacement seismograms.

   .. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/forward_config.yaml
       :language: yaml
       :caption: forward_config.yaml
       :linenos:
       :lineno-match:
       :start-at: receivers:
       :end-at: nstep_between_samples: 1

#. Lastly we define the source:

   .. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/forward_sources.yaml
       :language: yaml
       :caption: forward_sources.yaml

   The source is a horizontal point force. Its source time function is the
   first derivative of a Gaussian (``dGaussian``): this is the function given
   in Eq. 95 of the paper, although the paper calls it a Ricker wavelet.


With the above input files, we can run the forward simulation.

.. code:: bash

    specfem 2d -p forward_config.yaml

Generating adjoint sources
--------------------------

The next step is to generate the adjoint sources. In this example, we are
computing sensitivity kernels for travel-time measurements. The adjoint source
required for this kernel is defined by Eq. 45 of `Tromp et al. 2005
<https://doi.org/10.1111/j.1365-246X.2004.02453.x>`_, and relies only the
synthetic velocity seismogram. Here we use the utility ``xadj_seismogram``,
which computes this adjoint source from the displacement synthetics computed
during forward run i.e. by numerically differentiating the displacements.

.. code:: bash

    xadj_seismogram <window start time> <window end time> <station_name> <synthetics folder> <adjoint sources folder> <adjoint component>

Command line arguments:

#. ``window start time``: Start time of the window to compute the adjoint source.
#. ``window end time``: End time of the window to compute the adjoint source.
#. ``station_name``: Name of the station for which the adjoint source is to be computed.
#. ``synthetics folder``: Folder containing the synthetics.
#. ``adjoint sources folder``: Folder to store the adjoint sources.
#. ``adjoint component``: The adjoint component can be one of the following integers:

      - adjoint source given by X component ``adjoint-component = 1``
      - adjoint source given by Y component (SH waves) ``adjoint-component = 2``
      - adjoint source given by Z component ``adjoint-component = 3``
      - adjoint source given by X and Z components ``adjoint-component = 4``

For the current simulation we will use window start time = 27.0 and window end
time = 32.0 and adjoint component = 1.

.. code:: bash

    xadj_seismogram 27.0 32.0 AA.S0001.S2 OUTPUT_FILES/seismograms/ OUTPUT_FILES/adjoint_sources/ 1

Running the adjoint simulation
------------------------------

Now finally we can run the adjoint simulation. We use the same mesh database as
the forward run and the adjoint sources generated in the previous step. The
input file for the adjoint simulation is similar to the forward simulation with
the following changes:

#. The adjoint sources are added to the sources file.

   .. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/adjoint_sources.yaml
       :language: yaml
       :caption: adjoint_sources.yaml
       :emphasize-lines: 27-28

   The adjoint sources require an external source time function generated during
   the previous step. The source time function is stored as a trace in ASCII
   format. Where the ``BXX`` is the X-component of the adjoint source and ``BXZ``
   is the Z-component of the adjoint source.

   .. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/adjoint_sources.yaml
       :language: yaml
       :caption: adjoint_sources.yaml
       :start-at: X-component
       :end-at: Z-component

#. Set up the configuration file for the adjoint simulation.

   .. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/adjoint_config.yaml
       :language: yaml
       :caption: adjoint_config.yaml
       :emphasize-lines: 27-37



   Note the change to the ``simulation-mode`` section, where we've replaced the
   forward ``section`` with the ``combined`` section. The ``combined`` section
   requires a ``reader`` section defining where the forward wavefield was stored
   during the forward simulation and a ``writer`` section defining where the
   kernels are to be stored.

   .. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/adjoint_config.yaml
       :language: yaml
       :caption: adjoint_config.yaml
       :linenos:
       :start-at: simulation-mode
       :end-at: OUTPUT_FILES/kernels


With the above input files, we can run the adjoint simulation.

.. code:: bash

    specfem 2d -p adjoint_config.yaml

The kernels are stored in the directory specified in the input file. We can now
plot the kernels to visualize the banana donut kernels.

Visualizing the kernels
-----------------------

Lastly, we can use numpy to read the kernels and plot them. The script below
draws two figures: the kernels SPECFEM++ computes (``plot_kernels``), and, for
comparison with the paper, the same kernels in the old formulation
(``plot_old_formulation``, see the addendum).

.. literalinclude:: /../benchmarks/src/dim2/Tromp_2005/plot.py
    :language: python

Running ``python plot.py`` writes the figures to ``OUTPUT_FILES/figures``.


.. figure:: /../benchmarks/src/dim2/Tromp_2005/Reference_Kernels/Kernels.png
    :alt: Kernels
    :width: 800
    :align: center

    The six P-SV kernels for the PS+SP arrival, in the layout and on the
    colour scale of Fig. 9 of Tromp et al. 2005. The star is the source, the
    square the receiver and the triangles the PS and SP bounce points.

Addendum: the kernels in two dimensions and the published figure
----------------------------------------------------------------

SPECFEM++ uses one formulation of the isotropic kernels in two and three
dimensions. With :math:`n` the number of spatial dimensions,
:math:`\theta = \nabla \cdot \mathbf{s}` and
:math:`\boldsymbol{\varepsilon}` the strain, the strain is split into its trace
and its traceless part
:math:`\mathbf{D} = \boldsymbol{\varepsilon} - \tfrac{\theta}{n}\mathbf{I}`,
and the modulus that goes with that split is
:math:`\kappa = \lambda + \tfrac{2}{n}\mu`:

.. math::

    K_\kappa = -\kappa \int_0^T \theta^\dagger \theta \, dt,
    \qquad
    K_\mu = -2\mu \int_0^T \left[
        \boldsymbol{\varepsilon}^\dagger : \boldsymbol{\varepsilon}
        - \frac{1}{n} \theta^\dagger \theta \right] dt,

.. math::

    K_\alpha = 2 \left(1 + c_n \frac{\mu}{\kappa}\right) K_\kappa,
    \qquad
    K_\beta = 2 \left(K_\mu - c_n \frac{\mu}{\kappa} K_\kappa\right),
    \qquad
    K_{\rho'} = K_\rho + K_\kappa + K_\mu,
    \qquad
    c_n = \frac{2(n-1)}{n} .

For :math:`n = 3` these are Eqs. 16-20 of the paper
(:math:`\kappa = \lambda + \tfrac{2}{3}\mu`, :math:`c_3 = \tfrac{4}{3}`). In
this two-dimensional example :math:`\kappa = \lambda + \mu`, the deviator
carries :math:`\tfrac{1}{2}` and :math:`c_2 = 1`. The paper quotes the model's
bulk modulus as :math:`5.20 \times 10^{10}` Pa, which is
:math:`\lambda + \tfrac{2}{3}\mu`; the modulus of the two-dimensional kernel is
:math:`\lambda + \mu = 6.09 \times 10^{10}` Pa.

Earlier versions of SPECFEM++, following SPECFEM2D, used the two-dimensional
modulus :math:`\lambda + \mu` together with the three-dimensional constants
:math:`\tfrac{1}{3}` and :math:`\tfrac{4}{3}`. That mix leaves
:math:`K_\kappa`, :math:`K_\beta` and :math:`K_\rho` unchanged, but for the
model of this example it makes :math:`K_\alpha` 10 % too large and changes
:math:`K_\mu` and :math:`K_{\rho'}`.

The figure below shows the same simulation with the old constants, drawn like
the figure above. It is **not** what SPECFEM++ computes. It is kept for
reference because it is the closest match we obtain to the published Fig. 9.

No second simulation is needed to draw it. The model is homogeneous, so the old
kernels are a recombination of the computed ones, done in ``old_formulation``
of the plotting script (:math:`\kappa = \lambda + \mu`):

.. math::

    K_\mu^{\mathrm{old}} = K_\mu + \frac{\mu}{3\kappa} K_\kappa,
    \qquad
    K_\alpha^{\mathrm{old}} = 2 \left(1 + \frac{4\mu}{3\kappa}\right) K_\kappa,
    \qquad
    K_{\rho'}^{\mathrm{old}} = K_\rho + K_\kappa + K_\mu^{\mathrm{old}} .

.. figure:: /../benchmarks/src/dim2/Tromp_2005/Reference_Kernels/Kernels_OLD_FORMULATION.png
    :alt: Kernels computed with the old constants
    :width: 800
    :align: center

    OLD FORMULATION: the three-dimensional constants in the two-dimensional
    kernels. Shown only for comparison with Fig. 9 of Tromp et al. 2005.
