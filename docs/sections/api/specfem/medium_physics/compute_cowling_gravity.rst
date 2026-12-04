3D Cowling gravity
==================

The solid helpers add gravity contributions to the existing stress and
acceleration at a quadrature point. The fluid helper returns the unweighted
projection shared by stiffness assembly and acoustic pressure recovery.

.. doxygenfunction:: specfem::medium_physics::add_cowling_gravity_stress

.. doxygenfunction:: specfem::medium_physics::add_cowling_gravity_gradient

.. doxygenfunction:: specfem::medium_physics::cowling_fluid_gravity
