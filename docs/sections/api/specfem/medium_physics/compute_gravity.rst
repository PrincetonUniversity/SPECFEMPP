3D Cowling gravity
==================

Gravity enters the stiffness kernels the same way as attenuation: the kernel
loads a :cpp:struct:`specfem::point::gravity` and calls the hooks below
unconditionally. For media without gravity, or when gravity is disabled, the
point type is empty and the hooks are no-ops.

With Cowling gravity the outer-core potential is :math:`\chi_G`, with
:math:`\mathbf{u} = \nabla\chi_G`. Its equation is the default acoustic one
with :math:`\rho \to 1` and :math:`\kappa \to \kappa/\rho`, so the kernels
pass ``effective_properties`` to the unchanged acoustic stress, mass and
Stacey terms: the stress is :math:`\nabla\chi_G`, the mass
:math:`\rho/\kappa`, and the Stacey coefficient :math:`1/c`. Source injection
and pressure recovery keep the physical properties.

.. doxygenstruct:: specfem::point::gravity

With ``gravity_tag::cowling`` in 3D, ``specfem::point::gravity`` has two
specializations that carry data:

* elastic: ``density_gravity`` (:math:`\rho\mathbf{g}`) and
  ``density_gravity_gradient`` (:math:`\rho\nabla\mathbf{g}`, in xx, yy, zz,
  xy, xz, yz order). The body force needs only the displacement.
* acoustic: ``fluid_gravity``
  (:math:`-\rho g/\kappa\,\hat{\mathbf{r}}`). The body force needs the point
  stress :math:`\nabla\chi_G`.

``force_uses_stress`` tells the scatter kernel which pass adds the body force.

.. doxygenvariable:: specfem::point::uses_cowling_potential

.. doxygenfunction:: specfem::medium_physics::compute_gravity_stress

.. doxygenfunction:: specfem::medium_physics::compute_gravity_force

.. doxygenfunction:: specfem::medium_physics::compute_gravity_coupling

.. doxygenfunction:: specfem::medium_physics::effective_properties

Point formulas
--------------

The medium-specific formulas live in ``medium/dim3/elastic/gravity.hpp`` and
``medium/dim3/acoustic/gravity.hpp``.

.. doxygenfunction:: specfem::medium_physics::add_cowling_gravity_stress

.. doxygenfunction:: specfem::medium_physics::add_cowling_gravity_gradient

.. doxygenfunction:: specfem::medium_physics::cowling_fluid_gravity
