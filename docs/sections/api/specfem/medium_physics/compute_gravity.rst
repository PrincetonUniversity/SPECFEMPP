3D Cowling gravity
==================

Gravity enters the stiffness kernels the same way as attenuation: the kernel
loads a :cpp:struct:`specfem::point::gravity` and calls the hooks below
unconditionally. For media without gravity, or when gravity is disabled, the
point type is empty and the hooks are no-ops.

With Cowling gravity the outer-core field keeps the default acoustic potential
:math:`\chi`. Under neutral stratification (:math:`N^2 = 0`),
:math:`\nabla(\ln\rho) = (\rho/\kappa)\mathbf{g}`, so the fluid displacement is
:math:`\mathbf{u} = \rho^{-1}\nabla\chi - (\chi/\kappa)\mathbf{g}`. The
gravity stress hook adds :math:`-(\chi/\kappa)\mathbf{g}` to the standard
acoustic stress, while the mass matrix, boundary pressure scaling, and Stacey
terms remain unchanged.

.. doxygenstruct:: specfem::point::gravity

With ``gravity_tag::cowling`` in 3D, ``specfem::point::gravity`` has two
specializations that carry data:

* elastic: ``density_gravity`` (:math:`\rho\mathbf{g}`) and
  ``density_gravity_gradient`` (:math:`\rho\nabla\mathbf{g}`, in xx, yy, zz,
  xy, xz, yz order). The body force needs only the displacement.
* acoustic: ``fluid_gravity``
  (:math:`-\rho g/\kappa\,\hat{\mathbf{r}}`). The stress hook subtracts
  :math:`\chi \rho^{-1} \mathbf{v} = (\chi/\kappa)\mathbf{g}` and the body
  force needs the resulting point stress :math:`\mathbf{u}`.

``force_uses_stress`` tells the scatter kernel which pass adds the body force.

.. doxygenfunction:: specfem::medium_physics::compute_gravity_stress

.. doxygenfunction:: specfem::medium_physics::compute_gravity_force

.. doxygenfunction:: specfem::medium_physics::compute_gravity_coupling

Point formulas
--------------

The medium-specific formulas live in ``medium/dim3/elastic/gravity.hpp`` and
``medium/dim3/acoustic/gravity.hpp``.

.. doxygenfunction:: specfem::medium_physics::add_cowling_gravity_stress

.. doxygenfunction:: specfem::medium_physics::add_cowling_gravity_gradient

.. doxygenfunction:: specfem::medium_physics::cowling_fluid_gravity
