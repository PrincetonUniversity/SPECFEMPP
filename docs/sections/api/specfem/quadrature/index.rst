
.. _quadrature_api:

``specfem::quadrature``
=======================

Mesh quadrature uses a one-dimensional Gauss–Lobatto–Legendre rule on
``[-1, 1]``. The host rule groups the nodes, weights, and differentiation
matrix. Assembly owns the device storage and transfers.

.. doxygenfunction:: specfem::quadrature::make_gll

.. doxygenclass:: specfem::quadrature::GllRule
   :members:

.. doxygenstruct:: specfem::quadrature::QuadratureRules
   :members:

``specfem::quadrature::quadrature``
-----------------------------------

.. doxygenclass:: specfem::quadrature::quadrature
   :members:
   :undoc-members:
   :private-members:

Types of quadratures implemented
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   gll
