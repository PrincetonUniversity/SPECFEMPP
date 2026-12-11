
.. _quadrature_api:

``specfem::quadrature``
=======================

Mesh quadrature uses a one-dimensional Gauss-Lobatto-Legendre (GLL) rule on
``[-1, 1]``. A host rule groups the nodes, weights, and differentiation
matrix. ``make_rule`` takes the rule family as a template argument, and GLL is
currently the only family. ``GllRule`` and ``make_gll`` name the GLL case, which
is the only rule the mesh assembly accepts. Assembly owns the device storage
and transfers.

.. doxygenenum:: specfem::quadrature::rule_family

.. doxygenfunction:: specfem::quadrature::make_rule

.. doxygenclass:: specfem::quadrature::Rule
   :members:

.. doxygentypedef:: specfem::quadrature::GllRule

.. doxygenfunction:: specfem::quadrature::make_gll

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
