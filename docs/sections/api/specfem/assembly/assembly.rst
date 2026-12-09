.. _assembly_assembly:

``specfem::assembly::assembly``
===============================

.. doxygenstruct:: specfem::assembly::assembly
    :members:

The mesh constructors accept a configured host GLL rule. Assembly transfers
the rule to its device views and uses the same differentiation matrix layout
on host and device.

Dimension-Specific Implementations
----------------------------------

.. doxygenstruct:: specfem::assembly::assembly< specfem::element::dimension_tag::dim2 >
    :members:

.. doxygenstruct:: specfem::assembly::assembly< specfem::element::dimension_tag::dim3 >
    :members:
