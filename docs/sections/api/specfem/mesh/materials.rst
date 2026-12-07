.. _specfem_api_mesh_materials:

``specfem::mesh::materials``
============================

.. doxygenstruct:: specfem::mesh::materials
    :members:
    :private-members:

Dimension-Specific Specializations
----------------------------------

.. doxygenstruct:: specfem::mesh::materials< specfem::element::dimension_tag::dim2 >
    :members:
    :private-members:

.. doxygenstruct:: specfem::mesh::materials< specfem::element::dimension_tag::dim3 >
    :members:
    :private-members:

Preparing a 3D table material
-----------------------------

Call ``prepare_element<MediumTag, PropertyTag, AttenuationTag>`` with the
element's mesh index and GLL grid. The tags must match the element's tags.
The returned material supplies the same typed physical properties for every
local GLL index. Attenuating elastic materials also supply bulk and shear Q.

.. doxygenstruct:: specfem::mesh::MaterialRequest
    :members:

.. doxygenstruct:: specfem::mesh::QualityFactors
    :members:

.. doxygenclass:: specfem::mesh::UniformElementMaterial
    :members:

Implementation Details
----------------------

.. toctree::
    :maxdepth: 1

    material_specification
