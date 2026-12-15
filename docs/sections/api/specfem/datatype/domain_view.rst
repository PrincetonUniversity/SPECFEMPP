.. _specfem_api_datatypes_domain_view:

``specfem::datatype::DomainView``
=================================

Include ``specfem/datatype/domain_view.hpp``. ``DomainView<T, Rank,
MemorySpace>`` is the field type of the per-element containers: properties,
kernels, Jacobians, attenuation state and field derivatives. It is an alias of
``specfem::experimental::layout::ManagedView`` over
``DomainLayout<Kokkos::dextents<std::size_t, Rank>>``
(:ref:`specfem_api_datatypes_domain_layout`), not a separate class, so every
operation of :doc:`../experimental/layout/index` applies to it. The 2D scalar,
vector and tensor containers use ranks 3, 4 and 5; the 3D ones use ranks 4, 5
and 6. Equal ranks give one type whatever the dimension.

On CPU builds the storage is LayoutLeft: the element axis has stride 1, so SIMD
vectors can start at any element. CUDA and HIP builds tile the element axis by
``domain_tile_size`` (32 or 64 lanes), host mirrors included, and pad the last
tile. ``DomainView`` is not a ``Kokkos::View``; use the functions of
``specfem::experimental::layout`` instead of the Kokkos ones:

- ``V("label", extents...)`` or ``V("label", other.layout())`` allocates, and
  ``V{}`` is an empty handle. Copies share storage.
- ``create_mirror_view(v)`` returns ``V::host_mirror_type``; ``deep_copy`` and
  ``fill`` cover the whole physical span, padding included. A value fill such
  as ``Kokkos::deep_copy(v, 0)`` becomes ``fill(v, 0)``.
- ``v(indices...)`` accesses one element. Hot loops that read several fields at
  one point compute ``v.offset(indices...)`` once and apply it with
  ``at_offset``, after ``require_same_layout`` checks the layouts in debug
  builds.
- ``v.label()`` names the allocation, for example to label a snapshot clone.

.. code-block:: cpp

   namespace hl = specfem::experimental::layout;
   using V = specfem::datatype::DomainView<type_real, 3,
                                           Kokkos::DefaultExecutionSpace::memory_space>;
   V rho("rho", nspec, ngllz, ngllx);
   V::host_mirror_type h_rho = hl::create_mirror_view(rho);
   hl::fill(h_rho, 0.0);
   hl::deep_copy(rho, h_rho);
   V saved(std::string(rho.label()) + "_snapshot", rho.layout());
   hl::deep_copy(saved, rho);

A domain view cannot be passed to a dataset backend. Property and kernel files
stage values through ``specfem::io::impl::extract_sub_block`` and
``insert_sub_block``, which keep the logical row-major file order on every
backend.

Raw attenuation checkpoints use two interim helpers, ``storage_view`` and
``storage_tile_width``, which accept only roots over a ``DomainLayout``. The
tile width comes from the view's own layout, so stamps in existing CPU, CUDA
and HIP checkpoint files stay unchanged. They are removed once each checkpoint
stores its layout.

.. doxygentypedef:: specfem::datatype::DomainView

.. doxygenfunction:: specfem::datatype::storage_view

.. doxygenfunction:: specfem::datatype::storage_tile_width
