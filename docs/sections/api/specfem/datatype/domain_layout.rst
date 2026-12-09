.. _specfem_api_datatypes_domain_layout:

``specfem::datatype::DomainLayout``
===================================

Include ``specfem/datatype/domain_layout.hpp``. ``DomainLayout<Extents, B>`` is
the storage layout of a field over spectral elements, expressed with the
hierarchical layouts of :doc:`../experimental/layout/index`. The first extent
counts elements.

- For ``B = 1`` the layout is plain LayoutLeft: the element index varies
  fastest.
- For ``B > 1`` the first mode is ``(c<B>, ceil(N/B))``. Lanes of one storage
  tile are contiguous, the other axes follow, and the tile index varies slowest.
  The element count ``N`` is recorded as the logical extent of that mode, so
  ``extent(0)`` is ``N`` and padding lanes are invalid. A scalar element index
  ``view(e, i, j, k)`` addresses the tiled mode directly.

``B`` defaults to ``domain_tile_size``: the storage chunk size of
``specfem::parallel_configuration`` on CUDA and HIP, and one on every other
backend.

``DomainLayout`` derives from the ``Layout`` it describes and adds only
constructors, so queries, transformations and coordinate access are those of
the base ``Layout``. Construct it from a Kokkos extents object, or from one
logical extent per axis as ``Kokkos::extents`` would be: integer arguments
convert to the index type, integral constants must match static extents, and
negative values or values that do not fit the index type abort in builds with
checks. Dynamic leaves keep the index type of ``Extents`` and static extents
stay integral constants; ``extent<I>()`` always reports ``std::size_t`` or a
``std::size_t`` constant. Default construction gives the disabled mapping of an
empty view.

Because the mapping builds itself from extents, a managed view over it does too:

.. code-block:: cpp

    using Mapping = specfem::datatype::DomainLayout<Kokkos::dextents<std::size_t, 3>>;
    using Field = specfem::experimental::layout::ManagedView<double, Mapping>;
    Field field("field", nspec, ngll, ngll);
    Field clone("clone", field.layout());
    Field pending;
    pending = field;

``make_domain_layout<B>(extents...)`` deduces the extents type as Kokkos does,
with ``std::size_t`` indices and integral constants as static extents;
``make_domain_layout<B>(extents)`` takes an existing extents object.
``make_domain_view<T, B, MemorySpace>(label, extents...)`` allocates a managed
view over the resulting layout.

.. doxygenclass:: specfem::datatype::DomainLayout
    :members:

.. doxygenfunction:: specfem::datatype::make_domain_layout(Args... args)

.. doxygenfunction:: specfem::datatype::make_domain_layout(const Kokkos::extents<IndexType, E...> &extents)

.. doxygenfunction:: specfem::datatype::make_domain_view

.. doxygenvariable:: specfem::datatype::domain_tile_size
