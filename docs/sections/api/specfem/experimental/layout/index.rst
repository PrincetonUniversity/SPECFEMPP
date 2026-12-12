Hierarchical layouts
====================

The experimental ``specfem::experimental::layout`` module maps recursive logical
coordinates to element offsets independently of storage ownership. Include
``specfem/experimental/layout/layout.hpp`` for mappings or
``specfem/experimental/layout/view.hpp`` for borrowed element access, or
``specfem/experimental/layout/kokkos.hpp`` for native adaptation.
``transform.hpp`` and ``subview.hpp`` add reorganization and selection. The
module has no notion of spectral-element domains: the padded domain layout is
``specfem::datatype::DomainLayout`` (:ref:`specfem_api_datatypes_domain_layout`),
built on this module's public API, and ``specfem::datatype::DomainView``
(:ref:`specfem_api_datatypes_domain_view`) is an alias of ``ManagedView`` over
it.

Construction and indexing
-------------------------

.. code-block:: cpp

    namespace hl = specfem::experimental::layout;
    const auto mapping = hl::make_layout(
        hl::make_tuple(hl::make_tuple(hl::c<4>, 3), hl::c<2>),
        hl::make_tuple(hl::make_tuple(hl::c<1>, 16), hl::c<4>));
    const auto scalar = hl::make_tuple(5, 1);
    const auto nested = hl::make_tuple(hl::make_tuple(1, 1), 1);
    // Both coordinates have offset 21.
    const auto offset = mapping.offset(scalar);

    // backing points to 48 accessible elements in this example.
    const auto view = hl::make_view(backing, 48, mapping);
    if (mapping.valid(nested)) {
      view(nested) = value;
    }

``make_tuple`` constructs device-callable recursive metadata. ``c<N>`` preserves
an integral value in its type. Runtime integers and constants can occur
independently at every shape or stride leaf. Each ``make_tuple`` argument must
satisfy ``TupleElement``: a non-boolean integer, an integral constant of one, a
nested tuple, or a subview selector (``all`` or ``range``, see below). Other
types fail at the ``make_tuple`` call. Shapes, strides, and coordinates reject
selectors where they are used. Constants and fully
static subtuples occupy no storage, so a tuple's size is the size of its runtime
leaves. ``get<I>`` returns a copy of a tuple child without erasing its static
type. Hierarchy topology and rank are compile-time properties; nesting has no
fixed depth limit beyond compiler resources.

``is_tuple_v<T>`` identifies metadata tuples constructed by ``make_tuple``.
``is_static_leaf_v<T>`` is true for an integral-constant leaf such as
``c<4>`` and false for runtime integers, ``bool`` constants and tuples.
``tuple_size_v<T>`` counts a tuple's immediate children, including zero for an
empty tuple. Both queries ignore const and reference qualifiers. Query arity only
after establishing that the node is a tuple. Leaves include runtime integers and
integral constants. Together with ``get<I>``, these traits let generic adapters
walk the hierarchy without naming an implementation type. They do not add a
standard-library tuple protocol.

``rank()`` counts top-level modes. For rectangular layouts, ``extent<I>()``
multiplies the leaves in that mode. Roots with explicit logical bounds report
those bounds instead. Static extents retain their integral constant types.

A transformed mapping reports the parent's logical extent for every mode whose
scalar order the transformation keeps: modes kept whole by ``subview``, root
permutations, grouping or ungrouping a single mode, grouping or ungrouping below
a top-level mode, and tiled modes whose splits add no padding before the mode's
last scalar. A split adds padding only after its own leaf, so splitting the
slowest leaf of a mode, or splitting a static leaf by a static divisor, keeps the
extent. A ``subview`` range reports its count. A mode whose scalar order changes
reports its envelope extent: root grouping and ungrouping of several modes, a
non-identity permutation below a top-level mode, a tuple selector, and a split
that may pad inside the mode, such as tiling the first leaf of a mode (3, 2) by
two. Check ``valid()`` when looping over an envelope extent. A loop bounded by ``extent<I>()``
on a padded parent therefore runs the same number of times as on an unpadded
one whenever the mode's scalar order is unchanged.

A query is static when everything it depends on is static, as in CuTe.
For rectangular layouts, ``extent<I>()`` returns
``std::integral_constant<std::size_t, N>`` when the entire mode is static,
``envelope_size()`` when the entire shape is static, and ``offset(coord)`` when
the shape, strides, displacement, and coordinate are all static.
Otherwise each returns ``std::size_t``. ``required_span_size()`` always returns
``std::size_t``, because it depends on the runtime enabled flag. Generic code
that modifies a result should store it in ``std::size_t``.

``shape()`` and ``strides()`` retain the complete recursive metadata. A nested
mode need not have one affine stride.

Coordinates are tuples at the top level. A scalar can replace a nested subtree;
it decomposes recursively with the first leaf fastest. Explicit nested
coordinates follow the shape topology. The scalar must be less than the
subtree's full extent before decomposition. Modulo does not make an invalid
scalar coordinate valid. Callers establish validity before element access.

Domain and storage sizes
------------------------

``valid(coord)`` queries logical membership and returns false for negative or
out-of-bounds coordinates. ``offset(coord)`` requires a valid coordinate and
returns an offset in elements relative to the original backing pointer. The
offset is ``displacement()`` plus the sum of each coordinate leaf times its
stride. Root layouts have a static zero displacement, so their offsets need no
extra addition. Subviews carry the offset of their first selected element.

``envelope_size()`` is the product of the shape leaves. It counts the
rectangular coordinate envelope independently of logical restrictions. If
``empty()`` returns true, no coordinate is valid. Root layouts report emptiness
exactly, and reorganized mappings report their parent's answer. A subview can
return false even when it selects only invalid parent coordinates, such as tile
padding; anything reorganized from such a subview inherits that answer. Root
layouts use rectangular bounds and an optional ``enabled`` argument to
``make_layout``. Passing false disables the entire logical domain.
Transformations preserve the parent's logical restrictions, including for
coordinates inside the derived rectangular envelope.

Construction diagnoses type-known backing-span errors at compile time, with or
without an enabled flag, including roots with explicit logical bounds.
No runtime flag can make such a layout valid. Backing
spans that depend on runtime values are validated only when the layout is
enabled, in debug execution or constant evaluation. A disabled mapping needs no
backing storage even if its runtime values would require an unrepresentable
span. Leaf and envelope-size checks still apply.

For a nonempty root layout, ``required_span_size()`` is the displacement plus one
plus the sum of ``(extent - 1) * stride`` over the leaves. It includes holes,
but not arbitrary allocation padding. The example has envelope size 24, required
span 40, and a backing capacity of 48. Padding and holes never grant logical
validity.

A zero extent makes the domain empty and the required span zero. Empty-domain
queries avoid division by zero and extent subtraction underflow. A rank-zero
layout uses empty shape and stride tuples. It has one valid empty coordinate,
offset zero, and required span one, unless disabled. A disabled rank-zero
layout requires zero storage while retaining an envelope size of one.

Storage lifetime and transformations
------------------------------------

A borrowed view retains the original pointer, capacity in elements, and layout.
It allocates nothing and copies no elements. The caller must keep the storage
alive, use it only in an execution space that can access its memory, and wait
for asynchronous work before releasing it. ``const T *`` produces const element
references. A const view object over ``T *`` still permits writes, as with a
Kokkos handle. A view over ``T`` converts implicitly to a view over
``const T`` with the same mapping. Conversions that would change the element
size, such as derived to base, are rejected. A null pointer is permitted only for an empty logical domain.

The internal ``rebind_layout`` operation gives transformations one place to
retain the original backing handle and capacity. Subview displacements stay
relative to that original pointer, so the view never moves its pointer.
Rebinding checks backing capacity in debug builds, but does not establish
parent-domain correspondence. Each transformation must establish that property.
Use ``permute``, ``group``, ``ungroup``, and ``subview`` to transform a layout or
view.

Native Kokkos storage
---------------------

Include ``specfem/experimental/layout/kokkos.hpp`` and pass a native view to
``make_view``. The adapter retains the exact native handle. Managed views and
managed subviews keep their allocation alive after the original handles leave
scope. Unmanaged views remain borrowed, including team scratch views.

.. code-block:: cpp

    Kokkos::View<int ***, Kokkos::LayoutLeft> data("data", 3, 8, 5);
    const auto slot = Kokkos::subview(data, 1, Kokkos::ALL, Kokkos::ALL);
    const auto view = hl::make_view(slot);
    Kokkos::parallel_for("write_slot", 8, KOKKOS_LAMBDA(const int j) {
      view(hl::make_tuple(j, 2)) = j;
    });
    Kokkos::fence();
    // data(1, j, 2) now contains j. Read it in an accessible execution space.

The adapter imports actual native extents and strides through ``make_layout``
certification. Static native extents retain their compile-time values; strides
come from the native handle even when the shape is static. A subview's offsets
start at its own ``data()`` pointer. Its accessible capacity is its ``span()``,
which includes native holes and padding. The adapter does not infer logical
validity from padding.

``make_view(native, mapping)`` retains the same native handle with an explicit
certified mapping. The mapping may have a different hierarchy or rank, but its
offsets must be relative to ``native.data()`` and its required span must fit
``native.span()``. This overload does not infer validity restrictions for a flat
backing allocation. On a strided subview, ``native.span()`` includes parent
elements outside the subview, so a mapping that fits the span can still reach
them through element access. Physical storage operations reject such storage.

Supported native layouts are ``LayoutLeft``, ``LayoutRight`` and ``LayoutStride``
with ordinary element references. Atomic proxies and custom accessors/layouts
are not supported. Scratch wrappers that publicly derive from ``Kokkos::View``,
such as ``ScalarElementViewType``, deduce their native base and can be passed
directly:

.. code-block:: cpp

    const auto view = hl::make_view(scratch);

A wrapper without a public ``Kokkos::View`` base must be converted to its
native view type before adaptation.

A const handle over mutable elements still permits writes. A native view of
const elements gives const references. The adapter retains the native memory
space. Host construction and metadata queries do not dereference device memory.
Element access requires an execution space that can access that memory; debug
builds diagnose inaccessible access and release violations are undefined behavior.
Raw-pointer views carry no memory-space information.

Factories and supported transformations allocate no storage and fence no work.
Retain the managed adapter or another owner until asynchronous work completes.
Keep borrowed storage alive for that duration. A scratch adapter cannot extend
the team's scratch lifetime. Transformations retain the original handle through
the shared internal rewrapping operation, so they do not change these rules.
General mirrors and physical copies for transformed views remain outside this API.

Preconditions and diagnostics
-----------------------------

Shape and stride topology must match. Leaves must be nonnegative integers
representable in ``std::size_t``. Runtime arithmetic, bounds, nonnull storage,
and backing capacity receive descriptive host/device diagnostics in builds
without ``NDEBUG``. Release builds omit runtime validation; violating runtime
preconditions has undefined behavior. Type-known invalid configurations receive
compile-time diagnostics in either build mode. Invalid operations during
constant evaluation fail compilation.

Negative strides and general composed offset functions are excluded.

Uniqueness certification
------------------------

``make_layout`` certifies that distinct valid coordinates map to distinct
element offsets, so a layout introduces no hidden write aliasing. The rule
flattens the shape leaves, ignores leaves with extent one, and sorts the rest by
stride. Each stride must then be larger than the largest offset that the leaves
before it can reach, ``sum((extent - 1) * stride)``. Two coordinates that differ
then differ at a highest sorted leaf whose stride exceeds every lower
contribution, so their offsets differ.

The rule is sufficient, not necessary. It never accepts a broadcast (a zero
stride on a leaf with extent above one) or an overlap. It rejects some injective
layouts, for example shape ``(2, 3)`` with strides ``(3, 2)``. Gaps between
offsets are allowed, so padded storage certifies. Empty domains have no valid
coordinate and are always certified. Disabled domains skip runtime
certification, but a fully static descriptor must certify whatever the enabled
flag, because no runtime value can make it valid.

These layout families in current use are accepted. The certification tests
compare each one with the production code that produces it:

- contiguous ``Kokkos::LayoutLeft`` and ``Kokkos::LayoutRight`` views;
- the CUDA (32 lanes) and HIP (64 lanes) domain storage tiles, written as
  ``((T, tiles), E1, ...) : ((1, T * E1 * ...), T, T * E1, ...)``, including
  the padded lanes of the last tile;
- static scratch views of element and chunk data in either array layout;
- strided Kokkos subviews with a fixed leading index or a leading range, as
  used by the forward displacement buffer, the wavefield helper, element
  intersections, and the chunked domain iterators.

A fully static descriptor that fails certification does not compile, whatever
its ``enabled`` flag or logical bounds. Constant evaluation of any failing descriptor
fails compilation. Other descriptors are checked on host and device in builds
without ``NDEBUG``.
In release builds no certification code runs, and constructing an uncertified
layout has undefined behavior.

Transformations build derived layouts through an internal path that does
not certify again. Each transformation must guarantee that every valid derived
coordinate corresponds to exactly one valid parent coordinate with the same
offset, so the parent's certificate carries over. Certifying again would
wrongly reject some valid results. For example, tiling seven elements by four
leaves a padding slot whose offset can equal a valid element of the next row.

Reference
---------

.. doxygenclass:: specfem::experimental::layout::Layout
    :members:

.. doxygenclass:: specfem::experimental::layout::View
    :members:

.. doxygenfunction:: specfem::experimental::layout::make_layout(Shape, Strides)

.. doxygenfunction:: specfem::experimental::layout::make_layout(Shape, Strides, bool)

.. doxygenfunction:: specfem::experimental::layout::make_view(T *, std::size_t, const Mapping &)

.. doxygenfunction:: specfem::experimental::layout::make_view(const Kokkos::View<DataType, Properties...> &)

.. doxygenfunction:: specfem::experimental::layout::make_view(const Kokkos::View<DataType, Properties...> &, const Mapping &)

.. doxygenfunction:: specfem::experimental::layout::make_tuple

.. doxygenfunction:: specfem::experimental::layout::get

.. doxygenvariable:: specfem::experimental::layout::is_static_leaf_v

Permuting and regrouping
------------------------

Include ``specfem/experimental/layout/transform.hpp`` for ``permute``, ``group``
and ``ungroup``. Each accepts a mapping or an experimental ``View`` and returns
a value. These operations retain physical offsets, logical validity and backing
storage ownership. They allocate no element storage and copy no elements.
Managed views retain the original allocation after the parent objects leave
scope. Borrowed storage still requires the caller to keep storage alive until
asynchronous work completes. Element constness and memory-space access rules
remain those of the original view.

``ModePath<I...>`` selects a node by walking child positions. An empty path
selects the root tuple. Topology requests are compile-time values. Extents and
strides can remain runtime values without losing other leaves' static types.
Static queries keep the same return types as on a layout, so ``offset(coord)``
on a fully static result returns ``std::integral_constant<std::size_t, N>``.

* ``permute<Path, Order...>`` lists all immediate children of the selected tuple
  exactly once in their new order.
* ``group<Path, First, Count>`` replaces consecutive children with one tuple
  mode in the same order. Count must be positive. A count of one adds a level.
  Permute first to group nonconsecutive children.
* ``ungroup<Path>`` replaces a selected nonroot tuple child with its immediate
  children. Deeper nesting remains intact. An empty tuple child disappears.

.. code-block:: cpp

    #include "specfem/experimental/layout/transform.hpp"

    namespace hl = specfem::experimental::layout;
    const auto mapping = hl::make_layout(
        hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 8));
    const auto grouped = hl::group<hl::ModePath<>, 0, 2>(mapping);
    // Shape ((2, 3)), strides ((1, 8)). Both coordinates have offset 17.
    const auto scalar_offset = grouped.offset(hl::make_tuple(5));
    const auto nested_offset =
        grouped.offset(hl::make_tuple(hl::make_tuple(1, 2)));
    const auto permuted = hl::permute<hl::ModePath<0>, 1, 0>(grouped);
    // Shape ((3, 2)). The original point now has scalar coordinate 5 as well.
    const auto offset = permuted.offset(hl::make_tuple(5));
    const auto flat = hl::ungroup<hl::ModePath<0>>(permuted);
    // Shape (3, 2). Coordinate (2, 1) still has offset 17.

Scalar coordinates always decompose with the first leaf fastest in the result's
hierarchy. A permutation within a mode can change the original point addressed
by a scalar coordinate. For example, scalar 1 in ``((2, 3))`` refers to original
coordinate ``(1, 0)``, while scalar 1 after permutation refers to ``(0, 1)``.
Grouping retains recursive strides. It does not require or approximate a single
affine stride for the resulting mode.

Call ``result.layout().valid(coord)`` before accessing a transformed view, or
``result.valid(coord)`` for a mapping. Negative and out-of-envelope coordinates
return false. Empty domains remain empty, and a rank-zero identity permutation
preserves a scalar's validity. Envelope size and required backing span equal
the parent's. Allocation padding never creates valid logical coordinates.

Malformed paths, invalid permutations, invalid grouping intervals, and ungrouping
a leaf or root fail compilation in every build mode. Type-detectable invalid
constant coordinates also fail compilation. Runtime-invalid accesses produce
diagnostics in debug builds and have undefined behavior in release builds.
Transforms and indexing are device-callable. A kernel can use runtime metadata,
but cannot select a different hierarchy topology at runtime.

The result's concrete mapping type is unspecified. Consumers use ``shape()``,
``strides()``, ``rank()``, ``extent<I>()``, ``envelope_size()``, ``empty()``,
``valid()``, ``offset()`` and ``required_span_size()``. Accepting that interface
lets subviews and later tiling retain their logical restrictions. Each mapping
also provides ``displacement()``, which reorganization forwards unchanged.
General composed offset mappings and transformed-view mirror/copy operations
remain outside this interface.

.. doxygenstruct:: specfem::experimental::layout::ModePath

.. doxygenfunction:: specfem::experimental::layout::permute

.. doxygenfunction:: specfem::experimental::layout::group

.. doxygenfunction:: specfem::experimental::layout::ungroup

Selecting subviews
------------------

Include ``specfem/experimental/layout/subview.hpp`` for ``subview``. It accepts
a mapping or an experimental ``View`` and takes exactly one selector per
top-level mode, as ``Kokkos::subview`` does. Selectors mirror coordinates:

* an integer or ``c<N>`` fixes the node's scalar index (first leaf fastest) and
  removes the node;
* ``all`` keeps the whole node with its static types;
* ``range(b, e)`` keeps the half-open scalar range ``[b, e)`` and the node's
  topology;
* a tuple of selectors, one per child, selects inside a nested node. The tuple
  keeps its level even if it loses all but one child, or all children.
  ``all`` and ``range`` are ``TupleElement`` types, so ``make_tuple``
  builds selector tuples directly.

The result topology depends only on selector types. Fixing every top-level mode
gives a rank-zero mapping. Selector positions can be runtime values, including
inside kernels.

.. code-block:: cpp

    #include "specfem/experimental/layout/subview.hpp"

    namespace hl = specfem::experimental::layout;
    // 7 x 3 packed, column-major.
    const auto m = hl::make_layout(hl::make_tuple(7, 3), hl::make_tuple(1, 7));
    const auto column = hl::subview(m, hl::all, 1);       // rank 1, displacement 7
    const auto rows = hl::subview(m, hl::range(2, 7), 1); // rank 1, displacement 9
    // rows.offset(hl::make_tuple(0)) == 9, the parent's (2, 1).

A range on a leaf is always representable. A range on a nested node keeps every
leaf except the slowest one, L, and shortens L. Let P be the product of the
other leaves of that node. A nonempty range must start at a multiple of P. L's
extent becomes ``ceil((e - b) / P)`` and the displacement grows by
``(b / P) * stride(L)``. An unaligned start cannot be expressed with shapes and
strides. Select the parts with a tuple selector instead, for example
``hl::make_tuple(hl::range(b, e), tile)`` for a range inside one tile.

An unaligned end is accepted. The envelope rounds up to whole blocks of P, and
``valid`` rejects scalar indices at or past ``e - b``. The rounded envelope lies
inside the parent's envelope, so offsets stay distinct and inside the parent's
span.

.. code-block:: cpp

    // One mode of shape (4, 3) with strides (1, 10), and a mode of extent 2.
    const auto parent = hl::make_layout(
        hl::make_tuple(hl::make_tuple(4, 3), 2),
        hl::make_tuple(hl::make_tuple(1, 10), 5));
    const auto s = hl::subview(parent, hl::range(4, 10), hl::all);
    // Shape ((4, 2), 2), displacement 10, envelope 16.
    // Scalar 5 has offset 21, as parent scalar 9 does. Scalars 6 and 7 are
    // in the envelope but s.valid(hl::make_tuple(6, 0)) is false.
    const auto lanes = hl::subview(parent, hl::make_tuple(hl::range(2, 4), 1),
                                   hl::all);
    // Lanes 2 and 3 of block 1: shape ((2), 2), displacement 12.

Every valid subview coordinate corresponds to exactly one valid parent
coordinate with the same offset. ``valid`` checks the subview's envelope, then
the range restrictions, then the restrictions of every earlier level at the
corresponding coordinate. Holes, disabled domains and earlier range restrictions of the
parent therefore carry over, including through ``permute``, ``group`` and
``ungroup`` in either order. ``offset`` adds no work beyond the subview's own
descriptor in release builds.

``all`` and ``range(hl::c<0>, n)`` add a static zero, so selecting with them
alone keeps the parent's displacement type. A fixed index or a nonzero range
start adds a compile-time constant only when the index or both range bounds are
constants and the node's shape and strides are fully static. Otherwise the
displacement is a runtime ``std::size_t``. A subview of an empty or disabled
parent computes no displacement terms at runtime, because such a parent need not
have a representable span.

An empty range (``b == e``) at any position gives an empty subview. It skips
the alignment check and the displacement, and the selected extent is zero.
``empty()`` is conservative for subviews: true means no coordinate is valid,
but false does not prove that one is.

A view result retains the parent's backing handle, capacity and element
constness. Managed views keep their allocation alive after the parents leave
scope. Borrowed storage follows the rules of the parent view. ``subview``
allocates nothing and copies no elements.

Selector counts and tuple arities that do not match the topology, tuple
selectors on leaves, unsupported selector types, and invalid constant indices
or ranges on static extents fail compilation in every build mode. Runtime
checks in builds without ``NDEBUG`` report, in this order, "layout subview
index out of range", "layout subview range out of order or out of range", and
"layout subview range start not aligned to nested mode blocks", before any
division. Top-level indices and ranges are also checked against the parent's
logical extent, so a padded parent rejects the same selectors as an unpadded
one. Displacement arithmetic is checked for overflow. Accessing a coordinate
that ``valid`` rejects reports "layout subview coordinate out of bounds". In
release builds these checks are absent and invalid requests are undefined
behavior. Stepped, reversed and broadcast selections are not supported.

.. doxygenstruct:: specfem::experimental::layout::All

.. doxygenvariable:: specfem::experimental::layout::all

.. doxygenstruct:: specfem::experimental::layout::Range
    :members:

.. doxygenfunction:: specfem::experimental::layout::range

.. doxygenfunction:: specfem::experimental::layout::subview

Tiling modes
------------

Include ``specfem/experimental/layout/tile.hpp`` to call
``tile(object, selectors...)`` on a mapping or view. Supply one selector per
top-level mode. A positive integer or ``c<N>`` tiles that node, ``all`` keeps
it, and a tuple descends into its children. One call creates one derived
mapping, even when it tiles several modes.

A leaf ``n : s`` becomes ``(size, ceil(n/size)) : (s, size*s)``.
A nested node requires the size to divide its fastest leaf. It becomes
``(size, rest)``, where that leaf's extent is divided by the size and its
stride is multiplied by the size. Static inputs retain static metadata.

Check ``valid(coordinate)`` before element access. The rectangular envelope
includes boundary padding. Validity retains every parent restriction,
including intermediate slice limits and holes. Scalar coordinates retain
first-leaf-fastest indexing. For example::

    const auto selected = subview(mapping, range(0, 7));
    const auto tiled = tile(selected, c<4>);
    // The envelope has eight positions, but position seven is invalid.
    if (tiled.valid(make_tuple(i))) {
      const auto offset = tiled.offset(make_tuple(i));
    }

For every mapping, ``required_span_size()`` is zero when empty. Otherwise it
is at least the largest valid offset plus one. Derived mappings report at
most their parent's span. Root layouts use the displaced envelope span
formula above. Tiling reports its parent's span, and subview reports the
smaller of its descriptor span and its parent's span. This permits views of
exact-capacity storage even when a tile envelope extends beyond that storage.

Offset queries use the flattened descriptor without walking parent mappings
in release builds. Validity checks visit each operation in the chain. Views
retain backing ownership and constness through the shared rebind operation.

Type-detectable invalid requests fail compilation. Debug builds diagnose
runtime zero sizes, nested non-divisors, arithmetic overflow, and invalid
coordinate access. Invalid runtime requests have undefined behavior in
release builds. Tile counts use checked ceiling division without adding the
size to the extent.

.. doxygenfunction:: specfem::experimental::layout::tile

Mapping size
------------

Kernels capture views by value, so a derived mapping stores no copy of its
parent. It stores one descriptor (shape, strides, displacement and enabled
flag), at most one ``std::size_t`` span, and the data each earlier level needs
to reject its holes:

* ``permute``, ``group`` and ``ungroup`` store nothing.
* ``tile`` stores the runtime leaves of its parent's shape, which identify the
  overhang of a partial last tile. It stores no tile sizes.
* ``subview`` stores the runtime leaves of its parent's shape and its runtime
  selector values.
* The first transformation of a root layout with logical bounds, such as a
  domain layout, stores the bounds. A root layout without bounds adds nothing.
  A named mapping that derives from a ``Layout`` and declares it as
  ``layout_type``, such as ``specfem::datatype::DomainLayout``, counts as that
  ``Layout``. Any other root mapping, including another type derived from
  ``Layout``, is stored whole, because it can define its own ``valid``.

The first tile or subview, or the first transformation of a root mapping that
is not a ``Layout``, stores the required span. Later levels update it. Static
leaves store nothing. ``extent<I>()`` walks the same stored data back to the
root, so logical extents cost no storage.

A chain of reorganizations of a root layout therefore has the size of that
layout. After the first transformation of a root, a reorganization adds no
stored state. Its ``sizeof`` can still change when it reorders runtime leaves
of different widths, such as ``int`` and ``std::size_t``, because the
descriptor's padding changes. For example, a ``(2, 3)`` layout with ``int``
leaves is 20 bytes with GCC, and stays 20 bytes after ``permute``, ``group``
and ``ungroup``. Tiling a ``(7, 3)`` layout by four, permuting, taking a
subview and permuting again gives 72, 72, 112 and 112 bytes. Derived mappings
are not default-constructible.

Valid intervals and the CuTe bridge
-----------------------------------

``valid_intervals(view)`` returns the exact box of valid coordinates without
reading storage. ``begin`` and ``end`` are tuples of ``std::size_t`` with one
half-open interval per top-level mode, using the scalar first-leaf-fastest
coordinate of that mode. The query works on host and device, takes O(rank)
time, and needs no CuTe or CUDA dependency.

.. code-block:: cpp

    namespace hl = specfem::experimental::layout;
    using Extents = Kokkos::extents<std::size_t, Kokkos::dynamic_extent, 5>;
    const specfem::datatype::DomainLayout<Extents, 4> mapping(10, 5);
    const auto box = hl::valid_intervals(mapping);
    // The envelope of mode 0 has 12 positions; the box is [0, 10) x [0, 5).

A root ``Layout`` reports ``[0, extent)`` in every mode, or its logical bounds
when it has them. A named mapping with ``layout_type``, such as
``DomainLayout``, uses its ``Layout``'s rule. A top-level ``permute`` moves the
intervals with their modes. ``group``, ``ungroup`` and a nested ``permute``
accept only modes without logical bounds, because a bounded mode would no
longer be a rectangle. An empty mapping reports ``[0, 0)`` in every mode.

A group or ungroup that keeps a mode's scalar order, such as wrapping one mode
or regrouping leaves inside a mode, carries that mode's interval unchanged.
Every other case fails to compile with a message that names the cause: a
reorganization that merges, splits or reorders a bounded mode, rank zero, a custom root without
an interval rule (directly or through a derived view), and ``subview`` and
``tile`` until #2273 adds their rules. The rule is conservative, so it also
rejects some rectangular cases, such as a regroup whose bound equals its
envelope. A custom root mapping opts in by specializing
``specfem::experimental::layout_impl::IntervalRule`` with a static ``apply``
that returns one ``FullInterval`` or ``RuntimeInterval`` per mode.

``View::to_cute()`` exports a view to CuTe. It needs a CUDA build configured
with ``SPECFEM_CUTLASS_ROOT`` (a CMake cache path or an environment variable
pointing at a CUTLASS checkout) and an explicit include of
``specfem/experimental/layout/cute.hpp``. Only targets that link
``specfem::cute`` see that header. Without the include, the call fails a
``static_assert`` that names the header. Including it without CuTe support is
an ``#error``. Builds without the root, and non-CUDA builds, are unchanged.

.. code-block:: cpp

    #include "specfem/experimental/layout/cute.hpp"

    const auto [tensor, begin, end] = view.to_cute();

The result is a ``CuteExport``. ``tensor`` covers the envelope, padding
included. Static leaves become ``cute::Int``, or a 64-bit ``cute::C`` for a
static stride above ``INT_MAX``. Runtime shape leaves become ``int`` and
runtime strides become ``std::int64_t``, so offsets past ``INT_MAX`` stay
exact. The pointer is ``cute::make_gmem_ptr`` of the backing pointer plus the
displacement. For every valid coordinate ``c``, the tensor offset plus the
displacement equals ``view.offset(c)``. ``begin`` and ``end`` are
``cute::tuple`` of ``int`` taken from ``valid_intervals``. The export borrows
storage and keeps element constness. The caller keeps the allocation alive
until asynchronous work completes.

An empty view exports a null pointer, zero runtime leaves, unchanged static
leaves and ``[0, 0)`` in every mode. Never dereference the tensor when any
``begin`` equals its ``end``. Rank zero, an empty tuple mode and a static
shape leaf above ``INT_MAX`` fail to compile. Every export on the host checks
that each top-level mode extent fits in ``int``; exports in device code check
it only in debug builds. Debug builds also check that the displaced envelope
span fits the backing capacity. ``cute::size`` of the whole tensor can exceed
``int``, so iterate the box mode by mode. An empty view with static leaves
skips the extent check, so never take ``cute::size`` of an empty export.

.. doxygenfunction:: specfem::experimental::layout::valid_intervals(const Object &)

.. doxygenfunction:: specfem::experimental::layout::valid_intervals(const View<T, Mapping, Storage> &)

.. doxygenstruct:: specfem::experimental::layout::CuteExport
    :members:

Managed storage
---------------

``Layout`` default construction gives a disabled root mapping, the empty state
of a view: dynamic leaves are zero and no coordinate is valid. Its type is
certified like every other root constructor, so a static overlapping or
broadcast descriptor does not compile. Bounded layout types require logical
bounds when constructed from shape/strides, and their rectangular constructor
forms are disabled.

``ManagedView<T, Mapping, MemorySpace>`` aliases the shared ``View`` with managed
flat Kokkos storage. Construct it with a label and an existing mapping to
preserve that exact descriptor. A label and logical extents also work when
``Mapping`` itself is constructible from those extents, as
``specfem::datatype::DomainLayout`` is; ``View`` adds no rule of its own, and a
plain ``Layout`` has no extents constructor. Allocation requests exactly
``mapping.required_span_size()`` elements. Default construction allocates
nothing and is available only for views over a root mapping. A transformed view
is always made from an existing view.

The mapping retains logical bounds separately from its padded shape. A logical
extent of seven in a storage tile of 32 admits indices zero through six.
``valid`` accepts tuple coordinates or scalar variadic indices. Check validity
before access. Supported free transformations retain all parent restrictions and
storage ownership, including transformations performed in a device kernel.

``required_span_size()`` on a mapping or a view is the span its offsets can
reach from the backing pointer. For a padded root it includes the padding.
``storage_span_size()`` reports the declared backing region: borrowed storage
can have excess capacity, and a transformed view reports its parent's storage.

``offset`` returns an offset relative to the original backing pointer. Reuse it
only with a compatible mapping, element type and coordinate origin.
``at_offset(offset)`` on a root returns the element reference at such an
offset, preserving element constness, and taking its address gives the storage
address that contiguous SIMD loads use. Builds with checks abort when the
offset is not below ``required_span_size()``. To compute one offset and apply it
to several fields, call ``require_same_layout(first, other)`` at the site: both
views must have the same mapping type, which a device view and its host mirror
do, and builds with checks abort unless shape, strides, displacement, logical
extents, emptiness and physical span are equal. In release builds it compiles
to nothing. Both are device callable.

.. code-block:: cpp

   const std::size_t offset = xix.offset(ispec, iz, ix);
   hl::require_same_layout(xix, jacobian);
   const float value = xix.at_offset(offset) * jacobian.at_offset(offset);

Views over Kokkos storage report their allocation ``label()``; borrowed
raw-pointer views have none.

The ``flat_storage()`` handle retains managed storage and offers ``data()``,
``size()`` and flat element access. Raw-pointer and unmanaged handles remain
borrowed, including their flat handles. Callers retain external storage until
all asynchronous work completes. Const elements remain const; a const handle
alone does not make mutable elements const.

Every public transformation removes physical-operation root eligibility, even
an identity permutation or a full-range slice. Ordinary handle copies retain
it. Physical mirror/copy/fill operations require a root describing its exact
physical region. Include ``specfem/experimental/layout/physical.hpp`` for these
operations.

Statically invalid requests fail compilation. Debug builds diagnose runtime
bounds, arithmetic, backing-capacity and memory-accessibility violations.
Invalid runtime requests have undefined behavior in release builds.

Views with the same mapping type convert implicitly when the element array
pointers and backing handles convert. Converting to const with the same memory
traits shares ownership. Converting to a handle with the ``Unmanaged`` memory
trait borrows, as with Kokkos, and the caller keeps an owner alive. ``flat_storage()`` preserves element
constness, including when the converted view shares a mutable storage handle.

Physical storage operations
---------------------------

``create_mirror_view(root)`` returns a mutable host view with the same mapping
and full physical span. It uses the native Kokkos host-mirror memory space and
shares storage when that space matches the source and the elements are
mutable. Kokkos retains host-accessible spaces such as CUDA UVM. Other sources
receive a separate managed allocation in their native host-mirror memory space
without copying source values. This includes const-element host sources.
A root over Kokkos storage names that result type as its member
``host_mirror_type``; borrowed raw-pointer and transformed views have no such
member.
A const handle to mutable elements remains writable.

``fill(root, value)`` writes every physical element, including padding and holes.
``deep_copy(destination, source)`` copies that full region. Copy operands must
have compatible layouts and the same underlying element type. The destination
must have mutable elements. Const sources are permitted.
The element type must be trivially copyable. The copy moves raw bytes and never
calls the element's copy assignment, so a type such as one that owns heap memory
would end up shared between source and destination. ``fill`` has no such
restriction because Kokkos assigns each element for non-trivial types.

Every operand must be backed by a Kokkos view, managed or unmanaged, and be an
untransformed root with ``storage_span_size()`` equal
to ``required_span_size()``. Identity permutations and full-range slices also
lose eligibility. Handle copies retain it. No operation restores eligibility.
Incompatible descriptors and invalid exact spans abort in debug builds and
violate release preconditions. Different logical ranks, mismatched element
types and transformed operands fail compilation.

Native storage must also have a contiguous span, so that every element in
``[data(), data() + span())`` belongs to the native view. Each operation checks
``native.span_is_contiguous()`` on every native operand, in every build type,
and throws ``std::runtime_error`` when it is false. This rejects strided and
sliced Kokkos subviews such as ``Kokkos::subview(parent, 1, Kokkos::ALL)`` on a
``LayoutLeft`` parent, whose span covers parent elements the subview does not
select. It also rejects ``AllowPadding`` allocations. Full native allocations
of any rank and contiguous subviews remain eligible, and empty views pass.

These operations run on the host and use default Kokkos transfer completion
semantics. They do not manage dependencies between execution streams. Complete
producer work before transfer and retain borrowed allocations until all related
asynchronous work completes. A shared mirror of borrowed host storage remains
borrowed. A larger allocation may supply an exact-span interior region; the
operations leave storage outside that declared region untouched.

Raw-pointer ``make_view(pointer, span, mapping)`` results carry no memory-space
information, so physical operations reject them at compile time. Wrap the
pointer in an unmanaged Kokkos view tagged with its actual memory space and use
``make_view(native, mapping)``:

.. code-block:: cpp

   using Native = Kokkos::View<float *, Kokkos::HostSpace,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
   const auto root = hl::make_view(Native(pointer, span), mapping);
   hl::fill(root, 0.0f);

.. code-block:: cpp

   #include "specfem/datatype/domain_layout.hpp"
   #include "specfem/experimental/layout/physical.hpp"

   namespace hl = specfem::experimental::layout;
   const auto mapping = specfem::datatype::make_domain_layout<32>(7, 2);
   hl::ManagedView<float, decltype(mapping)> field("field", mapping);
   auto host = hl::create_mirror_view(field);
   hl::fill(host, 0.0f);
   host(6, 1) = 4.0f;
   hl::deep_copy(field, host);

.. doxygenfunction:: specfem::experimental::layout::create_mirror_view

.. doxygenfunction:: specfem::experimental::layout::fill

.. doxygenfunction:: specfem::experimental::layout::deep_copy

.. doxygenfunction:: specfem::experimental::layout::require_same_layout

Runtime layout descriptors
--------------------------

Include ``specfem/experimental/layout/descriptor.hpp`` to inspect a root
through its host handle. ``describe(view)`` owns a snapshot of the mapping's
metadata, including the element kind and size. It works for managed and
borrowed roots, including device allocations. It accepts a ``Layout`` or a
named mapping that declares its equivalent ``Layout`` as ``layout_type``.
The named mapping promises identical state, validity, offsets and span.
Describing a root requires no element access. Static and runtime metadata
with the same values yield equal descriptors.

``encode(descriptor)`` writes the raw metadata as text in this format::

   hl1;<type>;empty=<0|1>;disabled=<0|1>;disp=<n>;shape=<tree>;strides=<tree>;logical=(<n>,...)

The type is ``int<bits>``, ``uint<bits>``, ``float<bits>`` or ``bytes<n>``.
Each tree is a decimal leaf or a parenthesized, comma-separated list of
children. The outer lists contain one entry per top-level mode. A rank-zero
mapping uses empty lists. An explicitly constructed zero-extent mapping is
empty and enabled. A default-constructed mapping is empty and disabled.
``decode(text)`` throws ``std::runtime_error`` on invalid metadata, arithmetic
overflow or an unknown version. Moving a descriptor leaves its source with
a valid disabled rank-zero descriptor for one-byte opaque elements.

``compatible(a, b)`` requires matching element kinds and sizes, logical
extents, and empty and disabled flags. For nonempty roots it also requires the
same displacement, span and physical offset for every valid logical index.
It compares each mode independently by walking leaves in first-leaf-fastest
order, removing singleton leaves, merging contiguous adjacent leaves and
repeatedly clipping the outer leaf to the logical bound. For example, a flat
32-element mode and a mode split into 4 by 8 contiguous elements can be
compatible even though their encoded trees differ. Physical copies include
the entire span, including any padding and holes.

``first_layout_mismatch(a, b)`` returns the first failed check, in
``LayoutMismatch`` declaration order. Compatible pairs return
``std::nullopt``. A mode-offset mismatch can depend on both shape and
strides. Callers can report the failing check alongside the two encoded
descriptors.

.. doxygenclass:: specfem::experimental::layout::LayoutDescriptor
   :members:

.. doxygenfunction:: specfem::experimental::layout::describe

.. doxygenfunction:: specfem::experimental::layout::encode

.. doxygenfunction:: specfem::experimental::layout::decode

.. doxygenfunction:: specfem::experimental::layout::compatible

.. doxygenenum:: specfem::experimental::layout::LayoutMismatch

.. doxygenfunction:: specfem::experimental::layout::first_layout_mismatch
