#pragma once

#include "specfem/mesh_entity.hpp"

#define _CREATE_NAMED_VARIABLE(prefix, postfix)                                \
  BOOST_PP_CAT(prefix, BOOST_PP_CAT(_, postfix))

#define _ACCESS_ELEMENT_ON_DEVICE_CONST(elem, index)                           \
  BOOST_PP_CAT(_, BOOST_PP_SEQ_ELEM(0, elem))(index)

#define _ACCESS_ELEMENT_ON_DEVICE(elem, index)                                 \
  BOOST_PP_SEQ_ELEM(0, elem).at_offset(index)

#define _ACCESS_ELEMENT_ON_HOST(elem, index)                                   \
  BOOST_PP_CAT(h_, BOOST_PP_SEQ_ELEM(0, elem)).at_offset(index)

// A raw offset computed from the first field is reused by every field, so
// builds with checks require each field to share the first field's layout.
#define _REQUIRE_SAME_LAYOUT(first, view)                                      \
  specfem::experimental::layout::require_same_layout(first, view);

// data is (functor, raw offset, first field).
#define _CALL_FUNCTOR_ON_DEVICE_CONST(r, _d, elem)                             \
  _REQUIRE_SAME_LAYOUT(BOOST_PP_TUPLE_ELEM(2, _d), BOOST_PP_SEQ_ELEM(0, elem)) \
  BOOST_PP_TUPLE_ELEM(0, _d)                                                   \
  (_ACCESS_ELEMENT_ON_DEVICE(elem, BOOST_PP_TUPLE_ELEM(1, _d)),                \
   static_cast<std::size_t>(BOOST_PP_SEQ_ELEM(1, elem)));

#define _CALL_FUNCTOR_ON_DEVICE(r, data, elem)                                 \
  _REQUIRE_SAME_LAYOUT(BOOST_PP_TUPLE_ELEM(2, data),                           \
                       BOOST_PP_SEQ_ELEM(0, elem))                             \
  BOOST_PP_TUPLE_ELEM(0, data)                                                 \
  (_ACCESS_ELEMENT_ON_DEVICE(elem, BOOST_PP_TUPLE_ELEM(1, data)),              \
   BOOST_PP_SEQ_ELEM(1, elem));

#define _CALL_FUNCTOR_ON_HOST(r, data, elem)                                   \
  _REQUIRE_SAME_LAYOUT(BOOST_PP_TUPLE_ELEM(2, data),                           \
                       BOOST_PP_CAT(h_, BOOST_PP_SEQ_ELEM(0, elem)))           \
  BOOST_PP_TUPLE_ELEM(0, data)                                                 \
  (_ACCESS_ELEMENT_ON_HOST(elem, BOOST_PP_TUPLE_ELEM(1, data)),                \
   BOOST_PP_SEQ_ELEM(1, elem));

// The first field of the sequence, whose layout gives the raw offset.
#define _FIRST_VIEW(seq) BOOST_PP_SEQ_ELEM(0, BOOST_PP_SEQ_ELEM(0, seq))

#define _DATA_ACCESSOR_2D(seq)                                                 \
  template <typename FunctorType, typename IndexType>                          \
  KOKKOS_INLINE_FUNCTION std::enable_if_t<                                     \
      (std::is_invocable_v<FunctorType, const type_real &, std::size_t> &&     \
       IndexType::dimension_tag == specfem::element::dimension_tag::dim2),     \
      void>                                                                    \
  for_each_on_device(const IndexType &index, FunctorType f) const {            \
    const std::size_t _index =                                                 \
        specfem::medium_container::impl::get_flat_index(_FIRST_VIEW(seq),      \
                                                        index);                \
    BOOST_PP_SEQ_FOR_EACH(_CALL_FUNCTOR_ON_DEVICE_CONST,                       \
                          (f, _index, _FIRST_VIEW(seq)), seq)                  \
  }                                                                            \
  template <typename FunctorType, typename IndexType>                          \
  KOKKOS_INLINE_FUNCTION std::enable_if_t<                                     \
      (!std::is_invocable_v<FunctorType, const type_real &, std::size_t> &&    \
       std::is_invocable_v<FunctorType, type_real &, std::size_t> &&           \
       IndexType::dimension_tag == specfem::element::dimension_tag::dim2),     \
      void>                                                                    \
  for_each_on_device(const IndexType &index, FunctorType f) const {            \
    const std::size_t _index =                                                 \
        specfem::medium_container::impl::get_flat_index(_FIRST_VIEW(seq),      \
                                                        index);                \
    BOOST_PP_SEQ_FOR_EACH(_CALL_FUNCTOR_ON_DEVICE,                             \
                          (f, _index, _FIRST_VIEW(seq)), seq)                  \
  }                                                                            \
  template <typename FunctorType, typename IndexType,                          \
            std::enable_if_t<(IndexType::dimension_tag ==                      \
                              specfem::element::dimension_tag::dim2),          \
                             int> = 0>                                         \
  void for_each_on_host(const IndexType &index, FunctorType f) const {         \
    const std::size_t _index =                                                 \
        specfem::medium_container::impl::get_flat_index(_FIRST_VIEW(seq),      \
                                                        index);                \
    BOOST_PP_SEQ_FOR_EACH(_CALL_FUNCTOR_ON_HOST,                               \
                          (f, _index, _FIRST_VIEW(seq)), seq)                  \
  }

#define _DATA_ACCESSOR_3D(seq)                                                 \
  template <typename FunctorType, typename IndexType>                          \
  KOKKOS_INLINE_FUNCTION std::enable_if_t<                                     \
      (std::is_invocable_v<FunctorType, const type_real &, std::size_t> &&     \
       IndexType::dimension_tag == specfem::element::dimension_tag::dim3),     \
      void>                                                                    \
  for_each_on_device(const IndexType &index, FunctorType f) const {            \
    const std::size_t _index =                                                 \
        specfem::medium_container::impl::get_flat_index(_FIRST_VIEW(seq),      \
                                                        index);                \
    BOOST_PP_SEQ_FOR_EACH(_CALL_FUNCTOR_ON_DEVICE_CONST,                       \
                          (f, _index, _FIRST_VIEW(seq)), seq)                  \
  }                                                                            \
  template <typename FunctorType, typename IndexType>                          \
  KOKKOS_INLINE_FUNCTION std::enable_if_t<                                     \
      (!std::is_invocable_v<FunctorType, const type_real &, std::size_t> &&    \
       std::is_invocable_v<FunctorType, type_real &, std::size_t> &&           \
       IndexType::dimension_tag == specfem::element::dimension_tag::dim3),     \
      void>                                                                    \
  for_each_on_device(const IndexType &index, FunctorType f) const {            \
    const std::size_t _index =                                                 \
        specfem::medium_container::impl::get_flat_index(_FIRST_VIEW(seq),      \
                                                        index);                \
    BOOST_PP_SEQ_FOR_EACH(_CALL_FUNCTOR_ON_DEVICE,                             \
                          (f, _index, _FIRST_VIEW(seq)), seq)                  \
  }                                                                            \
  template <typename FunctorType, typename IndexType,                          \
            std::enable_if_t<(IndexType::dimension_tag ==                      \
                              specfem::element::dimension_tag::dim3),          \
                             int> = 0>                                         \
  void for_each_on_host(const IndexType &index, FunctorType f) const {         \
    const std::size_t _index =                                                 \
        specfem::medium_container::impl::get_flat_index(_FIRST_VIEW(seq),      \
                                                        index);                \
    BOOST_PP_SEQ_FOR_EACH(_CALL_FUNCTOR_ON_HOST,                               \
                          (f, _index, _FIRST_VIEW(seq)), seq)                  \
  }

#define _DEFINE_DOMAIN_VIEW(r, data, elem)                                     \
  domain_view_type BOOST_PP_SEQ_ELEM(0, elem);                                 \
  typename decltype(BOOST_PP_SEQ_ELEM(                                         \
      0, elem))::host_mirror_type BOOST_PP_CAT(h_,                             \
                                               BOOST_PP_SEQ_ELEM(0, elem));

#define _INSTANCE_DEVICE_VIEW2D(r, data, elem)                                 \
  BOOST_PP_SEQ_ELEM(0, elem)                                                   \
  (BOOST_PP_STRINGIZE(BOOST_PP_SEQ_ELEM(0, elem)), nspec, grid.ngllz, grid.ngllx)

#define _INSTANCE_DEVICE_VIEW3D(r, data, elem)                                 \
  BOOST_PP_SEQ_ELEM(0, elem)                                                   \
  (BOOST_PP_STRINGIZE(BOOST_PP_SEQ_ELEM(0, elem)), nspec, grid.ngllz,           \
                      grid.nglly, grid.ngllx)

#define _INSTANCE_HOST_VIEW(r, data, elem)                                     \
  BOOST_PP_CAT(h_, BOOST_PP_SEQ_ELEM(0, elem))                                 \
  (specfem::experimental::layout::create_mirror_view(                          \
      BOOST_PP_SEQ_ELEM(0, elem)))

#define _DATA_DEFINITION(seq)                                                  \
  using domain_view_type = specfem::datatype::DomainView<                      \
      type_real, specfem::element::dimension<dimension_tag>::dim + 1,          \
      Kokkos::DefaultExecutionSpace::memory_space>;                            \
  BOOST_PP_SEQ_FOR_EACH(_DEFINE_DOMAIN_VIEW, _, seq)

#define _DATA_CONSTRUCTORS(seq)                                                \
  data_container() = default;                                                  \
  template <                                                                   \
      specfem::element::dimension_tag U = dimension_tag,                       \
      std::enable_if_t<U == specfem::element::dimension_tag::dim2, int> = 0>   \
  data_container(const int nspec,                                              \
                 const specfem::mesh_entity::element_grid<U> &grid)            \
      : BOOST_PP_SEQ_ENUM(                                                     \
            BOOST_PP_SEQ_TRANSFORM(_INSTANCE_DEVICE_VIEW2D, _, seq)),          \
        BOOST_PP_SEQ_ENUM(                                                     \
            BOOST_PP_SEQ_TRANSFORM(_INSTANCE_HOST_VIEW, _, seq)) {}            \
  template <                                                                   \
      specfem::element::dimension_tag U = dimension_tag,                       \
      std::enable_if_t<U == specfem::element::dimension_tag::dim3, int> = 0>   \
  data_container(const int nspec,                                              \
                 const specfem::mesh_entity::element_grid<U> &grid)            \
      : BOOST_PP_SEQ_ENUM(                                                     \
            BOOST_PP_SEQ_TRANSFORM(_INSTANCE_DEVICE_VIEW3D, _, seq)),          \
        BOOST_PP_SEQ_ENUM(                                                     \
            BOOST_PP_SEQ_TRANSFORM(_INSTANCE_HOST_VIEW, _, seq)) {}

#define _SYNC_DEVICE(r, data, elem)                                            \
  specfem::experimental::layout::deep_copy(                                    \
      BOOST_PP_SEQ_ELEM(0, elem),                                              \
      BOOST_PP_CAT(h_, BOOST_PP_SEQ_ELEM(0, elem)));

#define _SYNC_HOST(r, data, elem)                                              \
  specfem::experimental::layout::deep_copy(                                    \
      BOOST_PP_CAT(h_, BOOST_PP_SEQ_ELEM(0, elem)),                            \
      BOOST_PP_SEQ_ELEM(0, elem));

#define _DATA_SYNCHRONIZE(seq)                                                 \
  void copy_to_device() { BOOST_PP_SEQ_FOR_EACH(_SYNC_DEVICE, _, seq) }        \
  void copy_to_host() { BOOST_PP_SEQ_FOR_EACH(_SYNC_HOST, _, seq) }

#define _ACCESS_DEVICE_VIEW(r, data, elem)                                     \
  BOOST_PP_TUPLE_ELEM(0, data)                                                 \
  (BOOST_PP_SEQ_ELEM(0, elem), BOOST_PP_STRINGIZE(BOOST_PP_SEQ_ELEM(0, elem)));

#define _ACCESS_HOST_VIEW(r, data, elem)                                       \
  BOOST_PP_TUPLE_ELEM(0, data)                                                 \
  (BOOST_PP_CAT(h_, BOOST_PP_SEQ_ELEM(0, elem)),                               \
   BOOST_PP_STRINGIZE(BOOST_PP_SEQ_ELEM(0, elem)));

#define _VIEW_ACCESSOR(seq)                                                    \
  template <typename FunctorType>                                              \
  void for_each_device_view(FunctorType f) const {                             \
    BOOST_PP_SEQ_FOR_EACH(_ACCESS_DEVICE_VIEW, (f), seq)                       \
  }                                                                            \
  template <typename FunctorType>                                              \
  void for_each_host_view(FunctorType f) const {                               \
    BOOST_PP_SEQ_FOR_EACH(_ACCESS_HOST_VIEW, (f), seq)                         \
  }

#define _DATA_CONTAINER_NUMBERED_SEQ(seq)                                      \
  _DATA_DEFINITION(seq)                                                        \
  _DATA_CONSTRUCTORS(seq)                                                      \
  _DATA_ACCESSOR_2D(seq)                                                       \
  _DATA_ACCESSOR_3D(seq)                                                       \
  _VIEW_ACCESSOR(seq)                                                          \
  _DATA_SYNCHRONIZE(seq)

#define _CREATE_SEQUENCE(r, data, i, elem) ((elem)(i))

#define _CREATE_NUMBERED_SEQ(seq)                                              \
  (BOOST_PP_SEQ_FOR_EACH_I(_CREATE_SEQUENCE, _, seq))

#define _DATA_CONTAINER_SEQ(seq)                                               \
  BOOST_PP_EXPAND(_DATA_CONTAINER_NUMBERED_SEQ _CREATE_NUMBERED_SEQ(seq))

#define _ARGS(...) BOOST_PP_VARIADIC_TO_SEQ(__VA_ARGS__)

/**
 * @brief Generate a data container where each element within the variadic
 * argument list is a DomainView.
 *
 * @param ... Variadic arguments representing the names of the DomainView
 * elements.
 *
 * @details This macro creates the following structure:
 * - A data container with a set of DomainView elements, each named according
 * to the provided arguments.
 * - Data container constructor that initializes each DomainView with the
 * specified number of spectral elements (nspec), number of GLL points in z
 * (ngllz), and number of GLL points in x (ngllx).
 * - Accessor methods for iterating over the elements on both device and host.
 * - Synchronization methods to copy data between device and host views.
 * - Accessor methods to iterate over the DomainView elements.
 *
 * Example usage:
 * @code
 * DATA_CONTAINER(rho, kappa)
 * @endcode
 * Generated code, with `hl` standing for `specfem::experimental::layout`:
 * @code
 * using domain_view_type = specfem::datatype::DomainView<
 *     type_real, dim + 1, Kokkos::DefaultExecutionSpace::memory_space>;
 * domain_view_type rho;
 * domain_view_type kappa;
 * typename decltype(rho)::host_mirror_type h_rho;
 * typename decltype(kappa)::host_mirror_type h_kappa;
 * data_container() = default;
 * data_container(const int nspec, const specfem::mesh_entity::element_grid<U>&
 * grid) : rho("rho", nspec, grid.ngllz, grid.ngllx), kappa("kappa", nspec,
 * grid.ngllz, grid.ngllx), h_rho(hl::create_mirror_view(rho)),
 *       h_kappa(hl::create_mirror_view(kappa)) {}
 * data_container(const int nspec, const specfem::mesh_entity::element_grid<U>&
 * grid) : rho("rho", nspec, grid.ngllz, grid.nglly, grid.ngllx), kappa("kappa",
 * nspec, grid.ngllz, grid.nglly, grid.ngllx),
 *       h_rho(hl::create_mirror_view(rho)),
 *       h_kappa(hl::create_mirror_view(kappa)) {}
 * template <typename FunctorType, typename IndexType>
 * KOKKOS_INLINE_FUNCTION
 * void for_each_on_device(const IndexType &index, FunctorType f) const {
 *   const std::size_t _index =
 *       specfem::medium_container::impl::get_flat_index(rho, index);
 *   hl::require_same_layout(rho, rho);
 *   f(rho.at_offset(_index), 0);
 *   hl::require_same_layout(rho, kappa);
 *   f(kappa.at_offset(_index), 1);
 * }
 * template <typename FunctorType, typename IndexType>
 * void for_each_on_host(const IndexType &index, FunctorType f) const {
 *   const std::size_t _index =
 *       specfem::medium_container::impl::get_flat_index(rho, index);
 *   hl::require_same_layout(rho, h_rho);
 *   f(h_rho.at_offset(_index), 0);
 *   hl::require_same_layout(rho, h_kappa);
 *   f(h_kappa.at_offset(_index), 1);
 * }
 * void copy_to_device() {
 *   hl::deep_copy(rho, h_rho);
 *   hl::deep_copy(kappa, h_kappa);
 * }
 * void copy_to_host() {
 *   hl::deep_copy(h_rho, rho);
 *   hl::deep_copy(h_kappa, kappa);
 * }
 * template <typename FunctorType>
 * void for_each_device_view(FunctorType f) const {
 *   f(rho, "rho");
 *   f(kappa, "kappa");
 * }
 * template <typename FunctorType>
 * void for_each_host_view(FunctorType f) const {
 *   f(h_rho, "rho");
 *   f(h_kappa, "kappa");
 * }
 * @endcode
 *
 */
#define DATA_CONTAINER(...) _DATA_CONTAINER_SEQ(_ARGS(__VA_ARGS__))
