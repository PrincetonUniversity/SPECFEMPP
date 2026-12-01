#include "specfem/datatype.hpp"
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

namespace {

using T = double;

/**
 * @brief Test matrix multiplication operator for TensorPointViewType
 *
 * Tests the (M×N) * (N×K) → M×K matrix multiplication
 */
TEST(TensorPointViewTypeOperators, MatrixMultiplication2x3_3x2) {
  // Test (2×3) * (3×2) → (2×2) matrix product
  // A = [[1, 2, 3],     B = [[1, 2],
  //      [4, 5, 6]]          [3, 4],
  //                           [5, 6]]
  // Expected C = [[22, 28],  (1*1 + 2*3 + 3*5 = 22, 1*2 + 2*4 + 3*6 = 28)
  //               [49, 64]]  (4*1 + 5*3 + 6*5 = 49, 4*2 + 5*4 + 6*6 = 64)

  auto A = specfem::datatype::TensorPointViewType<T, 2, 3, false>();
  auto B = specfem::datatype::TensorPointViewType<T, 3, 2, false>();

  A(0, 0) = 1.0;
  A(0, 1) = 2.0;
  A(0, 2) = 3.0;
  A(1, 0) = 4.0;
  A(1, 1) = 5.0;
  A(1, 2) = 6.0;

  B(0, 0) = 1.0;
  B(0, 1) = 2.0;
  B(1, 0) = 3.0;
  B(1, 1) = 4.0;
  B(2, 0) = 5.0;
  B(2, 1) = 6.0;

  auto C = A * B;

  EXPECT_DOUBLE_EQ(C(0, 0), 22.0);
  EXPECT_DOUBLE_EQ(C(0, 1), 28.0);
  EXPECT_DOUBLE_EQ(C(1, 0), 49.0);
  EXPECT_DOUBLE_EQ(C(1, 1), 64.0);
}

/**
 * @brief Test matrix multiplication for 3D case
 *
 * Tests (3×3) * (3×3) → (3×3) matrix product
 */
TEST(TensorPointViewTypeOperators, MatrixMultiplication3x3_3x3) {
  // Identity matrix multiplication: I * I = I
  auto I = specfem::datatype::TensorPointViewType<T, 3, 3, false>();
  I(0, 0) = 1.0;
  I(0, 1) = 0.0;
  I(0, 2) = 0.0;
  I(1, 0) = 0.0;
  I(1, 1) = 1.0;
  I(1, 2) = 0.0;
  I(2, 0) = 0.0;
  I(2, 1) = 0.0;
  I(2, 2) = 1.0;

  auto result = I * I;

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double expected = (i == j) ? 1.0 : 0.0;
      EXPECT_DOUBLE_EQ(result(i, j), expected);
    }
  }
}

/**
 * @brief Test scalar multiplication operator
 *
 * Tests operator*= for element-wise scalar multiplication
 */
TEST(TensorPointViewTypeOperators, ScalarMultiplication) {
  auto A = specfem::datatype::TensorPointViewType<T, 2, 2, false>();
  A(0, 0) = 1.0;
  A(0, 1) = 2.0;
  A(1, 0) = 3.0;
  A(1, 1) = 4.0;

  A *= 2.0;

  EXPECT_DOUBLE_EQ(A(0, 0), 2.0);
  EXPECT_DOUBLE_EQ(A(0, 1), 4.0);
  EXPECT_DOUBLE_EQ(A(1, 0), 6.0);
  EXPECT_DOUBLE_EQ(A(1, 1), 8.0);
}

/**
 * @brief Test matrix multiplication with scaling
 *
 * Verifies that matrix product followed by scalar multiplication
 * produces correct results
 */
TEST(TensorPointViewTypeOperators, MatrixMultiplicationWithScaling) {
  // Simple case: (2×2) * (2×2) * scalar
  auto A = specfem::datatype::TensorPointViewType<T, 2, 2, false>();
  A(0, 0) = 1.0;
  A(0, 1) = 2.0;
  A(1, 0) = 3.0;
  A(1, 1) = 4.0;

  auto B = specfem::datatype::TensorPointViewType<T, 2, 2, false>();
  B(0, 0) = 2.0;
  B(0, 1) = 0.0;
  B(1, 0) = 0.0;
  B(1, 1) = 2.0;

  auto C = A * B; // Multiply by 2x2 diagonal matrix
  C *= 0.5;       // Then scale by 0.5

  // A * B should give [[2, 4], [6, 8]]
  // Then C *= 0.5 should give [[1, 2], [3, 4]]
  EXPECT_DOUBLE_EQ(C(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(C(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(C(1, 0), 3.0);
  EXPECT_DOUBLE_EQ(C(1, 1), 4.0);
}

/**
 * @brief Fill a 2x2 and a 3x3 non-symmetric tensor pair with test values.
 *
 * 2x2: A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]
 *   tr(A) = 5, A^s : B^s = 1*5 + 4*8 + 2 * 2.5 * 6.5 = 69.5
 * 3x3: A = [[1, 2, 3], [4, 5, 6], [7, 8, 10]],
 *      B = [[2, 0, 1], [-1, 3, 0], [4, 1, -2]]
 *   tr(A) = 16, A^s : B^s = -3 + 2 * (3 * -0.5 + 5 * 2.5 + 7 * 0.5) = 26
 */
template <bool UseSIMD>
void fill_tensors(specfem::datatype::TensorPointViewType<T, 2, 2, UseSIMD> &A,
                  specfem::datatype::TensorPointViewType<T, 2, 2, UseSIMD> &B) {
  const T a_values[2][2] = { { 1.0, 2.0 }, { 3.0, 4.0 } };
  const T b_values[2][2] = { { 5.0, 6.0 }, { 7.0, 8.0 } };
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      A(i, j) = a_values[i][j];
      B(i, j) = b_values[i][j];
    }
  }
}

template <bool UseSIMD>
void fill_tensors(specfem::datatype::TensorPointViewType<T, 3, 3, UseSIMD> &A,
                  specfem::datatype::TensorPointViewType<T, 3, 3, UseSIMD> &B) {
  const T a_values[3][3] = { { 1.0, 2.0, 3.0 },
                             { 4.0, 5.0, 6.0 },
                             { 7.0, 8.0, 10.0 } };
  const T b_values[3][3] = { { 2.0, 0.0, 1.0 },
                             { -1.0, 3.0, 0.0 },
                             { 4.0, 1.0, -2.0 } };
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      A(i, j) = a_values[i][j];
      B(i, j) = b_values[i][j];
    }
  }
}

TEST(TensorPointViewTypeOperators, Trace2x2) {
  specfem::datatype::TensorPointViewType<T, 2, 2, false> A;
  specfem::datatype::TensorPointViewType<T, 2, 2, false> B;
  fill_tensors(A, B);
  EXPECT_DOUBLE_EQ(specfem::datatype::trace(A), 5.0);
}

TEST(TensorPointViewTypeOperators, Trace3x3) {
  specfem::datatype::TensorPointViewType<T, 3, 3, false> A;
  specfem::datatype::TensorPointViewType<T, 3, 3, false> B;
  fill_tensors(A, B);
  EXPECT_DOUBLE_EQ(specfem::datatype::trace(A), 16.0);
}

TEST(TensorPointViewTypeOperators, SymmetricContraction2x2) {
  specfem::datatype::TensorPointViewType<T, 2, 2, false> A;
  specfem::datatype::TensorPointViewType<T, 2, 2, false> B;
  fill_tensors(A, B);
  EXPECT_DOUBLE_EQ(specfem::datatype::symmetric_contraction(A, B), 69.5);
  EXPECT_DOUBLE_EQ(specfem::datatype::symmetric_contraction(B, A), 69.5);
}

TEST(TensorPointViewTypeOperators, SymmetricContraction3x3) {
  specfem::datatype::TensorPointViewType<T, 3, 3, false> A;
  specfem::datatype::TensorPointViewType<T, 3, 3, false> B;
  fill_tensors(A, B);
  EXPECT_DOUBLE_EQ(specfem::datatype::symmetric_contraction(A, B), 26.0);
  EXPECT_DOUBLE_EQ(specfem::datatype::symmetric_contraction(B, A), 26.0);
}

TEST(TensorPointViewTypeOperators, TraceAndSymmetricContraction2x2SIMD) {
  specfem::datatype::TensorPointViewType<T, 2, 2, true> A;
  specfem::datatype::TensorPointViewType<T, 2, 2, true> B;
  fill_tensors(A, B);
  const auto trace = specfem::datatype::trace(A);
  const auto contraction = specfem::datatype::symmetric_contraction(A, B);
  for (int lane = 0; lane < specfem::datatype::simd<T, true>::size(); ++lane) {
    EXPECT_DOUBLE_EQ(trace[lane], 5.0) << "lane " << lane;
    EXPECT_DOUBLE_EQ(contraction[lane], 69.5) << "lane " << lane;
  }
}

TEST(TensorPointViewTypeOperators, TraceAndSymmetricContraction3x3SIMD) {
  specfem::datatype::TensorPointViewType<T, 3, 3, true> A;
  specfem::datatype::TensorPointViewType<T, 3, 3, true> B;
  fill_tensors(A, B);
  const auto trace = specfem::datatype::trace(A);
  const auto contraction = specfem::datatype::symmetric_contraction(A, B);
  for (int lane = 0; lane < specfem::datatype::simd<T, true>::size(); ++lane) {
    EXPECT_DOUBLE_EQ(trace[lane], 16.0) << "lane " << lane;
    EXPECT_DOUBLE_EQ(contraction[lane], 26.0) << "lane " << lane;
  }
}

} // namespace

// Note: Additional integration tests should verify mathematical equivalence
// with the original explicit stress transformation implementations
