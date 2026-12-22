#include "array_helpers.hpp"

#ifndef _EIGENVALUES_EIGENVECTORS_
#define _EIGENVALUES_EIGENVECTORS_

void compute_eigenvalues_eigenvectors(
    array_helpers::Array1D &eigenvalues,
    array_helpers::Array2D &eigenvectors,
    const array_helpers::SquareArray &overlap,
    const array_helpers::SquareArray &matrix);

array_helpers::SquareArray sqrt(
    const array_helpers::SquareArray &symmetric);

array_helpers::SquareArray get_eigenvector_diag_inv_sqrt_eigenvalues_matrix(
    const array_helpers::SquareArray &symmetric);

void compute_eigenvalues_eigenvectors(
    array_helpers::SquareArray &eigenvalues,
    array_helpers::SquareArray &eigenvectors,
    const array_helpers::SquareArray &matrix
);

void compute_eigenvalues_eigenvectors(
    array_helpers::Array1D &eigenvalues,
    array_helpers::SquareArray &eigenvectors,
    const array_helpers::SquareArray &matrix
);

void compute_eigenvalues_eigenvectors(
    array_helpers::Array1D &eigenvalues,
    array_helpers::Array2D &eigenvectors,
    const array_helpers::SquareArray &matrix
);

#endif

