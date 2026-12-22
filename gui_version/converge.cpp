#include "converge.hpp"
#include <pthread.h>


void converge::iteration(
    array_helpers::Array1D &energies,
    array_helpers::Array2D &next_orbitals,
    const array_helpers::SquareArray &overlap,
    const array_helpers::SquareArray &kinetic_nuclear,
    const array_helpers::Symmetric4 &repulsion_exchange_tensor,
    const array_helpers::Array2D &orbitals) {
    array_helpers::SquareArray
    repulsion = repulsion_exchange_tensor.reduce_2nd3rd(orbitals);
    array_helpers::SquareArray
    exchange = repulsion_exchange_tensor.reduce_1st3rd(orbitals);
    array_helpers::SquareArray
    fock = kinetic_nuclear + (2.0*repulsion - exchange);

    compute_eigenvalues_eigenvectors(
        energies, next_orbitals, overlap, fock);
}

void converge::iteration(
    array_helpers::Array1D &energies_u,
    array_helpers::Array2D &next_orbitals_u,
    array_helpers::Array1D &energies_d,
    array_helpers::Array2D &next_orbitals_d,
    const array_helpers::SquareArray &overlap,
    const array_helpers::SquareArray &kinetic_nuclear,
    const array_helpers::Symmetric4 &repulsion_exchange_tensor,
    const array_helpers::Array2D &orbitals_u,
    const array_helpers::Array2D &orbitals_d
) {
    array_helpers::Array2D orbitals = array_helpers::row_stack(
        orbitals_u, orbitals_d);
    array_helpers::SquareArray
    repulsion = repulsion_exchange_tensor.reduce_2nd3rd(orbitals);
    array_helpers::SquareArray
    exchange_u = repulsion_exchange_tensor.reduce_1st3rd(orbitals_u);
    array_helpers::SquareArray
    exchange_d = repulsion_exchange_tensor.reduce_1st3rd(orbitals_d);
    // printf("Row sizes: %d, %d, %d\n", 
    //        kinetic_nuclear.row_size(), repulsion.row_size(), exchange_u.row_size());
    array_helpers::SquareArray
    fock_u = kinetic_nuclear + (repulsion - exchange_u);
    array_helpers::SquareArray
    fock_d = kinetic_nuclear + (repulsion - exchange_d);
    // for (int i = 0; i < fock_u.row_size(); i++) {
    //     for (int j = 0; j < fock_u.row_size(); j++) {

    //     }
    // }

    compute_eigenvalues_eigenvectors(
        energies_u, next_orbitals_u, overlap, fock_u);
    compute_eigenvalues_eigenvectors(
        energies_d, next_orbitals_d, overlap, fock_d);
}



void single_electron_solve(
    array_helpers::Array1D &energies_next,
    array_helpers::Array2D &orbitals_next,
    const array_helpers::SquareArray &overlap,
    const array_helpers::SquareArray &kinetic_nuclear
) {
    compute_eigenvalues_eigenvectors(
        energies_next, orbitals_next, 
        overlap, kinetic_nuclear);
}

static void closed_new_impl(
    array_helpers::Array1D &energies,
    array_helpers::Array2D &orbitals,
    // std::optional<array_helpers::Array2D> &energies_history,
    int occupied_count,
    const array_helpers::SquareArray &overlap,
    const array_helpers::SquareArray &kinetic_nuclear,
    const array_helpers::Symmetric4 &repulsion_exchange,
    int n_iterations, bool verbose) {
    array_helpers::Array1D energies_iter(occupied_count);
    array_helpers::SquareArray orbitals2( orbitals.row_size());
    single_electron_solve(
        energies_iter, orbitals,
        overlap, kinetic_nuclear);
    array_helpers::SquareArray transform
        = get_eigenvector_diag_inv_sqrt_eigenvalues_matrix(overlap);
    array_helpers::SquareArray transform_transpose 
        = array_helpers::transpose(transform);
    for (int i = 0; i < n_iterations; i++) {
        array_helpers::SquareArray
        repulsion = repulsion_exchange.reduce_2nd3rd(
            orbitals.sub_slice(0, occupied_count));
        array_helpers::SquareArray
        exchange = repulsion_exchange.reduce_1st3rd(
            orbitals.sub_slice(0, occupied_count));
        array_helpers::SquareArray
        fock = kinetic_nuclear + (2.0*repulsion - exchange);
        array_helpers::SquareArray
        fock2 = array_helpers::matmul(
            transform_transpose,
            array_helpers::matmul(fock, transform));
        compute_eigenvalues_eigenvectors(
            energies, orbitals2, fock2);
        orbitals.set_matmul(orbitals2, transform_transpose);
        if (verbose) {
            printf("Iteration: %d\n", i);
            for (int k = 0; k < energies_iter.size(); k++)
                printf("%g\n", energies_iter(k));
            printf(
                "############################################################\n");
        }
    }
}

static const bool USE_NEW_IMPL = false;

void converge::closed(
    array_helpers::Array1D &energies,
    array_helpers::Array2D &orbitals,
    // std::optional<array_helpers::Array2D> &energies_history,
    int occupied_count,
    const array_helpers::SquareArray &overlap,
    const array_helpers::SquareArray &kinetic_nuclear,
    const array_helpers::Symmetric4 &repulsion_exchange,
    int n_iterations, bool verbose) {
    if (USE_NEW_IMPL) {
         closed_new_impl(
            energies,
            orbitals,
            occupied_count,
            overlap,
            kinetic_nuclear,
            repulsion_exchange,
            n_iterations, verbose);
        return;
    }
    array_helpers::Array1D energies_iter(occupied_count);
    array_helpers::Array2D orbitals_iter(
        occupied_count, orbitals.row_size());
    single_electron_solve(
        energies_iter, orbitals_iter,
        overlap, kinetic_nuclear);
    for (int i = 0; i < n_iterations; i++) {
        if (i == n_iterations - 1) {
            iteration(energies, orbitals,
                overlap, kinetic_nuclear, repulsion_exchange,
                orbitals_iter);
        } else {
            iteration(energies_iter, orbitals_iter,
                overlap, kinetic_nuclear, repulsion_exchange,
                orbitals_iter);
        }
        if (verbose) {
            printf("Iteration: %d\n", i);
            for (int k = 0; k < energies_iter.size(); k++)
                printf("%g\n", energies_iter(k));
            printf(
                "############################################################\n");
        }
    }
}

void converge::open(
    array_helpers::Array1D &energies_up,
    array_helpers::Array2D &orbitals_up,
    int occupied_up_count,
    array_helpers::Array1D &energies_down,
    array_helpers::Array2D &orbitals_down,
    int occupied_down_count,
    const array_helpers::SquareArray &overlap,
    const array_helpers::SquareArray &kinetic_nuclear,
    const array_helpers::Symmetric4 &repulsion_exchange,
    int n_iterations, bool verbose) {
    array_helpers::Array1D energies_up_iter(occupied_up_count);
    array_helpers::Array2D orbitals_up_iter(
        occupied_up_count, orbitals_up.row_size());
    array_helpers::Array1D energies_down_iter(occupied_down_count);
    array_helpers::Array2D orbitals_down_iter(
        occupied_down_count, orbitals_down.row_size());
    single_electron_solve(
        energies_up_iter, orbitals_up_iter,
        overlap, kinetic_nuclear);
    single_electron_solve(
        energies_down_iter, orbitals_down_iter,
        overlap, kinetic_nuclear);
    for (int i = 0; i < n_iterations; i++) {
        if (i == n_iterations - 1) {
            iteration(
                energies_up, orbitals_up, 
                energies_down, orbitals_down,
                overlap, kinetic_nuclear, repulsion_exchange,
                orbitals_up_iter, orbitals_down_iter);
        } else {
            iteration(
                energies_up_iter, orbitals_up_iter, 
                energies_down_iter, orbitals_down_iter,
                overlap, kinetic_nuclear, repulsion_exchange,
                orbitals_up_iter, orbitals_down_iter);
        }
        if (verbose) {
            printf("Iteration: %d\n", i);
            int max_size = std::max(occupied_up_count, occupied_down_count);
            for (int k = 0; k < max_size; k++) {
                if (k < energies_up_iter.size())
                    printf("%g\n", energies_up_iter(k));
                if (k < energies_down_iter.size())
                    printf("%g\n", energies_down_iter(k));
            }
            printf(
                "############################################################\n");
        }
    }
}