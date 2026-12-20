#include "spatial.hpp"
#include "nuclear_charges.hpp"
#include "integrals/gaussian3d.hpp"
#include "array_helpers.hpp"
#include <vector>
#include <map>

#ifndef _BASIS_FUNCTION_
#define _BASIS_FUNCTION_

struct PrimitiveData {
    double amplitude;
    double exponent;
};

struct BasisFunctionData {
    struct {
        unsigned int offset;
        unsigned int count;
    } primitives;
    unsigned int shell;
    spatial::Vector position;
    spatial::UByte4 angular;
};

struct ShellData {
    unsigned int principle;
    unsigned int angular;
    struct {
        unsigned int offset;
        unsigned int count;
    } basis_functions;
    unsigned long hash;
};

class BasisFunctionArray {
    std::vector <PrimitiveData> m_gaussian_primitive_data;
    std::vector <BasisFunctionData> m_basis_function_data;
    std::vector <ShellData> m_shell_data;
    // std::vector <PositionsData> m_positions_data;   
    int m_primitive_count = 0;
    int m_basis_function_count = 0;
    int m_shell_count = 0;
    Gaussian3D primitive(
        const BasisFunctionData &basis_function_data, int index) const;
    Gaussian3D primitive(
        int basis_function_index, int primitive_index) const;
    public:
    BasisFunctionArray(
        int number_of_primitives, int number_of_basis_functions);
    // void extend_size(
    //     int number_of_primitives, int number_of_basis_functions);
    void add_basis_function(
        const spatial::Vector &position, const spatial::UByte4 &angular,
        int principle,
        const std::vector<double> &primitive_amplitudes,
        const std::vector<double> &primitive_exponents
    );
    double overlap(int i, int j) const;
    double kinetic(int i, int j) const;
    double nuclear(int i, int j, 
        const NuclearChargesArray &nuclear_charges) const;
    double repulsion_exchange(int i, int j, int k, int l) const;
    double repulsion_exchange(
        int i, int j, int k, int l,
        const array_helpers::SquareArray &re_abab) const;
    int get_number_of_basis_functions() const;

    double evaluate_at(
        int index, const spatial::Vector &r) const;
    double evaluate_at(
        const array_helpers::Array2D &orbitals,
        int index, const spatial::Vector &r
    ) const;
    int primitive_count_at(int index) const;
    int number_of_shells() const;
    ShellData get_shell(int index) const;
    int shell_at(int index) const;
    spatial::Vector get_position(int index) const;
    spatial::UByte4 get_angular(int index) const;
    Gaussian3D get_primitive(int ind_bf, int ind_p) const;
    BasisFunctionArray sort_by_angular() const;
    void print() const;
    std::map<spatial::Vector, std::vector<int>> get_indices_by_position() const;
};

class ShellArray {
    BasisFunctionArray m_basis_functions;

};

#endif
