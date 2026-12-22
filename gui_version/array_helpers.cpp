#include "array_helpers.hpp"

#include <cmath>
#include <iostream>

namespace array_helpers {

Array1D::Array1D(unsigned int size) {
    m_size = size;
    m_data = std::vector(size, 0.0);
}

Array1D::Array1D(std::vector<double> v) {
    m_data = std::vector(v);
}

double Array1D::operator()(unsigned int i) const {
    if (i >= this->size())
        return 0.0;
    return this->m_data[i];
}

double &Array1D::operator()(unsigned int i) {
    return this->m_data[i];
}

unsigned int Array1D::size() const {
    return this->m_size;
}

SquareArray::SquareArray(unsigned int size) {
    this->m_size = size;
    this->m_data = std::vector<double>(size*size, 0.0);
}

SquareArray::SquareArray(std::vector<std::vector<double>> m) {
    unsigned int size0 = 0;
    if (m.size() > 0)
        size0 = m[0].size();
    unsigned int size1 = m.size();
    unsigned int size = std::min(size0, size1);
    this->m_size = size;
    this->m_data = std::vector<double>(size*size, 0.0);
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++)
            this->operator()(i, j) = m[i][j];
    }
}

double SquareArray::operator()(unsigned int i, unsigned int j) const {
    if (this->row_size() == 0)
        return 0.0;
    return m_data[i*m_size + j];
}

double &SquareArray::operator()(unsigned int i, unsigned int j) {
    return m_data[i*m_size + j];
}

unsigned int SquareArray::row_size() const {
    return m_size;
}

SquareArray SquareArray::operator+(const SquareArray &m) const {
    SquareArray arr2(this->row_size());
    for (int i = 0; i < std::min(row_size(), m.row_size()); i++)
        for (int j = 0; j < std::min(row_size(), m.row_size()); j++)
            arr2(i, j) = m(i, j) + this->operator()(i, j); 
    return arr2;
}

SquareArray SquareArray::operator-(const SquareArray &m) const {
    SquareArray arr2(this->row_size());
    for (int i = 0; i < std::min(row_size(), m.row_size()); i++)
        for (int j = 0; j < std::min(row_size(), m.row_size()); j++)
            arr2(i, j) = this->operator()(i, j) - m(i, j); 
    return arr2;
}

double SquareArray::reduce(const Array2D &m) const {
    // if (m.row_size() != this->row_size())
    //     return 0.0;
    double sum = 0.0;
    for (int m_ind = 0; m_ind < m.row_count(); m_ind++) {
        for (int i = 0; i < this->row_size(); i++) {
            for (int j = 0; j < this->row_size(); j++) {
                sum += m(m_ind, j)*m(m_ind, i)*this->operator()(i, j);
            }
        }
    }
    return sum;
}

double SquareArray::reduce(const Array2D &m1, const Array2D &m2) const {
    if (m1.row_size() != m2.row_size())
        return 0.0;
    if (m1.row_size() != this->row_size())
        return 0.0;
    double sum = 0.0;
    for (int m_ind = 0; m_ind < m1.col_size(); m_ind++) {
        for (int i = 0; i < this->row_size(); i++) {
            for (int j = 0; j < this->row_size(); j++) {
                sum += m1(m_ind, i)*m2(m_ind, j)*this->operator()(i, j);
            }
        }
    }
    return sum;
}

void SquareArray::set_matmul(const SquareArray &a, const SquareArray &b) {
    if (this->row_size() != b.row_size() || this->row_size() != a.row_size() ||
        a.row_size() != b.row_size()) {
        std::printf("set_matmul: matrix size mismatch.\n");
        return;
    }
    for (int i = 0; i < this->row_size(); i++) {
        for (int j = 0; j < this->row_size(); j++) {
            this->operator()(i, j) = 0.0;
            for (int k = 0; k < this->row_size(); k++) {
                this->operator()(i, j) += a(i, k)*b(k, j);
            }
        }
    }
}

void SquareArray::print() const {
    for (int i = 0; i < this->row_size(); i++) {
        for (int j = 0; j < this->row_size(); j++) {
            std::cout << this->operator()(i, j);
            if (j < this->row_size() - 1)
                std::cout << ",";
        }
        std::cout << "\n";
    }
}

SquareArray operator*(double x, const SquareArray &arr) {
    SquareArray arr2(arr.row_size());
    for (int i = 0; i < arr.row_size(); i++)
        for (int j = 0; j < arr.row_size(); j++)
            arr2(i, j) = x*arr(i, j);
    return arr2;
}

Array2D::Array2D(unsigned int col_size, unsigned int row_size) {
    this->m_col_size = col_size;
    this->m_row_size = row_size;
    this->m_data = std::vector<double>(col_size*row_size, 0.0);
}

Array2D::Array2D(std::vector<std::vector<double>> m) {
    if (m.size() > 0)
        m_row_size = m[0].size();
    m_col_size = m.size();
    this->m_data = std::vector<double>(m_col_size*m_row_size, 0.0);
    for (int i = 0; i < m_col_size; i++) {
        for (int j = 0; j < m_row_size; j++)
            this->operator()(i, j) = m[i][j];
    }
}

double Array2D::operator()(unsigned int i, unsigned int j) const {
    if (i >= m_col_size || j >= m_row_size)
        return 0.0;
    return this->m_data[i*m_row_size + j];
}

double &Array2D::operator()(unsigned int i, unsigned int j) {
    // if (i >= m_col_size || j >= m_row_size)
    //     return;
    return this->m_data[i*m_row_size + j];
}

const double *Array2D::c_ptr(unsigned int i) const {
    return (const double *)&this->m_data[i*m_row_size];
}

unsigned int Array2D::row_size() const {
    return this->m_row_size;
}

unsigned int Array2D::row_count() const {
    return this->m_col_size;
}

unsigned int Array2D::col_size() const {
    return this->m_col_size;
}

unsigned int Array2D::column_count() const {
    return this->m_row_size;
}

Array2D Array2D::sub_slice(int a, int b) const {
    if (b < a) {
        return Array2D(1, this->row_size());
    }
    if (b >= this->col_size()) {
        return this->sub_slice(0, this->col_size());
    }
    Array2D res(b - a, this->row_size());
    for (int i = 0, j = a; j < b; i++, j++) {
        for (int col_ind = 0; col_ind < this->row_size(); col_ind++)
            res(i, col_ind) = this->operator()(j, col_ind);
    }
    return res;
}

void Array2D::set_matmul(const SquareArray &a, const SquareArray &b) {
    if (this->row_size() != b.row_size() || this->row_size() != a.row_size() ||
        a.row_size() != b.row_size()) {
        std::printf("set_matmul: matrix size mismatch.\n");
        return;
    }
    for (int i = 0; i < this->col_size(); i++) {
        for (int j = 0; j < this->row_size(); j++) {
            this->operator()(i, j) = 0.0;
            for (int k = 0; k < a.row_size(); k++) {
                this->operator()(i, j) += a(i, k)*b(k, j);
            }
        }
    }
}

Array2D row_stack(const Array2D &a, const Array2D &b) {
    int number_of_columns = std::min(a.column_count(), b.column_count());
    int number_of_rows = a.row_count() + b.row_count();
    Array2D arr(number_of_rows, number_of_columns);
    for (int i = 0; i < a.col_size(); i++)
        for (int j = 0; j < number_of_columns; j++)
            arr(i, j) = a(i, j);
    for (int i = 0; i < b.col_size(); i++)
        for (int j = 0; j < number_of_columns; j++)
            arr(a.col_size() + i, j) = b(i, j);
    return arr;
}

Array2D shuffle_stack(const Array2D &a, const Array2D &b) {
    int number_of_columns = std::min(a.column_count(), b.column_count());
    int number_of_rows = a.row_count() + b.row_count();
    Array2D arr(number_of_rows, number_of_columns);
    if (a.row_count() >= b.row_count()) {
        int k = 0;
        for (int i = 0; i < b.row_count(); i++) {
            for (int j = 0; j < number_of_columns; j++) {
                arr(k, j) = a(i, j);
            }
            k++;
            for (int j = 0; j < number_of_columns; j++) {
                arr(k, j) = b(i, j);
            }
            k++;
        }
        for (int i = b.row_count(); i < a.row_count(); i++) {
            for (int j = 0; j < number_of_columns; j++) {
                arr(k, j) = a(i, j);
            }
            k++;
        }
    } else {
        int k = 0;
        for (int i = 0; i < a.row_count(); i++) {
            for (int j = 0; j < number_of_columns; j++) {
                arr(k, j) = a(i, j);
            }
            k++;
            for (int j = 0; j < number_of_columns; j++) {
                arr(k, j) = b(i, j);
            }
            k++;
        }
        for (int i = a.row_count(); i < b.row_count(); i++) {
            for (int j = 0; j < number_of_columns; j++) {
                arr(k, j) = b(i, j);
            }
            k++;
        }
    }
    return arr;
}

void sort_stack(
    Array1D &dst_1d, Array2D &dst_2d,
    const Array1D &src_1d1, const Array1D &src_1d2,
    const Array2D &src_2d1, const Array2D &src_2d2,
    double eps) {
    int n1 = src_1d1.size();
    int n2 = src_1d2.size();
    int ind = 0, curr1 = 0, curr2 = 0;
    #define ROW_CP(x, curr) \
    for (int i = 0; i < dst_2d.row_size(); i++) \
        { dst_2d(ind, i) = x(curr, i); }
    #define INC(a) { a++; ind++; } 
    while (ind < (n1 + n2)) {
        // std::cout << "curr1: " << curr1 << std::endl;
        // std::cout << "curr2: " << curr2 << std::endl;
        double e1 = (curr1 < n1)? src_1d1(curr1): 1e30;
        double e2 = (curr2 < n2)? src_1d2(curr2): 1e30;
        std::cout << e1 << std::endl;
        std::cout << e2 << std::endl;
        if (std::abs(e1 - e2) <= eps) {
            dst_1d(ind) = e1;
            ROW_CP(src_2d1, curr1);
            INC(curr1);
            dst_1d(ind) = e2;
            ROW_CP(src_2d2, curr2);
            INC(curr2);
        } else if ((e2 - e1) > eps) {
            dst_1d(ind) = e1;
            ROW_CP(src_2d1, curr1);
            INC(curr1);
        } else if ((e1 - e2) > eps) {
            dst_1d(ind) = e2;
            ROW_CP(src_2d2, curr2);
            INC(curr2);
        }
    }
    #undef ROW_CP
    #undef INC
}

Symmetric4::Symmetric4(unsigned int size) {
    this->m_size = size;
    unsigned int size2 = (size*(size + 1))/2;
    this->m_data = std::vector<double>(
        (size2*(size2 + 1))/2, 0.0);
}

unsigned int Symmetric4::get_data_index(
    unsigned int a, unsigned int b,
    unsigned int c, unsigned int d) const {
    // 
    unsigned int n = this->m_size;
    unsigned int symmetric_size2 = (n*(n + 1))/2;
    unsigned int symmetric_size4 = this->get_size();
    if (b < a)
        std::swap(a, b);
    if (d < c)
        std::swap(c, d);
    unsigned int ind_ab 
        = symmetric_size2 - ((n - a)*((n - a) + 1))/2 + (b - a);
    unsigned int ind_cd
        = symmetric_size2 - ((n - c)*((n - c) + 1))/2 + (d - c);
    if (ind_cd < ind_ab)
        std::swap(ind_ab, ind_cd);
    
    return (symmetric_size4 
        - ((symmetric_size2 - ind_ab)*((symmetric_size2 - ind_ab) + 1))/2
        + (ind_cd - ind_ab));
}

unsigned int Symmetric4::get_size() const {
    return this->m_data.size();
}

unsigned int Symmetric4::get_1d_index_from_4d(
    unsigned int a, unsigned int b,
    unsigned int c, unsigned int d) const {
    return this->get_data_index(a, b, c, d);
}

void Symmetric4::set_4d_index_from_1d(
    unsigned int &a, unsigned int &b,
    unsigned int &c, unsigned int &d, int index) const {
    index = 0.0;
    unsigned int total_size = this->get_size();
    unsigned int n = this->m_size;
    unsigned int size2 = (n*(n + 1))/2;
    unsigned int ind2 = total_size - index;
    unsigned int ab = floor(size2
         + sqrt(-8.0*ind2 + 8.0*total_size + 1.0)/2.0 + 1.0/2.0);
    
    // ind2 = size4 - ((size2 - ab)*((size2 - ab) + 1))/2;
    // 2*ind2 = 2*size4 - ((size2 - ab)*((size2 - ab) + 1))
    // 2*ind2 - 2*size4 = -((size2 - ab)*((size2 - ab) + 1))
    // 2*ind2 - 2*size4 = -(size2^2 )

}

double Symmetric4::operator()(
    unsigned int a, unsigned int b,
    unsigned int c, unsigned int d) const {
    // 
    return this->m_data[this->get_data_index(a, b, c, d)];
}

double &Symmetric4::operator()(
    unsigned int a, unsigned int b,
    unsigned int c, unsigned int d) {
    // 
    return this->m_data[this->get_data_index(a, b, c, d)];
}

unsigned int Symmetric4::row_size() const {
    return m_size;
}

//
//
//
//


SquareArray Symmetric4::reduce(
        unsigned int sum_label_a, unsigned int sum_label_b,
        const SquareArray &a, const SquareArray &b) const {
    SquareArray res(this->row_size());
    sum_label_a = sum_label_a % 4;
    sum_label_b = sum_label_b % 4;
    if (sum_label_a == sum_label_b)
        return res;
    unsigned int final_labels[2] = {0, 0};
    unsigned int final_labels_index = 0;
    for (int indices_label = 0; indices_label < 4; indices_label++)
        if (indices_label != sum_label_a && indices_label != sum_label_b)
            final_labels[final_labels_index++] = indices_label;
    // std::cout << "Sum label a: " << sum_label_a << std::endl;
    // std::cout << "Sum label b: " << sum_label_b << std::endl;
    // std::cout << "Final label 0: " << final_labels[0] << std::endl;
    // std::cout << "Final label 1: " << final_labels[1] << std::endl;
    for (int ind0 = 0; ind0 < this->row_size(); ind0++) {
        for (int ind1 = 0; ind1 < this->row_size(); ind1++) {
            for (int m_ind = 0; m_ind < this->row_size(); m_ind++) {
                for (int ind2 = 0; ind2 < this->row_size(); ind2++) {
                    for (int ind3 = 0; ind3 < this->row_size(); ind3++) {
                        int sum_index_a = 0, sum_index_b = 1;
                        int final_index0 = 0, final_index1 = 1;
                        unsigned int indices[4] = {0, 0, 0, 0};
                        switch (sum_label_a) {
                            case 0:
                            sum_index_a = ind0;
                            break;
                            case 1:
                            sum_index_a = ind1;
                            break;
                            case 2:
                            sum_index_a = ind2;
                            break;
                            case 3:
                            sum_index_a = ind3;
                            break;
                            default:
                            break;
                        }
                        switch (sum_label_b) {
                            case 0:
                            sum_index_b = ind0;
                            break;
                            case 1:
                            sum_index_b = ind1;
                            break;
                            case 2:
                            sum_index_b = ind2;
                            break;
                            case 3:
                            sum_index_b = ind3;
                            break;
                            default:
                            break;
                        }
                        switch (final_labels[0]) {
                            case 0:
                            final_index0 = ind0;
                            break;
                            case 1:
                            final_index0 = ind1;
                            break;
                            case 2:
                            final_index0 = ind2;
                            break;
                            case 3:
                            final_index0 = ind3;
                            break;
                            default:
                            break;
                        }
                        switch (final_labels[1]) {
                            case 0:
                            final_index1 = ind0;
                            break;
                            case 1:
                            final_index1 = ind1;
                            break;
                            case 2:
                            final_index1 = ind2;
                            break;
                            case 3:
                            final_index1 = ind3;
                            break;
                            default:
                            break;
                        }
                        indices[sum_label_a] = sum_index_a;
                        indices[sum_label_b] = sum_index_b;
                        indices[final_labels[0]] = final_index0;
                        indices[final_labels[1]] = final_index1;
                        res(final_index0, final_index1)
                            += this->operator()(
                                indices[0], indices[1], 
                                indices[2], indices[3])
                                *a(m_ind, sum_index_a)*b(m_ind, sum_index_b);
                    }

                }
            }
        }
    }
    return res;
}

SquareArray Symmetric4::reduce_last(
    const Array2D &arr1, const Array2D &arr2
) const {
    SquareArray res(this->row_size());
    if (arr1.row_size() != arr2.row_size() &&  arr1.row_size() != this->row_size())
        return res;
    unsigned int mat_col_size = arr1.col_size();
    for (int a = 0; a < this->row_size(); a++) {
        for (int b = a; b < this->row_size(); b++) {
            for (int c = 0; c < this->row_size(); c++) {
                for (int d = c; d < this->row_size(); d++) {
                    for (int m_ind = 0; m_ind < mat_col_size; m_ind++) {
                        double abcd_val = this->operator()(a, b, c, d);
                        double val = abcd_val*arr1(m_ind, c)*arr2(m_ind, d);
                        if (c != d)
                            val += abcd_val*arr1(m_ind, d)*arr2(m_ind, c);
                        res(a, b) += val;
                        if (b != a)
                            res(b, a) += val;
                    }
                }
            }    
        }
    }
    return res;
}

SquareArray Symmetric4::reduce_2nd3rd(const Array2D &arr) const {
    SquareArray res(this->row_size());
    if (arr.row_size() != this->row_size())
        return res;
    unsigned int mat_col_size = arr.col_size();
    for (int a = 0; a < this->row_size(); a++) {
        for (int b = a; b < this->row_size(); b++) {
            double sum_val = 0.0;
            for (int c = 0; c < this->row_size(); c++) {
                for (int d = c; d < this->row_size(); d++) {
                    double abcd_val = this->operator()(a, b, c, d);
                    for (int m_ind = 0; m_ind < mat_col_size; m_ind++) {
                        double arr_mc = arr(m_ind, c);
                        double arr_md = arr(m_ind, d);
                        sum_val += ((c == d)? 1.0: 2.0)
                            *abcd_val*arr_mc*arr_md;
                    }
                }
            }
            res(a, b) = sum_val;
            if (a != b)
                res(b, a) = sum_val;
        }
    }
    return res;
}

SquareArray Symmetric4::reduce_1st3rd(const Array2D &arr) const {
    SquareArray res(this->row_size());
    if (arr.row_size() != this->row_size())
        return res;
    unsigned int mat_col_size = arr.col_size();
    for (int a = 0; a < this->row_size(); a++) {
        for (int b = a; b < this->row_size(); b++) {
            double sum_val = 0.0;
            for (int c = 0; c < this->row_size(); c++) {
                for (int d = 0; d < this->row_size(); d++) {
                    double abcd_val = this->operator()(a, c, b, d);
                    for (int m_ind = 0; m_ind < mat_col_size; m_ind++) {
                        double arr_mc = arr(m_ind, c);
                        double arr_md = arr(m_ind, d);
                        sum_val += abcd_val*arr_mc*arr_md;
                    }
                }
            }
            res(a, b) = sum_val;
            if (a != b)
                res(b, a) = sum_val;
        }
    }
    return res;
}

SquareArray Symmetric4::reduce(
        unsigned int sum_label_a, unsigned int sum_label_b,
        const Array2D &a, const Array2D &b) const {
    SquareArray res(this->row_size());
    sum_label_a = sum_label_a % 4;
    sum_label_b = sum_label_b % 4;
    if (sum_label_a == sum_label_b)
        return res;
    if (a.row_size() != b.row_size() &&  a.row_size() != this->row_size())
        return res;
    unsigned int mat_col_size = a.col_size();
    unsigned int final_labels[2] = {0, 0};
    unsigned int final_labels_index = 0;
    for (int indices_label = 0; indices_label < 4; indices_label++)
        if (indices_label != sum_label_a && indices_label != sum_label_b)
            final_labels[final_labels_index++] = indices_label;
    // std::cout << "Sum label a: " << sum_label_a << std::endl;
    // std::cout << "Sum label b: " << sum_label_b << std::endl;
    // std::cout << "Final label 0: " << final_labels[0] << std::endl;
    // std::cout << "Final label 1: " << final_labels[1] << std::endl;
    for (int m_ind = 0; m_ind < mat_col_size; m_ind++) {
        for (int ind0 = 0; ind0 < this->row_size(); ind0++) {
            for (int ind1 = 0; ind1 < this->row_size(); ind1++) {
                for (int ind2 = 0; ind2 < this->row_size(); ind2++) {
                    for (int ind3 = 0; ind3 < this->row_size(); ind3++) {
                        int sum_index_a = 0, sum_index_b = 0;
                        int final_index0 = 0, final_index1 = 0;
                        unsigned int indices[4] = {0, 0, 0, 0};
                        switch (sum_label_a) {
                            case 0: sum_index_a = ind0;
                            break;
                            case 1: sum_index_a = ind1;
                            break;
                            case 2: sum_index_a = ind2;
                            break;
                            case 3: sum_index_a = ind3;
                            break;
                            default: break;
                        }
                        switch (sum_label_b) {
                            case 0: sum_index_b = ind0;
                            break;
                            case 1: sum_index_b = ind1;
                            break;
                            case 2: sum_index_b = ind2;
                            break;
                            case 3: sum_index_b = ind3;
                            break;
                            default: break;
                        }
                        switch (final_labels[0]) {
                            case 0: final_index0 = ind0;
                            break;
                            case 1: final_index0 = ind1;
                            break;
                            case 2: final_index0 = ind2;
                            break;
                            case 3: final_index0 = ind3;
                            break;
                            default: break;
                        }
                        switch (final_labels[1]) {
                            case 0: final_index1 = ind0;
                            break;
                            case 1: final_index1 = ind1;
                            break;
                            case 2: final_index1 = ind2;
                            break;
                            case 3: final_index1 = ind3;
                            break;
                            default: break;
                        }
                        indices[sum_label_a] = sum_index_a;
                        indices[sum_label_b] = sum_index_b;
                        indices[final_labels[0]] = final_index0;
                        indices[final_labels[1]] = final_index1;
                        res(final_index0, final_index1)
                            += this->operator()(
                                indices[0], indices[1], 
                                indices[2], indices[3])
                                *a(m_ind, sum_index_a)*b(m_ind, sum_index_b);
                    }

                }
            }
        }
    }
    return res;
}

double 
Symmetric4::reduce(
    int n_label1, int n_label2,
    const Array2D &n_arr1, const Array2D &n_arr2,
    int m_label1, int m_label2,
    const Array2D &m_arr1, const Array2D &m_arr2) const {
    if (n_arr1.col_size() != n_arr2.col_size())
        return 0.0;
    if (n_arr1.row_size() != this->row_size() || 
        n_arr1.row_size() != n_arr2.row_size())
        return 0.0;
    if (m_arr1.col_size() != m_arr2.col_size())
        return 0.0;
    if (m_arr1.row_size() != this->row_size() || 
        m_arr1.row_size() != m_arr2.row_size())
        return 0.0;
    unsigned int n_size = n_arr1.col_size();
    unsigned int m_size = m_arr1.col_size();
    double sum = 0.0;
    for (int m = 0; m < m_size; m++) {
        for (int n = 0; n < n_size; n++) {
            for (int i = 0; i < this->row_size(); i++) {
                for (int j = 0; j < this->row_size(); j++) {
                    for (int k = 0; k < this->row_size(); k++) {
                        for (int l = 0; l < this->row_size(); l++) {
                            int m_index1 = (m_label1 == 0)? i: 
                                ((m_label1 == 1)? j: ((m_label1 == 2)? k: l));
                            int m_index2 = (m_label2 == 0)? i: 
                                ((m_label2 == 1)? j: ((m_label2 == 2)? k: l));
                            int n_index1 = (n_label1 == 0)? i: 
                                ((n_label1 == 1)? j: ((n_label1 == 2)? k: l));
                            int n_index2 = (n_label2 == 0)? i: 
                                ((n_label2 == 1)? j: ((n_label2 == 2)? k: l));
                            sum += this->operator()(i, j, k, l)
                                *m_arr1(m, m_index1)*m_arr2(m, m_index2)
                                *n_arr1(n, n_index1)*n_arr2(n, n_index2);
                        }
                    }
                }
            }
        }
    }
    return sum;

}

double Symmetric4::reduce(
    int n_label1, int n_label2,
    const Array1D &n_arr1, const Array1D &n_arr2,
    int m_label1, int m_label2,
    const Array1D &m_arr1, const Array1D &m_arr2) const {
    if (n_arr1.size() != this->row_size() || 
        n_arr1.size() != n_arr2.size())
        return 0.0;
    if (m_arr1.size() != this->row_size() || 
        m_arr1.size() != m_arr2.size())
        return 0.0;
    double sum = 0.0;
    for (int i = 0; i < this->row_size(); i++) {
        for (int j = 0; j < this->row_size(); j++) {
            for (int k = 0; k < this->row_size(); k++) {
                for (int l = 0; l < this->row_size(); l++) {
                    int m_index1 = (m_label1 == 0)? i: 
                        ((m_label1 == 1)? j: ((m_label1 == 2)? k: l));
                    int m_index2 = (m_label2 == 0)? i: 
                        ((m_label2 == 1)? j: ((m_label2 == 2)? k: l));
                    int n_index1 = (n_label1 == 0)? i: 
                        ((n_label1 == 1)? j: ((n_label1 == 2)? k: l));
                    int n_index2 = (n_label2 == 0)? i: 
                        ((n_label2 == 1)? j: ((n_label2 == 2)? k: l));
                    sum += this->operator()(i, j, k, l)
                        *m_arr1(m_index1)*m_arr2(m_index2)
                        *n_arr1(n_index1)*n_arr2(n_index2);
                }
            }
        }
    }
    return sum;
}

double Symmetric4::reduce(
    int n_label1, int n_label2,
    const double *n_arr1, const double *n_arr2,
    int m_label1, int m_label2,
    const double *m_arr1, const double *m_arr2) const {
    double sum = 0.0;
    for (int i = 0; i < this->row_size(); i++) {
        for (int j = 0; j < this->row_size(); j++) {
            for (int k = 0; k < this->row_size(); k++) {
                for (int l = 0; l < this->row_size(); l++) {
                    int m_index1 = (m_label1 == 0)? i: 
                        ((m_label1 == 1)? j: ((m_label1 == 2)? k: l));
                    int m_index2 = (m_label2 == 0)? i: 
                        ((m_label2 == 1)? j: ((m_label2 == 2)? k: l));
                    int n_index1 = (n_label1 == 0)? i: 
                        ((n_label1 == 1)? j: ((n_label1 == 2)? k: l));
                    int n_index2 = (n_label2 == 0)? i: 
                        ((n_label2 == 1)? j: ((n_label2 == 2)? k: l));
                    sum += this->operator()(i, j, k, l)
                        *m_arr1[m_index1]*m_arr2[m_index2]
                        *n_arr1[n_index1]*n_arr2[n_index2];
                }
            }
        }
    }
    return sum;
}


//
//
//
//

HypercubeArray::HypercubeArray(unsigned int size) {
    this->m_size = size;
    this->m_data = std::vector<double>(size*size*size*size, 0.0);
}

HypercubeArray
::HypercubeArray(
    std::vector<std::vector<std::vector<std::vector<double>>>> a) {
    unsigned int size0 = 0, size1 = 0, size2 = 0, size3 = 0;
    // TODO: check each subrows are of the same size.
    if (a.size() > 0 
        && a[0].size() > 0 
        && a[0][0].size() > 0 
        && a[0][0][0].size() > 0)
        size3 = a[0][0][0].size();
    if (a.size() > 0 
        && a[0].size() > 0 
        && a[0][0].size() > 0)
        size2 = a[0][0].size();
    if (a.size() > 0 
        && a[0].size() > 0)
        size1 = a[0].size();
    if (a.size() > 0)
        size0 = a.size();
    int size = std::min(std::min(std::min(size0, size1), size2), size3);
    for (int a_ = 0; a_ < size; a_++)
        for (int b = 0; b < size; b++)
            for (int c = 0; c < size; c++)
                for (int d = 0; d < size; d++)
                    this->operator()(a_, b, c, d)
                        = a[a_][b][c][d];

}

// SquareArraySlice HypercubeArray::operator()(
//     unsigned int a, unsigned int b) {
//     return SquareArraySlice(*this, a, b);
// }

double HypercubeArray::operator()(
    unsigned int a, unsigned int b, 
    unsigned int c, unsigned int d) const {
    if (this->row_size() == 0)
        return 0.0;
    unsigned int n = m_size;
    return m_data[a*n*n*n + b*n*n + c*n + d];
}

void HypercubeArray::operator()(
    unsigned int i, unsigned int j, 
    SquareArraySlice slice) {
    unsigned int n = m_size;
    for (int a = 0; a < std::min(slice.row_size(), n); a++)
        for (int b = 0; b < std::min(slice.row_size(), n); b++)
            this->operator()(i, j, a, b) = slice(a, b);
}

void HypercubeArray::operator()(
    unsigned int i, unsigned int j,
    const SquareArray &square_arr) {
    unsigned int n = m_size;
    for (int a = 0; a < std::min(square_arr.row_size(), n); a++)
        for (int b = 0; b < std::min(square_arr.row_size(), n); b++)
            this->operator()(i, j, a, b) = square_arr(a, b);
}

double &HypercubeArray::operator()(
    unsigned int a, unsigned int b, 
    unsigned int c, unsigned int d){
    unsigned int n = m_size;
    return m_data[a*n*n*n + b*n*n + c*n + d];
}

SquareArray HypercubeArray::reduce(
        unsigned int sum_label_a, unsigned int sum_label_b,
        const SquareArray &a, const SquareArray &b) const {
    SquareArray res(this->row_size());
    sum_label_a = sum_label_a % 4;
    sum_label_b = sum_label_b % 4;
    if (sum_label_a == sum_label_b)
        return res;
    unsigned int final_labels[2] = {0, 0};
    unsigned int final_labels_index = 0;
    for (int indices_label = 0; indices_label < 4; indices_label++)
        if (indices_label != sum_label_a && indices_label != sum_label_b)
            final_labels[final_labels_index++] = indices_label;
    // std::cout << "Sum label a: " << sum_label_a << std::endl;
    // std::cout << "Sum label b: " << sum_label_b << std::endl;
    // std::cout << "Final label 0: " << final_labels[0] << std::endl;
    // std::cout << "Final label 1: " << final_labels[1] << std::endl;
    for (int ind0 = 0; ind0 < this->row_size(); ind0++) {
        for (int ind1 = 0; ind1 < this->row_size(); ind1++) {
            for (int m_ind = 0; m_ind < this->row_size(); m_ind++) {
                for (int ind2 = 0; ind2 < this->row_size(); ind2++) {
                    for (int ind3 = 0; ind3 < this->row_size(); ind3++) {
                        int sum_index_a = 0, sum_index_b = 1;
                        int final_index0 = 0, final_index1 = 1;
                        unsigned int indices[4] = {0, 0, 0, 0};
                        switch (sum_label_a) {
                            case 0:
                            sum_index_a = ind0;
                            break;
                            case 1:
                            sum_index_a = ind1;
                            break;
                            case 2:
                            sum_index_a = ind2;
                            break;
                            case 3:
                            sum_index_a = ind3;
                            break;
                            default:
                            break;
                        }
                        switch (sum_label_b) {
                            case 0:
                            sum_index_b = ind0;
                            break;
                            case 1:
                            sum_index_b = ind1;
                            break;
                            case 2:
                            sum_index_b = ind2;
                            break;
                            case 3:
                            sum_index_b = ind3;
                            break;
                            default:
                            break;
                        }
                        switch (final_labels[0]) {
                            case 0:
                            final_index0 = ind0;
                            break;
                            case 1:
                            final_index0 = ind1;
                            break;
                            case 2:
                            final_index0 = ind2;
                            break;
                            case 3:
                            final_index0 = ind3;
                            break;
                            default:
                            break;
                        }
                        switch (final_labels[1]) {
                            case 0:
                            final_index1 = ind0;
                            break;
                            case 1:
                            final_index1 = ind1;
                            break;
                            case 2:
                            final_index1 = ind2;
                            break;
                            case 3:
                            final_index1 = ind3;
                            break;
                            default:
                            break;
                        }
                        indices[sum_label_a] = sum_index_a;
                        indices[sum_label_b] = sum_index_b;
                        indices[final_labels[0]] = final_index0;
                        indices[final_labels[1]] = final_index1;
                        res(final_index0, final_index1)
                            += this->operator()(
                                indices[0], indices[1], 
                                indices[2], indices[3])
                                *a(m_ind, sum_index_a)*b(m_ind, sum_index_b);
                    }

                }
            }
        }
    }
    return res;
}

SquareArray HypercubeArray::reduce(
        unsigned int sum_label_a, unsigned int sum_label_b,
        const Array2D &a, const Array2D &b) const {
    SquareArray res(this->row_size());
    sum_label_a = sum_label_a % 4;
    sum_label_b = sum_label_b % 4;
    if (sum_label_a == sum_label_b)
        return res;
    if (a.row_size() != b.row_size() &&  a.row_size() != this->row_size())
        return res;
    unsigned int mat_col_size = a.col_size();
    unsigned int final_labels[2] = {0, 0};
    unsigned int final_labels_index = 0;
    for (int indices_label = 0; indices_label < 4; indices_label++)
        if (indices_label != sum_label_a && indices_label != sum_label_b)
            final_labels[final_labels_index++] = indices_label;
    // std::cout << "Sum label a: " << sum_label_a << std::endl;
    // std::cout << "Sum label b: " << sum_label_b << std::endl;
    // std::cout << "Final label 0: " << final_labels[0] << std::endl;
    // std::cout << "Final label 1: " << final_labels[1] << std::endl;
    for (int m_ind = 0; m_ind < mat_col_size; m_ind++) {
        for (int ind0 = 0; ind0 < this->row_size(); ind0++) {
            for (int ind1 = 0; ind1 < this->row_size(); ind1++) {
                for (int ind2 = 0; ind2 < this->row_size(); ind2++) {
                    for (int ind3 = 0; ind3 < this->row_size(); ind3++) {
                        int sum_index_a = 0, sum_index_b = 0;
                        int final_index0 = 0, final_index1 = 0;
                        unsigned int indices[4] = {0, 0, 0, 0};
                        switch (sum_label_a) {
                            case 0: sum_index_a = ind0;
                            break;
                            case 1: sum_index_a = ind1;
                            break;
                            case 2: sum_index_a = ind2;
                            break;
                            case 3: sum_index_a = ind3;
                            break;
                            default: break;
                        }
                        switch (sum_label_b) {
                            case 0: sum_index_b = ind0;
                            break;
                            case 1: sum_index_b = ind1;
                            break;
                            case 2: sum_index_b = ind2;
                            break;
                            case 3: sum_index_b = ind3;
                            break;
                            default: break;
                        }
                        switch (final_labels[0]) {
                            case 0: final_index0 = ind0;
                            break;
                            case 1: final_index0 = ind1;
                            break;
                            case 2: final_index0 = ind2;
                            break;
                            case 3: final_index0 = ind3;
                            break;
                            default: break;
                        }
                        switch (final_labels[1]) {
                            case 0: final_index1 = ind0;
                            break;
                            case 1: final_index1 = ind1;
                            break;
                            case 2: final_index1 = ind2;
                            break;
                            case 3: final_index1 = ind3;
                            break;
                            default: break;
                        }
                        indices[sum_label_a] = sum_index_a;
                        indices[sum_label_b] = sum_index_b;
                        indices[final_labels[0]] = final_index0;
                        indices[final_labels[1]] = final_index1;
                        res(final_index0, final_index1)
                            += this->operator()(
                                indices[0], indices[1], 
                                indices[2], indices[3])
                                *a(m_ind, sum_index_a)*b(m_ind, sum_index_b);
                    }

                }
            }
        }
    }
    return res;
}

double 
HypercubeArray::reduce(
    int n_label1, int n_label2,
    const Array2D &n_arr1, const Array2D &n_arr2,
    int m_label1, int m_label2,
    const Array2D &m_arr1, const Array2D &m_arr2) const {
    if (n_arr1.col_size() != n_arr2.col_size())
        return 0.0;
    if (n_arr1.row_size() != this->row_size() || 
        n_arr1.row_size() != n_arr2.row_size())
        return 0.0;
    if (m_arr1.col_size() != m_arr2.col_size())
        return 0.0;
    if (m_arr1.row_size() != this->row_size() || 
        m_arr1.row_size() != m_arr2.row_size())
        return 0.0;
    unsigned int n_size = n_arr1.col_size();
    unsigned int m_size = m_arr1.col_size();
    double sum = 0.0;
    for (int m = 0; m < m_size; m++) {
        for (int n = 0; n < n_size; n++) {
            for (int i = 0; i < this->row_size(); i++) {
                for (int j = 0; j < this->row_size(); j++) {
                    for (int k = 0; k < this->row_size(); k++) {
                        for (int l = 0; l < this->row_size(); l++) {
                            int m_index1 = (m_label1 == 0)? i: 
                                ((m_label1 == 1)? j: ((m_label1 == 2)? k: l));
                            int m_index2 = (m_label2 == 0)? i: 
                                ((m_label2 == 1)? j: ((m_label2 == 2)? k: l));
                            int n_index1 = (n_label1 == 0)? i: 
                                ((n_label1 == 1)? j: ((n_label1 == 2)? k: l));
                            int n_index2 = (n_label2 == 0)? i: 
                                ((n_label2 == 1)? j: ((n_label2 == 2)? k: l));
                            sum += this->operator()(i, j, k, l)
                                *m_arr1(m, m_index1)*m_arr2(m, m_index2)
                                *n_arr1(n, n_index1)*n_arr2(n, n_index2);
                        }
                    }
                }
            }
        }
    }
    return sum;

}

double HypercubeArray::reduce(
    int n_label1, int n_label2,
    const Array1D &n_arr1, const Array1D &n_arr2,
    int m_label1, int m_label2,
    const Array1D &m_arr1, const Array1D &m_arr2) const {
    if (n_arr1.size() != this->row_size() || 
        n_arr1.size() != n_arr2.size())
        return 0.0;
    if (m_arr1.size() != this->row_size() || 
        m_arr1.size() != m_arr2.size())
        return 0.0;
    double sum = 0.0;
    for (int i = 0; i < this->row_size(); i++) {
        for (int j = 0; j < this->row_size(); j++) {
            for (int k = 0; k < this->row_size(); k++) {
                for (int l = 0; l < this->row_size(); l++) {
                    int m_index1 = (m_label1 == 0)? i: 
                        ((m_label1 == 1)? j: ((m_label1 == 2)? k: l));
                    int m_index2 = (m_label2 == 0)? i: 
                        ((m_label2 == 1)? j: ((m_label2 == 2)? k: l));
                    int n_index1 = (n_label1 == 0)? i: 
                        ((n_label1 == 1)? j: ((n_label1 == 2)? k: l));
                    int n_index2 = (n_label2 == 0)? i: 
                        ((n_label2 == 1)? j: ((n_label2 == 2)? k: l));
                    sum += this->operator()(i, j, k, l)
                        *m_arr1(m_index1)*m_arr2(m_index2)
                        *n_arr1(n_index1)*n_arr2(n_index2);
                }
            }
        }
    }
    return sum;
}

double HypercubeArray::reduce(
    int n_label1, int n_label2,
    const double *n_arr1, const double *n_arr2,
    int m_label1, int m_label2,
    const double *m_arr1, const double *m_arr2) const {
    double sum = 0.0;
    for (int i = 0; i < this->row_size(); i++) {
        for (int j = 0; j < this->row_size(); j++) {
            for (int k = 0; k < this->row_size(); k++) {
                for (int l = 0; l < this->row_size(); l++) {
                    int m_index1 = (m_label1 == 0)? i: 
                        ((m_label1 == 1)? j: ((m_label1 == 2)? k: l));
                    int m_index2 = (m_label2 == 0)? i: 
                        ((m_label2 == 1)? j: ((m_label2 == 2)? k: l));
                    int n_index1 = (n_label1 == 0)? i: 
                        ((n_label1 == 1)? j: ((n_label1 == 2)? k: l));
                    int n_index2 = (n_label2 == 0)? i: 
                        ((n_label2 == 1)? j: ((n_label2 == 2)? k: l));
                    sum += this->operator()(i, j, k, l)
                        *m_arr1[m_index1]*m_arr2[m_index2]
                        *n_arr1[n_index1]*n_arr2[n_index2];
                }
            }
        }
    }
    return sum;
}

unsigned int HypercubeArray::row_size() const {
    return m_size;
}

// SquareArraySlice::SquareArraySlice(HypercubeArray &arr, int i, int j) {
//     this->m_size = arr.row_size();
//     m_data_ptr = &arr(i, j, 0, 0);
// }

double SquareArraySlice::operator()(unsigned int i, unsigned int j) const {
    return m_data_ptr[i*m_size + j];
}

unsigned int SquareArraySlice::row_size() const {
    return m_size;
}

SquareArray outer(const Array2D &m) {
    SquareArray o(m.row_size());
    for (int i = 0; i < o.row_size(); i++) {
        for (int j = i; j < o.row_size(); j++) {
            o(i, j) = 0.0;
            for (int n = 0; n < m.row_count(); n++) {
                double val = m(n, i)*m(n, j);
                o(i, j) += val;
                if (j > i)
                    o(j, i) += val;
            }
        }
    }
    return o;
}

SquareArray matmul(const SquareArray &a, const SquareArray &b) {
    SquareArray c(a.row_size());
    // if (a.row_size() != b.row_size())
    //     return c;
    for (int i = 0; i < c.row_size(); i++) {
        for (int j = 0; j < c.row_size(); j++) {
            c(i, j) = 0.0;
            for (int k = 0; k < c.row_size(); k++) {
                c(i, j) += a(i, k)*b(k, j);
            }
        }
    }
    return c;
}

SquareArray transpose(const SquareArray &a) {
    SquareArray b(a.row_size());
    // if (a.row_size() != b.row_size())
    //     return c;
    for (int j = 0; j < a.row_size(); j++) {
        for (int k = 0; k < a.row_size(); k++) {
            b(j, k) = a(k, j);
        }
    }
    return b;
}

void test1() {
    HypercubeArray arr(3);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                for (int l = 0; l < 3; l++) {
                    arr(i, j, k, l) = i + j + k + l;
                }
            }
        }
    }
    SquareArray a(
        {
            {1, 2, 3}, 
            {4, 5, 6}, 
            {7, 8, 9}}
    );
    SquareArray b(
        {
            {1, -1, 1}, 
            {1,0, 1}, 
            {1, 1, 1}}
    );
    SquareArray res = arr.reduce(2, 3, a, b);
    // for (int i = 0; i < 3; i++) {
    //     for (int j = 0; j < 3; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }
    SquareArray answer = SquareArray(
        {{228.0, 336.0, 444.0},
         {336.0, 444.0, 552.0}, 
         {444.0, 552.0, 660.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }

}

void test2() {
    HypercubeArray arr(2);
    arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    SquareArray a({{1, 2}, {4, 5}});
    SquareArray b({{1, -1}, {1,0}}); 
    SquareArray res = arr.reduce(2, 3, a, b);

    // for (int i = 0; i < 2; i++) {
    //     for (int j = 0; j < 2; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }

    SquareArray answer = SquareArray(
        {{16.0, 52.0}, {-29.0, 9.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }
}

void test3() {
    HypercubeArray arr(2);
    arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    SquareArray a({{1, 2}, {4, 5}});
    SquareArray b({{1, -1}, {1,0}}); 
    SquareArray res = arr.reduce(1, 3, a, b);

    // for (int i = 0; i < 2; i++) {
    //     for (int j = 0; j < 2; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }

    SquareArray answer = SquareArray(
        {{26.0, 44.0}, {-12.0, -4.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }
}

void test4() {
    HypercubeArray arr(2);
    arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    SquareArray a({{1, 2}, {4, 5}});
    SquareArray b({{1, -1}, {1,0}}); 
    SquareArray res = arr.reduce(0, 3, a, b);

    // for (int i = 0; i < 2; i++) {
    //     for (int j = 0; j < 2; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }

    SquareArray answer = SquareArray(
        {{-19.0, -1.0}, {24.0, 32.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }
}

void test5() {
    HypercubeArray arr(2);
    arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    SquareArray a({{1, 2}, {4, 5}});
    SquareArray b({{1, -1}, {1,0}}); 
    SquareArray res = arr.reduce(2, 0, a, b);

    // for (int i = 0; i < 2; i++) {
    //     for (int j = 0; j < 2; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }

    SquareArray answer = SquareArray(
        {{34.0, 43.0}, {71.0, 83.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }
}

void test6() {
    // HypercubeArray arr(2);
    // arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    // arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    // arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    // arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    // arr(0 , 0, arr(1, 1));
    // arr(0 , 1, arr(1, 0));
    // HypercubeArray answer(2);
    // answer(0, 0, SquareArray({{1, 1}, {1, 1}}));
    // answer(0, 1, SquareArray({{-4, -3}, {-2, -1}}));
    // answer(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    // answer(1, 1, SquareArray({{1, 1}, {1, 1}}));
    // std::vector<std::vector<int>> indices {};
    // for (int i = 0; i < 2; i++)
    //     for (int j = 0; j < 2; j++)
    //         for (int k = 0; k < 2; k++)
    //             for (int l_ = 0; l_ < 2; l_++)
    //                 if (std::abs(answer(i, j, k, l_) 
    //                         - arr(i, j, k, l_)) > 1e-40)
    //                     indices.push_back({i, j, k, l_});
    // if (indices.size() > 0) {
    //     std::cout << "Test case failed: " << std::endl;
    //     for (auto &index: indices) {
    //         std::cout << "Expected " << answer(
    //             index[0], index[1], index[2], index[3])
    //             << " at (" << index[0] << ", " << index[1] << ").\n";
    //         std::cout << "Got " 
    //             << arr(index[0], index[1], index[2], index[3]) << " instead.\n";
    //     }
    // }
}

void test7() {
    HypercubeArray arr(2);
    arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    Array2D a({{1, 2}, {4, 5}, {1, 1}});
    Array2D b({{1, -1}, {1,0}, {1, -2}});
    SquareArray res = arr.reduce(2, 0, a, b);

    // for (int i = 0; i < 2; i++) {
    //     for (int j = 0; j < 2; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }

    SquareArray answer = SquareArray(
        {{50.0, 57.0}, {79.0, 93.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }
}

void test8() {
    HypercubeArray arr(2);
    arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    Array2D a({
        {1, 2}, 
        {4, 5}, 
        {1, 1},
        {0, -3}
    });
    Array2D b({
        {1, -1}, 
        {1,0}, 
        {1, -2},
        {0, 1}
    });
    SquareArray res = arr.reduce(2, 3, a, b);

    // for (int i = 0; i < 2; i++) {
    //     for (int j = 0; j < 2; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }

    SquareArray answer = SquareArray(
        {{-4.0, 12.0}, {-24.0, 4.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }
}

void test9() {
    HypercubeArray arr(2);
    arr(0, 0, SquareArray({{1, 2}, {3, 4}}));
    arr(0, 1, SquareArray({{5, 6}, {7, 8}}));
    arr(1, 0, SquareArray({{-4, -3}, {-2, -1}}));
    arr(1, 1, SquareArray({{1, 1}, {1, 1}}));
    Array2D a({
        {1, 2}, 
        {4, 5}, 
        {1, 1},
        {0, -3}
    });
    Array2D b({
        {1, -1}, 
        {1,0}, 
        {1, -2},
        {0, 1}
    });
    SquareArray res = arr.reduce(1, 3, a, b);

    // for (int i = 0; i < 2; i++) {
    //     for (int j = 0; j < 2; j++)
    //         std::cout << i << ", " << j << ": " << res(i, j) << std::endl;
    // }

    SquareArray answer = SquareArray(
        {{-2.0, 6.0}, {-14.0, -8.0}});
    std::vector<std::vector<int>> indices {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (std::abs(answer(i, j) - res(i, j)) > 1e-40) {
                indices.push_back({i, j});
            }
        }
    }
    if (indices.size() > 0) {
        std::cout << "Test case failed: " << std::endl;
        for (auto &index: indices) {
            std::cout << "Expected " << answer(index[0], index[1])
                << " at (" << index[0] << ", " << index[1] << ").\n";
            std::cout << "Got " 
                << res(index[0], index[1]) << " instead.\n";
        }
    }
}

static void symmetrize(
    HypercubeArray &arr, int i, int j, int k, int l, double x) {
    arr(i, j, k, l) = x;
    arr(j, i, k, l) = x;
    arr(i, j, l, k) = x;
    arr(j, i, l, k) = x;
    arr(k, l, i, j) = x;
    arr(l, k, i, j) = x;
    arr(k, l, j, i) = x;
    arr(l, k, j, i) = x;
}

void test10() {
    Symmetric4 arr = Symmetric4(2);
    arr(0, 0, 0, 0) = 2.0;
    arr(0, 0, 0, 1) = -1.0;
    arr(0, 0, 1, 0) = 3.0;
    arr(0, 0, 1, 1) = 7.0;
    arr(1, 1, 1, 1) = 2.0;
    arr(0, 1, 0, 1) = -3.0;
    HypercubeArray arr2(2);
    symmetrize(arr2, 0, 0, 0, 0, 2.0);
    symmetrize(arr2, 0, 0, 0, 1, -1.0);
    symmetrize(arr2, 0, 0, 1, 0, 3.0);
    symmetrize(arr2, 0, 0, 1, 1, 7.0);
    symmetrize(arr2, 1, 1, 1, 1, 2.0);
    symmetrize(arr2, 0, 1, 0, 1, -3.0);
    std::vector<std::vector<int>> indices{};
    for (int i = 0; i < arr.row_size(); i++) {
        for (int j = 0; j < arr.row_size(); j++) {
            for (int k = 0; k < arr.row_size(); k++) {
                for (int l = 0; l < arr.row_size(); l++) {
                    if (std::abs(arr2(i, j, k, l) - arr(i, j, k, l)) > 1e-60)
                        indices.push_back({i, j, k, l});
                }
            }
        }
    }
    if (indices.size() != 0) {
        std::cout << "Test case failed:" << std::endl;
        std::cout << "Difference(s) at:" << std::endl;
        for (auto index: indices) {
            std::cout << index[0] 
            << ", " << index[1] 
            << ", " << index[2] << ", " << index[3]
            << ":" << std::endl;
            std::cout << "Got " 
            << arr(index[0], index[1], index[2], index[3]) << ".";
            std::cout << std::endl;
            std::cout << "Expected " 
            << arr2(index[0], index[1], index[2], index[3]) << ".";
            std::cout << std::endl;

        }
    }
    // for (int i = 0; i < arr.row_size(); i++) {
    //     for (int j = 0; j < arr.row_size(); j++) {
    //         std::cout << i << ", " << j << ":" << std::endl;
    //         for (int k = 0; k < arr.row_size(); k++) {
    //             for (int l = 0; l < arr.row_size(); l++) {
    //                 std::cout <<  "(" << i << ", " 
    //                           << j << ", " << k << ", " << l << ")" 
    //                     << ": " << arr(i, j, k, l) << ", ";
    //             }
    //             std::cout << "\n";
    //         }
    //         std::cout << std::endl;
    //     }
    // }
}

void test11() {
    Symmetric4 arr = Symmetric4(2);
    arr(1, 1, 0, 0) = 2.0;
    arr(1, 1, 1, 0) = 3.0;
    arr(1, 1, 1, 1) = 7.0;
    arr(1, 0, 0, 1) = -3.0;
    HypercubeArray arr2(2);
    //
    arr2(1, 1, 0, 0) = 2.0;
    arr2(0, 0, 1, 1) = 2.0;
    //
    arr2(1, 1, 1, 0) = 3.0;
    arr2(1, 1, 0, 1) = 3.0;
    arr2(1, 0, 1, 1) = 3.0;
    arr2(0, 1, 1, 1) = 3.0;
    //
    arr2(1, 1, 1, 1) = 7.0;
    //
    arr2(1, 0, 0, 1) = -3.0;
    arr2(0, 1, 0, 1) = -3.0;
    arr2(1, 0, 1, 0) = -3.0;
    arr2(0, 1, 1, 0) = -3.0;
    std::vector<std::vector<int>> indices{};
    for (int i = 0; i < arr.row_size(); i++) {
        for (int j = 0; j < arr.row_size(); j++) {
            for (int k = 0; k < arr.row_size(); k++) {
                for (int l = 0; l < arr.row_size(); l++) {
                    if (std::abs(arr2(i, j, k, l) - arr(i, j, k, l)) > 1e-60)
                        indices.push_back({i, j, k, l});
                }
            }
        }
    }
    if (indices.size() != 0) {
        std::cout << "Test case failed:" << std::endl;
        std::cout << "Difference(s) at:" << std::endl;
        for (auto index: indices) {
            std::cout << index[0] 
            << ", " << index[1] 
            << ", " << index[2] << ", " << index[3]
            << ":" << std::endl;
            std::cout << "Got " 
            << arr(index[0], index[1], index[2], index[3]) << ".";
            std::cout << std::endl;
            std::cout << "Expected " 
            << arr2(index[0], index[1], index[2], index[3]) << ".";
            std::cout << std::endl;

        }
    }
    // for (int i = 0; i < arr.row_size(); i++) {
    //     for (int j = 0; j < arr.row_size(); j++) {
    //         std::cout << i << ", " << j << ":" << std::endl;
    //         for (int k = 0; k < arr.row_size(); k++) {
    //             for (int l = 0; l < arr.row_size(); l++) {
    //                 std::cout <<  "(" << i << ", " 
    //                           << j << ", " << k << ", " << l << ")" 
    //                     << ": " << arr(i, j, k, l) << ", ";
    //             }
    //             std::cout << "\n";
    //         }
    //         std::cout << std::endl;
    //     }
    // }
}

void test12() {
    Symmetric4 arr = Symmetric4(3);
    arr(0, 0, 0, 0) = 2.0;
    arr(0, 0, 0, 1) = -1.0;
    arr(0, 0, 0, 2) = 6.25;
    arr(0, 0, 1, 1) = -3.75;
    arr(0, 0, 1, 2) = 2.5;
    arr(0, 0, 2, 2) = -5.0;
    arr(1, 2, 1, 1) = -1.0;
    arr(2, 2, 1, 0) = -1.1;
    arr(2, 2, 1, 1) = -1.24;
    arr(2, 2, 2, 2) = 7.0;
    HypercubeArray arr2(3);
    symmetrize(arr2, 0, 0, 0, 0, 2.0);
    symmetrize(arr2, 0, 0, 0, 1, -1.0);
    symmetrize(arr2, 0, 0, 0, 2, 6.25);
    symmetrize(arr2, 0, 0, 1, 1, -3.75);
    symmetrize(arr2, 0, 0, 1, 2, 2.5);
    symmetrize(arr2, 0, 0, 2, 2, -5.0);
    symmetrize(arr2, 1, 2, 1, 1, -1.0);
    symmetrize(arr2, 2, 2, 1, 0, -1.1);
    symmetrize(arr2, 2, 2, 1, 1, -1.24);
    symmetrize(arr2, 2, 2, 2, 2, 7.0);
    std::vector<std::vector<int>> indices{};
    for (int i = 0; i < arr.row_size(); i++) {
        for (int j = 0; j < arr.row_size(); j++) {
            for (int k = 0; k < arr.row_size(); k++) {
                for (int l = 0; l < arr.row_size(); l++) {
                    if (std::abs(arr2(i, j, k, l) - arr(i, j, k, l)) > 1e-60)
                        indices.push_back({i, j, k, l});
                }
            }
        }
    }
    if (indices.size() != 0) {
        std::cout << "Test case failed:" << std::endl;
        std::cout << "Difference(s) at:" << std::endl;
        for (auto index: indices) {
            std::cout << index[0] 
            << ", " << index[1] 
            << ", " << index[2] << ", " << index[3]
            << ":" << std::endl;
            std::cout << "Got " 
            << arr(index[0], index[1], index[2], index[3]) << ".";
            std::cout << std::endl;
            std::cout << "Expected " 
            << arr2(index[0], index[1], index[2], index[3]) << ".";
            std::cout << std::endl;

        }
    }
    // for (int i = 0; i < arr.row_size(); i++) {
    //     for (int j = 0; j < arr.row_size(); j++) {
    //         std::cout << i << ", " << j << ":" << std::endl;
    //         for (int k = 0; k < arr.row_size(); k++) {
    //             for (int l = 0; l < arr.row_size(); l++) {
    //                 std::cout <<  "(" << i << ", " 
    //                           << j << ", " << k << ", " << l << ")" 
    //                     << ": " << arr(i, j, k, l) << ", ";
    //             }
    //             std::cout << "\n";
    //         }
    //         std::cout << std::endl;
    //     }
    // }
}

}