#include "simulation.hpp"
#include "cube_outline.hpp"
#include "cursor_outline3d.hpp"
#include "axes3d.hpp"
#include "gaussian1d.hpp"
#include "metropolis.hpp"
#include "quads_scatter3d.hpp"
#include "bmp.hpp"
#include "nuclear_charges.hpp"
#include "orbitals_description.hpp"
#include "converge.hpp"
#include "build_arrays.hpp"
#include "orbital_shader_creator.hpp"
#include "compute_energies.hpp"
#include "gaussian3d.hpp"
#include "integrals1d.hpp"
#include "levels_wireframe.hpp"
#include "bonds_wireframe.hpp"

#include <cmath>
#include <vector>
#include <ctime>
#include <cstring>

using namespace sim_3d;


static const std::vector<float> QUAD_VERTICES = {
    -1.0, -1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, -1.0, 0.0};
static const std::vector<int> QUAD_ELEMENTS = {0, 1, 2, 0, 2, 3};
static WireFrame get_quad_wire_frame() {
    return WireFrame(
        {{"position", Attribute{
            3, GL_FLOAT, false,
            0, 0}}},
        QUAD_VERTICES, QUAD_ELEMENTS,
        WireFrame::TRIANGLES
    );
}

static struct IVec2 decompose(unsigned int n) {
    struct IVec2 d = {.ind={(int)n, 1}};
    int i = 1;
    for (; i*i < n; i++) {}
    for (; n % i; i--) {}
    d.ind[0] = ((n / i) > i)? (n / i): i;
    d.ind[1] = ((n / i) < i)? (n / i): i;
    return d;
}

Programs::Programs() {
    this->copy = Quad::make_program_from_path(
        "./shaders/util/copy.frag"
    );
    this->visualization.gradient = Quad::make_program_from_path(
        "./shaders/gradient/gradient3d.frag"
    );
    this->visualization.domain_color = Quad::make_program_from_path(
        "./shaders/vol-render/domain-coloring.frag"
    );
    this->visualization.blur = Quad::make_program_from_path(
        "./shaders/util/blur.frag"
    );
    this->visualization.cube_outline = make_program_from_paths(
        "./shaders/cube-outline/cube-outline.vert",
        "./shaders/util/uniform-color.frag"
    );
    this->visualization.cursor_outline = make_program_from_paths(
        "./shaders/cursor/outline3d.vert",
        "./shaders/util/uniform-color.frag"
    );
    this->visualization.axes_3d = make_program_from_paths(
        "./shaders/axes/axes3d.vert",
        "./shaders/axes/axes3d.frag"
    );
    this->visualization.axes_labels_3d = make_program_from_paths(
        "./shaders/axes/axes-labels3d.vert",
        "./shaders/axes/axes3d.frag"
    );
    this->visualization.levels = make_program_from_paths(
        "./shaders/levels/levels.vert",
        "./shaders/levels/levels.frag");
    this->visualization.line_bonds = make_program_from_paths(
        "./shaders/bonds/bonds.vert",
        "./shaders/bonds/bonds.frag");
    this->orbital = 0;
    this->re_compute = Quad::make_program_from_path(
        "./shaders/repulsion-exchange/compute.frag"
    );
    // this->boys_compute = Quad::make_program_from_path(
    //     "./shaders/repulsion-exchange/boys-function.frag"
    // );
    // printf("%d\n", re_compute);
}

void Programs
::set_orbital_viewer(unsigned int program) {
    this->orbital = program;
}

Frames::
Frames(const TextureParams &default_tex_params, const SimParams &params):
    sim_tex_params({
        .format=GL_RG32F,
        .width=(unsigned int)get_2d_from_3d_dimensions(
            IVec3{
                .ind{params.texelSideLength,
                     params.texelSideLength,
                     params.texelSideLength}})[0],
        .height=(unsigned int)get_2d_from_3d_dimensions(
            IVec3{
                .ind{params.texelSideLength,
                     params.texelSideLength,
                     params.texelSideLength}})[1],
        .generate_mipmap=1, // default_tex_params.generate_mipmap,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=default_tex_params.min_filter,
        .mag_filter=default_tex_params.mag_filter
    }),
    particles_tex_params({
        .format=GL_RGBA32F,
        .width=(unsigned int)decompose(params.numberOfParticles)[0],
        .height=(unsigned int)decompose(params.numberOfParticles)[1],
        .generate_mipmap=1, // default_tex_params.generate_mipmap,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=default_tex_params.min_filter,
        .mag_filter=default_tex_params.mag_filter
    }),
    data_reduce_tex_params({
        .format=GL_RGBA32F,
        .width=(unsigned int)get_2d_from_3d_dimensions(
            params.dataTexelDimensions3D)[0],
        .height=(unsigned int)get_2d_from_3d_dimensions(
            params.dataTexelDimensions3D)[1],
        .generate_mipmap=default_tex_params.generate_mipmap,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=default_tex_params.min_filter,
        .mag_filter=default_tex_params.mag_filter
    }),
    data_reduce(data_reduce_tex_params),
    bf_spec1({
        .format=GL_RGBA32F,
        .width=1000,
        .height=1,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    bf_spec2({
        .format=GL_RGBA32F,
        .width=1000,
        .height=1,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    primitives(
        {
        .format=GL_RG32F,
        .width=200,
        .height=10,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    indices(
        {
        .format=GL_RGBA32F,
        .width=1024,
        .height=1024,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    shell_indices(
        {
        .format=GL_RGBA32F,
        .width=1024,
        .height=1024,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    re1(
        {
        .format=GL_R32F,
        .width=1024,
        .height=1024,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    re2(
        {
        .format=GL_R32F,
        .width=1024,
        .height=1024,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    shell_re(
        {
        .format=GL_RGBA32F,
        .width=1024,
        .height=1024,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    }),
    debugs {
        .debug_ind = Quad({
            .format=GL_RGBA32F,
            .width=1024,
            .height=1,
            .generate_mipmap=false,
            .wrap_s=GL_REPEAT,
            .wrap_t=GL_REPEAT,
            .min_filter=GL_NEAREST,
            .mag_filter=GL_NEAREST
        }),
        .overlap_coeff = Quad({
            .format=GL_R32F,
            .width=1024,
            .height=1,
            .generate_mipmap=false,
            .wrap_s=GL_REPEAT,
            .wrap_t=GL_REPEAT,
            .min_filter=GL_NEAREST,
            .mag_filter=GL_NEAREST
        }),
        .coulomb_coeff = Quad({
            .format=GL_R32F,
            .width=1024,
            .height=1,
            .generate_mipmap=false,
            .wrap_s=GL_REPEAT,
            .wrap_t=GL_REPEAT,
            .min_filter=GL_NEAREST,
            .mag_filter=GL_NEAREST
        }),
        .bf = Quad({
            .format=GL_R32F,
            .width=1024,
            .height=1,
            .generate_mipmap=false,
            .wrap_s=GL_REPEAT,
            .wrap_t=GL_REPEAT,
            .min_filter=GL_NEAREST,
            .mag_filter=GL_NEAREST
        })
    },
    /* wave_sim {
        .psi = {
            wave_sim_tex_params, wave_sim_tex_params, wave_sim_tex_params},
        .potential{wave_sim_tex_params},
        .tmp{wave_sim_tex_params}
    },
    particles_sim {
        .particles={trajectories_tex_params},
        .tmp={trajectories_tex_params},
        .rk4={
            trajectories_tex_params, trajectories_tex_params,
            trajectories_tex_params, trajectories_tex_params,
            trajectories_tex_params
        }
    },*/
    render_tmp(default_tex_params),
    // render_tmp2(default_tex_params),
    render(default_tex_params),
    quad_wire_frame(get_quad_wire_frame()),
    particles_wire_frame(WireFrame(
        {{"position", Attribute{
           .size=4, .type=GL_FLOAT, .normalized=false,
            .stride=0, .offset=0
    }}}, {}, {}, WireFrame::POINTS))
    /* arrows3d_frame(
        line_arrows3d::get_3d_vector_field_wire_frame(
            params.arrowDimensions)),
    conical_arrows3d_frame(
        conical_arrows3d::get_3d_vector_field_wire_frame(
            params.arrowDimensions, 13)) */
    {
}

// void Frames::reset_data_reduce_dimensions(IVec3 texel_dimensions3d) {
//     IVec2 texel_dimensions2d = get_2d_from_3d_dimensions(texel_dimensions3d);
//     this->data_reduce_tex_params.width = texel_dimensions2d[0];
//     this->data_reduce_tex_params.height = texel_dimensions2d[1];
//     data_reduce.reset(this->data_reduce_tex_params);
// }

void 
Frames::reset_simulation_discretization_dimensions(
    IVec3 texel_dimensions3d) {
    IVec2 texel_dimensions2d = get_2d_from_3d_dimensions(texel_dimensions3d);
    // this->wave_sim_tex_params.width = texel_dimensions2d[0];
    // this->wave_sim_tex_params.height = texel_dimensions2d[1];
    // for (int i = 0; i < 3; i++)
    //     this->wave_sim.psi[i].reset(this->wave_sim_tex_params);
    // this->wave_sim.potential.reset(this->wave_sim_tex_params);
    // this->wave_sim.tmp.reset(this->wave_sim_tex_params);
}

void
Frames::reset_particles_dimensions(int number_of_particles) {
    IVec2 d_2d = decompose(number_of_particles);
    // this->trajectories_tex_params.width = d_2d[0];
    // this->trajectories_tex_params.height = d_2d[1];
    // particles_sim.particles.reset(this->trajectories_tex_params);
    // particles_sim.tmp.reset(this->trajectories_tex_params);
    // for (int i = 0; i < 5; i++)
    //     particles_sim.rk4[i].reset(this->trajectories_tex_params);
}

static Vec3 scale_rotate(Vec3 r, float scale, Quaternion rotation) {
    Vec3 r2 = r - Vec3{.x=0.5, 0.5, 0.0};
    Quaternion q = rotate(
        Quaternion{.real=1.0, r2.x, r2.y, r2.z},
        rotation.conj());
    return Vec3{.x=q.i/scale, q.j/scale, q.k/scale};
}

static void take_screenshot(
    const SimParams &params, RenderTarget &render,
    std::vector<unsigned char> &image_data,
    std::vector<unsigned char> &image_rgba_arr) {
    if (params.takeScreenshots.is_recording) {
        BMPHeader header (
            params.takeScreenshots.width, 
            params.takeScreenshots.height);
        memcpy(
            (unsigned char *)&image_data[0], 
            &header, sizeof(BMPHeader));
        render.fill_array_with_contents(
            (unsigned char *)&image_rgba_arr[0]);
        for (int i = 0; i < params.takeScreenshots.height; i++) {
            for (int j = 0; j < params.takeScreenshots.width; j++) {
                // unsigned char a = image_rgba_arr[
                //     4*(i*params.takeScreenshots.width + j)];
                unsigned char r = image_rgba_arr[
                    4*(i*params.takeScreenshots.width + j) + 2];
                unsigned char g = image_rgba_arr[
                    4*(i*params.takeScreenshots.width + j) + 1];
                unsigned char b = image_rgba_arr[
                    4*(i*params.takeScreenshots.width + j)];
                image_data[
                    54 + 3*(i*params.takeScreenshots.width + j)
                ] = r;
                image_data[
                    54 + 3*(i*params.takeScreenshots.width + j) + 1
                ] = g;
                image_data[
                    54 + 3*(i*params.takeScreenshots.width + j) + 2
                ] = b;
            }
        }
        BMPHeader *header_ptr = (BMPHeader *)(&image_data[0]);
        int max_val = 0;
        for (int i = 54; i < image_data.size(); i++)
            max_val = (image_data[i] > max_val)? image_data[i]: max_val;
        // printf("Max val: %d\n", max_val);
        print_bmp_header(*header_ptr);
    }
}

Simulation::
Simulation(const TextureParams &default_tex_params, const SimParams &params
) : m_volume_render(default_tex_params,
    params.volumeTexelDimensions3D,
    params.dataTexelDimensions3D),
    m_planar_slices(default_tex_params),
    m_arrows3d(params.arrowDimensions, default_tex_params),
    m_conical_arrows3d(params.arrowDimensions, 13, default_tex_params),
    m_quads_scatter3d(decompose(params.numberOfParticles), default_tex_params),
    m_frames(default_tex_params, params),
    m_orbitals(1, 1),
    m_energies(1) {
    // m_image_data = std::vector<unsigned char>(
    //     54 + get_bmp_row_byte_size(params.takeScreenshots.width)
    //     *params.takeScreenshots.height, 0
    // );
    // m_image_rgba_arr = std::vector<unsigned char>(
    //     4*params.takeScreenshots.width*params.takeScreenshots.height, 0);
}

spatial::Vector Simulation::get_position_of_cursor(
    const SimParams &params,
    const Vec2 &cursor_pos,
    Quaternion rotation, float scale) const {
    return spatial::Vector{
        .t=0.0,
        .x=2.0*m_cursor_location.x*m_rad*params.sizeScale,
        .y=2.0*m_cursor_location.y*m_rad*params.sizeScale,
        .z=2.0*m_cursor_location.z*m_rad*params.sizeScale
    };
    // IVec2 tex_dims = m_frames.render.texture_dimensions();
    // Vec3 r = Vec3{
    //     .x=cursor_pos.x,
    //     .y=cursor_pos.y*(float(tex_dims[1])/float(tex_dims[0]))
    //         + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
    //     .z=0.0};
    // Vec3 res = scale_rotate(r, scale, rotation) + Vec3{.x=0.5, 0.5, 0.5};
    // return spatial::Vector{
    //     .t=0.0, 
    //     2.0*res.x*m_rad*params.sizeScale,
    //     2.0*res.y*m_rad*params.sizeScale,
    //     2.0*res.z*m_rad*params.sizeScale};
}


void Simulation::add_atom(
    const SimParams &params,
    unsigned int z, spatial::Vector position) {
    this->m_system.add_atom(z, position);
}

/* For a description of how to compute various bond orders,
see, for example, the book by Mayer I.
"Simple Theorems, Proofs, and Derivations in Quantum Chemistry",
Chapter 7, "Population analysis, bond orders, and valences" (Springer, 2003).
His bond order is written out as equation 7.35 on pg. 237, and review
text before that.
*/
void Simulation::compute_restricted_mayer_bond_orders(
        const array_helpers::SquareArray &overlap,
        const array_helpers::Array2D &occ_orbitals,
        const BasisFunctionArray &arr) {
    std::map<spatial::Vector, std::vector<int>> position_indices 
        = arr.get_indices_by_position();
    array_helpers::SquareArray density 
        = 2.0*array_helpers::outer(occ_orbitals);
    // std::cout << "density2:" << std::endl;
    // density2.print();
    // array_helpers::SquareArray density_overlap = array_helpers::matmul(
    //     array_helpers::outer(orbitals), overlap);
    array_helpers::SquareArray density_overlap 
        = array_helpers::matmul(density, overlap);
    std::vector<spatial::Vector> positions (0);
    for (auto &k_v: position_indices) {
        positions.push_back(k_v.first);
    }
    // std::cout << "row size: " << density_overlap.row_size() << std::endl;
    for (int i = 0; i < positions.size(); i++) {
        for (int j = i + 1; j < positions.size(); j++) {
            std::vector<int> ind_i = position_indices.at(positions[i]);
            std::vector<int> ind_j = position_indices.at(positions[j]);
            double weight = 0.0;
            for (int a: ind_i) {
                for (int b: ind_j) {
                    // std::cout << a << ", " << b << std::endl;
                    double val 
                        = density_overlap(a, b)*density_overlap(b, a);
                    weight += val;
                }
            }
            if (weight > 0.8) {
                spatial::Vector r_i = positions[i];
                spatial::Vector r_j = positions[j];
                spatial::Vector r_mid = (r_i + r_j)/2.0;
                spatial::Vector r_ij = r_j - r_i;
                spatial::Vector r1 = r_mid - r_ij*0.48;
                spatial::Vector r2 = r_mid + r_ij*0.48;
                for (spatial::Vector r: {r1, r2}) {
                    m_bond_wireframe.positions.push_back(
                        float(r.x));
                    m_bond_wireframe.positions.push_back(
                        float(r.y));
                    m_bond_wireframe.positions.push_back(
                        float(r.z));
                    m_bond_wireframe.positions.push_back(1.0);
                }
                m_bond_wireframe.elements.push_back(
                    m_bond_wireframe.positions.size() / 4 - 2
                );
                m_bond_wireframe.elements.push_back(
                    m_bond_wireframe.positions.size() / 4 - 1
                );
                // std::cout << "(" << positions[i].x << ", ";
                // std::cout << positions[i].y << ", ";
                // std::cout << positions[i].z << ")";
                // std::cout << " -> (" << positions[j].x << ", ";
                // std::cout << positions[j].y << ", ";
                // std::cout << positions[j].z << "): ";
                // std::cout << weight << std::endl;
                // std::cout << "Elements:" << std::endl;
                // for (int i = 0; i < m_bond_wireframe.elements.size(); i++)
                //     std::cout << m_bond_wireframe.elements[i] << std::endl;
            }
        }
    }
}

/* For a description of how to compute various bond orders,
see, for example, the book by Mayer I.
"Simple Theorems, Proofs, and Derivations in Quantum Chemistry",
Chapter 7, "Population analysis, bond orders, and valences" (Springer, 2003).
His bond order is written out as equation 7.36 on pg. 237, and review
text before that.
*/
void Simulation::compute_unrestricted_mayer_bond_orders(
    const array_helpers::SquareArray &overlap,
    const array_helpers::Array2D &occ_orbitals_u,
    const array_helpers::Array2D &occ_orbitals_d,
    const BasisFunctionArray &arr) {
    std::map<spatial::Vector, std::vector<int>> position_indices 
        = arr.get_indices_by_position();
    array_helpers::SquareArray density_u 
        = array_helpers::outer(occ_orbitals_u);
    array_helpers::SquareArray density_d 
        = array_helpers::outer(occ_orbitals_u);
    // std::cout << "density2:" << std::endl;
    // density2.print();
    // array_helpers::SquareArray density_overlap = array_helpers::matmul(
    //     array_helpers::outer(orbitals), overlap);
    array_helpers::SquareArray density_u_overlap 
        = array_helpers::matmul(density_u, overlap);
    array_helpers::SquareArray density_d_overlap 
        = array_helpers::matmul(density_d, overlap);
    std::vector<spatial::Vector> positions (0);
    for (auto &k_v: position_indices) {
        positions.push_back(k_v.first);
    }
    // std::cout << "row size: " << density_overlap.row_size() << std::endl;
    for (int i = 0; i < positions.size(); i++) {
        for (int j = i + 1; j < positions.size(); j++) {
            std::vector<int> ind_i = position_indices.at(positions[i]);
            std::vector<int> ind_j = position_indices.at(positions[j]);
            double weight = 0.0;
            for (int a: ind_i) {
                for (int b: ind_j) {
                    // std::cout << a << ", " << b << std::endl;
                    double val 
                        = density_u_overlap(a, b)*density_u_overlap(b, a);
                    val +=
                        density_d_overlap(a, b)*density_d_overlap(b, a);
                    weight += (2.0*val);
                }
            }
            if (weight > 0.8) {
                spatial::Vector r_i = positions[i];
                spatial::Vector r_j = positions[j];
                spatial::Vector r_mid = (r_i + r_j)/2.0;
                spatial::Vector r_ij = r_j - r_i;
                spatial::Vector r1 = r_mid - r_ij*0.48;
                spatial::Vector r2 = r_mid + r_ij*0.48;
                for (spatial::Vector r: {r1, r2}) {
                    m_bond_wireframe.positions.push_back(
                        float(r.x));
                    m_bond_wireframe.positions.push_back(
                        float(r.y));
                    m_bond_wireframe.positions.push_back(
                        float(r.z));
                    m_bond_wireframe.positions.push_back(1.0);
                }
                m_bond_wireframe.elements.push_back(
                    m_bond_wireframe.positions.size() / 4 - 2
                );
                m_bond_wireframe.elements.push_back(
                    m_bond_wireframe.positions.size() / 4 - 1
                );
                // std::cout << "(" << positions[i].x << ", ";
                // std::cout << positions[i].y << ", ";
                // std::cout << positions[i].z << ")";
                // std::cout << " -> (" << positions[j].x << ", ";
                // std::cout << positions[j].y << ", ";
                // std::cout << positions[j].z << "): ";
                // std::cout << weight << std::endl;
                // std::cout << "Elements:" << std::endl;
                // for (int i = 0; i < m_bond_wireframe.elements.size(); i++)
                //     std::cout << m_bond_wireframe.elements[i] << std::endl;
            }
        }
    }
}

void Simulation::solve(const SimParams &params) {
    if (m_system.electron_count() == 0)
        return;
    BasisFunctionArray arr = orbital_description_data::get_basis_function_array(
        this->m_system.get_atomic_orbital_description_list());
    arr = arr.sort_by_angular();
    int basis_size = arr.get_number_of_basis_functions();
    NuclearChargesArray nuclear_charges
         = this->m_system.get_nuclear_charges();
    array_helpers::SquareArray overlap(basis_size);
    array_helpers::SquareArray kinetic(basis_size);
    array_helpers::SquareArray nuclear(basis_size);
    array_helpers::Symmetric4 repulsion_exchange(basis_size);

    struct timespec time_build[2];
    clock_gettime(CLOCK_MONOTONIC, &time_build[0]);
    // debug_stuff();
    if (params.computeRepExcOnGPU)
        build_arrays::fill(
            m_frames.bf_spec1, m_frames.bf_spec2,
            m_frames.primitives,
            m_frames.indices, m_frames.shell_indices,
            m_frames.shell_re, m_frames.re1, m_frames.re2,
            overlap,
            kinetic,
            nuclear,
            repulsion_exchange,
            arr,
            nuclear_charges,
            m_programs.boys_compute,
            m_programs.re_compute);
    else
        build_arrays::fill(
            overlap, kinetic, nuclear, repulsion_exchange, 
            arr, nuclear_charges);

    array_helpers::SquareArray h = kinetic + nuclear;
    int n_electrons = this->m_system.electron_count();
    printf("Electron count: %d\n", n_electrons);
    printf("Selected: %d\n", params.shellMethodType.selected);
    arr.print();
    clock_gettime(CLOCK_MONOTONIC, &time_build[1]);
    {
        double t2_nsec = time_build[1].tv_nsec;
        double t1_nsec = time_build[0].tv_nsec;
        double t2_sec = (double)time_build[1].tv_sec;
        double t1_sec = (double)time_build[0].tv_sec;
        double delta_t = 0.0;
        if ((t2_sec - t1_sec) > 1.0) {
            delta_t += t2_sec - t1_sec;
        } else {
            if (t2_nsec < t1_nsec)
                std::swap(t2_nsec, t1_nsec);
            double delta_t_nsec = (t2_nsec - t1_nsec)/1000000000.0;
            delta_t += delta_t_nsec;
        }
        // printf("%gs \n", delta_t_nsec);
        printf("Construction time: %gs \n", delta_t);
    }

    struct timespec time_conv[2];
    clock_gettime(CLOCK_MONOTONIC, &time_conv[0]);
    m_bond_wireframe.positions.clear();
    m_bond_wireframe.elements.clear();

    if (params.shellMethodType.selected == 1) {
        unsigned int u_count = m_system.get_up_count();
        unsigned int d_count = m_system.get_down_count();
        printf("Up count: %d\n", u_count);
        printf("Down count: %d\n", d_count);
        array_helpers::Array1D energies_up(basis_size);
        array_helpers::Array1D energies_down(basis_size);
        array_helpers::Array2D orbitals_up
            = orbital_description_data
            ::get_orbital_basis_function_coefficients(
            basis_size, 
            this->m_system.get_atomic_orbital_description_list());
        array_helpers::Array2D orbitals_down
            = orbital_description_data
            ::get_orbital_basis_function_coefficients(
            basis_size, 
            this->m_system.get_atomic_orbital_description_list());
        converge::open(
            energies_up, orbitals_up, u_count,
            energies_down, orbitals_down, d_count,
            overlap, h, repulsion_exchange,
            params.maxNumberOfIterations, true
        );
        array_helpers::Array2D orbitals(
            orbitals_up.row_count() + orbitals_down.row_count(),
            orbitals_up.row_size());
        array_helpers::Array1D energies(
            energies_up.size() + energies_down.size());
        // for (int i = 0; i < energies_up.size(); i++) {
        //     std::cout << "u: " << energies_up(i) << std::endl;
        //     if (i < energies_down.size())
        //         std::cout << "d: " << energies_down(i) << std::endl;
        // }
        array_helpers::sort_stack(
            energies, orbitals,
            energies_up, energies_down,
            orbitals_up, orbitals_down);
        // for (int i = 0; i < energies.size(); i++) {
        //     std::cout << i << ": " << energies(i) << std::endl;
        // }
        printf("Electron count: %d\n", orbitals.row_count());
        array_helpers::Array2D
            occ_orbitals = orbitals.sub_slice(0, n_electrons);
        array_helpers::Array2D
            occ_orbitals_up = orbitals_up.sub_slice(
                0, this->m_system.get_up_count());
        array_helpers::Array2D
            occ_orbitals_down = orbitals_up.sub_slice(
                0, this->m_system.get_down_count());
        double ke = compute_energies::kinetic(kinetic, occ_orbitals)/2.0;
        double pe = compute_energies::nuclear_potential(nuclear, occ_orbitals)/2.0;
        double re = compute_energies::repulsion(repulsion_exchange, occ_orbitals);
        double ex_up = compute_energies::exchange(
            repulsion_exchange, occ_orbitals_up);
        double ex_down = compute_energies::exchange(
            repulsion_exchange, occ_orbitals_down);
        double ne = nuclear_charges.get_energy();
        this->m_total_energy = ke + pe + ne + (re - ex_up - ex_down)/2.0;
        printf("Total energy: %g\n", this->m_total_energy);
        std::string orbital_shader = get_shader_text(orbitals, arr);
        int status;
        uint32_t program;
        Quad::make_program_from_source(program, status, orbital_shader);
        if (status == GL_TRUE)
            this->m_programs.set_orbital_viewer(program);
        this->m_energies = energies;
        this->m_orbitals = orbitals;
        this->compute_unrestricted_mayer_bond_orders(
            overlap, occ_orbitals_up, occ_orbitals_down, arr);
    } else {
        array_helpers::Array1D energies(basis_size);
        array_helpers::Array2D orbitals
            = orbital_description_data
            ::get_orbital_basis_function_coefficients(
            basis_size, 
            this->m_system.get_atomic_orbital_description_list());
        converge::closed(
            energies, orbitals, n_electrons/2, overlap,
            h, repulsion_exchange, params.maxNumberOfIterations);
        std::string orbital_shader = get_shader_text(orbitals, arr);
        int status;
        uint32_t program;
        Quad::make_program_from_source(program, status, orbital_shader);
        if (status == GL_TRUE)
            this->m_programs.set_orbital_viewer(program);
        array_helpers::Array2D
            occ_orbitals = orbitals.sub_slice(0, n_electrons/2);
        double ke = compute_energies::kinetic(kinetic, occ_orbitals);
        double pe = compute_energies::nuclear_potential(
            nuclear, occ_orbitals);
        double re = compute_energies::repulsion_exchange(
            repulsion_exchange, occ_orbitals);
        double ne = nuclear_charges.get_energy();
        this->m_total_energy = ke + pe + re + ne;
        printf("Total energy: %g\n", m_total_energy // + mp2e
        );
        this->m_energies = energies;
        this->m_orbitals = orbitals;
        this->compute_restricted_mayer_bond_orders(
            overlap, occ_orbitals, arr);
    }

    clock_gettime(CLOCK_MONOTONIC, &time_conv[1]);
    {
        double t2_nsec = time_conv[1].tv_nsec;
        double t1_nsec = time_conv[0].tv_nsec;
        double t2_sec = time_conv[1].tv_sec;
        double t1_sec = time_conv[0].tv_sec;
        double delta_t = 0.0;
        if (std::abs(t2_sec - t1_sec) > 1.0) {
            if ((t2_sec - t1_sec) < 0.0)
                std::swap(t2_sec, t1_sec);
            delta_t += t2_sec - t1_sec;
        } else {
            if (t2_nsec < t1_nsec)
                std::swap(t2_nsec, t1_nsec);
            double delta_t_nsec = (t2_nsec - t1_nsec)/1000000000.0;
            delta_t += delta_t_nsec;
        }
        // printf("%gs \n", delta_t_nsec);
        printf("Convergence time: %gs \n", delta_t);
    }
    this->points_sample_generation(params, arr);

}

void Simulation::clear_atoms(const SimParams &params) {
    this->m_programs.orbital = 0;
    this->m_system.clear();
    // this->m_energies = array_helpers::Array1D(0);
    // this->m_orbitals.clear();
    this->m_bond_wireframe.positions.clear();
    this->m_bond_wireframe.elements.clear();

}


void Simulation::set_preset_system(
    const SimParams &params, int preset_label) {
    this->clear_atoms(params);
    int H_MOLECULE = 0, WATER = 1, CO2 = 2, O2 = 3, METHANE = 4, ACETYLENE = 5, BENZENE = 6, IRON = 7;
    #define vec(x, y, z) spatial::Vector{.t=0.0, x, y, z}
    if (preset_label == H_MOLECULE) {
        this->add_atom(params, 1, vec(0.685, 0.0, 0.0));
        this->add_atom(params, 1, vec(-0.685, 0.0, 0.0));
    }
    else if (preset_label == WATER) {
        this->add_atom(params, 1, vec(-1.93044664,  0.82666546,  0.0));
        this->add_atom(params, 1, vec(0.82666546, -1.93044664,  0.0));
        this->add_atom(params, 8, vec(0.0, 0.0, 0.0));
    } else if (preset_label == CO2) {
        this->add_atom(params, 8, vec(-2.2, 0.0,  0.0));
        this->add_atom(params, 8, vec(2.2, 0.0, 0.0));
        this->add_atom(params, 6, vec(0.0, 0.0, 0.0));
    } else if (preset_label == O2) {
        this->add_atom(params, 8, vec(1.155, 0.0,  0.0));
        this->add_atom(params, 8, vec(-1.155, 0.0, 0.0));
    } else if (preset_label == BENZENE) {
        double pi = 3.141592653589793;
        for (int i = 0; i < 6; i++) {
            double angle = pi/3.0;
            double r_c = 2.6;
            double r_h = 4.6;
            spatial::Vector c_pos {
                .t=0.0, .x=r_c*cos(i*angle), .y=r_c*sin(i*angle), .z=0.0};
            spatial::Vector h_pos {
                .t=0.0, .x=r_h*cos(i*angle), .y=r_h*sin(i*angle), .z=0.0};
            this->add_atom(params, 6, c_pos);
            this->add_atom(params, 1, h_pos);
        }
    } else if (preset_label == METHANE) {
        double theta = 2.0420352248333655;
        double r = 2.05;
        double pi = 3.141592653589793;
        double phi = 2.0*pi/3.0;
        spatial::Vector h_pos_top {
                .t=0.0, .x=0.0, .y=0.0, .z=r};
        this->add_atom(params, 1, h_pos_top);
        for (int i = 0; i < 3; i++) {
            spatial::Vector h_pos {
                .t=0.0,
                .x=r*cos(i*phi)*sin(theta),
                .y=r*sin(i*phi)*sin(theta),
                .z=r*cos(theta)};
            this->add_atom(params, 1, h_pos);
        }
        this->add_atom(
            params, 6,
            spatial::Vector{.t=0.0, 0.0, 0.0, 0.0});
    } else if (preset_label == ACETYLENE) {
        spatial::Vector c1 {
                .t=0.0, .x=0.0, .y=0.0, .z=-0.5*2.2};
        spatial::Vector c2 {
                .t=0.0, .x=0.0, .y=0.0, .z=0.5*2.2};
        spatial::Vector h1 {
                .t=0.0, .x=0.0, .y=0.0, .z=-0.5*2.2 - 1.8};
        spatial::Vector h2 {
                .t=0.0, .x=0.0, .y=0.0, .z=0.5*2.2 + 1.8};
        this->add_atom(params, 1, h1);
        this->add_atom(params, 6, c1);
        this->add_atom(params, 6, c2);
        this->add_atom(params, 1, h2);
    } else if (preset_label == IRON) {
        this->add_atom(params, 26, {.t=0.0, 0.0, 0.0, 0.0});
    }
    spatial::Vector center
             = this->m_system.get_nuclear_charges().get_center();
    float rad
        = this->m_system.get_nuclear_charges().furthest_from_center();
    if (this->m_system.get_nuclear_charges().size() <= 1) { 
        rad = 1.0;
    } else {

    }
    m_rad = rad;
    this->solve(params);
    #undef vec3
}

void Simulation::arrows_view(const SimParams &params,
    const std::optional<Vec2> &hover,
    ::Quaternion rotation, float scale) {
    IVec3 arrows_d3d = params.arrowDimensions;
    IVec2 arrows_d2d = get_2d_from_3d_dimensions(arrows_d3d);
    IVec3 tex_d3d = params.dataTexelDimensions3D;
    IVec2 tex_d2d = get_2d_from_3d_dimensions(tex_d3d);
    Vec3 dr = Vec3{.x=1.0F, .y=1.0F, .z=1.0F};
    // this->m_frames.render_tmp.clear();
    // this->m_frames.render.clear();
    if (params.useCones) {
        m_conical_arrows3d.view(
            this->m_frames.render, this->m_frames.data_reduce,
            2.0*scale, rotation,
            params.arrowDimensions,
            params.dataTexelDimensions3D,
            {
                {"useOrthogonalProjection", 
                        (params.usePerspectiveProjection)? int(0): int(1)},
                {"rescaleZ", int(0)}
            });
    } else {
        m_arrows3d.view(
            this->m_frames.render, this->m_frames.data_reduce,
            2.0*scale, rotation, 
            params.arrowDimensions,
            params.dataTexelDimensions3D,
            {
                {"useOrthogonalProjection", 
                        (params.usePerspectiveProjection)? int(0): int(1)},
                {"rescaleZ", int(0)}
            });
    }
}

/* void Simulation::new_wave_function_from_cursor_positions(
    const SimParams &sim_params,
    Quaternion rotate, float scale,
    const Vec2 &cursor_pos1, const Vec2 &cursor_pos2, float sigma) {
    IVec2 tex_dims = m_frames.render.texture_dimensions();
    Vec3 r0 = Vec3{
        .x=cursor_pos1.x,
        .y=cursor_pos1.y*(float(tex_dims[1])/float(tex_dims[0]))
            + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
        .z=0.0};
    r0 = scale_rotate(r0, scale, rotate) + Vec3{.x=0.5, 0.5, 0.5};
    Vec3 r1 = Vec3{
        .x=cursor_pos2.x,
        .y=cursor_pos2.y*(float(tex_dims[1])/float(tex_dims[0]))
            + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
        .z=0.0};
    r1 = scale_rotate(r1, scale, rotate) + Vec3{.x=0.5, 0.5, 0.5};
    Vec3 r = r1 - r0;
    Vec3 wavenum = {.ind{
        float(int(r.x*sim_params.texelSideLength)),
        float(int(r.y*sim_params.texelSideLength)),
        float(int(r.z*sim_params.texelSideLength))
    }};
    for (int i = 0; i < 3; i++) {
        wavenum[i] = (wavenum[i] > sim_params.texelSideLength/4.0F)?
            sim_params.texelSideLength/4.0F: wavenum[i];
        wavenum[i] = (wavenum[i] < -sim_params.texelSideLength/4.0F)?
            -sim_params.texelSideLength/4.0F: wavenum[i];
    }
    // printf("%g, %g, %g\n", r.x, r.y, r.z);
    this->new_wave_function(sim_params, r0, wavenum);
}*/

/* void Simulation::new_wave_function_from_cursor_positions(
    const SimParams &sim_params,
    Quaternion rotate, float scale,
    const Vec3 &r0, const Vec3 &r1, float sigma) {
    // IVec2 tex_dims = m_frames.render.texture_dimensions();
    Vec3 r = r1 - r0;
    Vec3 wavenum = {.ind{
        float(int(r.x*sim_params.texelSideLength)),
        float(int(r.y*sim_params.texelSideLength)),
        float(int(r.z*sim_params.texelSideLength))
    }};
    for (int i = 0; i < 3; i++) {
        wavenum[i] = (wavenum[i] > sim_params.texelSideLength/4.0F)?
            sim_params.texelSideLength/4.0F: wavenum[i];
        wavenum[i] = (wavenum[i] < -sim_params.texelSideLength/4.0F)?
            -sim_params.texelSideLength/4.0F: wavenum[i];
    }
    // printf("%g, %g, %g\n", r.x, r.y, r.z);
    this->new_wave_function(sim_params, r0, wavenum);
} */

// void Simulation::compute_guide(
//     Quad &q2, const Quad &wave, const Quad &q, const SimParams &params) {
//     Vec3 d_3d = {
//         .x=params.sideLength, .y=params.sideLength, .z=params.sideLength};
//     IVec3 id_3d = {
//         .x=params.texelSideLength,
//         .y=params.texelSideLength, .z=params.texelSideLength};
//     IVec2 id_2d = get_2d_from_3d_dimensions(id_3d);
//     q2.draw(
//         m_programs.particles_sim.guide,
//         {
//             {"hbar", params.hbar},
//             {"m", params.m},
//             {"psiTex", &wave},
//             {"qTex", &q},
//             {"dt", 0.0F},
//             {"dimensions3D", d_3d},
//             {"texelDimensions2D", id_2d},
//             {"texelDimensions3D", id_3d},
//             // {"potentialTex",&m_frames.potential},
//             {"imposeAbsorbingBoundaries", int(0)}
//                 // int(params.addAbsorbingBoundaries)}
//         }
//     );
// }

// void Simulation::compute_guide(
//     Quad &q2,
//     const Quad &wave,
//     const Quad &q, double dt, const Quad &q_dot,
//     const SimParams &params) {
//     // printf("Use nearest sampling: %d\n", use_nearest_sampling);
//     Vec3 d_3d = {
//         .x=params.sideLength, .y=params.sideLength, .z=params.sideLength};
//     IVec3 id_3d = {
//         .x=params.texelSideLength,
//         .y=params.texelSideLength, .z=params.texelSideLength};
//     IVec2 id_2d = get_2d_from_3d_dimensions(id_3d);
//     q2.draw(
//         m_programs.particles_sim.guide,
//         {
//             {"hbar", params.hbar},
//             {"m", params.m},
//             {"psiTex", &wave},
//             {"qTex", &q},
//             {"dt", float(dt)},
//             {"qDotTex", &q_dot},
//             {"dimensions3D", d_3d},
//             {"texelDimensions2D", id_2d},
//             {"texelDimensions3D", id_3d},
//             {"imposeAbsorbingBoundaries", int(0)}
//         }
//     );
// }

// void Simulation::trajectories_time_step_rk4(const SimParams &params) {
//     float dt = params.dt;
//     float hbar = params.hbar, m = params.m;
//     Vec3 d_3d = {
//         .x=params.sideLength, .y=params.sideLength, .z=params.sideLength};
//     IVec3 id_3d = {
//         .x=params.texelSideLength,
//         .y=params.texelSideLength, .z=params.texelSideLength};
//     IVec2 id_2d = get_2d_from_3d_dimensions(id_3d);
//     m_frames.particles_sim.tmp.draw(
//         m_programs.particles_sim.guide_rk4,
//         {
//             {"hbar", hbar},
//             {"m", m},
//             {"psiLastTex", &m_frames.wave_sim.psi[this->last]},
//             {"psiCurrTex", &m_frames.wave_sim.psi[this->curr]},
//             {"psiNextTex", &m_frames.wave_sim.psi[this->next]},
//             {"qTex", &m_frames.particles_sim.particles},
//             {"dt", dt},
//             {"dimensions3D", d_3d},
//             {"texelDimensions2D", id_2d},
//             {"texelDimensions3D", id_3d},
//             {"periodicizeResult", int(1)},
//             {"imposeAbsorbingBoundaries", int(1)}
//         }
//     );
//     m_frames.particles_sim.particles.draw(
//         m_programs.copy,
//         {
//             {"tex", &m_frames.particles_sim.tmp}
//         }
//     );
//     /*
//     m_frames.particles_sim.rk4[0].draw(
//         m_programs.copy,
//         {
//             {"tex", &m_frames.particles_sim.particles}
//         });
//     // q1
//     this->compute_guide(
//         m_frames.particles_sim.rk4[1],
//         m_frames.wave_sim.psi[this->last],
//         m_frames.particles_sim.particles, 
//         params);
//     // q2
//     this->compute_guide(
//         m_frames.particles_sim.rk4[2], 
//         m_frames.wave_sim.psi[this->curr],
//         m_frames.particles_sim.particles, dt/2.0, m_frames.particles_sim.rk4[1],
//         params);
//     // q3
//     this->compute_guide(
//         m_frames.particles_sim.rk4[3], 
//         m_frames.wave_sim.psi[this->curr],
//         m_frames.particles_sim.particles, dt/2.0, m_frames.particles_sim.rk4[2],
//         params);
//     // q4
//     this->compute_guide(
//         m_frames.particles_sim.rk4[4], 
//         m_frames.wave_sim.psi[this->next],
//         m_frames.particles_sim.particles, dt, m_frames.particles_sim.rk4[3],
//         params);
//     m_frames.particles_sim.particles.draw(
//         m_programs.particles_sim.rk4,
//         {
//             {"qTex", &m_frames.particles_sim.rk4[0]},
//             {"qDotTex1", &m_frames.particles_sim.rk4[1]},
//             {"qDotTex2", &m_frames.particles_sim.rk4[2]},
//             {"qDotTex3", &m_frames.particles_sim.rk4[3]},
//             {"qDotTex4", &m_frames.particles_sim.rk4[4]},
//             {"dt", params.dt},
//             {"periodicizeResult", int(true)},
//             {"minBoundaryVal", Vec4{.ind={0.0}}},
//             {"domainDimensions", Vec4{.ind{
//                    params.sideLength,
//                    params.sideLength,
//                    params.sideLength,
//                    params.sideLength}}},
//         }
//     );*/
// }

struct Gaussian3DParams {
    Vec3 tex_offset;
    double sigma;
};

static double gaussian(const std::vector<double> &r, void *void_params) {
    Gaussian3DParams *params = (Gaussian3DParams *)void_params;
    double sigma = params->sigma;
    double x0 = (double)params->tex_offset[0];
    double y0 = (double)params->tex_offset[1];
    double z0 = (double)params->tex_offset[2];
    double gx = std::exp(-0.5*pow((r[0] - x0)/sigma, 2.0));
    double gy = std::exp(-0.5*pow((r[1] - y0)/sigma, 2.0));
    double gz = std::exp(-0.5*pow((r[2] - z0)/sigma, 2.0));
    return gx*gy*gz;
}

void Simulation::new_particles(
    const SimParams &params, Quaternion rotation, float scale,
    const Vec2 &cursor_pos
) {
    IVec2 tex_dims = m_frames.render.texture_dimensions();
    Vec3 r = Vec3{
        .x=cursor_pos.x,
        .y=cursor_pos.y*(float(tex_dims[1])/float(tex_dims[0]))
            + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
        .z=0.0};
    r = scale_rotate(r, scale, rotation) + Vec3{.x=0.5, 0.5, 0.5};
    new_particles(params, r);
    
}

void Simulation::new_particles(
    const SimParams &params, Vec3 tex_position
) {
    /* int old_number_of_particles 
        = m_frames.trajectories_tex_params.width
            *m_frames.trajectories_tex_params.height;
    if (old_number_of_particles != params.numberOfParticles)
        m_frames.reset_trajectories_dimensions(params.numberOfParticles);
    std::vector<double> x0 = {
        (double)tex_position.x, 
        (double)tex_position.y,
        (double)tex_position.z};
    std::vector<double> delta = {
        1.5*params.sigma, 
        1.5*params.sigma,
        1.5*params.sigma};
    std::vector <double>configs 
        = std::vector<double>(params.numberOfParticles*3, 0.0);
    Gaussian3DParams gaussian_params = Gaussian3DParams {
        .tex_offset=tex_position,
        .sigma=params.sigma
    };
    metropolis(
        configs, x0, delta,
        gaussian, params.numberOfParticles, 
        (void *)&gaussian_params);
    std::vector<float> configs_f 
        = std::vector<float>(params.numberOfParticles*4); 
    for (int i = 0; i < params.numberOfParticles; i++) {
        float x = configs[3*i];
        float y = configs[3*i + 1];
        float z = configs[3*i + 2];
        configs_f[4*i] = x*params.sideLength;
        configs_f[4*i + 1] = y*params.sideLength;
        configs_f[4*i + 2] = z*params.sideLength;
        configs_f[4*i + 3] = 0.0;
        // printf("%g, %g, %g\n", x, y, z);
    }
    m_frames.particles_sim.particles.set_pixels(&configs_f[0]);
    // if (params.showTrails)
    //     m_frames.particles_sim.*/
}

/* void Simulation::new_wave_function(
    const SimParams &params, Vec3 tex_position, Vec3 wave_num) {
    Vec3 d_3d = {
        .x=params.sideLength, .y=params.sideLength, .z=params.sideLength};
    IVec3 id_3d = {
        .x=params.texelSideLength,
        .y=params.texelSideLength, .z=params.texelSideLength};
    IVec2 id_2d = get_2d_from_3d_dimensions(id_3d);
    this->last = 0;
    this->curr = 1;
    this->next = 2;
    this->m_time_step_count = 1;
    // params.t = 0.0;
    this->m_frames.wave_sim.psi[0].draw(
        m_programs.wave_sim.new_wavepacket,
        {
            {"waveNumber", wave_num},
            {"offsetTexCoord", tex_position},
            {"amplitude", 1.0F},
            {"sigmaTexCoord",
                Vec3{
                    .x=params.sigma, .y=params.sigma,
                    .z=params.sigma}},
            {"spinor", Vec4{.x=1.0, 0.0, 0.0, 0.0}},
            {"texelDimensions3D", id_3d},
            {"texelDimensions2D", id_2d},
            {"dimensions3D", d_3d}
        }
    );
    m_frames.wave_sim.psi[1].draw(
        m_programs.wave_sim.time_step,
        {
            {"m", params.m},
            {"hbar", params.hbar},
            {"dt", float(params.dt/2.0)},
            {"psi0Tex", &m_frames.wave_sim.psi[this->last]},
            {"psi1Tex", &m_frames.wave_sim.psi[this->last]},
            {"potentialTex", &m_frames.wave_sim.potential},
            {"enableVectorPotential", int(0)},
            {"dimensions3D", d_3d},
            {"texelDimensions2D", id_2d},
            {"texelDimensions3D", id_3d}
        }
    );
}*/

bool Simulation::modify_from_mouse_touch_input_planar_slices(
    const SimParams &params, Quaternion rotation, float scale,
    const std::vector<Vec2> &cursor_positions
    ) {
    IVec2 tex_dims = m_frames.render.texture_dimensions();
    Vec2 cursor_pos0_2d =  Vec2{
        .x=cursor_positions[0].x,
        .y=cursor_positions[0].y*(float(tex_dims[1])/float(tex_dims[0]))
            + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
    };
    Vec2 cursor_pos1_2d =  Vec2{
        .x=cursor_positions[cursor_positions.size() - 1].x,
        .y=cursor_positions[cursor_positions.size() - 1].y
            *(float(tex_dims[1])/float(tex_dims[0]))
            + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
    };
    Vec3 cursor_pos0 = m_planar_slices.most_perpendicular_intersection(
        params.dataTexelDimensions3D,
        rotation, scale,
        int(params.dataTexelDimensions3D.z
            * params.planarNormCoordOffsets[0]),
        int(params.dataTexelDimensions3D.x
            * params.planarNormCoordOffsets[1]),
        int(params.dataTexelDimensions3D.y
            * params.planarNormCoordOffsets[2]),
        cursor_pos0_2d);
    cursor_pos0 = cursor_pos0/2.0 + Vec3{.x=0.5, 0.5, 0.5};
    Vec3 cursor_pos1 = m_planar_slices.most_perpendicular_intersection(
        params.dataTexelDimensions3D,
        rotation, scale,
        int(params.dataTexelDimensions3D.z
            * params.planarNormCoordOffsets[0]),
        int(params.dataTexelDimensions3D.x
            * params.planarNormCoordOffsets[1]),
        int(params.dataTexelDimensions3D.y
            * params.planarNormCoordOffsets[2]),
        cursor_pos1_2d);
    cursor_pos1 = cursor_pos1/2.0 + Vec3{.x=0.5, 0.5, 0.5};
    Vec3 cursor_pos_last;
    if (cursor_positions.size() > 1) {
        Vec2 cursor_pos_last_2d =  Vec2{
            .x=cursor_positions[cursor_positions.size() - 2].x,
            .y=cursor_positions[cursor_positions.size() - 2].y
                *(float(tex_dims[1])/float(tex_dims[0]))
                + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
        };
        cursor_pos_last = m_planar_slices.most_perpendicular_intersection(
            params.dataTexelDimensions3D,
            rotation, scale,
            int(params.dataTexelDimensions3D.z
                * params.planarNormCoordOffsets[0]),
            int(params.dataTexelDimensions3D.x
                * params.planarNormCoordOffsets[1]),
            int(params.dataTexelDimensions3D.y
                * params.planarNormCoordOffsets[2]),
            cursor_pos_last_2d);
        cursor_pos_last = cursor_pos_last/2.0 + Vec3{.x=0.5, 0.5, 0.5};
    }
    if (params.mouseSelector.selected == 1 && 
        this->is_inside(
            params, rotation, scale, 
            cursor_pos0 - Vec3{.x=0.5, 0.5, 0.5})) {
        // printf("%g, %g, %g\n", cursor_pos0.x, cursor_pos0.y, cursor_pos0.z);
        // Vec3 cursor_location = sim.get_cursor_location();
        // this->new_wave_function_from_cursor_positions(
        //     params, rotation,
        //     scale, 
        //     cursor_pos0, 
        //     cursor_pos1,
        //     params.sigma);
        if (cursor_positions.size() == 1)
            this->new_particles(params, cursor_pos0);
        return true;
    } else if ((params.mouseSelector.selected == 2 
        || params.mouseSelector.selected == 3
        || params.mouseSelector.selected == 4
        || params.mouseSelector.selected == 5)
        && this->is_inside(params, rotation, scale, 
            cursor_pos0 - Vec3{.x=0.5, 0.5, 0.5})
    ) {
        return true;
    }
    return false;
}

static std::string get_atomic_symbol(int z) {
    switch(z) {
        case 1: return "H"; case 2: return "He";
        case 3: return "Li"; case 4: return "Be";
        case 5: return "B"; case 6: return "C"; 
        case 7: return "N"; case 8: return "O"; 
        case 9: return "F"; case 10: return "Ne";
        case 11: return "Na"; case 12: return "Mg";
        case 13: return "Al"; case 14: return "Si";
        case 15: return "P"; case 16: return "S";
        case 17: return "Cl"; case 18: return "Ar";
        case 19: return "K"; case 20: return "Ca";
        case 21: return "Sc"; case 22: return "Ti";
        case 23: return "V"; case 24: return "Cr";
        case 25: return "Mg"; case 26: return "Fe";
        case 27: return "Co"; case 28: return "Ni";
        case 29: return "Cu"; case 30: return "Zn";
        case 31: return "Ga"; case 32: return "Ge";
        case 33: return "As"; case 34: return "Se";
        case 35: return "Br"; case 36: return "Kr";
        case 37: return "Ru"; case 38: return "Sr";
        default: return "At.";
    }
}

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/bind.h>
using namespace emscripten;
#endif

static void clear_canvas_hud() {
    std::string string_val = 
    "clearCanvasHUD();";
    #ifdef __EMSCRIPTEN__
    emscripten_run_script(&string_val[0]);
    #endif
}

static void write_text_to_canvas_hud(std::string val, float x, float y) {
    std::string string_val = "writeTextToCanvasHUD(" 
        + std::string("\"") + val + "\"" + ", " 
        + std::to_string(x) + ", "
        + std::to_string(y) 
        + ");";
    #ifdef __EMSCRIPTEN__
    emscripten_run_script(&string_val[0]);
    #endif
}

void Simulation::place_atom_labels(const SimParams &params, Quaternion rotation, float scale) {
auto stuff = this->m_system.get_atomic_orbital_description_list();
    float rad = m_rad*params.sizeScale;
    Vec3 dimensions_3d = {.x=4.0F*rad, 4.0F*rad, 4.0F*rad};
    clear_canvas_hud();
    for (int i = 0; i < stuff.size(); i++) {
        orbital_description_data::PositionedOrbitalsData e = stuff[i];
        int z = m_system.get_nuclear_charges().strength(i);
        spatial::Vector pos = {
            .x=e.position.x/dimensions_3d.x,
            .y=e.position.y/dimensions_3d.y,
            .z=e.position.z/dimensions_3d.z
        };
        Quaternion q_pos = Quaternion {
            .i=(float)pos.x, .j=(float)pos.y, .k=(float)pos.z, .real=1.0};
        Quaternion qr = q_pos * rotation;
        Quaternion q2 = rotation.conj() * qr;
        q2.real = 1.0;
        q2 =scale*q2;
        IVec2 screen_dimensions = m_frames.render.texture_dimensions();
        Quaternion q3 {};
        // if (params.usePerspectiveProjection) {
        //     q2.i *= 2.0;
        //     q2.j *= 2.0;
        //     q2.k *= 2.0;
        //     q3.i = q2.i*4.0/(q2.k + 4.0);
        //     q3.j = float(screen_dimensions.x)/float(screen_dimensions.y)
        //             *q2.j*4.0/(q2.k + 4.0);
        //     q3.k = q2.k/4.0;
        //     q2.i = q3.i/2.0;
        //     q2.j = q3.j/2.0;
        //     q2.k = q3.k/2.0;
        // } else {
            q2.j *= float(screen_dimensions.x)/float(screen_dimensions.y);
        // }
        write_text_to_canvas_hud(get_atomic_symbol(z), q2.i + 0.5, q2.j + 0.5);
        // std::cout << z << "," << q2.i << ", " << q2.j << ", " << q2.k << "\n";
    }
}

bool Simulation::modify_from_mouse_touch_input_volumetric(
    const SimParams &params, Quaternion rotation, float scale,
    const std::vector<Vec2> &cursor_positions
    ) {
    Vec2 cursor_pos0 = cursor_positions[0];
    Vec2 cursor_pos1 = cursor_positions[cursor_positions.size() - 1];
    if (params.mouseSelector.selected == 1 && 
        this->is_inside(params, rotation, 
        scale, cursor_pos0)) {
        // Vec3 cursor_location = sim.get_cursor_location();
        // this->new_wave_function_from_cursor_positions(
        //     params, rotation,
        //     scale, 
        //     cursor_pos0, 
        //     cursor_pos1,
        //     params.sigma);
        if (cursor_positions.size() == 1)
            this->new_particles(
                params, rotation, scale, cursor_pos0);
        return true;
    } else if ((params.mouseSelector.selected == 2 
        || params.mouseSelector.selected == 3
        || params.mouseSelector.selected == 4
        || params.mouseSelector.selected == 5)
        && this->is_inside(params, rotation, scale, cursor_pos0)
    ) {
        return true;
    }
    return false;
}

bool Simulation::modify_from_mouse_touch_input(
    const SimParams &params, Quaternion rotation, float scale,
    const std::vector<Vec2> &cursor_positions
) {
    if (params.visualizationSelect.selected == VOL_RENDER_VIEW) {
        return this->modify_from_mouse_touch_input_volumetric(
            params, rotation, scale, cursor_positions);
    }
    if (params.visualizationSelect.selected == PLANAR_SLICES_VIEW) {
        return this->modify_from_mouse_touch_input_planar_slices(
            params, rotation, scale, cursor_positions);
    }
    return false;
}

/* void Simulation::time_step(const SimParams &params) {
    Vec3 d_3d = {
        .x=params.sideLength, .y=params.sideLength, .z=params.sideLength};
    IVec3 id_3d = {
        .x=params.texelSideLength,
        .y=params.texelSideLength, .z=params.texelSideLength};
    IVec2 id_2d = get_2d_from_3d_dimensions(id_3d);
    m_frames.wave_sim.psi[this->next].draw(
        m_programs.wave_sim.time_step,
        {
            {"m", params.m},
            {"hbar", params.hbar},
            {"dt", params.dt},
            {"psi0Tex", &m_frames.wave_sim.psi[this->last]},
            {"psi1Tex", &m_frames.wave_sim.psi[this->curr]},
            {"potentialTex", &m_frames.wave_sim.potential},
            {"enableVectorPotential", int(0)},
            {"dimensions3D", d_3d},
            {"texelDimensions2D", id_2d},
            {"texelDimensions3D", id_3d}
        }
    );
    int new_time_slice_positions[3] = {
        this->curr, this->next, this->last
    };
    // printf("Frames: %d, %d, %d\n", this->last, this->curr, this->next);
    this->last = new_time_slice_positions[0];
    this->curr = new_time_slice_positions[1];
    this->next = new_time_slice_positions[2];
    if (m_time_step_count % 2 && m_time_step_count != 0) {
        trajectories_time_step_rk4(params);
    }
    m_time_step_count++;
} */


const RenderTarget &Simulation
::view(
    const SimParams &params,
    const std::optional<Vec2> &hover,
    ::Quaternion rotation, float scale) {
    // printf("This is some text.\n");
    if (hover.has_value())
        place_atom_labels(params, rotation, scale);
    if (m_programs.orbital > 0) {
        int basis_func_count = this->m_orbitals.col_size();
        // int basis_func_count = this->m_system..col_size();
        int max_e_count = this->m_system.electron_count()/2;
        float rad = m_rad * params.sizeScale;
        if (params.shellMethodType.selected == 1)
            max_e_count = 
                this->m_system.get_up_count() 
                    + this->m_system.get_down_count();
        this->m_frames.data_reduce.draw(
            m_programs.orbital,
            {
                {"scale", params.brightness},
                {"showTotalDensity", int(params.showDensity)},
                {"isClosedShell", int((params.shellMethodType.selected == 0)? 1: 0)},
                {"orbitalCount", basis_func_count},
                {"occupiedCount", max_e_count},
                {"orbitalIndex", int(std::min(
                    params.whichOrbitalSliderVal,
                    basis_func_count))},
                {"texelDimensions3D", params.dataTexelDimensions3D},
                {"texelDimensions2D",
                    IVec2{.ind{
                        (int)m_frames.data_reduce_tex_params.width,
                        (int)m_frames.data_reduce_tex_params.height
                    }}},
            {"center", Vec3{.ind{2.0F*rad, 2.0F*rad, 2.0F*rad}}},
            {"dimensions3D", Vec3{
                .ind{4.0F*rad, 4.0F*rad, 4.0F*rad}}}
                
            }
        );
    } else {
        this->m_frames.data_reduce.clear();
    }
    // WireFrame wf = 
    switch(params.visualizationSelect.selected) {
        case PLANAR_SLICES_VIEW: {
            this->m_frames.render.clear();
            this->m_frames.render_tmp.clear();
            Vec2 scaled_hover;
            if (hover.has_value()) {
                IVec2 tex_dims = m_frames.render.texture_dimensions();
                scaled_hover = Vec2{
                    .x=hover->x,
                    .y=hover->y*(float(tex_dims[1])/float(tex_dims[0]))
                        + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])) 
                };
            }
            m_planar_slices.view(
                this->m_frames.render,
                this->m_frames.data_reduce, params.dataTexelDimensions3D,
                rotation, scale,
                int(params.dataTexelDimensions3D.z
                    *params.planarNormCoordOffsets[0]),
                int(params.dataTexelDimensions3D.x
                    *params.planarNormCoordOffsets[1]),
                int(params.dataTexelDimensions3D.y
                    *params.planarNormCoordOffsets[2]),
                (hover.has_value())? scaled_hover: Vec2{.ind {0.0, 0.0}},
                params.usePerspectiveProjection
            );
            this->m_cursor_location = m_planar_slices.most_perpendicular_intersection(
                params.dataTexelDimensions3D,
                rotation, scale,
                int(params.dataTexelDimensions3D.z
                    *params.planarNormCoordOffsets[0]),
                int(params.dataTexelDimensions3D.x
                    *params.planarNormCoordOffsets[1]),
                int(params.dataTexelDimensions3D.y
                    *params.planarNormCoordOffsets[2]),
                (hover.has_value())? scaled_hover: Vec2{.ind {0.0, 0.0}}
            );
            WireFrame axes = axes3d::get_axes_wireframe();
            WireFrame axes_labels = axes3d::get_xyz_axes_labels_wireframe();
            /* m_quads_scatter3d.view(
                this->m_frames.render,
                this->m_frames.particles_sim.particles,
                scale, rotation,
                Vec3{.ind{
                    params.sideLength, params.sideLength, 
                    params.sideLength
                }});
            axes3d::draw_axes(
                this->m_frames.render,
                {
                    .axes=m_programs.visualization.axes_3d,
                    .labels=m_programs.visualization.axes_labels_3d},
                axes, axes_labels,
                rotation, 110, 0.0F,
                params.usePerspectiveProjection, 
                m_frames.render.texture_dimensions());*/
            take_screenshot(
                params, m_frames.render, 
                m_image_data, m_image_rgba_arr);
            // return m_frames.render;
            break;
        }
        case VOL_RENDER_VIEW: {
            this->m_frames.render.clear();
            this->m_frames.render_tmp.clear();
            // this->m_frames.render_tmp2.clear();
            WireFrame cube_outline = get_cube_outline_wire_frame();
            m_volume_render.view(
                this->m_frames.render, this->m_frames.data_reduce,
                scale, rotation,
                params.alphaBrightness, 
                params.colorBrightness,
                params.usePerspectiveProjection
                // {{"noiseScale", params.noiseScale}}
            );
            if (params.blurSize >= 1 && params.applyBlur) { 
                this->m_frames.render_tmp.draw(
                    m_programs.visualization.blur,
                    {{"tex", {this->m_frames.render}}, 
                    {"textureDimensions2D",
                            m_frames.render.texture_dimensions()},
                    {"orientation", int(0)},
                    {"size", int(params.blurSize)}},
                    m_frames.quad_wire_frame
                );
                this->m_frames.render.draw(
                    m_programs.visualization.blur,
                    {{"tex", {this->m_frames.render_tmp}}, 
                    {"textureDimensions2D",
                        m_frames.render.texture_dimensions()},
                    {"orientation", int(1)},
                    {"size", int(params.blurSize)}},
                    m_frames.quad_wire_frame
                );
            }
            // this->m_frames.render.draw(
            //     m_programs.visualization.cube_outline,
            //     {
            //         {"rotation", rotation},
            //         {"viewScale", scale},
            //         {"color", Vec4{.ind{1.0, 1.0, 1.0, 0.5}}},
            //         {"usePerspectiveProjection", 
            //                 int(params.usePerspectiveProjection)},
            //         {"screenDimensions", m_frames.render.texture_dimensions()}
            //     },
            //     cube_outline
            // );
            /* m_quads_scatter3d.view(
                this->m_frames.render,
                this->m_frames.particles_sim.particles,
                scale, rotation,
                Vec3{.ind{
                    params.sideLength, params.sideLength, 
                    params.sideLength
            }});*/
            if (hover.has_value()) {
                IVec2 tex_dims = m_frames.render.texture_dimensions();
                Vec3 r = Vec3{
                    .x=hover->x,
                    .y=hover->y*(float(tex_dims[1])/float(tex_dims[0]))
                        + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
                    .z=0.0};
                r = 2.0*scale_rotate(r, scale, rotation);
                if (r.x >= -1.0 && r.x < 1.0 && 
                    r.y >= -1.0 && r.y < 1.0 &&
                    r.z >= -1.0 && r.z < 1.0) {
                    this->m_cursor_location = r;
                    // std::cout << r.x << ", " << r.y << ", " << r.z << std::endl;
                    WireFrame cursor_frame 
                        = cursor_outline3d::get_cursor_wire_frame();
                    // this->m_frames.render.draw(
                    //     m_programs.visualization.cursor_outline,
                    //     {
                    //         {"rotation", rotation},
                    //         {"viewScale", scale},
                    //         {"cursorPosition", r},
                    //         {"color", Vec4{.ind{0.3, 0.3, 0.3, 0.1}}},
                    //         {"usePerspectiveProjection", 
                    //                 int(params.usePerspectiveProjection)},
                    //         {"screenDimensions", m_frames.render.texture_dimensions()}
                    //     },
                    //     cursor_frame
                    // );
                }
            }
            WireFrame axes = axes3d::get_axes_wireframe();
            WireFrame axes_labels = axes3d::get_xyz_axes_labels_wireframe();
            { // show wireframe
                int occupation_count = (params.shellMethodType.selected == 0)?
                    this->m_system.electron_count()/2: this->m_system.electron_count();
                WireFrame levels_frame = get_levels_wireframe(
                    levels_vis.offset, 
                    levels_vis.size, this->m_energies,
                    params.whichOrbitalSliderVal,
                    occupation_count);
                this->m_frames.render.draw(
                    m_programs.visualization.levels,
                    {
                        {"color", Vec4{.ind{0.8, 0.8, 0.8, 1.0}}},
                    }, levels_frame
                );
                WireFrame levels_frame2 = get_chosen_level_wireframe(
                    levels_vis.offset, 
                    levels_vis.size, this->m_energies,
                    params.whichOrbitalSliderVal,
                    occupation_count);
                if (!params.showDensity) {
                    this->m_frames.render.draw(
                        m_programs.visualization.levels,
                        {
                            {"color", Vec4{.ind{1.0, 0.0, 0.0, 1.0}}},
                        }, levels_frame2
                    );
                }
                // auto occ_energies = array_helpers::Array1D(m_system.electron_count());
                // for (int i = 0; i < m_system.electron_count(); i++)
                //     occ_energies(i) = m_energies(i);
                // WireFrame levels_frame2 = get_levels_wireframe(
                //     Vec2{.x=0.75, .y=-0.95}, 
                //     Vec2{.x=0.25, .y=1.8}, occ_energies, 
                //     params.whichOrbitalSliderVal);
                // this->m_frames.render.draw(
                //     m_programs.visualization.levels,
                //     {
                //         {"color", Vec4{.ind{1.0, 1.0, 1.0, 1.0}}},
                //     }, levels_frame2
                // );
            }
            if (m_bond_wireframe.elements.size() > 1) {
                WireFrame bonds_wireframe = get_bonds_wire_frame(
                    m_bond_wireframe.positions,
                    m_bond_wireframe.elements
                );
                this->m_frames.render.draw(
                    this->m_programs.visualization.line_bonds,
                    {
                        {"viewScale", scale},
                        {"rotation", rotation},
                        {"usePerspectiveProjection", params.usePerspectiveProjection},
                        {"screenDimensions", m_frames.render.texture_dimensions()},
                        {"dimensions3D",  params.sizeScale*Vec3{
                            .ind{4.0F*m_rad, 4.0F*m_rad, 4.0F*m_rad}}}
                    },
                    bonds_wireframe
                );
            }
            axes3d::draw_axes(
                this->m_frames.render,
                {.axes=m_programs.visualization.axes_3d, .labels=m_programs.visualization.axes_labels_3d},
                axes, axes_labels,
                rotation, 110, 0.0F,
                params.usePerspectiveProjection, 
                m_frames.render.texture_dimensions());
            take_screenshot(
                params, m_frames.render, 
                m_image_data, m_image_rgba_arr);
            // return this->m_frames.render;
            break;
        }
    }
    m_frames.render.draw(
        m_programs.visualization.line_bonds, {
            {"viewScale", scale},
            {"rotation", rotation},
            {"usePerspectiveProjection", params.usePerspectiveProjection},
            {"screenDimensions", m_frames.render.texture_dimensions()},
            {"dimensions3D",  params.sizeScale*Vec3{
                .ind{4.0F*m_rad, 4.0F*m_rad, 4.0F*m_rad}}}
        },
        m_frames.particles_wire_frame
    );
    return this->m_frames.render;
}

const RenderTarget &Simulation
::view_data_texture(SimParams &params, ::Quaternion rotation, float scale) {
    m_frames.render.draw(
        m_programs.copy,
        {{"tex", &m_frames.data_reduce}},
        m_frames.quad_wire_frame
    );
    return m_frames.render;
}

double Simulation::get_total_energy() const {
    return this->m_total_energy;
}

double Simulation::get_orbital_energy(const SimParams &params) const {
    if (params.whichOrbitalSliderVal >= this->m_energies.size())
        return 1e30;
    return this->m_energies(params.whichOrbitalSliderVal);
}

void Simulation::orbitals_selection(SimParams &params, const Vec2 &pos) {
    Vec2 r0 = 2.0*pos - Vec2{.x=1.0, .y=1.0};
    Vec2 rel = r0 - this->levels_vis.offset;
    float x_box = rel.x/this->levels_vis.size.x;
    float y_box = rel.y/this->levels_vis.size.y;
    float marg = 0.05;
    if (x_box >= 0.0 - marg && x_box <= 1.0 + marg 
        && y_box >= 0.0 - marg && y_box <= 1.0 + marg) {
        params.showDensity = false;
        double e_min = this->m_energies(0);
        double e_max = this->m_energies(this->m_energies.size() - 1);
        double e = e_min + y_box*(e_max - e_min);
        // std::cout << e << std::endl;
        std::vector<int> indices = {};
        for (int i = 0; i < this->m_energies.size(); i++) {
            if (std::abs(e - this->m_energies(i)) < (e_max - e_min)*0.01)
                indices.push_back(i);
        }
        if (indices.size() > 0) {
            int choice = indices[0];
            for (int &index: indices) {
                float e_prev = this->m_energies(choice);
                float e_next = this->m_energies(index);
                if (std::abs(e_prev - e) > std::abs(e_next - e))
                    choice = index;
            }
            int degen_ind = choice;
            while(degen_ind >= 0
                  && std::abs(this->m_energies(choice)
                               - this->m_energies(degen_ind)) 
                  < this->levels_vis.degeneracy_eps) {
                degen_ind--;
            }
            degen_ind++;
            int degen_start = degen_ind;
            int degen_count = 0;
            while(degen_ind < this->m_energies.size()
                  && std::abs(this->m_energies(choice)
                               - this->m_energies(degen_ind)) 
                  < this->levels_vis.degeneracy_eps) {
                degen_count++;
                degen_ind++;
            }
            int degen_offset_choice 
                = int(std::floor(degen_count*x_box)) + degen_start;
            params.whichOrbitalSliderVal = degen_offset_choice;
        }
    }

}

void Simulation::debug_stuff() {
    m_frames.debugs.debug_ind.reset({
        .format=GL_RGBA32F,
        .width=1024,
        .height=1,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    });
    m_frames.debugs.coulomb_coeff.reset({
        .format=GL_R32F,
        .width=1024,
        .height=1,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    });
    m_frames.debugs.bf.reset({
        .format=GL_R32F,
        .width=1024,
        .height=1,
        .generate_mipmap=false,
        .wrap_s=GL_REPEAT,
        .wrap_t=GL_REPEAT,
        .min_filter=GL_NEAREST,
        .mag_filter=GL_NEAREST
    });
    std::vector<float> indices(
        4*m_frames.debugs.debug_ind.width(), 0.0);
    std::vector<float> res(
        m_frames.debugs.coulomb_coeff.width(), 0.0);

    bool compare_coulomb_coeff_values = true;
    bool compare_overlap_coeff_values = true;
    if (compare_overlap_coeff_values) {
        double x1 = 1.0;
        double x2 = 1.1;
        double e1 = 20.4;
        double e2 = 40.5;
        int index_count = 0;
        for (int a1 = 0; a1 < 5; a1++) {
            for (int a2 = 0; a2 < 5; a2++) {
                for (int n = 0; n < (a1 + a2 + 1); n++) {
                    indices[index_count] = (float)n;
                    index_count++;
                    indices[index_count] = (float)a1;
                    index_count++;
                    indices[index_count] = (float)a2;
                    index_count++;
                    indices[index_count] = 0.0;
                    index_count++;
                }
            }
        }
        m_frames.debugs.debug_ind.set_pixels((float *)&indices[0]);
        m_frames.debugs.overlap_coeff.draw(
            m_programs.re_compute,
            {
                {"debug", int(2)},
                {"debugIndTex", (Quad *)&m_frames.debugs.debug_ind},
                {"debugOverlapPositions",
                        Vec2{.ind{(float)x1, (float)x2}}},
                {"debugOverlapExponents",
                        Vec2{.ind{(float)e1, (float)e2}}}
            }
        );
        index_count = 0;
        m_frames.debugs.overlap_coeff.fill_array_with_contents(&res[0]);
        for (int a1 = 0; a1 < 5; a1++) {
            for (int a2 = 0; a2 < 5; a2++) {
                for (int n = 0; n < (a1 + a2 + 1); n++) {
                    Gaussian1D g1 (e1, x1, a1);
                    Gaussian1D g2 (e2, x2, a2);
                    double val = overlap_coefficient(n, g1, g2);
                    double val2 = res[index_count];
                    printf("%d, %d, %d \t %g\n", n, a1, a2, val);
                    printf("%d, %d, %d \t %g\n", n, a1, a2, val2);
                    index_count++;
                }
            }
        }

    }
    if (compare_coulomb_coeff_values) {
        int index_count = 0;
        for (int i = 0; i <= 7; i++) {
            for (int j = 0; j <= i; j++) {
                for (int k = 0; k <= j; k++) {
                    indices[index_count] = (float)i;
                    index_count++;
                    indices[index_count] = (float)j;
                    index_count++;
                    indices[index_count] = (float)k;
                    index_count++;
                    indices[index_count] = 0.0;
                    index_count++;
                }
            }
        }
        // for (int i = 0; i < indices.size(); i++)
        //     if (indices[i] > 0 && i != 0)
        //         printf("%g\n", indices[i]);
        m_frames.debugs.debug_ind.set_pixels((float *)&indices[0]);
        std::srand(std::time(0));
        double orb_exp = 100.0;
        // double orb_exp = double(std::rand() % 100) + 5.0;
        double x = 5.0, y = 2.0, z = 3.0;
        printf("Boys function argument: %g\n", orb_exp*(x*x + y*y + z*z));
        // double x = 0.125, y = 0.125, z = 0.125;
        int coulomb_factor = 0;
        m_frames.debugs.coulomb_coeff.draw(
            m_programs.re_compute,
            {
                {"debug", int(1)},
                {"debugIndTex", (Quad *)&m_frames.debugs.debug_ind},
                {"debugCoulombFactor", int(coulomb_factor)},
                {"debugCoulombOrbExp", float(orb_exp)},
                {"debugCoulombR", Vec3{.x=(float)x, (float)y, (float)z}}
            }
        );
        m_frames.debugs.coulomb_coeff.fill_array_with_contents(&res[0]);
        index_count = 0;
        printf("Orbital exponent: %g\n", orb_exp);
        // for (int i = 0; i <= 7; i++) {
        //     for (int j = 0; j <= i; j++) {
        //         for (int k = 0; k <= j; k++) {
        //             printf("%d, %d, %d\t%g\n", i, j, k, res[index_count]);
        //             printf("%d, %d, %d\t%g\n", i, j, k,
        //                 coulomb_coefficient(i, j, k, coulomb_factor, orb_exp,
        //                     spatial::Vector{.t=0.0, .x=x, y, z}));
        //                 // overlap_coefficient(
        //                 //     indices[4*index_count], g1, g2));
        //             index_count++;
        //         }
        //     }
        // }
    }

}

const RenderTarget &Simulation
::view_volume_texture(
    SimParams &params, ::Quaternion rotation, float scale
    ) {
    m_frames.render.draw(
        m_programs.copy,
        {{"tex", &m_frames.data_reduce}},
        m_frames.quad_wire_frame
    );
    return m_frames.render;
}

void Simulation::reset_data_reduce_dimensions(IVec3 texel_dimensions_3d) {
    m_volume_render.reset_data_dimensions(texel_dimensions_3d);
    // m_frames.reset_data_reduce_dimensions(texel_dimensions_3d);
}

void 
Simulation::reset_simulation_discretization_dimensions(
    IVec3 texel_dimensions3d) {
    m_frames.reset_simulation_discretization_dimensions(texel_dimensions3d);
}

void Simulation::reset_volume_dimensions(IVec3 texel_dimensions_3d) {
    m_volume_render.reset_volume_dimensions(texel_dimensions_3d);
}

void Simulation::reset_volume_filtering(unsigned int filtering) {
    m_volume_render.reset_filtering(filtering);
}

void
Simulation::reset_particles_dimensions(int number_of_particles) {
    // this->m_frames.reset_trajectories_dimensions(number_of_particles);
}

Vec3 Simulation::get_cursor_location() const {
    return m_cursor_location;
}

Vec3 Simulation::get_scaled_cursor_location(const SimParams &params) const {
    // float side_length = params.sideLength;
    float side_length = (float)params.texelSideLength;
    float rad
        = this->m_system.get_nuclear_charges().furthest_from_center();
    if (this->m_system.get_nuclear_charges().size() <= 1) { 
        rad = 1.0;
    } else {

    }
    rad *= params.sizeScale;
    return Vec3{
        .x=m_cursor_location.x*rad*2.0F,
        .y=m_cursor_location.y*rad*2.0F,
        .z=m_cursor_location.z*rad*2.0F,
    };
}


bool Simulation::is_inside(
    const SimParams &params, Quaternion rotate, float scale,
    const Vec3 &r) const {
    // return true;
    bool inside_view_space = 
        (r.x > -0.5 && r.y > -0.5 && r.z > -0.5 && 
         r.x < 0.5 && r.y < 0.5 && r.z < 0.5);
    std::cout << r.x << ", " << r.y << ", " << r.z << std::endl;
    return inside_view_space;
}

bool Simulation::is_inside(
    const SimParams &params, Quaternion rotate, float scale,
    const Vec2 &cursor_pos) const {
    IVec2 tex_dims = m_frames.render.texture_dimensions();
    Vec3 r = Vec3{
        .x=cursor_pos.x,
        .y=cursor_pos.y*(float(tex_dims[1])/float(tex_dims[0]))
        + 0.5F*(1.0F - float(tex_dims[1])/float(tex_dims[0])),
        .z=0.0};
    r = scale_rotate(r, scale, rotate);
    bool inside_view_space = (
        r.x > -0.5 && r.y > -0.5 && r.z > -0.5 && 
        r.x < 0.5 && r.y < 0.5 && r.z < 0.5);
    std::cout << r.x << ", " << r.y << ", " << r.z << std::endl;
    return inside_view_space;
}

std::vector<unsigned char> &Simulation::get_image_data() {
    return m_image_data;
}

static double evaluate_orbital_explicitly(
    const spatial::Vector &r,
    int n, const array_helpers::Array2D &orbitals,
    const BasisFunctionArray &arr
) {
    double val = 0.0;
    for (int basis_ind = 0; 
            basis_ind < orbitals.row_count(); basis_ind++) {
        double basis_coeff = orbitals(n, basis_ind);
        if (std::abs(orbitals(n, basis_ind)) > 0.0) {
            for (int p_ind = 0;
                    p_ind < arr.primitive_count_at(basis_ind);
                    p_ind++) {
                Gaussian3D g = arr.get_primitive(
                    basis_ind, p_ind);
                double primitive_coeff = g.amplitude();
                if (std::abs(basis_coeff*primitive_coeff) > 1e-30) {
                    double orb_exp = g.orbital_exponent();
                    spatial::Vector position = g.position();
                    spatial::Vector angular = g.angular();
                    double amplitude = basis_coeff*primitive_coeff;
                    spatial::Vector dist = r - position;
                    double ax = std::pow(dist.x, angular.x);
                    double ay = std::pow(dist.y, angular.y);
                    double az = std::pow(dist.z, angular.z);
                    double prim_val = amplitude*ax*ay*az
                        * std::exp(-orb_exp*dot(dist, dist));
                    val += prim_val;
                }
            }
        }
    }
    return val;
}

struct OrbitalDistParam {
    const int n;
    const array_helpers::Array2D &orbitals;
    const BasisFunctionArray &arr;
};


double orbital_dist_func(const std::vector<double> &point_vec, void *void_param) {
    OrbitalDistParam *param = (OrbitalDistParam *)void_param;
    spatial::Vector point = {
        .x=point_vec[0], .y=point_vec[1], .z=point_vec[2]};
    double val = evaluate_orbital_explicitly(
        point, param->n, param->orbitals, param->arr);
    return 100.0*val*val;
}


void Simulation::points_sample_generation(const SimParams &params,
    const BasisFunctionArray &arr) {
    if (params.whichOrbitalSliderVal >= this->m_system.electron_count()/2 
        && params.shellMethodType.selected == 0) {
        return;
    }
    if (params.whichOrbitalSliderVal >= this->m_system.electron_count()
        && params.shellMethodType.selected == 1) {
        return;
    }
    std::vector<double> x0 {0.0, 0.0, 0.0, 0.0};
    std::vector<double> delta {
        0.5*m_rad, 0.5*m_rad, 0.5*m_rad, 0.5*m_rad};
    OrbitalDistParam orbital_dist_params = {
        .n=params.whichOrbitalSliderVal, .orbitals=this->m_orbitals, .arr=arr};
    std::vector<double> configs (4*params.numberOfParticles, 0.0);
    metropolis(configs, x0, delta, orbital_dist_func,
            params.numberOfParticles, (void *)&orbital_dist_params);
    std::vector<int> elements (0);
    for (int i = 0; i < params.numberOfParticles; i++)
        elements.push_back(i);
    std::vector<float> vertices(4*params.numberOfParticles, 0.0);
    for (int i = 0; i < params.numberOfParticles; i++) {
        int ind = 4*i;
        vertices[ind] = configs[ind];
        vertices[ind + 1] = configs[ind + 1];
        vertices[ind + 2] = configs[ind + 2];
        vertices[ind + 3] = 1.0;
        // std::cout << "vertices: " << 
    }
    this->m_frames.particles_wire_frame =  WireFrame(
        {{"position", Attribute{
            .size=4, .type=GL_FLOAT, .normalized=false,
            .stride=0, .offset=0
        }}}, vertices, elements, WireFrame::POINTS
    );
}