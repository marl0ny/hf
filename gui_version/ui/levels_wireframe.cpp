#include "levels_wireframe.hpp"

static std::vector<float> get_vertices_set_elements(
    Vec2 offset, Vec2 size,
    array_helpers::Array1D &energies, std::vector<int> &elements,
    int which, int occupation_count, int type
) {
    std::vector<float> vertices {};
    double e_min = energies(0);
    double e_max = energies(energies.size() - 1);
    double e_range = e_max - e_min;
    int ind = 0;
    // std::cout << e_max << ", " << e_min << std::endl;
    int vertex_count = 0;
    double margin = 0.025;
    double eps = 1e-5;
    if (type == 1) {
        int degen_ind = which;
        while (degen_ind >= 0 
                && std::abs(energies(which) - energies(degen_ind)) < eps) {
            degen_ind--;
        }
        degen_ind++;
        int degen_start = degen_ind;
        int degen_count = 0;
        while (degen_ind < energies.size()
               && std::abs(energies(which) - energies(degen_ind)) < eps) {
            degen_count++;
            degen_ind++;
        }
        double intensity = 3.0;
        int k = which - degen_start;
        double x_vis = double(k) / double(degen_count);
        double line_size = 1.0 / double(degen_count);
        double y_vis = (energies(which) - e_min) / e_range;
        Vec3 start = {{.x=float(x_vis + margin), .y=float(y_vis)}};
        Vec3 end = {{.x=float(x_vis + line_size - margin), .y=float(y_vis)}};
        vertices.push_back(start.x*size.x + offset.x);
        vertices.push_back(start.y*size.y + offset.y - margin/8.0);
        vertices.push_back(0.0);
        vertices.push_back(intensity);
        vertices.push_back(end.x*size.x + offset.x);
        vertices.push_back(end.y*size.y + offset.y - margin/8.0);
        vertices.push_back(0.0);
        vertices.push_back(intensity);
        vertices.push_back(start.x*size.x + offset.x);
        vertices.push_back(start.y*size.y + offset.y + margin/8.0);
        vertices.push_back(0.0);
        vertices.push_back(intensity);
        vertices.push_back(end.x*size.x + offset.x);
        vertices.push_back(end.y*size.y + offset.y + margin/8.0);
        vertices.push_back(0.0);
        vertices.push_back(intensity);
        elements.push_back(0);
        elements.push_back(1);
        elements.push_back(2);
        elements.push_back(2);
        elements.push_back(1);
        elements.push_back(3);
        return vertices;
    }
    while (ind < energies.size()) {
        int degen_ind = ind;
        int degen_count = 0;
        while (degen_ind < energies.size() &&
               std::abs(energies(degen_ind) - energies(ind)) < eps
               ) {
            degen_ind++;
            degen_count++;
        }
        double y_vis = (energies(ind) - e_min) / e_range;
        for (int k = 0; k < degen_count; k++) {
            float intensity = 0.5;
            if ((ind + k) < occupation_count)
                intensity = 2.0;
            double x_vis = double(k) / double(degen_count);
            double line_size = 1.0 / double(degen_count);
            Vec3 start = {{.x=float(x_vis + margin), .y=float(y_vis)}};
            Vec3 end = {{.x=float(x_vis + line_size - margin), .y=float(y_vis)}};
            // std::cout << start.x << ", " << start.y << std::endl;
            // std::cout << degen_count << std::endl;
            vertices.push_back(start.x*size.x + offset.x);
            vertices.push_back(start.y*size.y + offset.y);
            vertices.push_back(0.0);
            vertices.push_back(intensity);
            elements.push_back(vertex_count);
            vertex_count++;
            vertices.push_back(end.x*size.x + offset.x);
            vertices.push_back(end.y*size.y + offset.y);
            vertices.push_back(0.0);
            vertices.push_back(intensity);
            elements.push_back(vertex_count);
            vertex_count++;
        }
        ind += degen_count;
    }
    return vertices;
}

// static std::vector<float> get_vertices_set_elements(
//     int number_of_levels,
//     std::vector<int> &elements
// ) {
//     std::vector<float> vertices {};
//     int vertex_count = 0;
//     for (int i = 0; i < number_of_levels; i++) {
//         float v = ((float)(i) + 0.5)/number_of_levels;
//         if (i == 0) {
//             vertices.push_back(0.0);
//             vertices.push_back(v);
//             vertices.push_back(0);
//             vertices.push_back(1);
//             elements.push_back(vertex_count);
//             vertex_count++;
//             vertices.push_back(1.0);
//             vertices.push_back(v);
//             vertices.push_back(0);
//             vertices.push_back(1);
//             elements.push_back(vertex_count);
//             vertex_count++;
//         }
//         vertices.push_back(0.0);
//         vertices.push_back(v);
//         vertices.push_back(0);
//         vertices.push_back(0);
//         elements.push_back(vertex_count);
//         vertex_count++;
//         vertices.push_back(1.0);
//         vertices.push_back(v);
//         vertices.push_back(0);
//         vertices.push_back(0);
//         elements.push_back(vertex_count);
//         vertex_count++;
//     }
//     return vertices;
// }

WireFrame get_levels_wireframe(Vec2 offset, Vec2 size,
    array_helpers::Array1D &energies, int which,
    int occupation_count) {
    Attributes attributes = {
        {"position", {
            .size=4, .type=GL_FLOAT, .normalized=false, .stride=0, .offset=0
    }}};
    std::vector<int> elements {};
    std::vector<float> vertices 
        = get_vertices_set_elements(offset, size, energies, elements, which, 
            occupation_count, 0);
    return WireFrame(attributes, vertices, elements, WireFrame::LINES);

}

WireFrame get_chosen_level_wireframe(
    Vec2 offset, Vec2 size,
    array_helpers::Array1D &energies,
    int which, int occupation_count) {
    Attributes attributes = {
        {"position", {
            .size=4, .type=GL_FLOAT, .normalized=false, .stride=0, .offset=0
    }}};
    std::vector<int> elements {};
    std::vector<float> vertices 
        = get_vertices_set_elements(offset, size, energies, elements, which, 
            occupation_count, 1);
    return WireFrame(attributes, vertices, elements, WireFrame::TRIANGLES);
}