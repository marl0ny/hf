#include "bonds_wireframe.hpp"

WireFrame get_bonds_wire_frame(
    const std::vector<float> &vertices,
    const std::vector<int> &elements
) {
    return WireFrame(
        {{"position", Attribute{
                .size=4, .type=GL_FLOAT, .normalized=false,
                .stride=0, .offset=0}}
        }, vertices, elements, WireFrame::LINES);
}