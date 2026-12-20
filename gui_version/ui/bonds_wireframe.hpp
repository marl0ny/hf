#ifndef _BONDS_WIREFRAME_
#define _BONDS_WIREFRAME_

#include "gl_wrappers.hpp"
#include "array_helpers.hpp"

WireFrame get_bonds_wire_frame(
    const std::vector<float> &vertices,
    const std::vector<int> &elements
);


#endif