#ifndef _LEVELS_WIREFRAME_
#define _LEVELS_WIREFRAME_

#include "gl_wrappers.hpp"
#include "array_helpers.hpp"

WireFrame get_levels_wireframe(
    Vec2 offset, Vec2 size,
    array_helpers::Array1D &energies,
    int which, int occupation_count);


WireFrame get_chosen_level_wireframe(
    Vec2 offset, Vec2 size,
    array_helpers::Array1D &energies,
    int which, int occupation_count);


#endif