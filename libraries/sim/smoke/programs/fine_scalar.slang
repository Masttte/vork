// A closed wall has zero normal scalar gradient. Leave open coordinates
// outside the grid so even a mixed corner still draws ambient air.
int3 fine_scalar_cell(int3 p, int3 dims, uint closedFaces) {
#ifdef SMOKE_COLLIDERS
    // Each coarse MAC face spans two fine cells per tangential axis.
    // Sealed low and high faces occupy bits 0..2 and 4..6 respectively.
    if (any(p < 0) || any(p >= dims)) {
        uint3 cell = uint3(clamp(p, int3(0), dims - 1)) >> 1u;
        uint row = coarse_page_load(sparse_tile_key(cell, coarse_page_dims));
        if (row != 0xffffffffu) {
            uint flags = coarse_solid_load(row * 512u + sparse_tile_offset(cell));
            for (uint a = 0u; a < 3u; ++a) {
                if ((flags & (1u << a)) != 0u) closedFaces |= 1u << (2u * a);
                if ((flags & (16u << a)) != 0u) closedFaces |= 2u << (2u * a);
            }
        }
    }
#endif
    for (int axis = 0; axis < 3; ++axis) {
        uint walls = closedFaces >> (2u * uint(axis));
        if ((walls & 1u) != 0u) p[axis] = max(p[axis], 0);
        if ((walls & 2u) != 0u) p[axis] = min(p[axis], dims[axis] - 1);
    }
    return p;
}
