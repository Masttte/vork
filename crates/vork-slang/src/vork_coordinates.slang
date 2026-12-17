// Normalize relative to the minimum so a thin off-origin box keeps both endpoints.
public float3 generated_coordinate(uint row, float3 position, StructuredBuffer<uint> words) {
    let lo = asfloat(uint3(words[row], words[row+1], words[row+2]));
    let extent = asfloat(uint3(words[row+3], words[row+4], words[row+5]));
    let width = select(extent == 0., float3(2.), max(extent, 2e-5));
    return ((position - lo) + 0.5 * (width - extent)) / width;
}
