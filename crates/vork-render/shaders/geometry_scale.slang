// 2^126 has the smallest normal FP32 reciprocal. Capping the divisor
// keeps division safe on GPUs that flush subnormals; |scaled[i]| stays <= 4.
public float geometry_component_scale(float3 v) {
    let largest=max(abs(v.x),max(abs(v.y),abs(v.z)));
    return isfinite(largest) ? min(largest,asfloat(253u<<23u)) : 0.;
}
