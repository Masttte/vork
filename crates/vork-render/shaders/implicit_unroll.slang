// Slang drops [unroll] for Metal. Keep constant corner indices there,
// but let SPIR-V drivers decide whether to expand the field walk.
#ifdef VORK_METAL
#define IMPLICIT_UNROLL [ForceUnroll]
#define IMPLICIT_METAL_UNROLL [ForceUnroll]
#else
#define IMPLICIT_UNROLL [unroll]
#define IMPLICIT_METAL_UNROLL
#endif
