#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct BenchParams {
    uint iters;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Every arm does 32,768 SGs * iters * 8,192 FLOPs/SG = 68.719476736 GFLOPs/dispatch (iters=256).
// Exact dyadic inputs: a = +1/16, b0 = +1/16, b1 = -1/32 -> delta = +1/64 per outer iter (exact in half AND float!).

kernel void armA_mma_f32(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f); c0.thread_elements()[0] = in_f[384 + 0]; c0.thread_elements()[1] = in_f[384 + 0];
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f); c1.thread_elements()[0] = in_f[384 + 1]; c1.thread_elements()[1] = in_f[384 + 1];
    simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f); c2.thread_elements()[0] = in_f[384 + 2]; c2.thread_elements()[1] = in_f[384 + 2];
    simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f); c3.thread_elements()[0] = in_f[384 + 3]; c3.thread_elements()[1] = in_f[384 + 3];

    simdgroup_half8x8 a0 = simdgroup_half8x8(0.0h), a1 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 a2 = simdgroup_half8x8(0.0h), a3 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 b0 = simdgroup_half8x8(0.0h), b1 = simdgroup_half8x8(0.0h);
    a0.thread_elements()[0] = in_h[0   + lane * 2]; a0.thread_elements()[1] = in_h[1   + lane * 2];
    a1.thread_elements()[0] = in_h[64  + lane * 2]; a1.thread_elements()[1] = in_h[65  + lane * 2];
    a2.thread_elements()[0] = in_h[256 + lane * 2]; a2.thread_elements()[1] = in_h[257 + lane * 2];
    a3.thread_elements()[0] = in_h[320 + lane * 2]; a3.thread_elements()[1] = in_h[321 + lane * 2];
    b0.thread_elements()[0] = in_h[128 + lane * 2]; b0.thread_elements()[1] = in_h[129 + lane * 2];
    b1.thread_elements()[0] = in_h[192 + lane * 2]; b1.thread_elements()[1] = in_h[193 + lane * 2];

    uint n = p.iters;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < n; ++i) {
        simdgroup_multiply_accumulate(c0, a0, b0, c0);
        simdgroup_multiply_accumulate(c1, a1, b0, c1);
        simdgroup_multiply_accumulate(c2, a2, b0, c2);
        simdgroup_multiply_accumulate(c3, a3, b0, c3);
        simdgroup_multiply_accumulate(c0, a0, b1, c0);
        simdgroup_multiply_accumulate(c1, a1, b1, c1);
        simdgroup_multiply_accumulate(c2, a2, b1, c2);
        simdgroup_multiply_accumulate(c3, a3, b1, c3);
    }

    out[(tgid * 4u + sg) * 32u + lane] =
        (c0.thread_elements()[0] + c0.thread_elements()[1]) +
        (c1.thread_elements()[0] + c1.thread_elements()[1]) +
        (c2.thread_elements()[0] + c2.thread_elements()[1]) +
        (c3.thread_elements()[0] + c3.thread_elements()[1]);
}

kernel void armH_mma_f16(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    simdgroup_half8x8 c0 = simdgroup_half8x8(0.0h); c0.thread_elements()[0] = in_h[384 + 0]; c0.thread_elements()[1] = in_h[384 + 0];
    simdgroup_half8x8 c1 = simdgroup_half8x8(0.0h); c1.thread_elements()[0] = in_h[384 + 1]; c1.thread_elements()[1] = in_h[384 + 1];
    simdgroup_half8x8 c2 = simdgroup_half8x8(0.0h); c2.thread_elements()[0] = in_h[384 + 2]; c2.thread_elements()[1] = in_h[384 + 2];
    simdgroup_half8x8 c3 = simdgroup_half8x8(0.0h); c3.thread_elements()[0] = in_h[384 + 3]; c3.thread_elements()[1] = in_h[384 + 3];

    simdgroup_half8x8 a0 = simdgroup_half8x8(0.0h), a1 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 a2 = simdgroup_half8x8(0.0h), a3 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 b0 = simdgroup_half8x8(0.0h), b1 = simdgroup_half8x8(0.0h);
    a0.thread_elements()[0] = in_h[0   + lane * 2]; a0.thread_elements()[1] = in_h[1   + lane * 2];
    a1.thread_elements()[0] = in_h[64  + lane * 2]; a1.thread_elements()[1] = in_h[65  + lane * 2];
    a2.thread_elements()[0] = in_h[256 + lane * 2]; a2.thread_elements()[1] = in_h[257 + lane * 2];
    a3.thread_elements()[0] = in_h[320 + lane * 2]; a3.thread_elements()[1] = in_h[321 + lane * 2];
    b0.thread_elements()[0] = in_h[128 + lane * 2]; b0.thread_elements()[1] = in_h[129 + lane * 2];
    b1.thread_elements()[0] = in_h[192 + lane * 2]; b1.thread_elements()[1] = in_h[193 + lane * 2];

    uint n = p.iters;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < n; ++i) {
        simdgroup_multiply_accumulate(c0, a0, b0, c0);
        simdgroup_multiply_accumulate(c1, a1, b0, c1);
        simdgroup_multiply_accumulate(c2, a2, b0, c2);
        simdgroup_multiply_accumulate(c3, a3, b0, c3);
        simdgroup_multiply_accumulate(c0, a0, b1, c0);
        simdgroup_multiply_accumulate(c1, a1, b1, c1);
        simdgroup_multiply_accumulate(c2, a2, b1, c2);
        simdgroup_multiply_accumulate(c3, a3, b1, c3);
    }

    out[(tgid * 4u + sg) * 32u + lane] =
        (float(c0.thread_elements()[0]) + float(c0.thread_elements()[1])) +
        (float(c1.thread_elements()[0]) + float(c1.thread_elements()[1])) +
        (float(c2.thread_elements()[0]) + float(c2.thread_elements()[1])) +
        (float(c3.thread_elements()[0]) + float(c3.thread_elements()[1]));
}

kernel void armI_dual_sg_mma_f32_f16(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint idx = (tgid * 4u + sg) * 32u + lane;
    uint n = p.iters;
    simdgroup_half8x8 a0 = simdgroup_half8x8(0.0h), a1 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 a2 = simdgroup_half8x8(0.0h), a3 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 b0 = simdgroup_half8x8(0.0h), b1 = simdgroup_half8x8(0.0h);
    a0.thread_elements()[0] = in_h[0   + lane * 2]; a0.thread_elements()[1] = in_h[1   + lane * 2];
    a1.thread_elements()[0] = in_h[64  + lane * 2]; a1.thread_elements()[1] = in_h[65  + lane * 2];
    a2.thread_elements()[0] = in_h[256 + lane * 2]; a2.thread_elements()[1] = in_h[257 + lane * 2];
    a3.thread_elements()[0] = in_h[320 + lane * 2]; a3.thread_elements()[1] = in_h[321 + lane * 2];
    b0.thread_elements()[0] = in_h[128 + lane * 2]; b0.thread_elements()[1] = in_h[129 + lane * 2];
    b1.thread_elements()[0] = in_h[192 + lane * 2]; b1.thread_elements()[1] = in_h[193 + lane * 2];

    if ((sg & 1u) == 0u) {
        simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f); c0.thread_elements()[0] = in_f[384 + 0]; c0.thread_elements()[1] = in_f[384 + 0];
        simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f); c1.thread_elements()[0] = in_f[384 + 1]; c1.thread_elements()[1] = in_f[384 + 1];
        simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f); c2.thread_elements()[0] = in_f[384 + 2]; c2.thread_elements()[1] = in_f[384 + 2];
        simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f); c3.thread_elements()[0] = in_f[384 + 3]; c3.thread_elements()[1] = in_f[384 + 3];
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < n; ++i) {
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a1, b0, c1);
            simdgroup_multiply_accumulate(c2, a2, b0, c2);
            simdgroup_multiply_accumulate(c3, a3, b0, c3);
            simdgroup_multiply_accumulate(c0, a0, b1, c0);
            simdgroup_multiply_accumulate(c1, a1, b1, c1);
            simdgroup_multiply_accumulate(c2, a2, b1, c2);
            simdgroup_multiply_accumulate(c3, a3, b1, c3);
        }
        out[idx] = (c0.thread_elements()[0] + c0.thread_elements()[1]) +
                   (c1.thread_elements()[0] + c1.thread_elements()[1]) +
                   (c2.thread_elements()[0] + c2.thread_elements()[1]) +
                   (c3.thread_elements()[0] + c3.thread_elements()[1]);
    } else {
        simdgroup_half8x8 c0 = simdgroup_half8x8(0.0h); c0.thread_elements()[0] = in_h[384 + 0]; c0.thread_elements()[1] = in_h[384 + 0];
        simdgroup_half8x8 c1 = simdgroup_half8x8(0.0h); c1.thread_elements()[0] = in_h[384 + 1]; c1.thread_elements()[1] = in_h[384 + 1];
        simdgroup_half8x8 c2 = simdgroup_half8x8(0.0h); c2.thread_elements()[0] = in_h[384 + 2]; c2.thread_elements()[1] = in_h[384 + 2];
        simdgroup_half8x8 c3 = simdgroup_half8x8(0.0h); c3.thread_elements()[0] = in_h[384 + 3]; c3.thread_elements()[1] = in_h[384 + 3];
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < n; ++i) {
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a1, b0, c1);
            simdgroup_multiply_accumulate(c2, a2, b0, c2);
            simdgroup_multiply_accumulate(c3, a3, b0, c3);
            simdgroup_multiply_accumulate(c0, a0, b1, c0);
            simdgroup_multiply_accumulate(c1, a1, b1, c1);
            simdgroup_multiply_accumulate(c2, a2, b1, c2);
            simdgroup_multiply_accumulate(c3, a3, b1, c3);
        }
        out[idx] = (float(c0.thread_elements()[0]) + float(c0.thread_elements()[1])) +
                   (float(c1.thread_elements()[0]) + float(c1.thread_elements()[1])) +
                   (float(c2.thread_elements()[0]) + float(c2.thread_elements()[1])) +
                   (float(c3.thread_elements()[0]) + float(c3.thread_elements()[1]));
    }
}

kernel void armJ_interleaved_mma_f32_f16(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f); c0.thread_elements()[0] = in_f[384 + 0]; c0.thread_elements()[1] = in_f[384 + 0];
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f); c1.thread_elements()[0] = in_f[384 + 1]; c1.thread_elements()[1] = in_f[384 + 1];
    simdgroup_half8x8  h2 = simdgroup_half8x8(0.0h);  h2.thread_elements()[0] = in_h[384 + 2]; h2.thread_elements()[1] = in_h[384 + 2];
    simdgroup_half8x8  h3 = simdgroup_half8x8(0.0h);  h3.thread_elements()[0] = in_h[384 + 3]; h3.thread_elements()[1] = in_h[384 + 3];

    simdgroup_half8x8 a0 = simdgroup_half8x8(0.0h), a1 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 a2 = simdgroup_half8x8(0.0h), a3 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 b0 = simdgroup_half8x8(0.0h), b1 = simdgroup_half8x8(0.0h);
    a0.thread_elements()[0] = in_h[0   + lane * 2]; a0.thread_elements()[1] = in_h[1   + lane * 2];
    a1.thread_elements()[0] = in_h[64  + lane * 2]; a1.thread_elements()[1] = in_h[65  + lane * 2];
    a2.thread_elements()[0] = in_h[256 + lane * 2]; a2.thread_elements()[1] = in_h[257 + lane * 2];
    a3.thread_elements()[0] = in_h[320 + lane * 2]; a3.thread_elements()[1] = in_h[321 + lane * 2];
    b0.thread_elements()[0] = in_h[128 + lane * 2]; b0.thread_elements()[1] = in_h[129 + lane * 2];
    b1.thread_elements()[0] = in_h[192 + lane * 2]; b1.thread_elements()[1] = in_h[193 + lane * 2];

    uint n = p.iters;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < n; ++i) {
        simdgroup_multiply_accumulate(c0, a0, b0, c0);
        simdgroup_multiply_accumulate(h2, a2, b0, h2);
        simdgroup_multiply_accumulate(c1, a1, b0, c1);
        simdgroup_multiply_accumulate(h3, a3, b0, h3);
        simdgroup_multiply_accumulate(c0, a0, b1, c0);
        simdgroup_multiply_accumulate(h2, a2, b1, h2);
        simdgroup_multiply_accumulate(c1, a1, b1, c1);
        simdgroup_multiply_accumulate(h3, a3, b1, h3);
    }

    out[(tgid * 4u + sg) * 32u + lane] =
        (c0.thread_elements()[0] + c0.thread_elements()[1]) +
        (c1.thread_elements()[0] + c1.thread_elements()[1]) +
        (float(h2.thread_elements()[0]) + float(h2.thread_elements()[1])) +
        (float(h3.thread_elements()[0]) + float(h3.thread_elements()[1]));
}
