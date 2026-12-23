#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct BenchParams {
    uint iters;   // outer loop iterations; each outer iter = 8 MMA-equivalents = 8192 FLOPs/SG
    uint pad0;
    uint pad1;
    uint pad2;
};

// Every arm executes EXACTLY:
//   32,768 SIMDgroups * iters * 8,192 FLOPs/SG
// With iters = 256 -> 68,719,476,736 FLOPs/dispatch (68.719 GFLOPs).
// Input buffer layout (in_h: 512 halfs, in_f: 512 floats):
//   [0..63]    a0 (lane*2 + 0..1)     [64..127]  a1
//   [128..191] b0                     [192..255] b1
//   [256..319] a2                     [320..383] a3
//   [384..447] init_c (distinct per accumulator so LLVM cannot CSE accumulators!)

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

    float s = (c0.thread_elements()[0] + c0.thread_elements()[1])
            + (c1.thread_elements()[0] + c1.thread_elements()[1])
            + (c2.thread_elements()[0] + c2.thread_elements()[1])
            + (c3.thread_elements()[0] + c3.thread_elements()[1]);
    out[(tgid * 4u + sg) * 32u + lane] = s;
}

kernel void armB_fma_f16(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    half4 c0 = half4(in_h[384 + 0]), c1 = half4(in_h[384 + 1]), c2 = half4(in_h[384 + 2]), c3 = half4(in_h[384 + 3]);
    half4 c4 = half4(in_h[384 + 4]), c5 = half4(in_h[384 + 5]), c6 = half4(in_h[384 + 6]), c7 = half4(in_h[384 + 7]);

    half4 a0 = half4(in_h[0 + lane*2],   in_h[1 + lane*2],   in_h[64 + lane*2],  in_h[65 + lane*2]);
    half4 a1 = half4(in_h[256 + lane*2], in_h[257 + lane*2], in_h[320 + lane*2], in_h[321 + lane*2]);
    half4 b0 = half4(in_h[128 + lane*2], in_h[129 + lane*2], in_h[128 + lane*2], in_h[129 + lane*2]);
    half4 b1 = half4(in_h[192 + lane*2], in_h[193 + lane*2], in_h[192 + lane*2], in_h[193 + lane*2]);

    uint n = p.iters;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < n; ++i) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            c0 = fma(a0, b0, c0); c1 = fma(a1, b0, c1); c2 = fma(a0, b0, c2); c3 = fma(a1, b0, c3);
            c4 = fma(a0, b0, c4); c5 = fma(a1, b0, c5); c6 = fma(a0, b0, c6); c7 = fma(a1, b0, c7);
            c0 = fma(a0, b1, c0); c1 = fma(a1, b1, c1); c2 = fma(a0, b1, c2); c3 = fma(a1, b1, c3);
            c4 = fma(a0, b1, c4); c5 = fma(a1, b1, c5); c6 = fma(a0, b1, c6); c7 = fma(a1, b1, c7);
        }
    }

    half4 sum = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));
    out[(tgid * 4u + sg) * 32u + lane] = float(sum.x) + float(sum.y) + float(sum.z) + float(sum.w);
}

kernel void armC_dual_sg_mma_f16(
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
    if ((sg & 1u) == 0u) {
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
        out[idx] = (c0.thread_elements()[0] + c0.thread_elements()[1])
                 + (c1.thread_elements()[0] + c1.thread_elements()[1])
                 + (c2.thread_elements()[0] + c2.thread_elements()[1])
                 + (c3.thread_elements()[0] + c3.thread_elements()[1]);
    } else {
        half4 c0 = half4(in_h[384 + 0]), c1 = half4(in_h[384 + 1]), c2 = half4(in_h[384 + 2]), c3 = half4(in_h[384 + 3]);
        half4 c4 = half4(in_h[384 + 4]), c5 = half4(in_h[384 + 5]), c6 = half4(in_h[384 + 6]), c7 = half4(in_h[384 + 7]);
        half4 a0 = half4(in_h[0 + lane*2],   in_h[1 + lane*2],   in_h[64 + lane*2],  in_h[65 + lane*2]);
        half4 a1 = half4(in_h[256 + lane*2], in_h[257 + lane*2], in_h[320 + lane*2], in_h[321 + lane*2]);
        half4 b0 = half4(in_h[128 + lane*2], in_h[129 + lane*2], in_h[128 + lane*2], in_h[129 + lane*2]);
        half4 b1 = half4(in_h[192 + lane*2], in_h[193 + lane*2], in_h[192 + lane*2], in_h[193 + lane*2]);
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < n; ++i) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                c0 = fma(a0, b0, c0); c1 = fma(a1, b0, c1); c2 = fma(a0, b0, c2); c3 = fma(a1, b0, c3);
                c4 = fma(a0, b0, c4); c5 = fma(a1, b0, c5); c6 = fma(a0, b0, c6); c7 = fma(a1, b0, c7);
                c0 = fma(a0, b1, c0); c1 = fma(a1, b1, c1); c2 = fma(a0, b1, c2); c3 = fma(a1, b1, c3);
                c4 = fma(a0, b1, c4); c5 = fma(a1, b1, c5); c6 = fma(a0, b1, c6); c7 = fma(a1, b1, c7);
            }
        }
        half4 sum = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));
        out[idx] = float(sum.x) + float(sum.y) + float(sum.z) + float(sum.w);
    }
}

kernel void armD_interleaved_mma_f16(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    simdgroup_float8x8 m0 = simdgroup_float8x8(0.0f); m0.thread_elements()[0] = in_f[384 + 0]; m0.thread_elements()[1] = in_f[384 + 0];
    simdgroup_float8x8 m1 = simdgroup_float8x8(0.0f); m1.thread_elements()[0] = in_f[384 + 1]; m1.thread_elements()[1] = in_f[384 + 1];
    simdgroup_half8x8 ma0 = simdgroup_half8x8(0.0h), ma1 = simdgroup_half8x8(0.0h);
    simdgroup_half8x8 mb0 = simdgroup_half8x8(0.0h), mb1 = simdgroup_half8x8(0.0h);
    ma0.thread_elements()[0] = in_h[0   + lane * 2]; ma0.thread_elements()[1] = in_h[1   + lane * 2];
    ma1.thread_elements()[0] = in_h[64  + lane * 2]; ma1.thread_elements()[1] = in_h[65  + lane * 2];
    mb0.thread_elements()[0] = in_h[128 + lane * 2]; mb0.thread_elements()[1] = in_h[129 + lane * 2];
    mb1.thread_elements()[0] = in_h[192 + lane * 2]; mb1.thread_elements()[1] = in_h[193 + lane * 2];

    half4 h0 = half4(in_h[384 + 0]), h1 = half4(in_h[384 + 1]), h2 = half4(in_h[384 + 2]), h3 = half4(in_h[384 + 3]);
    half4 ha0 = half4(in_h[0 + lane*2],   in_h[1 + lane*2],   in_h[64 + lane*2],  in_h[65 + lane*2]);
    half4 ha1 = half4(in_h[256 + lane*2], in_h[257 + lane*2], in_h[320 + lane*2], in_h[321 + lane*2]);
    half4 hb0 = half4(in_h[128 + lane*2], in_h[129 + lane*2], in_h[128 + lane*2], in_h[129 + lane*2]);
    half4 hb1 = half4(in_h[192 + lane*2], in_h[193 + lane*2], in_h[192 + lane*2], in_h[193 + lane*2]);

    uint n = p.iters;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < n; ++i) {
        simdgroup_multiply_accumulate(m0, ma0, mb0, m0);
        h0 = fma(ha0, hb0, h0); h1 = fma(ha1, hb0, h1); h2 = fma(ha0, hb0, h2); h3 = fma(ha1, hb0, h3);
        simdgroup_multiply_accumulate(m1, ma1, mb0, m1);
        h0 = fma(ha0, hb1, h0); h1 = fma(ha1, hb1, h1); h2 = fma(ha0, hb1, h2); h3 = fma(ha1, hb1, h3);
        simdgroup_multiply_accumulate(m0, ma0, mb1, m0);
        h0 = fma(ha0, hb0, h0); h1 = fma(ha1, hb0, h1); h2 = fma(ha0, hb0, h2); h3 = fma(ha1, hb0, h3);
        simdgroup_multiply_accumulate(m1, ma1, mb1, m1);
        h0 = fma(ha0, hb1, h0); h1 = fma(ha1, hb1, h1); h2 = fma(ha0, hb1, h2); h3 = fma(ha1, hb1, h3);
    }

    half4 hsum = (h0 + h1) + (h2 + h3);
    float ms = (m0.thread_elements()[0] + m0.thread_elements()[1])
             + (m1.thread_elements()[0] + m1.thread_elements()[1]);
    out[(tgid * 4u + sg) * 32u + lane] = ms + float(hsum.x) + float(hsum.y) + float(hsum.z) + float(hsum.w);
}

kernel void armE_fma_f32(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    float4 c0 = float4(in_f[384 + 0]), c1 = float4(in_f[384 + 1]), c2 = float4(in_f[384 + 2]), c3 = float4(in_f[384 + 3]);
    float4 c4 = float4(in_f[384 + 4]), c5 = float4(in_f[384 + 5]), c6 = float4(in_f[384 + 6]), c7 = float4(in_f[384 + 7]);

    float4 a0 = float4(in_f[0 + lane*2],   in_f[1 + lane*2],   in_f[64 + lane*2],  in_f[65 + lane*2]);
    float4 a1 = float4(in_f[256 + lane*2], in_f[257 + lane*2], in_f[320 + lane*2], in_f[321 + lane*2]);
    float4 b0 = float4(in_f[128 + lane*2], in_f[129 + lane*2], in_f[128 + lane*2], in_f[129 + lane*2]);
    float4 b1 = float4(in_f[192 + lane*2], in_f[193 + lane*2], in_f[192 + lane*2], in_f[193 + lane*2]);

    uint n = p.iters;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < n; ++i) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            c0 = fma(a0, b0, c0); c1 = fma(a1, b0, c1); c2 = fma(a0, b0, c2); c3 = fma(a1, b0, c3);
            c4 = fma(a0, b0, c4); c5 = fma(a1, b0, c5); c6 = fma(a0, b0, c6); c7 = fma(a1, b0, c7);
            c0 = fma(a0, b1, c0); c1 = fma(a1, b1, c1); c2 = fma(a0, b1, c2); c3 = fma(a1, b1, c3);
            c4 = fma(a0, b1, c4); c5 = fma(a1, b1, c5); c6 = fma(a0, b1, c6); c7 = fma(a1, b1, c7);
        }
    }

    float4 sum = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));
    out[(tgid * 4u + sg) * 32u + lane] = sum.x + sum.y + sum.z + sum.w;
}

kernel void armF_dual_sg_f32_f16(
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
    if ((sg & 1u) == 0u) {
        float4 c0 = float4(in_f[384 + 0]), c1 = float4(in_f[384 + 1]), c2 = float4(in_f[384 + 2]), c3 = float4(in_f[384 + 3]);
        float4 c4 = float4(in_f[384 + 4]), c5 = float4(in_f[384 + 5]), c6 = float4(in_f[384 + 6]), c7 = float4(in_f[384 + 7]);
        float4 a0 = float4(in_f[0 + lane*2],   in_f[1 + lane*2],   in_f[64 + lane*2],  in_f[65 + lane*2]);
        float4 a1 = float4(in_f[256 + lane*2], in_f[257 + lane*2], in_f[320 + lane*2], in_f[321 + lane*2]);
        float4 b0 = float4(in_f[128 + lane*2], in_f[129 + lane*2], in_f[128 + lane*2], in_f[129 + lane*2]);
        float4 b1 = float4(in_f[192 + lane*2], in_f[193 + lane*2], in_f[192 + lane*2], in_f[193 + lane*2]);
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < n; ++i) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                c0 = fma(a0, b0, c0); c1 = fma(a1, b0, c1); c2 = fma(a0, b0, c2); c3 = fma(a1, b0, c3);
                c4 = fma(a0, b0, c4); c5 = fma(a1, b0, c5); c6 = fma(a0, b0, c6); c7 = fma(a1, b0, c7);
                c0 = fma(a0, b1, c0); c1 = fma(a1, b1, c1); c2 = fma(a0, b1, c2); c3 = fma(a1, b1, c3);
                c4 = fma(a0, b1, c4); c5 = fma(a1, b1, c5); c6 = fma(a0, b1, c6); c7 = fma(a1, b1, c7);
            }
        }
        float4 sum = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));
        out[idx] = sum.x + sum.y + sum.z + sum.w;
    } else {
        half4 c0 = half4(in_h[384 + 0]), c1 = half4(in_h[384 + 1]), c2 = half4(in_h[384 + 2]), c3 = half4(in_h[384 + 3]);
        half4 c4 = half4(in_h[384 + 4]), c5 = half4(in_h[384 + 5]), c6 = half4(in_h[384 + 6]), c7 = half4(in_h[384 + 7]);
        half4 a0 = half4(in_h[0 + lane*2],   in_h[1 + lane*2],   in_h[64 + lane*2],  in_h[65 + lane*2]);
        half4 a1 = half4(in_h[256 + lane*2], in_h[257 + lane*2], in_h[320 + lane*2], in_h[321 + lane*2]);
        half4 b0 = half4(in_h[128 + lane*2], in_h[129 + lane*2], in_h[128 + lane*2], in_h[129 + lane*2]);
        half4 b1 = half4(in_h[192 + lane*2], in_h[193 + lane*2], in_h[192 + lane*2], in_h[193 + lane*2]);
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < n; ++i) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                c0 = fma(a0, b0, c0); c1 = fma(a1, b0, c1); c2 = fma(a0, b0, c2); c3 = fma(a1, b0, c3);
                c4 = fma(a0, b0, c4); c5 = fma(a1, b0, c5); c6 = fma(a0, b0, c6); c7 = fma(a1, b0, c7);
                c0 = fma(a0, b1, c0); c1 = fma(a1, b1, c1); c2 = fma(a0, b1, c2); c3 = fma(a1, b1, c3);
                c4 = fma(a0, b1, c4); c5 = fma(a1, b1, c5); c6 = fma(a0, b1, c6); c7 = fma(a1, b1, c7);
            }
        }
        half4 sum = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));
        out[idx] = float(sum.x) + float(sum.y) + float(sum.z) + float(sum.w);
    }
}

kernel void armG_interleaved_f32_f16(
    constant BenchParams& p [[buffer(0)]],
    device const half* in_h [[buffer(1)]],
    device const float* in_f [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    float4 f0 = float4(in_f[384 + 0]), f1 = float4(in_f[384 + 1]), f2 = float4(in_f[384 + 2]), f3 = float4(in_f[384 + 3]);
    float4 fa0 = float4(in_f[0 + lane*2],   in_f[1 + lane*2],   in_f[64 + lane*2],  in_f[65 + lane*2]);
    float4 fa1 = float4(in_f[256 + lane*2], in_f[257 + lane*2], in_f[320 + lane*2], in_f[321 + lane*2]);
    float4 fb0 = float4(in_f[128 + lane*2], in_f[129 + lane*2], in_f[128 + lane*2], in_f[129 + lane*2]);
    float4 fb1 = float4(in_f[192 + lane*2], in_f[193 + lane*2], in_f[192 + lane*2], in_f[193 + lane*2]);

    half4 h0 = half4(in_h[384 + 4]), h1 = half4(in_h[384 + 5]), h2 = half4(in_h[384 + 6]), h3 = half4(in_h[384 + 7]);
    half4 ha0 = half4(in_h[0 + lane*2],   in_h[1 + lane*2],   in_h[64 + lane*2],  in_h[65 + lane*2]);
    half4 ha1 = half4(in_h[256 + lane*2], in_h[257 + lane*2], in_h[320 + lane*2], in_h[321 + lane*2]);
    half4 hb0 = half4(in_h[128 + lane*2], in_h[129 + lane*2], in_h[128 + lane*2], in_h[129 + lane*2]);
    half4 hb1 = half4(in_h[192 + lane*2], in_h[193 + lane*2], in_h[192 + lane*2], in_h[193 + lane*2]);

    uint n = p.iters;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < n; ++i) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            f0 = fma(fa0, fb0, f0); h0 = fma(ha0, hb0, h0);
            f1 = fma(fa1, fb0, f1); h1 = fma(ha1, hb0, h1);
            f2 = fma(fa0, fb0, f2); h2 = fma(ha0, hb0, h2);
            f3 = fma(fa1, fb0, f3); h3 = fma(ha1, hb0, h3);
            f0 = fma(fa0, fb1, f0); h0 = fma(ha0, hb1, h0);
            f1 = fma(fa1, fb1, f1); h1 = fma(ha1, hb1, h1);
            f2 = fma(fa0, fb1, f2); h2 = fma(ha0, hb1, h2);
            f3 = fma(fa1, fb1, f3); h3 = fma(ha1, hb1, h3);
        }
    }

    float4 fsum = (f0 + f1) + (f2 + f3);
    half4  hsum = (h0 + h1) + (h2 + h3);
    out[(tgid * 4u + sg) * 32u + lane] = (fsum.x + fsum.y + fsum.z + fsum.w) + (float(hsum.x) + float(hsum.y) + float(hsum.z) + float(hsum.w));
}
