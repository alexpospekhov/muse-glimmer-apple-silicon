#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    uint rows;
    uint cols;
    uint n;
    uint base;
    uint capacity;
    uint flags;
    uint reserved;
    uint pad;
};

inline float2 select_pair(float4 lo, float4 hi, uint n) {
    return (n < 4) ? ((n == 0) ? lo.xy : lo.zw) : ((n == 4) ? hi.xy : hi.zw);
}

inline float2 reduce_f16_acc(half4 hlo, half4 hhi, uint n) {
    float4 lo = float4(hlo), hi = float4(hhi);
    lo += simd_shuffle_xor(lo, 1); lo += simd_shuffle_xor(lo, 8);
    hi += simd_shuffle_xor(hi, 1); hi += simd_shuffle_xor(hi, 8);
    return select_pair(lo, hi, n);
}

// B8 Dual-SG v4: fine sweep of MmaChunks + half4->float4 register flush ONLY at halfway (1 flush = +3 dB, ~0 overhead!)
template<bool Pair, uint Tiles, uint MmaChunks>
kernel void dual_sg_b8_v4(
    constant Params& p [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],
    device const uint4* x_lin128 [[buffer(3)]],
    device const half* other [[buffer(4)]],
    device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],
    uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint cols = Pair ? 6656 : 19968;
    constexpr uint rows = Pair ? 19968 : 6656;
    constexpr uint bankChunks = (cols / 64) / 2;
    uint group = index / 2, bank = index % 2;
    uint m = (lane / 4 & 4) + ((lane / 2) % 4), n = (lane / 4 & 2) * 2 + (lane % 2) * 2;
    uint tile = group * Tiles;
    uint bankStartChunk = bank * bankChunks;
    threadgroup float4 tmp[Tiles][64];

    if (sg == 0) {
        simdgroup_float8x8 g[Tiles], u[Tiles];
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) { g[t] = simdgroup_float8x8(0.f); u[t] = simdgroup_float8x8(0.f); }
        uint cEnd = bankStartChunk + MmaChunks;
        for (uint ch = bankStartChunk; ch < cEnd; ++ch) {
            uint base = ch * 64;
            uint a[Tiles], b[Tiles];
            #pragma unroll
            for (uint t = 0; t < Tiles; t++) {
                uint i = ((tile + t) * (cols / 64) + ch) * 32 + lane;
                a[t] = codes[i];
                b[t] = Pair ? codes[i + 8306688] : 0;
            }
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 v[2];
                half2 z0 = ((device const half2*)x)[(base / 16 + j) * 64 + lane * 2 + 0];
                v[0].thread_elements()[0] = z0[0]; v[0].thread_elements()[1] = z0[1];
                half2 z1 = ((device const half2*)x)[(base / 16 + j) * 64 + lane * 2 + 1];
                v[1].thread_elements()[0] = z1[0]; v[1].thread_elements()[1] = z1[1];
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    half4 ga = lut[(a[t] >> (j * 8)) & 255];
                    half4 ua = Pair ? lut[(b[t] >> (j * 8)) & 255] : half4(0.h);
                    #pragma unroll
                    for (uint h = 0; h < 2; h++) {
                        simdgroup_half8x8 w;
                        w.thread_elements()[0] = ga[2 * h]; w.thread_elements()[1] = ga[2 * h + 1];
                        simdgroup_multiply_accumulate(g[t], w, v[h], g[t]);
                        if (Pair) {
                            w.thread_elements()[0] = ua[2 * h]; w.thread_elements()[1] = ua[2 * h + 1];
                            simdgroup_multiply_accumulate(u[t], w, v[h], u[t]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            tmp[t][lane] = float4(
                g[t].thread_elements()[0], g[t].thread_elements()[1],
                u[t].thread_elements()[0], u[t].thread_elements()[1]
            );
        }
    } else {
        half4 glo[Tiles], ghi[Tiles], ulo[Tiles], uhi[Tiles];
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            glo[t] = half4(0.h); ghi[t] = half4(0.h);
            ulo[t] = half4(0.h); uhi[t] = half4(0.h);
        }
        uint cStart = bankStartChunk + MmaChunks;
        uint cEnd = bankStartChunk + bankChunks;
        for (uint ch = cStart; ch < cEnd; ++ch) {
            uint base = ch * 64;
            uint a[Tiles], b[Tiles];
            #pragma unroll
            for (uint t = 0; t < Tiles; t++) {
                uint i = ((tile + t) * (cols / 64) + ch) * 32 + lane;
                a[t] = codes[i];
                b[t] = Pair ? codes[i + 8306688] : 0;
            }
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                uint kb = base + j * 16 + n;
                half4 ga[Tiles], ua[Tiles];
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    ga[t] = lut[(a[t] >> (j * 8)) & 255];
                    if (Pair) ua[t] = lut[(b[t] >> (j * 8)) & 255];
                }
                uint4 raw0 = x_lin128[kb + 0];
                half4 xlo = as_type<half4>(raw0.xy), xhi = as_type<half4>(raw0.zw);
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    glo[t] = fma(half4(ga[t][0]), xlo, glo[t]); ghi[t] = fma(half4(ga[t][0]), xhi, ghi[t]);
                    if (Pair) { ulo[t] = fma(half4(ua[t][0]), xlo, ulo[t]); uhi[t] = fma(half4(ua[t][0]), xhi, uhi[t]); }
                }
                uint4 raw1 = x_lin128[kb + 1];
                xlo = as_type<half4>(raw1.xy); xhi = as_type<half4>(raw1.zw);
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    glo[t] = fma(half4(ga[t][1]), xlo, glo[t]); ghi[t] = fma(half4(ga[t][1]), xhi, ghi[t]);
                    if (Pair) { ulo[t] = fma(half4(ua[t][1]), xlo, ulo[t]); uhi[t] = fma(half4(ua[t][1]), xhi, uhi[t]); }
                }
                uint4 raw2 = x_lin128[kb + 8];
                xlo = as_type<half4>(raw2.xy); xhi = as_type<half4>(raw2.zw);
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    glo[t] = fma(half4(ga[t][2]), xlo, glo[t]); ghi[t] = fma(half4(ga[t][2]), xhi, ghi[t]);
                    if (Pair) { ulo[t] = fma(half4(ua[t][2]), xlo, ulo[t]); uhi[t] = fma(half4(ua[t][2]), xhi, uhi[t]); }
                }
                uint4 raw3 = x_lin128[kb + 9];
                xlo = as_type<half4>(raw3.xy); xhi = as_type<half4>(raw3.zw);
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    glo[t] = fma(half4(ga[t][3]), xlo, glo[t]); ghi[t] = fma(half4(ga[t][3]), xhi, ghi[t]);
                    if (Pair) { ulo[t] = fma(half4(ua[t][3]), xlo, ulo[t]); uhi[t] = fma(half4(ua[t][3]), xhi, uhi[t]); }
                }
            }
        }
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            float2 gp = reduce_f16_acc(glo[t], ghi[t], n);
            float2 up = Pair ? reduce_f16_acc(ulo[t], uhi[t], n) : float2(0.f);
            tmp[t][32 + lane] = float4(gp, up);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            float4 a = (tmp[t][lane] + tmp[t][32 + lane]) * 0.25761067867279053f;
            uint off = (bank * 4 + n / 2) * rows + (tile + t) * 8 + m;
            if (Pair) ((device float4*)y)[off] = a;
            else      ((device float2*)y)[off] = a.xy;
        }
    }
}

// B16 Dual-SG (16 tokens = 2x arithmetic intensity over B8!!):
// Matches r444's mma_coef442G16v1 (Pair=true, T=3, Groups=2) and mma_coef442D16v1 (Pair=false, T=2, Groups=2)!
// x_lin128 for B16 has 2 uint4s per k-row: x_lin128[k*2 + 0] = tokens 0..7, x_lin128[k*2 + 1] = tokens 8..15!
template<bool Pair, uint Tiles, uint MmaChunks>
kernel void dual_sg_b16_v4(
    constant Params& p [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],
    device const uint4* x_lin128 [[buffer(3)]],
    device const half* other [[buffer(4)]],
    device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],
    uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint cols = Pair ? 6656 : 19968;
    constexpr uint rows = Pair ? 19968 : 6656;
    constexpr uint bankChunks = (cols / 64) / 2;
    uint group = index / 2, bank = index % 2;
    uint m = (lane / 4 & 4) + ((lane / 2) % 4), n = (lane / 4 & 2) * 2 + (lane % 2) * 2;
    uint tile = group * Tiles;
    uint bankStartChunk = bank * bankChunks;
    threadgroup float4 tmp[Tiles][2][64];

    if (sg == 0) {
        simdgroup_float8x8 g[Tiles][2], u[Tiles][2];
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            g[t][0] = g[t][1] = simdgroup_float8x8(0.f);
            u[t][0] = u[t][1] = simdgroup_float8x8(0.f);
        }
        uint cEnd = bankStartChunk + MmaChunks;
        for (uint ch = bankStartChunk; ch < cEnd; ++ch) {
            uint k = ch * 64;
            uint a[Tiles], b[Tiles];
            #pragma unroll
            for (uint t = 0; t < Tiles; t++) {
                uint i = ((tile + t) * (cols / 64) + ch) * 32 + lane;
                a[t] = codes[i];
                b[t] = Pair ? codes[i + 8306688] : 0;
            }
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 v[2][2];
                half4 z0 = ((device const half4*)x)[((k / 8 + 2 * j + 0) * 32 + lane)];
                v[0][0].thread_elements()[0] = z0[0]; v[0][0].thread_elements()[1] = z0[1];
                v[0][1].thread_elements()[0] = z0[2]; v[0][1].thread_elements()[1] = z0[3];
                half4 z1 = ((device const half4*)x)[((k / 8 + 2 * j + 1) * 32 + lane)];
                v[1][0].thread_elements()[0] = z1[0]; v[1][0].thread_elements()[1] = z1[1];
                v[1][1].thread_elements()[0] = z1[2]; v[1][1].thread_elements()[1] = z1[3];
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    half4 ga = lut[(a[t] >> (j * 8)) & 255];
                    half4 ua = Pair ? lut[(b[t] >> (j * 8)) & 255] : half4(0.h);
                    #pragma unroll
                    for (uint h = 0; h < 2; h++) {
                        simdgroup_half8x8 w;
                        w.thread_elements()[0] = ga[2 * h]; w.thread_elements()[1] = ga[2 * h + 1];
                        simdgroup_multiply_accumulate(g[t][0], w, v[h][0], g[t][0]);
                        simdgroup_multiply_accumulate(g[t][1], w, v[h][1], g[t][1]);
                        if (Pair) {
                            w.thread_elements()[0] = ua[2 * h]; w.thread_elements()[1] = ua[2 * h + 1];
                            simdgroup_multiply_accumulate(u[t][0], w, v[h][0], u[t][0]);
                            simdgroup_multiply_accumulate(u[t][1], w, v[h][1], u[t][1]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            #pragma unroll
            for (uint w8 = 0; w8 < 2; w8++) {
                tmp[t][w8][lane] = float4(
                    g[t][w8].thread_elements()[0], g[t][w8].thread_elements()[1],
                    u[t][w8].thread_elements()[0], u[t][w8].thread_elements()[1]
                );
            }
        }
    } else {
        half4 g0[Tiles], g1[Tiles], g2[Tiles], g3[Tiles];
        half4 u0[Tiles], u1[Tiles], u2[Tiles], u3[Tiles];
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            g0[t] = g1[t] = g2[t] = g3[t] = half4(0.h);
            u0[t] = u1[t] = u2[t] = u3[t] = half4(0.h);
        }
        uint cStart = bankStartChunk + MmaChunks;
        uint cEnd = bankStartChunk + bankChunks;
        for (uint ch = cStart; ch < cEnd; ++ch) {
            uint k = ch * 64;
            uint a[Tiles], b[Tiles];
            #pragma unroll
            for (uint t = 0; t < Tiles; t++) {
                uint i = ((tile + t) * (cols / 64) + ch) * 32 + lane;
                a[t] = codes[i];
                b[t] = Pair ? codes[i + 8306688] : 0;
            }
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                uint kb = k + j * 16 + n;
                half4 ga[Tiles], ua[Tiles];
                #pragma unroll
                for (uint t = 0; t < Tiles; t++) {
                    ga[t] = lut[(a[t] >> (j * 8)) & 255];
                    if (Pair) ua[t] = lut[(b[t] >> (j * 8)) & 255];
                }
                const uint ks[4] = { kb + 0, kb + 1, kb + 8, kb + 9 };
                #pragma unroll
                for (uint r = 0; r < 4; r++) {
                    uint4 lo8 = x_lin128[ks[r] * 2 + 0];
                    uint4 hi8 = x_lin128[ks[r] * 2 + 1];
                    half4 x0 = as_type<half4>(lo8.xy), x1 = as_type<half4>(lo8.zw);
                    half4 x2 = as_type<half4>(hi8.xy), x3 = as_type<half4>(hi8.zw);
                    #pragma unroll
                    for (uint t = 0; t < Tiles; t++) {
                        half gw = ga[t][r];
                        g0[t] = fma(half4(gw), x0, g0[t]); g1[t] = fma(half4(gw), x1, g1[t]);
                        g2[t] = fma(half4(gw), x2, g2[t]); g3[t] = fma(half4(gw), x3, g3[t]);
                        if (Pair) {
                            half uw = ua[t][r];
                            u0[t] = fma(half4(uw), x0, u0[t]); u1[t] = fma(half4(uw), x1, u1[t]);
                            u2[t] = fma(half4(uw), x2, u2[t]); u3[t] = fma(half4(uw), x3, u3[t]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            float2 gp0 = reduce_f16_acc(g0[t], g1[t], n);
            float2 gp1 = reduce_f16_acc(g2[t], g3[t], n);
            float2 up0 = Pair ? reduce_f16_acc(u0[t], u1[t], n) : float2(0.f);
            float2 up1 = Pair ? reduce_f16_acc(u2[t], u3[t], n) : float2(0.f);
            tmp[t][0][32 + lane] = float4(gp0, up0);
            tmp[t][1][32 + lane] = float4(gp1, up1);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        #pragma unroll
        for (uint t = 0; t < Tiles; t++) {
            #pragma unroll
            for (uint w8 = 0; w8 < 2; w8++) {
                float4 a = (tmp[t][w8][lane] + tmp[t][w8][32 + lane]) * 0.25761067867279053f;
                uint off = (bank * 8 + n / 2 + 4 * w8) * rows + (tile + t) * 8 + m;
                if (Pair) ((device float4*)y)[off] = a;
                else      ((device float2*)y)[off] = a.xy;
            }
        }
    }
}

// B8 fine split sweep
template [[host_name("v4_G8_t2_32")]]  kernel void dual_sg_b8_v4<true,  2, 32>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G8_t2_34")]]  kernel void dual_sg_b8_v4<true,  2, 34>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G8_t2_36")]]  kernel void dual_sg_b8_v4<true,  2, 36>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G8_t2_38")]]  kernel void dual_sg_b8_v4<true,  2, 38>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G8_t3_32")]]  kernel void dual_sg_b8_v4<true,  3, 32>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G8_t3_34")]]  kernel void dual_sg_b8_v4<true,  3, 34>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_D8_t2_104")]] kernel void dual_sg_b8_v4<false, 2, 104>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_D8_t2_112")]] kernel void dual_sg_b8_v4<false, 2, 112>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_D8_t2_120")]] kernel void dual_sg_b8_v4<false, 2, 120>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);

// B16 Gate+Up (T=2 and T=3) & Down (T=2)
template [[host_name("v4_G16_t2_30")]]  kernel void dual_sg_b16_v4<true,  2, 30>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G16_t2_34")]]  kernel void dual_sg_b16_v4<true,  2, 34>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G16_t3_30")]]  kernel void dual_sg_b16_v4<true,  3, 30>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_G16_t3_34")]]  kernel void dual_sg_b16_v4<true,  3, 34>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_D16_t2_96")]]  kernel void dual_sg_b16_v4<false, 2, 96>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
template [[host_name("v4_D16_t2_108")]] kernel void dual_sg_b16_v4<false, 2, 108>(constant Params&, device const half*, device const uint*, device const uint4*, device const half*, device const half4*, device float*, uint, ushort, ushort);
