#include <metal_stdlib>
using namespace metal;

// The host validates all dimensions. Each row is contiguous, little-endian.
struct Params {
    uint rows, cols, n, base, window, capacity, flags, reserved;
};
inline float bf(ushort u) { return as_type<float>(uint(u)<<16); }

kernel void muse_embed(
    constant Params& p [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const ushort* s [[buffer(3)]],
    device const ushort* b [[buffer(4)]],
    device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]) {
    if (pos.x>=6656 || pos.y>=p.n) return;
    uint i=ids[pos.y]*6656+pos.x;
    y[pos.y*6656+pos.x]=fma(float(w[i]),bf(s[i/64]),bf(b[i/64]));
}

// One SIMD group per (token, output row).
kernel void muse_affine8(
    constant Params& p [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const ushort* s [[buffer(3)]],
    device const ushort* b [[buffer(4)]],
    device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32;
    if (row>=p.rows || pos.y>=p.n) return;
    float acc=0;
    for(uint col=lane*4;col<p.cols;col+=128) {
        uint i=row*p.cols+col;
        float4 q=float4(*((device const uchar4*)(w+i)));
        float4 v=*((device const float4*)(x+pos.y*p.cols+col));
        acc+=dot(v,fma(q,float4(bf(s[i/64])),float4(bf(b[i/64]))));
    }
    float z=simd_sum(acc);
    if(!lane) y[pos.y*p.rows+row]=(p.flags&1) ? 20.f*tanh(z*0.19611613513818404f/20.f) : z;
}

kernel void muse_h32(
    constant Params& p [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (pos.x>=p.cols || pos.y>=p.n) return;
    uint i=pos.y*p.cols+pos.x;
    float value=x[i];
    for(ushort k=1;k<32;k*=2) {
        float other=simd_shuffle_xor(value,k);
        value=(lane&k)?other-value:value+other;
    }
    y[i]=value*0.17677669529663687f;
}

kernel void muse_q2(
    constant Params& p [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* w [[buffer(2)]],
    device const half* s [[buffer(3)]],
    device const float* lut [[buffer(4)]],
    device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32;
    if (row>=p.rows || pos.y>=p.n) return;
    float a=0;
    for(uint j=lane;j<p.cols/16;j+=32) {
        uint z=w[row*(p.cols/16)+j];
        for(uint k=0;k<16;++k) {
            a=fma(x[pos.y*p.cols+j*16+k],lut[z&3],a);
            z>>=2;
        }
    }
    float sum=simd_sum(a);
    if(!lane) y[pos.y*p.rows+row]=sum*float(s[row]);
}

// flags 0 = scaleless, 1 = centered, 2 = post-layer norm and residual.
kernel void muse_norm(
    constant Params& p [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* y [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint base=pos.y*6656;
    float sum=0;
    for(uint c=lane;c<6656;c+=32) {
        float v=x[base+c]; sum=fma(v,v,sum);
    }
    float a=rsqrt(simd_sum(sum)/6656.f+(p.flags==2?1e-8f:1e-5f));
    for(uint c=lane;c<6656;c+=32) {
        float h=x[base+c]*a;
        if(p.flags!=0) h*=(p.flags==3 ? bf(w[c]) : 1.f+bf(w[c]));
        if(p.flags==2) h+=residual[base+c];
        y[base+c]=h;
    }
}

// Each lane handles two half-split pairs of a 128-wide head.
kernel void muse_qknorm(
    constant Params& p [[buffer(0)]],
    device float* x [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint i=pos.y*p.cols+pos.x/32*128+lane;
    float4 v=float4(x[i],x[i+32],x[i+64],x[i+96]);
    v*=rsqrt(simd_sum(dot(v,v))/128.f+1e-5f)*(p.cols==4096?3.87f:1.f);
    if (p.window!=0) {
        float2 angle=float(pos.y+p.base)*pow(float2(500000.f),-float2(lane,lane+32)/64.f);
        float2 c=cos(angle), s=sin(angle);
        v=float4(v.xy*c-v.zw*s,v.zw*c+v.xy*s);
    }
    x[i]=v.x; x[i+32]=v.y; x[i+64]=v.z; x[i+96]=v.w;
}

kernel void muse_swiglu(
    constant Params& p [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* up [[buffer(2)]],
    device float* y [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    if(pos.x>=19968) return;
    uint i=pos.y*19968+pos.x;
    y[i]=gate[i]/(1.f+exp(-gate[i]))*up[i];
}

// Staged rows are visible to subsequent positions before ring commit.
// A warp owns one head, softmax is accumulated online in float.
kernel void muse_gqa(
    constant Params& p [[buffer(0)]],
    device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],
    device const float4* v [[buffer(3)]],
    device const float4* gate [[buffer(4)]],
    device const float4* bank [[buffer(5)]],
    device float4* y [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint t=p.base+pos.y;
    uint first=p.window && t>=p.window?t+1-p.window:0;
    uint qi=pos.y*1024+pos.x, h=pos.x/512;
    float4 query=q[qi];
    float4 acc=0;
    float m=-INFINITY, d=0.f;
    for(uint j=first;j<=t;++j) {
        uint kv=h*32+lane;
        uint slot=(j%p.capacity)*128+kv;
        uint offset=(j-p.base)*64+kv;
        float4 key=j<p.base?bank[slot]:k[offset];
        float4 val=j<p.base?bank[slot+64]:v[offset];
        float score=simd_sum(dot(query,key))*0.08838834764831844f;
        float mx=max(m,score), a=exp(m-mx), b=exp(score-mx);
        d=d*a+b; acc=acc*a+val*b; m=mx;
    }
    y[qi]=(acc/d)/(1.f+exp(-gate[qi]));
}

kernel void muse_commit(
    constant Params& p [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* bank [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    uint dst=((p.base+pos.y)%p.capacity)*512+pos.x;
    uint src=pos.y*256+pos.x;
    bank[dst]=k[src]; bank[dst+256]=v[src];
}

// First reduce independent 1024-wide strips, then the 198 winners.
// A nonfinite value marks the entire result invalid. Preserve first-index ties.
kernel void muse_pick(
    constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device uint* ids [[buffer(2)]], uint2 pos [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    uint strip=pos.x/32;
    float best=-INFINITY;
    uint index=0xffffffffu;
    bool invalid=false;
    for (uint i=strip*1024+lane;i<min(202048u,(strip+1)*1024);i+=32) {
        float v=x[pos.y*202048+i];
        invalid=invalid || !isfinite(v);
        if (v>best) { best=v; index=i; }
    }
    float mx=simd_max(best);
    uint winner=simd_min(mx==best ? index : 0xffffffffu);
    bool bad=simd_any(invalid);
    if (!lane) ids[pos.y*198+strip]=bad ? 0xffffffffu : winner;
}

kernel void muse_winner(
    constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* ids [[buffer(2)]], device uint* out [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    float best=-INFINITY;
    uint index=0xffffffffu;
    bool invalid=false;
    for(uint j=lane;j<198;j+=32) {
        uint i=ids[pos.y*198+j];
        if (i>=202048) { invalid=true; continue; }
        float v=x[pos.y*202048+i];
        if (v>best) { best=v; index=i; }
    }
    float mx=simd_max(best);
    uint winner=simd_min(mx==best ? index : 0xffffffffu);
    bool bad=simd_any(invalid);
    if (!lane) out[pos.y]=bad ? 0xffffffffu : winner;
}

kernel void muse_accept(
    constant Params& p [[buffer(0)]], device const float4* staged [[buffer(1)]],
    device float4* bank [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    uint slot=(p.base+pos.y)%p.capacity;
    bank[slot*128+pos.x]=staged[pos.y*128+pos.x];
}

// Trained Meta fractional_q4, g256. Exact code order. Round the dequantized
// weight once to BF16 as specified. FP32 accumulation, BF16 operator inputs.
inline float4 mu_bf16(float4 x) {
    uint4 u=as_type<uint4>(x);
    return as_type<float4>((u+32767u+((u>>16)&1u))&0xffff0000u);
}
kernel void muse_embedding4(
    constant Params& p [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device const half* offsets [[buffer(4)]],
    device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]) {
    if(pos.x>=6656 || pos.y>=p.n) return;
    uint idx=ids[pos.y]*6656+pos.x;
    uint code=(uint(weights[idx/2])>>((idx&1)*4))&15;
    float val=(float(code)+float(offsets[idx/256]))*float(scales[idx/256]);
    y[pos.y*6656+pos.x]=mu_bf16(float4(val)).x;
}
kernel void muse_fractional4(
    constant Params& p [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device const uint* w [[buffer(2)]],
    device const half* s [[buffer(3)]],
    device const half* b [[buffer(4)]],
    device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32,token=4*pos.y;
    if (row>=p.rows || token>=p.n) return;
    float4 acc=0.f;
    uint words=p.cols/8;
    for(uint col=lane;col<words;col+=32) {
        uint i=row*words+col, z=w[i];
        float scale=float(s[i/32]),off=float(b[i/32]);
        #pragma unroll
        for(uint d=0;d<2;d++) {
            float4 codes=float4(z&15,(z>>4)&15,(z>>8)&15,(z>>12)&15);
            float4 weight=mu_bf16((codes+off)*scale);
            #pragma unroll
            for(uint a=0;a<4;a++) {
                if(token+a<p.n) {
                    float4 v=x[(token+a)*(p.cols/4)+col*2+d];
                    acc[a]+=dot((p.flags&2u)?v:mu_bf16(v),weight);
                }
            }
            z>>=16;
        }
    }
    acc=simd_sum(acc);
    if(!lane) for(uint a=0;a<4 && token+a<p.n;a++) {
        float dotp=acc[a];
        y[(token+a)*p.rows+row]=(p.flags&1) ? 20.f*tanh(dotp*0.19611613513818404f/20.f) : dotp;
    }
}

// Local RTN profile. Contiguous four-value groups for exact 4, 6 or 8 bit unpack.
kernel void muse_rtn_embed(
    constant Params& p [[buffer(0)]],device const uint* ids [[buffer(1)]],
    device const uchar* w [[buffer(2)]],device const half* s [[buffer(3)]],
    device const half* low [[buffer(4)]],device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]) {
    uint i=ids[pos.y]*6656+pos.x;
    y[pos.y*6656+pos.x]=fma(float(w[i]),float(s[i/64]),float(low[i/64]));
}
kernel void muse_rtn(
    constant Params& p [[buffer(0)]],device const float4* x [[buffer(1)]],
    device const uchar* w [[buffer(2)]],device const half* s [[buffer(3)]],
    device const half* low [[buffer(4)]],device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32,t=4*pos.y;
    if(row>=p.rows || t>=p.n)return;
    uint bits=p.reserved, stride=p.cols/4;
    float4 accum=0.f;
    for(uint col=lane;col<stride;col+=32) {
        uint i=row*stride+col;
        device const uchar* ptr=w+i*(bits/2);
        uint v=uint(ptr[0])|(uint(ptr[1])<<8);
        if(bits>=6)v|=uint(ptr[2])<<16;
        if(bits==8)v|=uint(ptr[3])<<24;
        uint4 q=(uint4(v)>>(uint4(0,1,2,3)*bits))&((1u<<bits)-1u);
        float4 weight=fma(float4(q),float4(float(s[i/16])),float4(float(low[i/16])));
        #pragma unroll
        for(uint j=0;j<4;j++) if(t+j<p.n) accum[j]+=dot(x[(t+j)*stride+col],weight);
    }
    accum=simd_sum(accum);
    if(lane==0)for(uint j=0;j<4 && t+j<p.n;j++) {
        float v=accum[j];
        y[(t+j)*p.rows+row]=(p.flags&1)?20.f*tanh(v*0.19611613513818404f/20.f):v;
    }
}

// Four SIMD groups partition one query head. Host uses 128 threads per group.
// Every group sees at least four positions. Only SIMD group zero stores the result.
kernel void muse_gqa4(
    constant Params& p [[buffer(0)]],
    device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],
    device const float4* v [[buffer(3)]],
    device const float4* gate [[buffer(4)]],
    device const float4* bank [[buffer(5)]],
    device float4* y [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 partial[4][32];
    threadgroup float4 stats[4];
    uint t=p.base+group.y;
    uint first=p.window && t>=p.window?t+1-p.window:0;
    uint qi=group.y*1024+group.x*32+lane, kv=(group.x/16)*32+lane;
    float4 query=q[qi], acc=0;
    float m=-INFINITY, d=0.f;
    for(uint j=first+part;j<=t;j+=4) {
        uint slot=(j%p.capacity)*128+kv;
        uint offset=(j-p.base)*64+kv;
        float4 key=j<p.base?bank[slot]:k[offset];
        float4 val=j<p.base?bank[slot+64]:v[offset];
        float score=simd_sum(dot(query,key))*0.08838834764831844f;
        float mx=max(m,score), a=exp(m-mx), b=exp(score-mx);
        d=d*a+b; acc=acc*a+val*b; m=mx;
    }
    partial[part][lane]=acc;
    if(lane==0) stats[part]=float4(m,d,0,0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part==0) {
        float peak=max(max(stats[0].x,stats[1].x),max(stats[2].x,stats[3].x));
        float den=0.f;
        float4 num=0.f;
        for(uint i=0;i<4;++i) {
            float scale=exp(stats[i].x-peak);
            den+=scale*stats[i].y;
            num+=scale*partial[i][lane];
        }
        y[qi]=(num/den)/(1.f+exp(-gate[qi]));
    }
}
