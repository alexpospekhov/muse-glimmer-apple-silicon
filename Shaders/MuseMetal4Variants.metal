// === begin r444/Bank.metal ===
// === begin r433/Bank.metal ===
// === begin r421/Bank.metal ===
// === begin r169/Wide.metal ===
// === begin r166/Select.metal ===
// === begin r149/Combined.metal ===
// === begin r142/Packed.metal ===
// === begin r126/Input.metal ===
// === begin r118/Scale.metal ===
// === begin r107/Bridge.metal ===
// === begin r106/Joined.metal ===
// === begin r101/Unified.metal ===
// === begin r80/English.metal ===
// === begin r79/Inline.metal ===
// === begin r77/Bank.metal ===
// === begin r75/Persistent.metal ===
// === begin r62/Loads.metal ===
// === begin r58/Parallel.metal ===
// === begin r56/Live.metal ===
// === begin r55/Combo.metal ===
// === begin r51/WideTree.metal ===
// === begin r32/Combined.metal ===
// === begin r31/Propose.metal ===
// === begin r26/Quarter.metal ===
// === begin r23/Tile.metal ===
// === begin r22/Tile.metal ===
// === begin r18/Wide.metal ===
// === begin r17/Flow.metal ===
// === begin r17/Reuse.metal ===
// === begin assistant/D.metal ===
// === begin r15/Variants.metal ===
// === begin kernels/Variants.metal ===
// Research kernels only. Include the actual production-candidate controls.
// === begin Kernels/Muse.metal ===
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
// === end Kernels/Muse.metal ===


// Four rows in the token dimension reuse each decoded vector.
// No change of codebook or word order relative to muse_q2.
kernel void ad_q2x4(
    constant Params& p [[buffer(0)]], device const float4* x [[buffer(1)]],
    device const uint* w [[buffer(2)]], device const half* scales [[buffer(3)]],
    device const float* levels [[buffer(4)]], device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32, token=4*pos.y;
    if(row>=p.rows || token>=p.n) return;
    float4 lut=float4(levels[0],levels[1],levels[2],levels[3]);
    float4 acc=0.f;
    uint wc=p.cols/16;
    for(uint j=lane;j<wc;j+=32) {
        uint z=w[row*wc+j];
        #pragma unroll
        for(uint d=0;d<4;d++) {
            float4 weight=float4(lut[z&3],lut[(z>>2)&3],lut[(z>>4)&3],lut[(z>>6)&3]);
            z>>=8;
            #pragma unroll
            for(uint a=0;a<4;a++) {
                if(token+a<p.n) acc[a]+=dot(x[(token+a)*(p.cols/4)+j*4+d],weight);
            }
        }
    }
    acc=simd_sum(acc);
    if(!lane) for(uint a=0;a<4 && token+a<p.n;a++)
        y[(token+a)*p.rows+row]=acc[a]*float(scales[row]);
}

// Meta uses low-nibble first and fractional offset, with reconstruction
// rounded to BF16. Local Q4 uses affine minimum after multiplication.
inline float4 roundBF(float4 v) {
    uint4 u=as_type<uint4>(v);
    return as_type<float4>((u+32767u+((u>>16u)&1u))&0xffff0000u);
}
kernel void ad_q4x4(
    constant Params& p [[buffer(0)]], device const float4* x [[buffer(1)]],
    device const uint* w [[buffer(2)]], device const half* scales [[buffer(3)]],
    device const half* offset [[buffer(4)]], device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32, token=4*pos.y;
    if(row>=p.rows || token>=p.n) return;
    float4 acc=0.f;
    uint wc=p.cols/8;
    for(uint j=lane;j<wc;j+=32) {
        uint i=row*wc+j,z=w[i],group=i/(p.reserved/8);
        float s=float(scales[group]),b=float(offset[group]);
        #pragma unroll
        for(uint d=0;d<2;d++) {
            float4 q=float4(z&15,(z>>4)&15,(z>>8)&15,(z>>12)&15);
            z>>=16;
            float4 weight=p.flags ? roundBF((q+b)*s) : fma(q,float4(s),float4(b));
            #pragma unroll
            for(uint a=0;a<4;a++) {
                if(token+a<p.n) acc[a]+=dot(x[(token+a)*(p.cols/4)+j*2+d],weight);
            }
        }
    }
    acc=simd_sum(acc);
    if(!lane) for(uint a=0;a<4 && token+a<p.n;a++) y[(token+a)*p.rows+row]=acc[a];
}

kernel void ad_rms(
    constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]], device const float* residual [[buffer(3)]],
    device float* y [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]],
    uint2 threads [[threads_per_threadgroup]]) {
    threadgroup float sums[8];
    threadgroup float factor;
    uint base=pos.y*6656;
    float v=0.f;
    for(uint i=tid;i<6656;i+=threads.x) v=fma(x[base+i],x[base+i],v);
    v=simd_sum(v);
    if(!lane) sums[simd]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!simd) {
        float total=simd_sum(lane<threads.x/32 ? sums[lane] : 0.f);
        if(!lane) factor=rsqrt(total/6656.f+(p.flags==2 ? 1e-8f : 1e-5f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint c=tid;c<6656;c+=threads.x) {
        float h=x[base+c]*factor;
        if(p.flags) h*=(p.flags==3 ? bf(w[c]) : 1.f+bf(w[c]));
        if(p.flags==2) h+=residual[base+c];
        y[base+c]=h;
    }
}

// Late-binding research candidates. H32 is applied once before paired projections.
// Each SIMD group shares the activation across both projections.
inline float4 level4(uint bits, float4 lut) {
    uint4 c=(uint4(bits)>>uint4(0,2,4,6))&3u;
    return float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
}
kernel void ad_pair(
    constant Params& p [[buffer(0)]], device const float4* x [[buffer(1)]],
    device const uint* g [[buffer(2)]], device const half* gs [[buffer(3)]],
    device const uint* u [[buffer(4)]], device const half* us [[buffer(5)]],
    device const float* levels [[buffer(6)]], device float* out [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32,token=4*pos.y;
    if(row>=p.rows || token>=p.n) return;
    float4 lut=float4(levels[0],levels[1],levels[2],levels[3]);
    float4 ga=0.f,ua=0.f;
    uint wc=p.cols/16;
    for(uint j=lane;j<wc;j+=32) {
        uint gw=g[row*wc+j],uw=u[row*wc+j];
        #pragma unroll
        for(uint d=0;d<4;d++) {
            float4 gv=level4(gw,lut),uv=level4(uw,lut);
            gw>>=8;uw>>=8;
            #pragma unroll
            for(uint a=0;a<4;a++) {
                if(token+a<p.n) {
                    float4 activation=x[(token+a)*(p.cols/4)+j*4+d];
                    ga[a]+=dot(activation,gv);
                    ua[a]+=dot(activation,uv);
                }
            }
        }
    }
    ga=simd_sum(ga)*float(gs[row]);
    ua=simd_sum(ua)*float(us[row]);
    if(!lane) {
        float4 result=ga/(1.f+exp(-ga))*ua;
        for(uint a=0;a<4 && token+a<p.n;a++) out[(token+a)*p.rows+row]=result[a];
    }
}

// Reuse dequantization across four positions for Q8 projections.
kernel void ad_q8x4(
    constant Params& p [[buffer(0)]], device const float4* x [[buffer(1)]],
    device const uchar4* w [[buffer(2)]], device const ushort* s [[buffer(3)]],
    device const ushort* b [[buffer(4)]], device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32,token=4*pos.y;
    if (row>=p.rows || token>=p.n) return;
    float4 a=0.f;
    for(uint col=lane;col<p.cols/4;col+=32) {
        uint i=row*(p.cols/4)+col;
        float4 val=fma(float4(w[i]),float4(bf(s[i/16])),float4(bf(b[i/16])));
        #pragma unroll
        for(uint j=0;j<4;j++) if(token+j<p.n)
            a[j]+=dot(x[(token+j)*(p.cols/4)+col],val);
    }
    a=simd_sum(a);
    if(!lane) for(uint j=0;j<4 && token+j<p.n;j++)
        y[(token+j)*p.rows+row]=a[j];
}

// === begin kernels/Draft.metal ===
// Five-layer JANGH2 companion. No new shader types beyond the existing Params.
kernel void ad_tap(constant Params& p [[buffer(0)]],
    device const float* x [[buffer(1)]], device float* h [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) {
    h[(pos.y*5+p.flags)*6656+pos.x]=x[pos.y*6656+pos.x];
}

kernel void ad_dlinear(
    constant Params& p [[buffer(0)]], device const float4* x [[buffer(1)]],
    device const uint* w [[buffer(2)]], device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]], device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos.x/32,t=4*pos.y;
    if(row>=p.rows || t>=p.n) return;
    float4 acc=0.f;
    for(uint j=lane;j<p.cols/8;j+=32) {
        uint i=row*(p.cols/8)+j,z=w[i];
        float scale=bf(scales[i/8]),b=bf(biases[i/8]);
        #pragma unroll
        for(uint d=0;d<2;d++) {
            float4 a=fma(float4(z&15,(z>>4)&15,(z>>8)&15,(z>>12)&15),float4(scale),float4(b));
            #pragma unroll
            for(uint k=0;k<4;k++) if(t+k<p.n)
                acc[k]+=dot(x[(t+k)*(p.cols/4)+j*2+d],a);
            z>>=16;
        }
    }
    acc=simd_sum(acc);
    if(!lane) for(uint k=0;k<4 && t+k<p.n;k++) y[(t+k)*p.rows+row]=acc[k];
}

kernel void ad_dconv(
    constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const ushort* weights [[buffer(2)]], device const float* dyn [[buffer(3)]],
    device const float* residual [[buffer(4)]], device float* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]) {
    uint i=pos.y*6656+pos.x,a=p.flags*13312+pos.x,b=pos.y*1664+p.flags*832+pos.x/16;
    float h=x[i]*(bf(weights[a])+dyn[b]);
    if(pos.y>0) h+=x[i-6656]*(bf(weights[a+6656])+dyn[b+416]);
    y[i]=p.flags?h+residual[i]:h;
}

kernel void ad_drope(
    constant Params& p [[buffer(0)]], device float* x [[buffer(1)]],
    device const ushort* gain [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint j=pos.y*p.cols+(pos.x/32)*128+lane;
    float4 v=float4(x[j],x[j+32],x[j+64],x[j+96]);
    v*=rsqrt(simd_sum(dot(v,v))/128.f+1e-5f);
    v*=float4(bf(gain[lane]),bf(gain[lane+32]),bf(gain[lane+64]),bf(gain[lane+96]));
    float2 angle=float(pos.y+p.base)*pow(float2(500000.f),-float2(lane,lane+32)/64.f);
    float2 c=cos(angle),s=sin(angle);
    float4 o=float4(v.xy*c-v.zw*s,v.zw*c+v.xy*s);
    x[j]=o.x;x[j+32]=o.y;x[j+64]=o.z;x[j+96]=o.w;
}

kernel void ad_dcommit(
    constant Params& p [[buffer(0)]], device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]], device float* cache [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    uint i=(p.base+pos.y)%2048*2048+pos.x;
    cache[i]=k[pos.y*1024+pos.x];cache[i+1024]=v[pos.y*1024+pos.x];
}

kernel void ad_dattn(
    constant Params& p [[buffer(0)]], device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]], device const float4* v [[buffer(3)]],
    device const float4* cache [[buffer(4)]], device float4* y [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint qi=pos.y*1024+pos.x,h=pos.x/128;
    uint t=p.base+pos.y,first=t>=2048?t+1-2048:0;
    float4 query=q[qi],acc=0.f;
    float m=-INFINITY,d=0.f;
    for(uint j=first;j<p.base+p.n;++j) {
        uint offset=h*32+lane,slot=j%2048*512+offset,idx=(j-p.base)*256+offset;
        float4 key=j<p.base?cache[slot]:k[idx];
        float4 val=j<p.base?cache[slot+256]:v[idx];
        float score=simd_sum(dot(query,key))*0.08838834764831844f;
        float mx=max(m,score),a=exp(m-mx),b=exp(score-mx);
        d=d*a+b;acc=acc*a+val*b;m=mx;
    }
    y[qi]=acc/d;
}

// Ordered top-16, first per strip of 1024 and then per position.
// Preserve deterministic ties by vocabulary index at both levels.
kernel void ad_dtop(
    constant Params& p [[buffer(0)]],device const float* logits [[buffer(1)]],
    device const uint* stage [[buffer(2)]],device uint* out [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint strip=pos.x/32;
    uint first=p.flags?0:strip*1024, last=p.flags?198*16:min(first+1024,202048u);
    uint off=p.flags?pos.y*16:(pos.y*198+strip)*16;
    float ceiling=INFINITY;
    uint previous=0;
    for(uint rank=0;rank<16;rank++){
        float best=-INFINITY;
        uint idx=0xffffffffu;
        for(uint i=first+lane;i<last;i+=32) {
            uint token=p.flags?stage[pos.y*3168+i]:i;
            if(token>=202048) continue;
            float score=logits[pos.y*202048+token];
            if((score<ceiling || (score==ceiling && token>previous)) &&
               (score>best || (score==best && token<idx))) {
                best=score;idx=token;
            }
        }
        ceiling=simd_max(best);
        previous=simd_min(best==ceiling ? idx : 0xffffffffu);
        if(!lane) out[off+rank]=previous;
    }
}

kernel void ad_dmarkov(
    constant Params& p [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const uint* candidates [[buffer(2)]],device const float* h [[buffer(3)]],
    device const ushort* pred [[buffer(4)]], device const ushort* succ [[buffer(5)]],
    device uint* path [[buffer(6)]],ushort lane [[thread_index_in_simdgroup]]) {
    uint prev=p.reserved;
    if(!lane)path[0]=prev;
    for(uint t=0;t<p.rows;t++){
        float best=-INFINITY;
        uint winner=0xffffffffu;
        for(uint r=0;r<16;r++){
            uint id=candidates[t*16+r];
            if(id>=202048 || prev>=202048) continue;
            float add=0.f;
            for(uint k=lane;k<256;k+=32)
                add+=bf(pred[prev*256+k])*h[t*256+k]*bf(succ[id*256+k]);
            float score=logits[t*202048+id]+simd_sum(add);
            if(score>best){best=score;winner=id;}
        }
        prev=winner;
        if(!lane)path[t+1]=winner;
    }
}
// === end kernels/Draft.metal ===

// === begin kernels/Zip.metal ===
// Shape-specialized verification/prefill. Same dot order as ad_pair.
// The 256-entry table expands four exact Q2 levels at a time.
template<uint M, bool Zip>
kernel void fastpair(constant Params& p [[buffer(0)]],device const float4* x [[buffer(1)]],
    device const uint* gate [[buffer(2)]],device const half* gs [[buffer(3)]],
    device const uint* up [[buffer(4)]],device const half* us [[buffer(5)]],
    device const float4* table [[buffer(6)]],device float* out [[buffer(7)]],
    uint pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos/32;
    float ga[M]={},ua[M]={};
    for(uint j=lane;j<416;j+=32) {
        uint i=row*416+j;
        uint2 pair=Zip ? ((device const uint2*)gate)[i] : uint2(gate[i],up[i]);
        #pragma unroll
        for(uint d=0;d<4;d++) {
            float4 g=table[pair.x&255],u=table[pair.y&255];
            pair>>=8;
            #pragma unroll
            for(uint a=0;a<M;a++) {
                float4 v=x[a*1664+j*4+d];
                ga[a]+=dot(v,g); ua[a]+=dot(v,u);
            }
        }
    }
    #pragma unroll
    for(uint a=0;a<M;a++) {
        float g=simd_sum(ga[a])*float(gs[row]),u=simd_sum(ua[a])*float(us[row]);
        if(!lane) out[a*19968+row]=g/(1.f+exp(-g))*u;
    }
}

template<uint M>
kernel void fastdown(constant Params& p [[buffer(0)]],device const float4* x [[buffer(1)]],
    device const uint* w [[buffer(2)]],device const half* s [[buffer(3)]],
    device const float4* table [[buffer(4)]],device float* out [[buffer(5)]],
    uint pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=pos/32;
    float sum[M]={};
    for(uint j=lane;j<1248;j+=32) {
        uint z=w[row*1248+j];
        #pragma unroll
        for(uint d=0;d<4;d++) {
            float4 weight=table[z&255];
            z>>=8;
            #pragma unroll
            for(uint a=0;a<M;a++) sum[a]+=dot(x[a*4992+j*4+d],weight);
        }
    }
    #pragma unroll
    for(uint a=0;a<M;a++) {
        float v=simd_sum(sum[a]);
        if(!lane) out[a*6656+row]=v*float(s[row]);
    }
}

#define MUSE_M(N) \
template [[host_name("zip" #N)]] kernel void fastpair<N,true>(constant Params&,device const float4*,device const uint*,device const half*,device const uint*,device const half*,device const float4*,device float*,uint,ushort); \
template [[host_name("table" #N)]] kernel void fastpair<N,false>(constant Params&,device const float4*,device const uint*,device const half*,device const uint*,device const half*,device const float4*,device float*,uint,ushort); \
template [[host_name("down" #N)]] kernel void fastdown<N>(constant Params&,device const float4*,device const uint*,device const half*,device const float4*,device float*,uint,ushort);
MUSE_M(1)
MUSE_M(2)
MUSE_M(4)
MUSE_M(8)
#undef MUSE_M
// === end kernels/Zip.metal ===

// === begin kernels/MMA.metal ===
// Apple9 research path. The fragment mapping is tested experimentally,
// and remains disabled outside an explicitly selected policy.
#include <metal_simdgroup_matrix>
template<bool Dual, bool Split>
kernel void packed8(constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scales [[buffer(3)]],
    device const half* other [[buffer(4)]], device const float4* lut [[buffer(5)]],
    device float* out [[buffer(6)]],uint tid [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    uint tile=tid/(Split ? 128 : 32);
    uint part=Split ? ((tid/32)%4) : 0;
    uint m=(lane/4&4)+((lane/2)%4);
    uint n=(lane/4&2)*2+(lane%2)*2;
    uint row=tile*8+m;
    constexpr uint cols=Dual?6656:19968;
    constexpr uint rows=Dual?19968:6656;
    simdgroup_float8x8 acc(0.0f),second(0.0f);
    for(uint base=part*64;base<cols;base+=(Split ? 256 : 64)) {
        uint idx=(tile*(cols/64)+base/64)*32+lane;
        uint z=codes[idx];
        uint u=Dual ? codes[idx+8306688] : 0;
        #pragma unroll
        for(uint j=0;j<8;j++) {
            simdgroup_float8x8 a,b;
            a.thread_elements()[0]=lut[z&15].x;
            a.thread_elements()[1]=lut[z&15].y;
            z>>=4;
            uint pos=n*cols+base+8*j+m;
            b.thread_elements()[0]=n<p.n ? x[pos] : 0.f;
            b.thread_elements()[1]=n+1<p.n ? x[pos+cols] : 0.f;
            simdgroup_multiply_accumulate(acc,a,b,acc);
            if(Dual) {
                a.thread_elements()[0]=lut[u&15].x;
                a.thread_elements()[1]=lut[u&15].y;
                u>>=4;
                simdgroup_multiply_accumulate(second,a,b,second);
            }
        }
    }
    threadgroup float4 sums[Split ? 128 : 1];
    if(Split) {
        sums[part*32+lane]=float4(acc.thread_elements()[0],acc.thread_elements()[1],
            second.thread_elements()[0],second.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part) return;
        float4 z=(sums[lane]+sums[lane+32])+(sums[lane+64]+sums[lane+96]);
        acc.thread_elements()[0]=z.x;
        acc.thread_elements()[1]=z.y;
        second.thread_elements()[0]=z.z;
        second.thread_elements()[1]=z.w;
    }
    for(uint j=0;j<2;j++) {
        float v=acc.thread_elements()[j]*float(scales[row]);
        if(Dual) v=v/(1.f+exp(-v))*(second.thread_elements()[j]*float(other[row]));
        if(n+j<p.n) out[(n+j)*rows+row]=v;
    }
}
#define EIGHT(NAME, D, S) template [[host_name(NAME)]] kernel void packed8<D,S>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort);
EIGHT("mma_gate", true, false)
EIGHT("mma_down", false, false)
EIGHT("mma_gate4", true, true)
EIGHT("mma_down4", false, true)
#undef EIGHT

// One group computes eight features for up to eight positions. Original
// affine byte rows are directly addressable, including the shared LM head.
template<bool Q4>
kernel void mma_bytes(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* out [[buffer(5)]],
    uint tid [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4);
    uint n=(lane/4&2)*2+(lane%2)*2;
    uint row=(tid/32)*8+m;
    uint stride=p.cols;
    simdgroup_float8x8 acc(0.f);
    for(uint base=0;base<stride;base+=64) {
        uint first=row*stride+base;
        float s=bf(scale[first/64]),b=bf(bias[first/64]);
        #pragma unroll
        for(uint j=0;j<8;j++) {
            simdgroup_float8x8 a,v;
            uint i=(first+8*j+n)/2;
            float2 raw;
            if(Q4) {
                uchar z=((device const uchar*)codes)[i];
                raw=float2(z&15,z>>4);
            } else raw=float2(codes[i]);
            float2 w=fma(raw,float2(s),float2(b));
            a.thread_elements()[0]=w.x;
            a.thread_elements()[1]=w.y;
            uint pos=n*stride+base+j*8+m;
            v.thread_elements()[0]=n<p.n ? x[pos] : 0.f;
            v.thread_elements()[1]=n+1<p.n ? x[pos+stride] : 0.f;
            simdgroup_multiply_accumulate(acc,a,v,acc);
        }
    }
    for(uint j=0;j<2;j++) if(n+j<p.n) {
        float v=acc.thread_elements()[j];
        out[(n+j)*p.rows+row]=(!Q4 && (p.flags&1)) ? 20.f*tanh(v*0.19611613513818404f/20.f) : v;
    }
}
#define BYTE_TILE(NAME,D) template [[host_name(NAME)]] kernel void mma_bytes<D>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort);
BYTE_TILE("mma_affine",false)
BYTE_TILE("mma_draft",true)
#undef BYTE_TILE
// === end kernels/MMA.metal ===

// === end kernels/Variants.metal ===


// Each threadgroup owns eight output channels, split across P SIMD groups.
// Q8 coefficients use the original BF16 scale and bias for each group of 64.
template<uint P>
kernel void tiled8(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* w [[buffer(2)]],device const ushort* s [[buffer(3)]],
    device const ushort* b [[buffer(4)]],device float* y [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=tile*8+m;
    simdgroup_float8x8 acc(0.f);
    for(uint base=part*64;base<p.cols;base+=P*64) {
        uint i=row*p.cols+base;
        float2 scale=bf(s[i/64]),bias=bf(b[i/64]);
        #pragma unroll
        for(uint j=0;j<8;j++) {
            simdgroup_float8x8 a,v;
            float2 q=fma(float2(w[(i+8*j+n)/2]),scale,bias);
            a.thread_elements()[0]=q.x;
            a.thread_elements()[1]=q.y;
            uint pos=n*p.cols+base+8*j+m;
            v.thread_elements()[0]=x[pos];
            v.thread_elements()[1]=x[pos+p.cols];
            simdgroup_multiply_accumulate(acc,a,v,acc);
        }
    }
    threadgroup float2 tmp[P*32];
    tmp[part*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        float2 sum=tmp[lane];
        #pragma unroll
        for(uint j=1;j<P;j++) sum+=tmp[j*32+lane];
        y[n*p.rows+row]=sum.x;
        y[(n+1)*p.rows+row]=sum.y;
    }
}
#define T8(N) template [[host_name("mma_q8p" #N)]] kernel void tiled8<N>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
T8(2)
T8(4)
T8(8)
T8(16)
#undef T8

// Reuse each byte-table fetch across two 8-wide reductions. M8 only.
template<bool Pair>
kernel void dualStep(constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort part [[simdgroup_index_in_threadgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=tile*8+m;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    simdgroup_float8x8 g(0.f),u(0.f);
    for(uint base=part*64;base<cols;base+=256) {
        uint i=(tile*(cols/64)+base/64)*32+lane;
        uint a=codes[i],b=Pair ? codes[i+8306688] : 0;
        #pragma unroll
        for(uint j=0;j<4;j++){
            float4 ga=lut[(a>>(j*8))&255],ua=Pair?lut[(b>>(j*8))&255]:float4(0);
            #pragma unroll
            for(uint h=0;h<2;h++){
                simdgroup_float8x8 w,v;
                w.thread_elements()[0]=ga[h*2];w.thread_elements()[1]=ga[h*2+1];
                uint pos=n*cols+base+j*16+8*h+m;
                v.thread_elements()[0]=x[pos];v.thread_elements()[1]=x[pos+cols];
                simdgroup_multiply_accumulate(g,w,v,g);
                if(Pair) {
                    w.thread_elements()[0]=ua[h*2];w.thread_elements()[1]=ua[h*2+1];
                    simdgroup_multiply_accumulate(u,w,v,u);
                }
            }
        }
    }
    threadgroup float4 sums[128];
    sums[part*32+lane]=float4(g.thread_elements()[0],g.thread_elements()[1],
                             u.thread_elements()[0],u.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        float4 z=(sums[lane]+sums[lane+32])+(sums[lane+64]+sums[lane+96]);
        float2 prod=z.xy*float(scale[row]);
        if(Pair)prod=prod/(1.f+exp(-prod))*(z.zw*float(other[row]));
        y[n*rows+row]=prod.x;y[(n+1)*rows+row]=prod.y;
    }
}
#define L8(NAME,P) template [[host_name(NAME)]] kernel void dualStep<P>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
L8("mma_lut_pair",true)
L8("mma_lut_down",false)
#undef L8

// === end r15/Variants.metal ===


// Each threadgroup owns eight output channels, split across P SIMD groups.
// Q8 coefficients use the original BF16 scale and bias for each group of 64.
template<uint P>
kernel void draftTile(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar* w [[buffer(2)]],device const ushort* s [[buffer(3)]],
    device const ushort* b [[buffer(4)]],device float* y [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=tile*8+m;
    simdgroup_float8x8 acc(0.f);
    for(uint base=part*64;base<p.cols;base+=P*64) {
        uint i=row*p.cols+base;
        float2 scale=bf(s[i/64]),bias=bf(b[i/64]);
        #pragma unroll
        for(uint j=0;j<8;j++) {
            simdgroup_float8x8 a,v;
            uchar packed=w[(i+8*j+n)/2]; float2 q=fma(float2(packed&15,packed>>4),scale,bias);
            a.thread_elements()[0]=q.x;
            a.thread_elements()[1]=q.y;
            uint pos=n*p.cols+base+8*j+m;
            v.thread_elements()[0]=x[pos];
            v.thread_elements()[1]=x[pos+p.cols];
            simdgroup_multiply_accumulate(acc,a,v,acc);
        }
    }
    threadgroup float2 tmp[P*32];
    tmp[part*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        float2 sum=tmp[lane];
        #pragma unroll
        for(uint j=1;j<P;j++) sum+=tmp[j*32+lane];
        y[n*p.rows+row]=sum.x;
        y[(n+1)*p.rows+row]=sum.y;
    }
}
#define T8(N) template [[host_name("mma_d4p" #N)]] kernel void draftTile<N>(constant Params&,device const float*,device const uchar*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
T8(8)
#undef T8

// === end assistant/D.metal ===

// M8 only. Keep the split-4 reduction order. Shape variants are compile-time constants.
template<bool Pair, uint Tiles, uint Mode>
kernel void reuse8(constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort part [[simdgroup_index_in_threadgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];
    float2 reg=lut[lane].xy;
    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=base+j*16+8*h;
                if(Mode==1){
                    simdgroup_load(v[h],x+off,cols,ulong2(0),true);
                }else{
                    v[h].thread_elements()[0]=x[n*cols+off+m];
                    v[h].thread_elements()[1]=x[(n+1)*cols+off+m];
                }
            }
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                float4 ga=Mode==2 ? float4(simd_shuffle(reg,ushort(c&15)),simd_shuffle(reg,ushort(c>>4))) : lut[c];
                float4 ua=0.f;
                if(Pair)ua=Mode==2 ? float4(simd_shuffle(reg,ushort(d&15)),simd_shuffle(reg,ushort(d>>4))) : lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }
    threadgroup float4 s[Tiles][128];
    #pragma unroll
    for(uint t=0;t<Tiles;t++)s[t][part*32+lane]=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
       u[t].thread_elements()[0],u[t].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint row=(tile+t)*8+m;
            float4 z=(s[t][lane]+s[t][lane+32])+(s[t][lane+64]+s[t][lane+96]);
            float2 prod=z.xy*float(scale[row]);
            if(Pair)prod=prod/(1.f+exp(-prod))*(z.zw*float(other[row]));
            y[n*rows+row]=prod.x;y[(n+1)*rows+row]=prod.y;
        }
    }
}
#define R17(NAME,D,T,M) template [[host_name(NAME)]] kernel void reuse8<D,T,M>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
R17("mma_g1",true,2,0)
R17("mma_d1",false,2,0)
R17("mma_g2",true,1,1)
R17("mma_d2",false,1,1)
R17("mma_g3",true,1,2)
R17("mma_d3",false,1,2)
R17("mma_g4",true,2,1)
R17("mma_d4",false,2,1)
#undef R17
// === end r17/Reuse.metal ===

// Post-attention RMS+residual, pre-FFN RMS, then H32. Same SIMD reduction tree as ad_rms.
kernel void paired_norm(constant Params& p [[buffer(0)]],device const float *a [[buffer(1)]],
 device const float *res [[buffer(2)]],device const ushort *g0 [[buffer(3)]],
 device const ushort *g1 [[buffer(4)]],device float *h [[buffer(5)]],device float *rot [[buffer(6)]],
 uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    uint offset=group.y*6656+tid;
    float u=0;
    for(uint j=0;j<26;j++){
        float v=a[offset+j*256];
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[26];u=0;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint i=offset+j*256;
        float v=(a[i]*factor)*(1.f+bf(g0[tid+j*256]))+res[i];
        h[i]=v;
        values[j]=v;
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        float v=(values[j]*factor)*(1.f+bf(g1[tid+j*256]));
        for(ushort k=1;k<32;k*=2){
            float w=simd_shuffle_xor(v,k);
            v=(lane&k)?w-v:v+w;
        }
        rot[offset+j*256]=v*0.17677669529663687f;
    }
}

// Partition the causal context inside one threadgroup. Called only at base >= 32.
template<uint P>
kernel void reduce_attn(constant Params& p [[buffer(0)]],device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],device const float4* v [[buffer(3)]],
    device const float4* gate [[buffer(4)]],device const float4* bank [[buffer(5)]],
    device float4* y [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort part [[simdgroup_index_in_threadgroup]]){
    threadgroup float4 partial[P][32];
    threadgroup float2 stats[P];
    uint t=p.base+group.y,first=p.window && t>=p.window?t+1-p.window:0;
    uint qi=group.y*1024+group.x*32+lane,kv=(group.x/16)*32+lane;
    float4 query=q[qi],acc=0;
    float m=-INFINITY,d=0.f;
    for(uint j=first+part;j<=t;j+=P){
        uint slot=(j%p.capacity)*128+kv,offset=(j-p.base)*64+kv;
        float4 key=j<p.base?bank[slot]:k[offset];
        float4 val=j<p.base?bank[slot+64]:v[offset];
        float score=simd_sum(dot(query,key))*0.08838834764831844f;
        float peak=max(m,score),a=exp(m-peak),b=exp(score-peak);
        d=d*a+b;acc=acc*a+val*b;m=peak;
    }
    partial[part][lane]=acc;
    if(!lane)stats[part]=float2(m,d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        float peak=simd_max(lane<P?stats[lane].x:-INFINITY);
        float den=0;float4 num=0;
        #pragma unroll
        for(uint i=0;i<P;i++){
            float r=exp(stats[i].x-peak);
            den+=r*stats[i].y;num+=r*partial[i][lane];
        }
        y[qi]=(num/den)/(1.f+exp(-gate[qi]));
    }
}
#define CTX(N) template [[host_name("context" #N)]] kernel void reduce_attn<N>(constant Params&,device const float4*,device const float4*,device const float4*,device const float4*,device const float4*,device float4*,uint2,ushort,ushort);
CTX(4)
CTX(8)
CTX(16)
#undef CTX
// === end r17/Flow.metal ===


// Process two 8-token fragments against the same decoded weights.
// First 8 positions are always valid. Pad the second fragment and suppress tail writes.
template<bool Dual>
kernel void wideFF(constant Params& p [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uint *w [[buffer(2)]], device const half *scale [[buffer(3)]],
    device const half *upScale [[buffer(4)]],device const float4 *lut [[buffer(5)]],
    device float *y [[buffer(6)]],uint tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Dual?6656:19968,rows=Dual?19968:6656;
    uint row=tile*8+m;
    simdgroup_float8x8 g0(0.f),g1(0.f),u0(0.f),u1(0.f);
    for(uint k=64*part;k<cols;k+=256){
        uint i=(tile*(cols/64)+k/64)*32+lane;
        uint a=w[i],b=Dual ? w[i+8306688]:0;
        #pragma unroll
        for(uint j=0;j<4;j++){
            float4 ga=lut[(a>>(j*8))&255],ua=Dual ? lut[(b>>(j*8))&255]:float4(0);
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint pos=n*cols+k+j*16+8*h+m;
                simdgroup_float8x8 weight,v0,v1;
                weight.thread_elements()[0]=ga[h*2];weight.thread_elements()[1]=ga[h*2+1];
                v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=x[pos+cols];
                v1.thread_elements()[0]=n+8<p.n ? x[pos+8*cols]:0.f;
                v1.thread_elements()[1]=n+9<p.n ? x[pos+9*cols]:0.f;
                simdgroup_multiply_accumulate(g0,weight,v0,g0);
                simdgroup_multiply_accumulate(g1,weight,v1,g1);
                if(Dual){
                    weight.thread_elements()[0]=ua[h*2];weight.thread_elements()[1]=ua[h*2+1];
                    simdgroup_multiply_accumulate(u0,weight,v0,u0);
                    simdgroup_multiply_accumulate(u1,weight,v1,u1);
                }
            }
        }
    }
    threadgroup float4 partial[2][128];
    uint l=part*32+lane;
    partial[0][l]=float4(g0.thread_elements()[0],g0.thread_elements()[1],u0.thread_elements()[0],u0.thread_elements()[1]);
    partial[1][l]=float4(g1.thread_elements()[0],g1.thread_elements()[1],u1.thread_elements()[0],u1.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part<2){
        float4 z=(partial[part][lane]+partial[part][lane+32])+(partial[part][lane+64]+partial[part][lane+96]);
        float2 value=z.xy*float(scale[row]);
        if(Dual)value=value/(1.f+exp(-value))*(z.zw*float(upScale[row]));
        uint token=n+8*part;
        if(token<p.n)y[token*rows+row]=value.x;
        if(token+1<p.n)y[(token+1)*rows+row]=value.y;
    }
}
#define WFF(TAG,PAIR) template [[host_name(TAG)]] kernel void wideFF<PAIR>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
WFF("mma_pair16",true)
WFF("mma_down16",false)
#undef WFF

// Shared 64-channel affine groups. P=1 for the head, 8 elsewhere.
template<bool Q4,uint P>
kernel void wideAffine(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=tile*8+m,stride=p.cols;
    simdgroup_float8x8 a0(0.f),a1(0.f);
    for(uint base=part*64;base<stride;base+=P*64) {
        uint first=row*stride+base;
        float2 s=bf(scale[first/64]),b=bf(bias[first/64]);
        #pragma unroll
        for(uint j=0;j<8;j++) {
            simdgroup_float8x8 a,v,v1;
            uint i=first+8*j+n;
            float2 raw;
            if(Q4){uint z=codes[i/2];raw=float2(z&15,z>>4);}
            else raw=float2(((device const uchar2*)codes)[i/2]);
            float2 w=fma(raw,s,b);
            a.thread_elements()[0]=w.x;a.thread_elements()[1]=w.y;
            uint pos=n*stride+base+j*8+m;
            v.thread_elements()[0]=x[pos];v.thread_elements()[1]=x[pos+stride];
            v1.thread_elements()[0]=n+8<p.n ? x[pos+8*stride]:0.f;
            v1.thread_elements()[1]=n+9<p.n ? x[pos+9*stride]:0.f;
            simdgroup_multiply_accumulate(a0,a,v,a0);
            simdgroup_multiply_accumulate(a1,a,v1,a1);
        }
    }
    float4 z=float4(a0.thread_elements()[0],a0.thread_elements()[1],a1.thread_elements()[0],a1.thread_elements()[1]);
    threadgroup float4 sums[P*32];
    if(P>1){
        sums[part*32+lane]=z;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
        #pragma unroll
        for(uint i=1;i<P;i++) z+=sums[32*i+lane];
    }
    if(!Q4 && (p.flags&1))z=20.f*tanh(z*0.19611613513818404f/20.f);
    y[n*p.rows+row]=z.x;y[(n+1)*p.rows+row]=z.y;
    if(n+8<p.n)y[(n+8)*p.rows+row]=z.z;
    if(n+9<p.n)y[(n+9)*p.rows+row]=z.w;
}
#define WAFF(TAG,Q,P) template [[host_name(TAG)]] kernel void wideAffine<Q,P>(constant Params&,device const float*,device const uchar*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
WAFF("mma_q8wide",false,8)
WAFF("mma_q4wide",true,8)
WAFF("mma_headwide",false,1)
#undef WAFF
// === end r18/Wide.metal ===

// Full sixteen-row blocks only. Two 8x8 input fragments per channel tile.
// Keep the four reduction partitions and FP32 order used by R18.
template<bool Pair,uint T>
kernel void fixedFF(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2][2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint pos=n*cols+k+j*16+8*h+m;
                v[h][0].thread_elements()[0]=x[pos];
                v[h][0].thread_elements()[1]=x[pos+cols];
                v[h][1].thread_elements()[0]=x[pos+8*cols];
                v[h][1].thread_elements()[1]=x[pos+9*cols];
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                float4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:float4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 s[T][2][128];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint z=0;z<2;z++){
            s[t][z][part*32+lane]=float4(g[t][z].thread_elements()[0],g[t][z].thread_elements()[1],
                u[t][z].thread_elements()[0],u[t][z].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part<2){
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint row=(tile+t)*8+m;
            float4 z=(s[t][part][lane]+s[t][part][lane+32])+(s[t][part][lane+64]+s[t][part][lane+96]);
            float2 val=z.xy*float(scale[row]);
            if(Pair)val=val/(1.f+exp(-val))*(z.zw*float(other[row]));
            uint token=n+part*8;
            y[token*rows+row]=val.x;y[(token+1)*rows+row]=val.y;
        }
    }
}
#define FT(N,B,T) template [[host_name(N)]] kernel void fixedFF<B,T>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
FT("mma_gateT1",true,1)
FT("mma_gateT2",true,2)
FT("mma_downT1",false,1)
FT("mma_downT2",false,2)
FT("mma_downT4",false,4)
#undef FT

// Share activation fragments across output channels of affine Q8.
// Each partition still handles the same 64-channel groups as R18.
template<uint P,uint T>
kernel void fixedQ(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint ig=((row+8*t)*stride+k)/64;
            sc[t]=bf(scale[ig]);bi[t]=bf(bias[ig]);
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0,v1;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=x[pos+stride];
            v1.thread_elements()[0]=x[pos+8*stride];v1.thread_elements()[1]=x[pos+9*stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint i=(row+t*8)*stride+k+j*8+n;
                float2 w=fma(float2(codes[i/2]),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(P==1)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint base=n*p.rows+row+8*t;
        y[base]=z.x;y[base+p.rows]=z.y;y[base+8*p.rows]=z.z;y[base+9*p.rows]=z.w;
    }
}
#define QT(N,P,T) template [[host_name(N)]] kernel void fixedQ<P,T>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
QT("mma_qT1",8,1)
QT("mma_qT2",8,2)
QT("mma_hT1",1,1)
QT("mma_hT2",1,2)
#undef QT
// === end r22/Tile.metal ===

template [[host_name("mma_qT4")]] kernel void fixedQ<8,4>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_hT4")]] kernel void fixedQ<1,4>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
template<uint P,uint T>
kernel void narrowQ(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint ig=((row+8*t)*stride+k)/64;
            sc[t]=bf(scale[ig]);bi[t]=bf(bias[ig]);
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=x[pos+stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint i=(row+t*8)*stride+k+j*8+n;
                float2 w=fma(float2(codes[i/2]),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(P==1)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint base=n*p.rows+row+8*t;
        y[base]=z.x;y[base+p.rows]=z.y;
    }
}
#define QT(N,P,T) template [[host_name(N)]] kernel void narrowQ<P,T>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
QT("mma_nqT1",8,1)
QT("mma_nqT2",8,2)
QT("mma_nhT1",1,1)
QT("mma_nhT2",1,2)
QT("mma_nqT4",8,4)
QT("mma_nhT4",1,4)
#undef QT
// === end r23/Tile.metal ===

kernel void quarterMarkov(
    constant Params& p [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const uint* candidates [[buffer(2)]],device const float* h [[buffer(3)]],
    device const ushort* pred [[buffer(4)]], device const ushort* succ [[buffer(5)]],
    device uint* path [[buffer(6)]],ushort lane [[thread_index_in_simdgroup]]) {
    uint prev=p.reserved;
    if(!lane)path[0]=prev;
    for(uint t=0;t<p.rows;t++){
        float best=-INFINITY;
        uint winner=0xffffffffu;
        for(uint r=0;r<16;r++){
            uint id=candidates[t*16+r];
            if(id>=202048 || prev>=202048) continue;
            float add=0.f;
            for(uint k=lane;k<256;k+=32)
                add+=bf(pred[prev*256+k])*h[t*256+k]*bf(succ[id*256+k]);
            float score=logits[t*202048+id]+0.25f*simd_sum(add);
            if(score>best){best=score;winner=id;}
        }
        prev=winner;
        if(!lane)path[t+1]=winner;
    }
}
// === end r26/Quarter.metal ===

template<uint P,uint T>
kernel void draftQ(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint ig=((row+8*t)*stride+k)/64;
            sc[t]=bf(scale[ig]);bi[t]=bf(bias[ig]);
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=(P==1 && n==6) ? 0.f:x[pos+stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint i=(row+t*8)*stride+k+j*8+n;
                float2 raw;
                if(P==1){ raw=float2(codes[i/2]); }
                else {
                    uchar z=((device const uchar*)codes)[i/2];
                    raw=float2(z&15,z>>4);
                }
                float2 w=fma(raw,sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(P==1)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint base=n*p.rows+row+8*t;
        y[base]=z.x;if(P!=1 || n<6)y[base+p.rows]=z.y;
    }
}
#define QT(N,P,T) template [[host_name(N)]] kernel void draftQ<P,T>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
QT("mma_draftM7T1",1,1)
QT("mma_draftM7T2",1,2)
QT("mma_draftM7T4",1,4)
QT("mma_draftQ4T2",8,2)
QT("mma_draftQ4T4",8,4)
#undef QT
// === end r31/Propose.metal ===

template [[host_name("mma_gateT3")]] kernel void fixedFF<true,3>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
// === end r32/Combined.metal ===

kernel void branchNorm(
    constant Params& p [[buffer(0)]],
    device float* x [[buffer(1)]],
    constant uint4* route [[buffer(2)]], uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint i=pos.y*p.cols+pos.x/32*128+lane;
    float4 v=float4(x[i],x[i+32],x[i+64],x[i+96]);
    v*=rsqrt(simd_sum(dot(v,v))/128.f+1e-5f)*(p.cols==4096?3.87f:1.f);
    if (p.window!=0) {
        float2 angle=float(route[pos.y].x+p.base)*pow(float2(500000.f),-float2(lane,lane+32)/64.f);
        float2 c=cos(angle), s=sin(angle);
        v=float4(v.xy*c-v.zw*s,v.zw*c+v.xy*s);
    }
    x[i]=v.x; x[i+32]=v.y; x[i+64]=v.z; x[i+96]=v.w;
}

kernel void contextTree(constant Params& p [[buffer(0)]],device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],device const float4* v [[buffer(3)]],
    device const float4* gate [[buffer(4)]],device const float4* bank [[buffer(5)]],
    device float4* y [[buffer(6)]],constant uint4* route [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8;
    uint4 ancestry=route[group.y];
    threadgroup float4 partial[P][32];
    threadgroup float2 stats[P];
    uint t=p.base+ancestry.x,first=p.window && t>=p.window?t+1-p.window:0;
    uint qi=group.y*1024+group.x*32+lane,kv=(group.x/16)*32+lane;
    float4 query=q[qi],acc=0;
    float m=-INFINITY,d=0.f;
    for(uint j=first+part;j<=t;j+=P){
        uint depth=j-p.base;
        uint word=depth<8?ancestry.y:ancestry.z;
        uint row=(word>>(4*(depth&7)))&15u;
        uint slot=(j%p.capacity)*128+kv,offset=row*64+kv;
        float4 key=j<p.base?bank[slot]:k[offset];
        float4 val=j<p.base?bank[slot+64]:v[offset];
        float score=simd_sum(dot(query,key))*0.08838834764831844f;
        float peak=max(m,score),a=exp(m-peak),b=exp(score-peak);
        d=d*a+b;acc=acc*a+val*b;m=peak;
    }
    partial[part][lane]=acc;
    if(!lane)stats[part]=float2(m,d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        float peak=simd_max(lane<P?stats[lane].x:-INFINITY);
        float den=0;float4 num=0;
        #pragma unroll
        for(uint i=0;i<P;i++){
            float r=exp(stats[i].x-peak);
            den+=r*stats[i].y;num+=r*partial[i][lane];
        }
        y[qi]=(num/den)/(1.f+exp(-gate[qi]));
    }
}
kernel void branchAccept(
    constant Params& p [[buffer(0)]], device const float4* staged [[buffer(1)]],
    device float4* bank [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    uint slot=(p.base+pos.y)%p.capacity;
    bank[slot*128+pos.x]=staged[(((pos.y<8?p.reserved:p.flags)>>(4*(pos.y&7)))&15u)*128+pos.x];
}
// Gather only verified hidden rows for the five context taps.
kernel void branchTaps(constant Params& p [[buffer(0)]],device const float4* src [[buffer(1)]],
    device float4* dst [[buffer(2)]],uint2 pos [[thread_position_in_grid]]){
    uint row=((pos.y<8?p.reserved:p.flags)>>(4*(pos.y&7)))&15u;
    dst[pos.y*8320+pos.x]=src[row*8320+pos.x];
}
kernel void treeTop4(
    constant Params& p [[buffer(0)]],device const float* logits [[buffer(1)]],
    device const uint* stage [[buffer(2)]],device uint* out [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint strip=pos.x/32;
    uint first=p.flags?0:strip*1024, last=p.flags?198*4:min(first+1024,202048u);
    uint off=p.flags?pos.y*4:(pos.y*198+strip)*4;
    float ceiling=INFINITY;
    uint previous=0;
    for(uint rank=0;rank<4;rank++){
        float best=-INFINITY;
        uint idx=0xffffffffu;
        for(uint i=first+lane;i<last;i+=32) {
            uint token=p.flags?stage[pos.y*792+i]:i;
            if(token>=202048) continue;
            float score=logits[pos.y*202048+token];
            if((score<ceiling || (score==ceiling && token>previous)) &&
               (score>best || (score==best && token<idx))) {
                best=score;idx=token;
            }
        }
        ceiling=simd_max(best);
        previous=simd_min(best==ceiling ? idx : 0xffffffffu);
        if(!lane) out[off+rank]=previous;
    }
}

// === end r51/WideTree.metal ===

// A SIMD-uniform decision: for finite scores one factor is always exp(0).
template<uint Op>
inline void observe(float score, float4 val, thread float& peak,
                    thread float& den, thread float4& num) {
    if(Op==0){
        float high=max(peak,score),a=exp(peak-high),b=exp(score-high);
        den=den*a+b;
        num=num*a+val*b;
        peak=high;
    } else if(Op==1){
        float w=exp(-abs(score-peak));
        float a=score>peak?w:1.f,b=score>peak?1.f:w;
        den=den*a+b;
        num=num*a+val*b;
        peak=max(score,peak);
    } else if(score>peak){
        float w=exp(peak-score);
        den=den*w+1.f;
        num=num*w+val;
        peak=score;
    } else {
        float w=exp(score-peak);
        den+=w;num+=val*w;
    }
}

template<uint H,uint Op,bool Peel,uint P>
kernel void foldAttention(constant Params& p [[buffer(0)]],device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],device const float4* v [[buffer(3)]],
    device const float4* gate [[buffer(4)]],device const float4* bank [[buffer(5)]],
    device float4* y [[buffer(6)]],constant uint4* route [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){

    uint4 lineage=p.flags?route[group.y]:uint4(group.y,0,0,0);
    uint t=p.base+lineage.x, first=p.window && t>=p.window ? t+1-p.window:0;
    uint head=group.x*H,qi=group.y*1024+head*32+lane,kv=(head/16)*32+lane;
    float4 query[H],acc[H];
    float m[H],d[H];
    #pragma unroll
    for(uint h=0;h<H;h++){query[h]=q[qi+32*h];acc[h]=0.f;m[h]=-INFINITY;d[h]=0.f;}
    uint j=first+part;
    if(Peel) {
        // Host admits the mask path only with a power-of-two ring.
        for(;j<p.base;j+=P){
            uint slot=(j&(p.capacity-1))*128+kv;
            float4 key=bank[slot],val=bank[slot+64];
            #pragma unroll
            for(uint h=0;h<H;h++){
                float a=simd_sum(dot(query[h],key))*0.08838834764831844f;
                observe<Op>(a,val,m[h],d[h],acc[h]);
            }
        }
    }
    for(;j<=t;j+=P){
        uint depth=j-p.base;
        uint word=depth<8 ? lineage.y:lineage.z;
        uint row=p.flags?((word>>(4*(depth&7)))&15u):depth;
        uint offset=row*64+kv;
        float4 key,val;
        if(!Peel && j<p.base){
            uint slot=(j%p.capacity)*128+kv;
            key=bank[slot];val=bank[slot+64];
        }else{key=k[offset];val=v[offset];}
        #pragma unroll
        for(uint h=0;h<H;h++){
            float a=simd_sum(dot(query[h],key))*0.08838834764831844f;
            observe<Op>(a,val,m[h],d[h],acc[h]);
        }
    }
    threadgroup float4 partial[H][P][32];
    threadgroup float2 stats[H][P];
    #pragma unroll
    for(uint h=0;h<H;h++){
        partial[h][part][lane]=acc[h];
        if(!lane)stats[h][part]=float2(m[h],d[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part<H){
        float peak=simd_max(lane<P?stats[part][lane].x:-INFINITY);
        float den=0;float4 num=0;
        #pragma unroll
        for(uint i=0;i<P;i++){
            float f=exp(stats[part][i].x-peak);
            den+=f*stats[part][i].y;num+=f*partial[part][i][lane];
        }
        uint o=qi+32*part;
        y[o]=(num/den)/(1.f+exp(-gate[o]));
    }
}
#define FOLD(tag,H,O,P) template [[host_name(tag)]] kernel void foldAttention<H,O,P,8>(constant Params&,device const float4*,device const float4*,device const float4*,device const float4*,device const float4*,device float4*,constant uint4*,uint2,ushort,ushort);
FOLD("contextFold1",1,1,false)
FOLD("contextFold2",1,0,true)
FOLD("contextFold3",1,1,true)
FOLD("contextFold4",1,2,true)
FOLD("contextFold5",2,1,true)
FOLD("contextFold6",2,2,true)
FOLD("contextFold7",4,1,true)
FOLD("contextFold8",4,2,true)
#undef FOLD
#define PREFILL(tag,H) template [[host_name(tag)]] kernel void foldAttention<H,1,true,4>(constant Params&,device const float4*,device const float4*,device const float4*,device const float4*,device const float4*,device float4*,constant uint4*,uint2,ushort,ushort);
PREFILL("foldPrefill1",1)
PREFILL("foldPrefill2",2)
PREFILL("foldPrefill4",4)
#undef PREFILL
// === begin r55/Serial.metal ===
// P=1 target prefill or bidirectional draft. Preserve each score's order.
template<uint H,bool Draft>
kernel void serialFold(constant Params& p [[buffer(0)]], device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],device const float4* v [[buffer(3)]],
    device const float4* arg4 [[buffer(4)]], device const float4* arg5 [[buffer(5)]],
    device float4* y [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]){
    constexpr uint KV=Draft?256:64;
    const device float4* bank=Draft?arg4:arg5;
    uint i=group.y;
    uint t=p.base+i;
    uint window=Draft?2048:p.window;
    uint first=window && t>=window?t+1-window:0;
    uint last=Draft?p.n:i+1;
    uint mask=Draft?2047:p.capacity-1;
    uint head=group.x*H,qi=i*1024+head*32+lane,kv=(head/(Draft?4:16))*32+lane;
    float4 query[H],acc[H];float m[H],d[H];
    #pragma unroll
    for(uint h=0;h<H;h++){query[h]=q[qi+h*32];acc[h]=0;m[h]=-INFINITY;d[h]=0;}
    for(uint j=first;j<p.base;j++){
        uint slot=(j&mask)*(2*KV)+kv;
        float4 key=bank[slot],val=bank[slot+KV];
        #pragma unroll
        for(uint h=0;h<H;h++){
            float a=simd_sum(dot(query[h],key))*0.08838834764831844f;
            observe<1>(a,val,m[h],d[h],acc[h]);
        }
    }
    for(uint j=0;j<last;j++){
        uint off=j*KV+kv;
        float4 key=k[off],val=v[off];
        #pragma unroll
        for(uint h=0;h<H;h++){
            float a=simd_sum(dot(query[h],key))*0.08838834764831844f;
            observe<1>(a,val,m[h],d[h],acc[h]);
        }
    }
    #pragma unroll
    for(uint h=0;h<H;h++){
        uint idx=qi+32*h;
        float4 result=acc[h]/d[h];
        if(!Draft) result=result/(1.f+exp(-arg4[idx]));
        y[idx]=result;
    }
}
#define SF(NAME,H,D) template [[host_name(NAME)]] kernel void serialFold<H,D>(constant Params&,device const float4*,device const float4*,device const float4*,device const float4*,device const float4*,device float4*,uint2,ushort);
SF("serialTarget1",1,false)
SF("serialTarget2",2,false)
SF("serialTarget4",4,false)
SF("serialDraft1",1,true)
SF("serialDraft2",2,true)
SF("serialDraft4",4,true)
#undef SF
// === end r55/Serial.metal ===


// === end r55/Combo.metal ===

// One SIMD group per transition. Score the existing Markov correction
// independently for each possible predecessor rather than a single path.
kernel void siblingScore(constant Params& p [[buffer(0)]],
    device const float* logits [[buffer(1)]],device const uint* top [[buffer(2)]],
    device const float* hidden [[buffer(3)]],device const ushort* pred [[buffer(4)]],
    device const ushort* succ [[buffer(5)]],device float* scores [[buffer(6)]],
    uint tid [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]){
    uint index=tid/32;
    uint row=index/256, prevIndex=(index/16)%16, col=index%16;
    uint prev=row?top[(row-1)*16+prevIndex]:p.reserved;
    uint token=top[row*16+col];
    if(token>=202048 || prev>=202048){
        if(!lane)scores[index]=-INFINITY;
        return;
    }
    float dot=0.f;
    for(uint k=lane;k<256;k+=32)
        dot+=bf(pred[prev*256+k])*hidden[row*256+k]*bf(succ[token*256+k]);
    float score=logits[row*202048+token]+0.125f*simd_sum(dot);
    if(!lane)scores[index]=score;
}

// === end r56/Live.metal ===

// Only the drafter. Read committed ring positions first and all proposal
// rows after them. Causal slicing of the proposal would change the model.
template<uint H,uint P>
kernel void draftParallel(constant Params& p [[buffer(0)]],device const float4* q [[buffer(1)]],
    device const float4* k [[buffer(2)]],device const float4* v [[buffer(3)]],
    device const float4* bank [[buffer(4)]],device float4* y [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint t=p.base+group.y,first=t>=2048?t+1-2048:0;
    uint head=group.x*H, qi=group.y*1024+head*32+lane,kv=(head/4)*32+lane;
    float4 query[H],acc[H];float m[H],d[H];
    #pragma unroll
    for(uint h=0;h<H;h++){query[h]=q[qi+32*h];acc[h]=0;m[h]=-INFINITY;d[h]=0;}
    uint j=first+part;
    for(;j<p.base;j+=P){
        uint slot=(j&2047)*512+kv;
        float4 key=bank[slot],val=bank[slot+256];
        #pragma unroll
        for(uint h=0;h<H;h++){
            float a=simd_sum(dot(query[h],key))*0.08838834764831844f;
            observe<1>(a,val,m[h],d[h],acc[h]);
        }
    }
    for(;j<p.base+p.n;j+=P){
        uint row=(j-p.base)*256+kv;
        float4 key=k[row],val=v[row];
        #pragma unroll
        for(uint h=0;h<H;h++){
            float a=simd_sum(dot(query[h],key))*0.08838834764831844f;
            observe<1>(a,val,m[h],d[h],acc[h]);
        }
    }
    threadgroup float4 partial[H][P][32];
    threadgroup float2 stats[H][P];
    #pragma unroll
    for(uint h=0;h<H;h++){
        partial[h][part][lane]=acc[h];
        if(!lane)stats[h][part]=float2(m[h],d[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part<H){
        float high=simd_max(lane<P?stats[part][lane].x:-INFINITY);
        float total=0;float4 num=0;
        #pragma unroll
        for(uint i=0;i<P;i++){
            float factor=exp(stats[part][i].x-high);
            total+=stats[part][i].y*factor;
            num+=partial[part][i][lane]*factor;
        }
        y[qi+part*32]=num/total;
    }
}
#define DPAR(N,H,P) template [[host_name(N)]] kernel void draftParallel<H,P>(constant Params&,device const float4*,device const float4*,device const float4*,device const float4*,device float4*,uint2,ushort,ushort);
DPAR("draftParallel1",1,4)
DPAR("draftParallel2",2,4)
DPAR("draftParallel3",1,8)
DPAR("draftParallel4",2,8)
#undef DPAR
// === end r58/Parallel.metal ===

template<int W>
inline uint blockIndex(uint k,uint token,uint rows){
    uint start=(k/8)*8*rows;
    if(W<=2)return start+token*8+k%8;
    if(W<=4 || rows==8)return start+(k%8)*rows+token;
    if(W==5)return start+(token/8)*64+(k%8)*8+token%8;
    return start+(k%8)*16+((token&7)/2)*4+(token/8)*2+(token&1);
}

template<int W> kernel void tileNorm(constant Params& p [[buffer(0)]],device const float *a [[buffer(1)]],
 device const float *res [[buffer(2)]],device const ushort *g0 [[buffer(3)]],
 device const ushort *g1 [[buffer(4)]],device float *h [[buffer(5)]],device float *rot [[buffer(6)]],
 uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    uint offset=group.y*6656+tid;
    float u=0;
    for(uint j=0;j<26;j++){
        float v=a[offset+j*256];
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[26];u=0;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint i=offset+j*256;
        float v=(a[i]*factor)*(1.f+bf(g0[tid+j*256]))+res[i];
        h[i]=v;
        values[j]=v;
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        float v=(values[j]*factor)*(1.f+bf(g1[tid+j*256]));
        for(ushort k=1;k<32;k*=2){
            float w=simd_shuffle_xor(v,k);
            v=(lane&k)?w-v:v+w;
        }
        rot[blockIndex<W>(tid+j*256,group.y,p.n)]=v*0.17677669529663687f;
    }
}
template<int W> kernel void tileDown(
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
    y[blockIndex<W>(pos.x,pos.y,p.n)]=value*0.17677669529663687f;
}
template<bool Pair,uint Tiles,int W>
kernel void tile8(constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort part [[simdgroup_index_in_threadgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint Mode=0;
    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];
    float2 reg=lut[lane].xy;
    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=base+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h],x+off*8,8,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,8);
                    v[h].thread_elements()[0]=x[pos];
                    v[h].thread_elements()[1]=x[pos+8];
                }else{
                    float2 z=((device const float2*)x)[blockIndex<W>(off+m,n,8)/2];
                    v[h].thread_elements()[0]=z.x;
                    v[h].thread_elements()[1]=z.y;
                }
            }
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                float4 ga=Mode==2 ? float4(simd_shuffle(reg,ushort(c&15)),simd_shuffle(reg,ushort(c>>4))) : lut[c];
                float4 ua=0.f;
                if(Pair)ua=Mode==2 ? float4(simd_shuffle(reg,ushort(d&15)),simd_shuffle(reg,ushort(d>>4))) : lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }
    threadgroup float4 s[Tiles][128];
    #pragma unroll
    for(uint t=0;t<Tiles;t++)s[t][part*32+lane]=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
       u[t].thread_elements()[0],u[t].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint row=(tile+t)*8+m;
            float4 z=(s[t][lane]+s[t][lane+32])+(s[t][lane+64]+s[t][lane+96]);
            float2 prod=z.xy*float(scale[row]);
            if(Pair)prod=prod/(1.f+exp(-prod))*(z.zw*float(other[row]));
            y[n*rows+row]=prod.x;y[(n+1)*rows+row]=prod.y;
        }
    }
}

template<bool Pair,uint T,int W>
kernel void tile16(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2][2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=k+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h][0],x+off*16,W==2?8:16,ulong2(0),W==2);
                    simdgroup_load(v[h][1],x+off*16+(W==2?64:8),W==2?8:16,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,16);
                    v[h][0].thread_elements()[0]=x[pos];
                    v[h][0].thread_elements()[1]=x[pos+8];
                    v[h][1].thread_elements()[0]=x[pos+64];
                    v[h][1].thread_elements()[1]=x[pos+72];
                }else{
                    uint pos=blockIndex<W>(off+m,n,16);
                    float4 z;
                    if(W==6)z=((device const float4*)x)[pos/4];
                    else z=float4(((device const float2*)x)[pos/2],
                        ((device const float2*)x)[blockIndex<W>(off+m,n+8,16)/2]);
                    v[h][0].thread_elements()[0]=z.x;
                    v[h][0].thread_elements()[1]=z.y;
                    v[h][1].thread_elements()[0]=z.z;
                    v[h][1].thread_elements()[1]=z.w;
                }
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                float4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:float4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 s[T][2][128];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint z=0;z<2;z++){
            s[t][z][part*32+lane]=float4(g[t][z].thread_elements()[0],g[t][z].thread_elements()[1],
                u[t][z].thread_elements()[0],u[t][z].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part<2){
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint row=(tile+t)*8+m;
            float4 z=(s[t][part][lane]+s[t][part][lane+32])+(s[t][part][lane+64]+s[t][part][lane+96]);
            float2 val=z.xy*float(scale[row]);
            if(Pair)val=val/(1.f+exp(-val))*(z.zw*float(other[row]));
            uint token=n+part*8;
            y[token*rows+row]=val.x;y[(token+1)*rows+row]=val.y;
        }
    }
}

template [[host_name("tileNorm1")]] kernel void tileNorm<1>(constant Params&,device const float*,device const float*,device const ushort*,device const ushort*,device float*,device float*,uint2,uint,ushort,ushort);
template [[host_name("tileDown1")]] kernel void tileDown<1>(constant Params&,device const float*,device float*,uint2,ushort);
template [[host_name("mma_blockG8v1")]] kernel void tile8<true,2,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD8v1")]] kernel void tile8<false,2,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockG16v1")]] kernel void tile16<true,3,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD16v1")]] kernel void tile16<false,2,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("tileNorm2")]] kernel void tileNorm<2>(constant Params&,device const float*,device const float*,device const ushort*,device const ushort*,device float*,device float*,uint2,uint,ushort,ushort);
template [[host_name("tileDown2")]] kernel void tileDown<2>(constant Params&,device const float*,device float*,uint2,ushort);
template [[host_name("mma_blockG8v2")]] kernel void tile8<true,2,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD8v2")]] kernel void tile8<false,2,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockG16v2")]] kernel void tile16<true,3,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD16v2")]] kernel void tile16<false,2,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("tileNorm3")]] kernel void tileNorm<3>(constant Params&,device const float*,device const float*,device const ushort*,device const ushort*,device float*,device float*,uint2,uint,ushort,ushort);
template [[host_name("tileDown3")]] kernel void tileDown<3>(constant Params&,device const float*,device float*,uint2,ushort);
template [[host_name("mma_blockG8v3")]] kernel void tile8<true,2,3>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD8v3")]] kernel void tile8<false,2,3>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockG16v3")]] kernel void tile16<true,3,3>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD16v3")]] kernel void tile16<false,2,3>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("tileNorm4")]] kernel void tileNorm<4>(constant Params&,device const float*,device const float*,device const ushort*,device const ushort*,device float*,device float*,uint2,uint,ushort,ushort);
template [[host_name("tileDown4")]] kernel void tileDown<4>(constant Params&,device const float*,device float*,uint2,ushort);
template [[host_name("mma_blockG8v4")]] kernel void tile8<true,2,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD8v4")]] kernel void tile8<false,2,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockG16v4")]] kernel void tile16<true,3,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD16v4")]] kernel void tile16<false,2,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("tileNorm5")]] kernel void tileNorm<5>(constant Params&,device const float*,device const float*,device const ushort*,device const ushort*,device float*,device float*,uint2,uint,ushort,ushort);
template [[host_name("tileDown5")]] kernel void tileDown<5>(constant Params&,device const float*,device float*,uint2,ushort);
template [[host_name("mma_blockG8v5")]] kernel void tile8<true,2,5>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD8v5")]] kernel void tile8<false,2,5>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockG16v5")]] kernel void tile16<true,3,5>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD16v5")]] kernel void tile16<false,2,5>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("tileNorm6")]] kernel void tileNorm<6>(constant Params&,device const float*,device const float*,device const ushort*,device const ushort*,device float*,device float*,uint2,uint,ushort,ushort);
template [[host_name("tileDown6")]] kernel void tileDown<6>(constant Params&,device const float*,device float*,uint2,ushort);
template [[host_name("mma_blockG8v6")]] kernel void tile8<true,2,6>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD8v6")]] kernel void tile8<false,2,6>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockG16v6")]] kernel void tile16<true,3,6>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_blockD16v6")]] kernel void tile16<false,2,6>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
// === end r62/Loads.metal ===

template<bool Pair,uint Tiles,int W>
kernel void persistenttile8(constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint start [[threadgroup_position_in_grid]],uint grid [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort part [[simdgroup_index_in_threadgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint Mode=0;
    threadgroup float4 s[Tiles][128];
    constexpr uint count=rows/(8*Tiles);
    for(uint group=start;group<count;group+=grid){
    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];
    float2 reg=lut[lane].xy;
    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=base+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h],x+off*8,8,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,8);
                    v[h].thread_elements()[0]=x[pos];
                    v[h].thread_elements()[1]=x[pos+8];
                }else{
                    float2 z=((device const float2*)x)[blockIndex<W>(off+m,n,8)/2];
                    v[h].thread_elements()[0]=z.x;
                    v[h].thread_elements()[1]=z.y;
                }
            }
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                float4 ga=Mode==2 ? float4(simd_shuffle(reg,ushort(c&15)),simd_shuffle(reg,ushort(c>>4))) : lut[c];
                float4 ua=0.f;
                if(Pair)ua=Mode==2 ? float4(simd_shuffle(reg,ushort(d&15)),simd_shuffle(reg,ushort(d>>4))) : lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for(uint t=0;t<Tiles;t++)s[t][part*32+lane]=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
       u[t].thread_elements()[0],u[t].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!part){
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint row=(tile+t)*8+m;
            float4 z=(s[t][lane]+s[t][lane+32])+(s[t][lane+64]+s[t][lane+96]);
            float2 prod=z.xy*float(scale[row]);
            if(Pair)prod=prod/(1.f+exp(-prod))*(z.zw*float(other[row]));
            y[n*rows+row]=prod.x;y[(n+1)*rows+row]=prod.y;
        }
    }
    if(group+grid<count)threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template<bool Pair,uint T,int W>
kernel void persistenttile16(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint start [[threadgroup_position_in_grid]],uint grid [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    threadgroup float4 s[T][2][128];
    constexpr uint count=rows/(8*T);
    for(uint group=start;group<count;group+=grid){
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2][2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=k+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h][0],x+off*16,W==2?8:16,ulong2(0),W==2);
                    simdgroup_load(v[h][1],x+off*16+(W==2?64:8),W==2?8:16,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,16);
                    v[h][0].thread_elements()[0]=x[pos];
                    v[h][0].thread_elements()[1]=x[pos+8];
                    v[h][1].thread_elements()[0]=x[pos+64];
                    v[h][1].thread_elements()[1]=x[pos+72];
                }else{
                    uint pos=blockIndex<W>(off+m,n,16);
                    float4 z;
                    if(W==6)z=((device const float4*)x)[pos/4];
                    else z=float4(((device const float2*)x)[pos/2],
                        ((device const float2*)x)[blockIndex<W>(off+m,n+8,16)/2]);
                    v[h][0].thread_elements()[0]=z.x;
                    v[h][0].thread_elements()[1]=z.y;
                    v[h][1].thread_elements()[0]=z.z;
                    v[h][1].thread_elements()[1]=z.w;
                }
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                float4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:float4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint z=0;z<2;z++){
            s[t][z][part*32+lane]=float4(g[t][z].thread_elements()[0],g[t][z].thread_elements()[1],
                u[t][z].thread_elements()[0],u[t][z].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part<2){
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint row=(tile+t)*8+m;
            float4 z=(s[t][part][lane]+s[t][part][lane+32])+(s[t][part][lane+64]+s[t][part][lane+96]);
            float2 val=z.xy*float(scale[row]);
            if(Pair)val=val/(1.f+exp(-val))*(z.zw*float(other[row]));
            uint token=n+part*8;
            y[token*rows+row]=val.x;y[(token+1)*rows+row]=val.y;
        }
    }
    if(group+grid<count)threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("mma_strideG8v1")]] kernel void persistenttile8<true,2,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,uint,ushort,ushort);
template [[host_name("mma_strideD8v1")]] kernel void persistenttile8<false,2,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,uint,ushort,ushort);
template [[host_name("mma_strideG16v1")]] kernel void persistenttile16<true,3,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,uint,ushort,ushort);
template [[host_name("mma_strideD16v1")]] kernel void persistenttile16<false,2,1>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,uint,ushort,ushort);
// === end r75/Persistent.metal ===

template<bool Pair,uint Tiles,int W,uint Groups>
kernel void bank8(constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint Mode=0;
    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];
    float2 reg=lut[lane].xy;
    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=base+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h],x+off*8,8,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,8);
                    v[h].thread_elements()[0]=x[pos];
                    v[h].thread_elements()[1]=x[pos+8];
                }else{
                    float2 z=((device const float2*)x)[blockIndex<W>(off+m,n,8)/2];
                    v[h].thread_elements()[0]=z.x;
                    v[h].thread_elements()[1]=z.y;
                }
            }
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                float4 ga=Mode==2 ? float4(simd_shuffle(reg,ushort(c&15)),simd_shuffle(reg,ushort(c>>4))) : lut[c];
                float4 ua=0.f;
                if(Pair)ua=Mode==2 ? float4(simd_shuffle(reg,ushort(d&15)),simd_shuffle(reg,ushort(d>>4))) : lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[Tiles][1][64];
    #pragma unroll
    for(uint t=0;t<Tiles;t++){
        #pragma unroll
        for(uint j=0;j<1;j++){
            float4 a=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
                            u[t].thread_elements()[0],u[t].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                #pragma unroll
                for(uint j=0;j<1;j++){
                    float4 a=tmp[t][j][lane]+tmp[t][j][32+lane];
                    uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_bankG8v2")]] kernel void bank8<true,2,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_bankG8v4")]] kernel void bank8<true,2,1,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_bankD8v2")]] kernel void bank8<false,2,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_bankD8v4")]] kernel void bank8<false,2,1,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template<bool Pair,uint T,int W,uint Groups>
kernel void bank16(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2][2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=k+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h][0],x+off*16,W==2?8:16,ulong2(0),W==2);
                    simdgroup_load(v[h][1],x+off*16+(W==2?64:8),W==2?8:16,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,16);
                    v[h][0].thread_elements()[0]=x[pos];
                    v[h][0].thread_elements()[1]=x[pos+8];
                    v[h][1].thread_elements()[0]=x[pos+64];
                    v[h][1].thread_elements()[1]=x[pos+72];
                }else{
                    uint pos=blockIndex<W>(off+m,n,16);
                    float4 z;
                    if(W==6)z=((device const float4*)x)[pos/4];
                    else z=float4(((device const float2*)x)[pos/2],
                        ((device const float2*)x)[blockIndex<W>(off+m,n+8,16)/2]);
                    v[h][0].thread_elements()[0]=z.x;
                    v[h][0].thread_elements()[1]=z.y;
                    v[h][1].thread_elements()[0]=z.z;
                    v[h][1].thread_elements()[1]=z.w;
                }
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                float4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:float4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[T][2][64];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint j=0;j<2;j++){
            float4 a=float4(g[t][j].thread_elements()[0],g[t][j].thread_elements()[1],
                            u[t][j].thread_elements()[0],u[t][j].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<T;t++){
                #pragma unroll
                for(uint j=0;j<2;j++){
                    float4 a=tmp[t][j][lane]+tmp[t][j][32+lane];
                    uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_bankG16v2")]] kernel void bank16<true,3,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_bankG16v4")]] kernel void bank16<true,3,1,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_bankD16v2")]] kernel void bank16<false,2,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_bankD16v4")]] kernel void bank16<false,2,1,4>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template<bool Pair,uint Groups>
kernel void foldBank(constant Params& p [[buffer(0)]],device const float* data [[buffer(1)]],
    device const half* scale [[buffer(2)]],device const half* other [[buffer(3)]],
    device float* y [[buffer(4)]],uint2 pos [[thread_position_in_grid]]){
    constexpr uint rows=Pair?19968:6656;
    uint idx=pos.y*(rows/2)+pos.x;
    uint step=rows*(p.n/2);
    uint row=idx%rows,token=2*(idx/rows);
    float2 a;
    if(Pair){
        device const float4* q=(device const float4*)data;
        float4 v=q[idx]+q[idx+step];
        if(Groups==4)v+=(q[idx+step*2]+q[idx+step*3]);
        a=v.xy*float(scale[row]);
        a=a/(1.f+exp(-a))*(v.zw*float(other[row]));
    }else{
        device const float2* q=(device const float2*)data;
        a=q[idx]+q[idx+step];
        if(Groups==4)a+=(q[idx+step*2]+q[idx+step*3]);
        a*=float(scale[row]);
    }
    y[token*rows+row]=a.x;
    y[(token+1)*rows+row]=a.y;
}
#define BF(N,B,G) template [[host_name(N)]] kernel void foldBank<B,G>(constant Params&,device const float*,device const half*,device const half*,device float*,uint2);
BF("foldBankG2",true,2)
BF("foldBankG4",true,4)
BF("foldBankD2",false,2)
BF("foldBankD4",false,4)
#undef BF
// === end r77/Bank.metal ===

// One thread per adjacent token pair. Each value keeps R64 reduction order.
template<uint B>
kernel void inlineGate(constant Params& p [[buffer(0)]],device const float4* a [[buffer(1)]],
    device float* out [[buffer(2)]],device const half* s [[buffer(3)]],
    device const half* u [[buffer(4)]],uint2 pos [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]){
    constexpr uint R=19968;
    uint off=pos.y*R+pos.x,step=R*(p.n/2);
    float4 z=a[off]+a[off+step];
    if(B==4)z+=a[off+step*2]+a[off+step*3];
    float2 v=z.xy*float(s[pos.x]);
    v=v/(1.f+exp(-v))*(z.zw*float(u[pos.x]));
    for(ushort k=1;k<32;k*=2){
        float2 t=simd_shuffle_xor(v,k);
        v=(lane&k)?t-v:v+t;
    }
    uint i=blockIndex<1>(pos.x,pos.y*2,p.n);
    out[i]=v.x*0.17677669529663687f;
    out[i+8]=v.y*0.17677669529663687f;
}
template<uint B>
kernel void inlineDown(constant Params& p [[buffer(0)]],device const float2* a [[buffer(1)]],
    device const ushort* w [[buffer(2)]],device const float* res [[buffer(3)]],
    device float* out [[buffer(4)]],device const half* s [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    constexpr uint R=6656;
    uint base=pos.y*R,step=R*(p.n/2);
    float values[26];
    float v=0.f;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint c=tid+256*j,i=(pos.y/2)*R+c;
        float2 z=a[i]+a[i+step];
        if(B==4)z+=a[i+step*2]+a[i+step*3];
        float h=z[pos.y&1]*float(s[c]);
        values[j]=h;
        v=fma(h,h,v);
    }
    v=simd_sum(v);
    if(!lane)sums[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float total=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(total/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint c=tid+256*j;
        // Mirror the original ad_rms sequence, including statement boundaries.
        float h=values[j]*factor;
        h*=1.f+bf(w[c]);
        h+=res[base+c];
        out[base+c]=h;
    }
}
#define IG(N,B) template [[host_name(N)]] kernel void inlineGate<B>(constant Params&,device const float4*,device float*,device const half*,device const half*,uint2,ushort);
#define IDN(N,B) template [[host_name(N)]] kernel void inlineDown<B>(constant Params&,device const float2*,device const ushort*,device const float*,device float*,device const half*,uint2,uint,ushort,ushort);
IG("foldInGate2",2)
IG("foldInGate4",4)
IDN("foldInDown2",2)
IDN("foldInDown4",4)
#undef IG
#undef IDN

// === end r79/Inline.metal ===

kernel void mma_englishHead(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* out [[buffer(5)]],device const uint* map [[buffer(6)]],
    uint tid [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    uint m=(lane/4&4)+((lane/2)%4);
    uint n=(lane/4&2)*2+(lane%2)*2;
    uint row=(tid/32)*8+m;
    uint stride=p.cols;
    simdgroup_float8x8 acc(0.f);
    for(uint base=0;base<stride;base+=64) {
        uint first=map[row]*stride+base;
        float s=bf(scale[first/64]),b=bf(bias[first/64]);
        #pragma unroll
        for(uint j=0;j<8;j++) {
            simdgroup_float8x8 a,v;
            uint i=(first+8*j+n)/2;
            float2 raw=float2(codes[i]);
            float2 w=fma(raw,float2(s),float2(b));
            a.thread_elements()[0]=w.x;
            a.thread_elements()[1]=w.y;
            uint pos=n*stride+base+j*8+m;
            v.thread_elements()[0]=n<p.n ? x[pos] : 0.f;
            v.thread_elements()[1]=n+1<p.n ? x[pos+stride] : 0.f;
            simdgroup_multiply_accumulate(acc,a,v,acc);
        }
    }
    for(uint j=0;j<2;j++) if(n+j<p.n) {
        float v=acc.thread_elements()[j];
        out[(n+j)*202048+map[row]]=(p.flags&1) ? 20.f*tanh(v*0.19611613513818404f/20.f) : v;
    }
}
kernel void englishTop(
    constant Params& p [[buffer(0)]],device const float* logits [[buffer(1)]],
    device const uint* stage [[buffer(2)]],device uint* out [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint strip=pos.x/32;
    uint first=p.flags?0:strip*1024, last=p.flags?p.window*16:first+1024;
    uint off=p.flags?pos.y*16:(pos.y*p.window+strip)*16;
    float ceiling=INFINITY;
    uint previous=0;
    for(uint rank=0;rank<16;rank++){
        float best=-INFINITY;
        uint idx=0xffffffffu;
        for(uint i=first+lane;i<last;i+=32) {
            uint token=p.flags?stage[pos.y*p.window*16+i]:stage[i];
            if(token>=202048) continue;
            float score=logits[pos.y*202048+token];
            if((score<ceiling || (score==ceiling && token>previous)) &&
               (score>best || (score==best && token<idx))) {
                best=score;idx=token;
            }
        }
        ceiling=simd_max(best);
        previous=simd_min(best==ceiling ? idx : 0xffffffffu);
        if(!lane) out[off+rank]=previous;
    }
}

// === end r80/English.metal ===

// Match the original single-token dot reduction by reversing lane placement
// for the two adjacent ushort pairs that make a float4 input vector.
kernel void singlePacked(constant Params& p [[buffer(0)]],
    device const float* x [[buffer(1)]],device const uint* words [[buffer(2)]],
    device const uint* order [[buffer(3)]],device const ushort* unused [[buffer(4)]],
    device float* y [[buffer(5)]],uint2 pos [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]){
    uint row=pos.x/32,m=row%8;
    uint source=(m/4)*16+(m%4)*2+(lane%2)*8;
    float acc=0;
    for(uint col=lane*4;col<p.cols;col+=128){
        uint slot=(row/8)*(p.cols/64)+col/64;
        uint page=slot/4*544;
        uint meta=words[page+512+(slot%4)*8+m];
        uint i=page+slot%4*128+source*4+col%64/16;
        uint shift=(col%16/8)*16;
        uint v=((words[i]>>shift)&65535u)|(words[i+4]>>shift)<<16;
        float4 a=float4(as_type<uchar4>(v));
        float4 z=*((device const float4*)(x+col));
        acc+=dot(z,fma(a,float4(as_type<float>(meta<<16)),float4(as_type<float>(meta&0xffff0000u))));
    }
    float z=simd_sum(acc);
    if(!lane){
        if(p.flags&1)y[order[row]]=20.f*tanh(z*0.19611613513818404f/20.f);
        else y[row]=z;
    }
}

template<uint P,uint T,bool Tail,bool Head>
kernel void laneQ8(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const uint* order [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=(Tail && n>=p.n)?0.f:x[pos];v0.thread_elements()[1]=(Tail && n+1>=p.n)?0.f:x[pos+stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(Head)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint strideY=Head?202048:p.rows;
        uint logical=row+8*t;
        uint base=n*strideY+(Head?order[logical]:logical);
        if(!Tail || n<p.n)y[base]=z.x;
        if(!Tail || n+1<p.n)y[base+strideY]=z.y;
    }
}

template [[host_name("mma_nativeQ8v0")]] kernel void laneQ8<8,2,false,false>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_nativeH8v0")]] kernel void laneQ8<1,2,false,true>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_nativeQ8v1")]] kernel void laneQ8<1,2,true,false>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_nativeH8v1")]] kernel void laneQ8<1,2,true,true>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template<uint P,uint T,bool Tail,bool Head>
kernel void laneQ16(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const uint* order [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0,v1;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=x[pos+stride];
            v1.thread_elements()[0]=(Tail && n+8>=p.n)?0.f:x[pos+8*stride];v1.thread_elements()[1]=(Tail && n+9>=p.n)?0.f:x[pos+9*stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(Head)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint strideY=Head?202048:p.rows;
        uint logical=row+8*t;
        uint base=n*strideY+(Head?order[logical]:logical);
        y[base]=z.x;y[base+strideY]=z.y;
        if(!Tail || n+8<p.n)y[base+8*strideY]=z.z;
        if(!Tail || n+9<p.n)y[base+9*strideY]=z.w;
    }
}

template [[host_name("mma_nativeQ16v0")]] kernel void laneQ16<8,2,false,false>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_nativeH16v0")]] kernel void laneQ16<1,4,false,true>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_nativeQ16v1")]] kernel void laneQ16<8,2,true,false>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_nativeH16v1")]] kernel void laneQ16<1,4,true,true>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
// === end r101/Unified.metal ===

// Normalize all 32 Q heads and 2 K heads. Optionally store the exact
// transactional KV rows in the same dispatch. Never writes the live ring.
kernel void joinedNorm(constant Params& p [[buffer(0)]],device float* q [[buffer(1)]],
    device float* k [[buffer(2)]],device const float* v [[buffer(3)]],
    device float* staged [[buffer(4)]],constant uint4* route [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]){
    uint h=pos.x/32;
    if(h>=34)return;
    bool query=h<32;
    device float* x=query?q:k;
    uint i=pos.y*(query?4096:256)+(query?h:h-32)*128+lane;
    float4 z=float4(x[i],x[i+32],x[i+64],x[i+96]);
    z*=rsqrt(simd_sum(dot(z,z))/128.f+1e-5f)*(query?3.87f:1.f);
    if(p.window!=0){
        uint t=(p.flags&1)?route[pos.y].x:pos.y;
        float2 angle=float(t+p.base)*pow(float2(500000.f),-float2(lane,lane+32)/64.f);
        float2 c=cos(angle),sn=sin(angle);
        z=float4(z.xy*c-z.zw*sn,z.zw*c+z.xy*sn);
    }
    x[i]=z.x;x[i+32]=z.y;x[i+64]=z.z;x[i+96]=z.w;
    if(!query && (p.flags&2)){
        uint dst=i+pos.y*256;
        #pragma unroll
        for(uint j=0;j<4;j++){
            staged[dst+j*32]=z[j];
            staged[dst+j*32+256]=v[i+j*32];
        }
    }
}

kernel void mma_join8(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device float* dstQ [[buffer(3)]],
    device float* dstK [[buffer(4)]],device float* dstV [[buffer(5)]],device float* dstG [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8,T=2;
    constexpr bool Tail=false;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=(Tail && n>=p.n)?0.f:x[pos];v0.thread_elements()[1]=(Tail && n+1>=p.n)?0.f:x[pos+stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        uint r=row+8*t;
        device float* y=r<4096?dstQ:r<4352?dstK:r<4608?dstV:dstG;
        uint start=r<4096?0:r<4352?4096:r<4608?4352:4608;
        uint strideY=r<4096||r>=4608?4096:256;
        uint base=n*strideY+(r-start);
        if(!Tail || n<p.n)y[base]=z.x;
        if(!Tail || n+1<p.n)y[base+strideY]=z.y;
    }
}


kernel void mma_join16(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device float* dstQ [[buffer(3)]],
    device float* dstK [[buffer(4)]],device float* dstV [[buffer(5)]],device float* dstG [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8,T=2;
    constexpr bool Tail=false;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0,v1;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=x[pos+stride];
            v1.thread_elements()[0]=(Tail && n+8>=p.n)?0.f:x[pos+8*stride];v1.thread_elements()[1]=(Tail && n+9>=p.n)?0.f:x[pos+9*stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        uint r=row+8*t;
        device float* y=r<4096?dstQ:r<4352?dstK:r<4608?dstV:dstG;
        uint start=r<4096?0:r<4352?4096:r<4608?4352:4608;
        uint strideY=r<4096||r>=4608?4096:256;
        uint base=n*strideY+(r-start);
        y[base]=z.x;y[base+strideY]=z.y;
        if(!Tail || n+8<p.n)y[base+8*strideY]=z.z;
        if(!Tail || n+9<p.n)y[base+9*strideY]=z.w;
    }
}

// === end r106/Joined.metal ===

template<uint W>
kernel void afterLayer(constant Params& p [[buffer(0)]],device const float2* a [[buffer(1)]],
    device const ushort* w [[buffer(2)]],device const float* res [[buffer(3)]],
    device float* out [[buffer(4)]],device const half* s [[buffer(5)]],
    device const ushort* gain [[buffer(6)]], device float* ready [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    constexpr uint R=6656;
    uint base=pos.y*R,step=R*(p.n/2);
    float values[26];
    float v=0.f;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint c=tid+256*j,i=(pos.y/2)*R+c;
        float2 z=a[i]+a[i+step];

        float h=z[pos.y&1]*float(s[c]);
        if(W==4){
            device const float* b=(device const float*)a;
            uint t=i*2+(pos.y&1);
            h=(b[t]+b[t+step*2])*float(s[c]);
        }
        values[j]=h;
        v=fma(h,h,v);
    }
    v=simd_sum(v);
    if(!lane)sums[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float total=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(total/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v=0.f;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint c=tid+256*j;
        // Mirror the original ad_rms sequence, including statement boundaries.
        float h=values[j]*factor;
        h*=1.f+bf(w[c]);
        h+=res[base+c];
        out[base+c]=h;
        values[j]=h;
        v=fma(h,h,v);
    }
    v=simd_sum(v);
    if(!lane)sums[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float total=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(total/6656.f+1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint c=tid+256*j;
        float v2=values[j]*factor;
        v2*=1.f+bf(gain[c]);
        uint dst=W==2 ? blockIndex<1>(c,pos.y,p.n) : W==3 ? c*p.n+pos.y : base+c;
        ready[dst]=v2;
    }
}

template [[host_name("bridge1")]] kernel void afterLayer<1>(constant Params&,device const float2*,device const ushort*,device const float*,device float*,device const half*,device const ushort*,device float*,uint2,uint,ushort,ushort);
template [[host_name("bridge2")]] kernel void afterLayer<2>(constant Params&,device const float2*,device const ushort*,device const float*,device float*,device const half*,device const ushort*,device float*,uint2,uint,ushort,ushort);
template [[host_name("bridge3")]] kernel void afterLayer<3>(constant Params&,device const float2*,device const ushort*,device const float*,device float*,device const half*,device const ushort*,device float*,uint2,uint,ushort,ushort);
template [[host_name("bridge4")]] kernel void afterLayer<4>(constant Params&,device const float2*,device const ushort*,device const float*,device float*,device const half*,device const ushort*,device float*,uint2,uint,ushort,ushort);
kernel void mma_join8v2(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device float* dstQ [[buffer(3)]],
    device float* dstK [[buffer(4)]],device float* dstV [[buffer(5)]],device float* dstG [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8,T=2;
    constexpr bool Tail=false;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint c=k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=x[blockIndex<1>(c,n+0,8)];
            v0.thread_elements()[1]=x[blockIndex<1>(c,n+1,8)];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        uint r=row+8*t;
        device float* y=r<4096?dstQ:r<4352?dstK:r<4608?dstV:dstG;
        uint start=r<4096?0:r<4352?4096:r<4608?4352:4608;
        uint strideY=r<4096||r>=4608?4096:256;
        uint base=n*strideY+(r-start);
        if(!Tail || n<p.n)y[base]=z.x;
        if(!Tail || n+1<p.n)y[base+strideY]=z.y;
    }
}
kernel void mma_join8v3(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device float* dstQ [[buffer(3)]],
    device float* dstK [[buffer(4)]],device float* dstV [[buffer(5)]],device float* dstG [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8,T=2;
    constexpr bool Tail=false;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint c=k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=x[c*8+n+0];
            v0.thread_elements()[1]=x[c*8+n+1];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        uint r=row+8*t;
        device float* y=r<4096?dstQ:r<4352?dstK:r<4608?dstV:dstG;
        uint start=r<4096?0:r<4352?4096:r<4608?4352:4608;
        uint strideY=r<4096||r>=4608?4096:256;
        uint base=n*strideY+(r-start);
        if(!Tail || n<p.n)y[base]=z.x;
        if(!Tail || n+1<p.n)y[base+strideY]=z.y;
    }
}
kernel void mma_join16v2(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device float* dstQ [[buffer(3)]],
    device float* dstK [[buffer(4)]],device float* dstV [[buffer(5)]],device float* dstG [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8,T=2;
    constexpr bool Tail=false;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint c=k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=x[blockIndex<1>(c,n+0,16)];
            v0.thread_elements()[1]=x[blockIndex<1>(c,n+1,16)];
            simdgroup_float8x8 v1;
            v1.thread_elements()[0]=x[blockIndex<1>(c,n+8,16)];
            v1.thread_elements()[1]=x[blockIndex<1>(c,n+9,16)];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        uint r=row+8*t;
        device float* y=r<4096?dstQ:r<4352?dstK:r<4608?dstV:dstG;
        uint start=r<4096?0:r<4352?4096:r<4608?4352:4608;
        uint strideY=r<4096||r>=4608?4096:256;
        uint base=n*strideY+(r-start);
        y[base]=z.x;y[base+strideY]=z.y;
        if(!Tail || n+8<p.n)y[base+8*strideY]=z.z;
        if(!Tail || n+9<p.n)y[base+9*strideY]=z.w;
    }
}
kernel void mma_join16v3(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device float* dstQ [[buffer(3)]],
    device float* dstK [[buffer(4)]],device float* dstV [[buffer(5)]],device float* dstG [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8,T=2;
    constexpr bool Tail=false;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint c=k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=x[c*16+n+0];
            v0.thread_elements()[1]=x[c*16+n+1];
            simdgroup_float8x8 v1;
            v1.thread_elements()[0]=x[c*16+n+8];
            v1.thread_elements()[1]=x[c*16+n+9];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        uint r=row+8*t;
        device float* y=r<4096?dstQ:r<4352?dstK:r<4608?dstV:dstG;
        uint start=r<4096?0:r<4352?4096:r<4608?4352:4608;
        uint strideY=r<4096||r>=4608?4096:256;
        uint base=n*strideY+(r-start);
        y[base]=z.x;y[base+strideY]=z.y;
        if(!Tail || n+8<p.n)y[base+8*strideY]=z.z;
        if(!Tail || n+9<p.n)y[base+9*strideY]=z.w;
    }
}
// === end r107/Bridge.metal ===

// The non-causal draft receives an anchor and seven masked positions.
// Apply after the scaleless norm so that magnitude actually changes.
kernel void draftScale(constant Params& p [[buffer(0)]],
    device float* embedding [[buffer(1)]],uint2 pos [[thread_position_in_grid]]) {
    float strength=as_type<float>(pos.y==0 ? p.flags:p.reserved);
    embedding[pos.y*6656+pos.x]*=strength;
}
// === end r118/Scale.metal ===

kernel void prefillPair(constant Params& p [[buffer(0)]],device const float *a [[buffer(1)]],
 device const float *res [[buffer(2)]],device const ushort *g0 [[buffer(3)]],
 device const ushort *g1 [[buffer(4)]],device float *h [[buffer(5)]],device float *rot [[buffer(6)]],
 uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    uint offset=group.y*6656+tid;
    float u=0;
    for(uint j=0;j<26;j++){
        float v=a[offset+j*256];
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[26];u=0;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint i=offset+j*256;
        // Preserve the exact gain-add statement boundaries used by ad_rms.
        float v=a[i]*factor;
        v*=1.f+bf(g0[tid+j*256]);
        v+=res[i];
        h[i]=v;
        values[j]=v;
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        float v=(values[j]*factor)*(1.f+bf(g1[tid+j*256]));
        for(ushort k=1;k<32;k*=2){
            float w=simd_shuffle_xor(v,k);
            v=(lane&k)?w-v:v+w;
        }
        rot[blockIndex<1>(tid+j*256,group.y,p.n)]=v*0.17677669529663687f;
    }
}
// === end r126/Input.metal ===

// 4 consecutive 8x64 tiles per page. Store 4 sets of 32 lane vectors
// followed by 4 sets of 8 pairs of unmodified BF16 bit patterns.
kernel void draftPack(constant Params& p [[buffer(0)]],device const uchar *src [[buffer(1)]],
    device const ushort *scale [[buffer(2)]],device const ushort *bias [[buffer(3)]],
    device uint *dst [[buffer(4)]],uint gid [[thread_position_in_grid]]){
    uint lane=gid%32,slot=gid/32,tile=slot/(p.cols/64),k=slot%(p.cols/64);
    uint m=(lane/4&4)+((lane/2)%4),b=(lane/4&2)+lane%2;
    uint i=(8*tile+m)*(p.cols/2)+k*32+b;
    uint page=slot/4*288,sub=slot%4;
    uint2 w=uint2(0);
    #pragma unroll
    for(uint j=0;j<8;j++)w[j/4]|=uint(src[i+j*4])<<((j%4)*8);
    ((device uint2*)dst)[page/2+sub*32+lane]=w;
    if(lane<8){
        uint ig=(8*tile+lane)*(p.cols/64)+k;
        dst[page+256+sub*8+lane]=uint(scale[ig])|(uint(bias[ig])<<16);
    }
}
// Source-linear traversal, inverse lane formula. Only report error counts.
kernel void draftUnpackCheck(constant Params& p [[buffer(0)]],device const uchar *src [[buffer(1)]],
    device const ushort *scale [[buffer(2)]],device const ushort *bias [[buffer(3)]],
    device const uint *bank [[buffer(4)]],device atomic_uint *fail [[buffer(5)]],
    uint gid [[thread_position_in_grid]]){
    uint row=gid/(p.cols/16), col=gid%(p.cols/16)*8, m=row%8;
    uint page=(row/8*(p.cols/256)+col/128)*288,sub=(col/32)%4;
    bool wrong=false;
    #pragma unroll
    for(uint j=0;j<8;j++){
        uint b=col+j,lane=m/4*16+(b%4)/2*8+(m%4)*2+b%2;
        uint at=(page+sub*64)*4+lane*8+(b%32)/4;
        wrong|=((device const uchar*)bank)[at]!=src[gid*8+j];
    }
    if(col%32==0){
        uint ig=gid/4,z=bank[page+256+sub*8+m];
        wrong|=ushort(z)!=scale[ig] || ushort(z>>16)!=bias[ig];
    }
    if(wrong) atomic_fetch_add_explicit(fail,1u,memory_order_relaxed);
}

template<uint P,uint T>
kernel void laneDraftQ(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];
        uint2 packed[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*288,sub=slot%4;
            packed[t]=((device const uint2*)codes)[page/2+sub*32+lane];
            uint meta=((device const uint*)codes)[page+256+sub*8+m];
            sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=(P==1 && n==6) ? 0.f:x[pos+stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint z=packed[t][j/4]>>((j%4)*8);
                float2 raw=float2(z&15,(z>>4)&15);
                float2 w=fma(raw,sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(P==1)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint base=n*p.rows+row+8*t;
        y[base]=z.x;if(P!=1 || n<6)y[base+p.rows]=z.y;
    }
}
#define QT(N,P,T) template [[host_name(N)]] kernel void laneDraftQ<P,T>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
QT("mma_draftLane2",8,2)
QT("mma_draftLane4",8,4)
#undef QT
// === end r142/Packed.metal ===

template<bool Pair,uint T,int W,uint Groups>
kernel void stripsFF(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const float4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint physical [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint P=4/Groups;
    uint count=p.n/16, stripe=physical%count, index=physical/count;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2][2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=k+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h][0],x+off*16,W==2?8:16,ulong2(0),W==2);
                    simdgroup_load(v[h][1],x+off*16+(W==2?64:8),W==2?8:16,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n+stripe*16,p.n);
                    v[h][0].thread_elements()[0]=x[pos];
                    v[h][0].thread_elements()[1]=x[pos+8];
                    v[h][1].thread_elements()[0]=x[pos+64];
                    v[h][1].thread_elements()[1]=x[pos+72];
                }else{
                    uint pos=blockIndex<W>(off+m,n+stripe*16,p.n);
                    float4 z;
                    if(W==6)z=((device const float4*)x)[pos/4];
                    else z=float4(((device const float2*)x)[pos/2],
                        ((device const float2*)x)[blockIndex<W>(off+m,n+8,16)/2]);
                    v[h][0].thread_elements()[0]=z.x;
                    v[h][0].thread_elements()[1]=z.y;
                    v[h][1].thread_elements()[0]=z.z;
                    v[h][1].thread_elements()[1]=z.w;
                }
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                float4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:float4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_float8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[T][2][64];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint j=0;j<2;j++){
            float4 a=float4(g[t][j].thread_elements()[0],g[t][j].thread_elements()[1],
                            u[t][j].thread_elements()[0],u[t][j].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(p.n/2)+stripe*8+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<T;t++){
                #pragma unroll
                for(uint j=0;j<2;j++){
                    float4 a=tmp[t][j][lane]+tmp[t][j][32+lane];
                    uint off=(bank*(p.n/2)+stripe*8+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_stripsG")]] kernel void stripsFF<true,3,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template [[host_name("mma_stripsD")]] kernel void stripsFF<false,2,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const float4*,device float*,uint,ushort,ushort);
template<uint P,uint T,bool Tail,bool Head>
kernel void stripsQ8(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const uint* order [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint physical [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint count=p.n/16, group=physical/count;
    n+=(physical%count)*16;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0,v1;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=x[pos+stride];
            v1.thread_elements()[0]=(Tail && n+8>=p.n)?0.f:x[pos+8*stride];v1.thread_elements()[1]=(Tail && n+9>=p.n)?0.f:x[pos+9*stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(Head)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint strideY=Head?202048:p.rows;
        uint logical=row+8*t;
        uint base=n*strideY+(Head?order[logical]:logical);
        y[base]=z.x;y[base+strideY]=z.y;
        if(!Tail || n+8<p.n)y[base+8*strideY]=z.z;
        if(!Tail || n+9<p.n)y[base+9*strideY]=z.w;
    }
}
template [[host_name("mma_stripsQ")]] kernel void stripsQ8<8,2,false,false>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("mma_stripsH")]] kernel void stripsQ8<1,4,false,true>(constant Params&,device const float*,device const uchar2*,device const uint*,device const ushort*,device float*,uint,ushort,ushort);
kernel void mma_stripsJ(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device float* dstQ [[buffer(3)]],
    device float* dstK [[buffer(4)]],device float* dstV [[buffer(5)]],device float* dstG [[buffer(6)]],
    uint physical [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    constexpr uint P=8,T=2;
    constexpr bool Tail=false;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint count=p.n/16, group=physical/count;
    n+=(physical%count)*16;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];uint4 values[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*136;
            values[t]=((device const uint4*)codes)[page+(slot%4)*32+lane];
            {
                uint meta=((device const uint*)codes)[(page+128)*4+(slot%4)*8+m];
                sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
            }
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0,v1;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=x[pos+stride];
            v1.thread_elements()[0]=(Tail && n+8>=p.n)?0.f:x[pos+8*stride];v1.thread_elements()[1]=(Tail && n+9>=p.n)?0.f:x[pos+9*stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint v=values[t][j/2]>>((j&1)*16);
                float2 w=fma(float2(v&255,(v>>8)&255),sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        uint r=row+8*t;
        device float* y=r<4096?dstQ:r<4352?dstK:r<4608?dstV:dstG;
        uint start=r<4096?0:r<4352?4096:r<4608?4352:4608;
        uint strideY=r<4096||r>=4608?4096:256;
        uint base=n*strideY+(r-start);
        y[base]=z.x;y[base+strideY]=z.y;
        if(!Tail || n+8<p.n)y[base+8*strideY]=z.z;
        if(!Tail || n+9<p.n)y[base+9*strideY]=z.w;
    }
}
// === end r149/Combined.metal ===

// Group-local candidates are disjoint, so the global first 16 must occur
// among their first 16. Each entry stores the original FP32 score and token ID.
template<uint Items>
kernel void rankLocal(constant Params& p [[buffer(0)]],
    device const float *scores [[buffer(1)]],device const uint *map [[buffer(2)]],
    device uint2 *out [[buffer(3)]],uint2 pos [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    uint strip=pos.x/32;
    uint ids[Items]; float values[Items];
    #pragma unroll
    for(uint i=0;i<Items;i++){
        uint id=map[(strip*Items+i)*32+lane];
        ids[i]=id;
        values[i]=scores[pos.y*202048+id];
    }
    for(uint j=0;j<16;j++){
        float best=-INFINITY; uint token=0xffffffffu;
        #pragma unroll
        for(uint i=0;i<Items;i++){
            // Strict '>' is sufficient locally: the source map is ascending.
            if(values[i]>best){best=values[i];token=ids[i];}
        }
        float peak=simd_max(best);
        uint pick=simd_min(best==peak ? token:0xffffffffu);
        if(!lane)out[(pos.y*p.window+strip)*16+j]=uint2(as_type<uint>(peak),pick);
        #pragma unroll
        for(uint i=0;i<Items;i++)if(ids[i]==pick)values[i]=-INFINITY;
    }
}
#define LOCAL(N,S) template [[host_name(N)]] kernel void rankLocal<S>(constant Params&,device const float*,device const uint*,device uint2*,uint2,ushort);
LOCAL("rank128",4)
LOCAL("rank256",8)
LOCAL("rank512",16)
#undef LOCAL

template<bool Final,bool Shift>
kernel void mergeLists(constant Params& p [[buffer(0)]],
    device const uint2 *lists [[buffer(1)]],device uint *out [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    uint group=pos.x/32;
    uint sub=group*32+lane;
    uint base=(pos.y*p.window+sub)*16;
    uint cursor=0;
    uint2 empty=uint2(as_type<uint>(-INFINITY),0xffffffffu);
    uint2 top=sub<p.window?lists[base]:empty;
    uint2 more[15];
    if(Shift){
        #pragma unroll
        for(uint j=0;j<15;j++)more[j]=sub<p.window?lists[base+j+1]:empty;
    }
    for(uint j=0;j<16;j++){
        float v=as_type<float>(top.x);
        float peak=simd_max(v);
        uint pick=simd_min(v==peak?top.y:0xffffffffu);
        if(!lane){
            if(Final) out[pos.y*16+j]=pick;
            else ((device uint2*)out)[(pos.y*((p.window+31)/32)+group)*16+j]=uint2(as_type<uint>(peak),pick);
        }
        if(top.y==pick && j<15){
            if(Shift){
                top=more[0];
                #pragma unroll
                for(uint k=0;k<14;k++)more[k]=more[k+1];
            } else {
                cursor++;
                top=lists[base+cursor];
            }
        }
    }
}
#define MERGE(N,F,S) template [[host_name(N)]] kernel void mergeLists<F,S>(constant Params&,device const uint2*,device uint*,uint2,ushort);
MERGE("rankMerge0",false,false)
MERGE("rankMerge1",false,true)
MERGE("rankLast0",true,false)
MERGE("rankLast1",true,true)
#undef MERGE
// === end r166/Select.metal ===

template<uint P,uint T>
kernel void pairedDraft(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];
        uint2 packed[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*288,sub=slot%4;
            packed[t]=((device const uint2*)codes)[page/2+sub*32+lane];
            uint meta=((device const uint*)codes)[page+256+sub*8+m];
            sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0,v1;
            v1.thread_elements()[0]=x[pos+8*stride];v1.thread_elements()[1]=x[pos+9*stride];
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=(P==1 && n==6) ? 0.f:x[pos+stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint z=packed[t][j/4]>>((j%4)*8);
                float2 raw=float2(z&15,(z>>4)&15);
                float2 w=fma(raw,sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(P==1)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint base=n*p.rows+row+8*t;
        y[base]=z.x;y[base+p.rows]=z.y;
        y[base+8*p.rows]=z.z;y[base+9*p.rows]=z.w;
    }
}
#define QT(N,P,T) template [[host_name(N)]] kernel void pairedDraft<P,T>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
QT("mma_pairDraft1",8,1)
QT("mma_pairDraft2",8,2)
QT("mma_pairDraft4",8,4)
#undef QT
// === end r169/Wide.metal ===

template<bool Pair,uint Tiles,int W,uint Groups>
kernel void linear419_8_2(constant Params& p [[buffer(0)]], device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;

    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];

    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=base+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h],x+off*8,8,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,8);
                    v[h].thread_elements()[0]=x[pos];
                    v[h].thread_elements()[1]=x[pos+8];
                }else{
                    float2 z=((device const float2*)x)[blockIndex<W>(off+m,n,8)/2];
                    v[h].thread_elements()[0]=z.x;
                    v[h].thread_elements()[1]=z.y;
                }
            }
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                half4 ga=lut[c];
                half4 ua=0.h;
                if(Pair)ua=lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[Tiles][1][64];
    #pragma unroll
    for(uint t=0;t<Tiles;t++){
        #pragma unroll
        for(uint j=0;j<1;j++){
            float4 a=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
                            u[t].thread_elements()[0],u[t].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                #pragma unroll
                for(uint j=0;j<1;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_smallReadG8v2")]] kernel void linear419_8_2<true,2,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_smallReadD8v2")]] kernel void linear419_8_2<false,2,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template<bool Pair,uint T,int W,uint Groups>
kernel void linear419_16_2(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_float8x8 v[2][2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=k+j*16+8*h;
                if(W==2 || W==4) {
                    simdgroup_load(v[h][0],x+off*16,W==2?8:16,ulong2(0),W==2);
                    simdgroup_load(v[h][1],x+off*16+(W==2?64:8),W==2?8:16,ulong2(0),W==2);
                }else if(W==1){
                    uint pos=blockIndex<W>(off+m,n,16);
                    v[h][0].thread_elements()[0]=x[pos];
                    v[h][0].thread_elements()[1]=x[pos+8];
                    v[h][1].thread_elements()[0]=x[pos+64];
                    v[h][1].thread_elements()[1]=x[pos+72];
                }else{
                    uint pos=blockIndex<W>(off+m,n,16);
                    float4 z;
                    if(W==6)z=((device const float4*)x)[pos/4];
                    else z=float4(((device const float2*)x)[pos/2],
                        ((device const float2*)x)[blockIndex<W>(off+m,n+8,16)/2]);
                    v[h][0].thread_elements()[0]=z.x;
                    v[h][0].thread_elements()[1]=z.y;
                    v[h][1].thread_elements()[0]=z.z;
                    v[h][1].thread_elements()[1]=z.w;
                }
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                half4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:half4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[T][2][64];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint j=0;j<2;j++){
            float4 a=float4(g[t][j].thread_elements()[0],g[t][j].thread_elements()[1],
                            u[t][j].thread_elements()[0],u[t][j].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<T;t++){
                #pragma unroll
                for(uint j=0;j<2;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_smallReadG16v2")]] kernel void linear419_16_2<true,3,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_smallReadD16v2")]] kernel void linear419_16_2<false,2,1,2>(constant Params&,device const float*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
// === end r421/Bank.metal ===

template<bool Pair,uint Tiles,int W,uint Groups>
kernel void mixed427_2_8_2(constant Params& p [[buffer(0)]], device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;

    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];

    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 v[2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=base+j*16+8*h;
                {
                    uint pos=blockIndex<W>(off+m,n,8);
                    v[h].thread_elements()[0]=x[pos];
                    v[h].thread_elements()[1]=x[pos+8];
                }
            }
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                half4 ga=lut[c];
                half4 ua=0.h;
                if(Pair)ua=lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[Tiles][1][64];
    #pragma unroll
    for(uint t=0;t<Tiles;t++){
        #pragma unroll
        for(uint j=0;j<1;j++){
            float4 a=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
                            u[t].thread_elements()[0],u[t].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                #pragma unroll
                for(uint j=0;j<1;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_coefG8v2")]] kernel void mixed427_2_8_2<true,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_coefD8v2")]] kernel void mixed427_2_8_2<false,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template<bool Pair,uint T,int W,uint Groups>
kernel void mixed427_2_16_2(constant Params& p [[buffer(0)]],device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 v[2][2];
            #pragma unroll
            for(uint h=0;h<2;h++){
                uint off=k+j*16+8*h;
                {
                    uint pos=blockIndex<W>(off+m,n,16);
                    v[h][0].thread_elements()[0]=x[pos];
                    v[h][0].thread_elements()[1]=x[pos+8];
                    v[h][1].thread_elements()[0]=x[pos+64];
                    v[h][1].thread_elements()[1]=x[pos+72];
                }
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                half4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:half4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[T][2][64];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint j=0;j<2;j++){
            float4 a=float4(g[t][j].thread_elements()[0],g[t][j].thread_elements()[1],
                            u[t][j].thread_elements()[0],u[t][j].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<T;t++){
                #pragma unroll
                for(uint j=0;j<2;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_coefG16v2")]] kernel void mixed427_2_16_2<true,3,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_coefD16v2")]] kernel void mixed427_2_16_2<false,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
kernel void packedGate427(constant Params& p [[buffer(0)]],device const float *a [[buffer(1)]],
 device const float *res [[buffer(2)]],device const ushort *g0 [[buffer(3)]],
 device const ushort *g1 [[buffer(4)]],device float *h [[buffer(5)]],device half *rot [[buffer(6)]],
 uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    uint offset=group.y*6656+tid;
    float u=0;
    for(uint j=0;j<26;j++){
        float v=a[offset+j*256];
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[26];u=0;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint i=offset+j*256;
        float v=(a[i]*factor)*(1.f+bf(g0[tid+j*256]))+res[i];
        h[i]=v;
        values[j]=v;
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        float v=(values[j]*factor)*(1.f+bf(g1[tid+j*256]));
        for(ushort k=1;k<32;k*=2){
            float w=simd_shuffle_xor(v,k);
            v=(lane&k)?w-v:v+w;
        }
        rot[blockIndex<1>(tid+j*256,group.y,p.n)]=v*0.17677669529663687f;
    }
}

kernel void packedDown427(constant Params& p [[buffer(0)]],device const float4* a [[buffer(1)]],
    device half* out [[buffer(2)]],device const half* s [[buffer(3)]],
    device const half* u [[buffer(4)]],uint2 pos [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]){
    constexpr uint R=19968;
    uint off=pos.y*R+pos.x,step=R*(p.n/2);
    float4 z=a[off]+a[off+step];
    
    float2 v=z.xy*float(s[pos.x]);
    v=v/(1.f+exp(-v))*(z.zw*float(u[pos.x]));
    for(ushort k=1;k<32;k*=2){
        float2 t=simd_shuffle_xor(v,k);
        v=(lane&k)?t-v:v+t;
    }
    uint i=blockIndex<1>(pos.x,pos.y*2,p.n);
    out[i]=v.x*0.17677669529663687f;
    out[i+8]=v.y*0.17677669529663687f;
}

kernel void margin430(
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
    // All nonwinning strips contribute their original maximum.
    // Scan the winner's strip again, excluding the winner itself.
    uint offset=pos.y*202048;
    float second=-INFINITY;
    uint alt=0xffffffffu;
    if(!bad){
        for(uint j=lane;j<198;j+=32){
            uint i=ids[pos.y*198+j];
            if(i==winner)continue;
            float score=x[offset+i];
            if(score>second){second=score;alt=i;}
        }
        uint base=(winner/1024)*1024;
        for(uint i=base+lane;i<min(202048u,base+1024);i+=32){
            if(i==winner)continue;
            float score=x[offset+i];
            if(score>second || (score==second && i<alt)){second=score;alt=i;}
        }
    }
    float runner=simd_max(second);
    uint other=simd_min(second==runner?alt:0xffffffffu);
    if(!lane){
        out[pos.y]=bad?0xffffffffu:winner;
        out[p.n+pos.y]=other;
        out[2*p.n+pos.y]=as_type<uint>(mx-runner);
    }
}
// === end r433/Bank.metal ===

template<uint P,uint T>
kernel void validNarrow(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][1];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];
        uint2 packed[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*288,sub=slot%4;
            packed[t]=((device const uint2*)codes)[page/2+sub*32+lane];
            uint meta=((device const uint*)codes)[page+256+sub*8+m];
            sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0;
            v0.thread_elements()[0]=n<p.n?x[pos]:0.f;
            v0.thread_elements()[1]=n+1<p.n?x[pos+stride]:0.f;
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint z=packed[t][j/4]>>((j%4)*8);
                float2 raw=float2(z&15,(z>>4)&15);
                float2 w=fma(raw,sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
            }
        }
    }
    threadgroup float2 s[T][P*32];
    float2 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float2(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float2 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(P==1)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint base=n*p.rows+row+8*t;
        if(n<p.n)y[base]=z.x;
        if(n+1<p.n)y[base+p.rows]=z.y;
    }
}
template<uint P,uint T>
kernel void validWide(constant Params& p [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uchar2* codes [[buffer(2)]],device const ushort* scale [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],device float* y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]]){
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint row=group*T*8+m,stride=p.cols;
    simdgroup_float8x8 a[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++)a[t][0]=a[t][1]=simdgroup_float8x8(0.f);
    for(uint k=64*part;k<stride;k+=64*P){
        float2 sc[T],bi[T];
        uint2 packed[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint slot=(group*T+t)*(stride/64)+k/64;
            uint page=(slot/4)*288,sub=slot%4;
            packed[t]=((device const uint2*)codes)[page/2+sub*32+lane];
            uint meta=((device const uint*)codes)[page+256+sub*8+m];
            sc[t]=as_type<float>(meta<<16);bi[t]=as_type<float>(meta&0xffff0000u);
        }
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint pos=n*stride+k+j*8+m;
            simdgroup_float8x8 v0,v1;
            v1.thread_elements()[0]=n+8<p.n?x[pos+8*stride]:0.f;
            v1.thread_elements()[1]=n+9<p.n?x[pos+9*stride]:0.f;
            v0.thread_elements()[0]=x[pos];v0.thread_elements()[1]=(P==1 && n==6) ? 0.f:x[pos+stride];
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint z=packed[t][j/4]>>((j%4)*8);
                float2 raw=float2(z&15,(z>>4)&15);
                float2 w=fma(raw,sc[t],bi[t]);
                simdgroup_float8x8 q;
                q.thread_elements()[0]=w.x;q.thread_elements()[1]=w.y;
                simdgroup_multiply_accumulate(a[t][0],q,v0,a[t][0]);
                simdgroup_multiply_accumulate(a[t][1],q,v1,a[t][1]);
            }
        }
    }
    threadgroup float4 s[T][P*32];
    float4 out[T];
    #pragma unroll
    for(uint t=0;t<T;t++){
        out[t]=float4(a[t][0].thread_elements()[0],a[t][0].thread_elements()[1],
            a[t][1].thread_elements()[0],a[t][1].thread_elements()[1]);
        if(P>1)s[t][part*32+lane]=out[t];
    }
    if(P>1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part)return;
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        float4 z=out[t];
        #pragma unroll
        for(uint i=1;i<P;i++)z+=s[t][32*i+lane];
        if(P==1)z=20.f*tanh(z*0.19611613513818404f/20.f);
        uint base=n*p.rows+row+8*t;
        y[base]=z.x;y[base+p.rows]=z.y;
        if(n+8<p.n)y[base+8*p.rows]=z.z;
        if(n+9<p.n)y[base+9*p.rows]=z.w;
    }
}
template [[host_name("validNarrow222")]] kernel void validNarrow<8,2>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);
template [[host_name("validWide222")]] kernel void validWide<8,2>(constant Params&,device const float*,device const uchar2*,device const ushort*,device const ushort*,device float*,uint,ushort,ushort);

inline uint idx442v1(uint c,uint token,uint width){
    uint l=((c&4)*4)+((c&3)*2)+((token&4)*2)+((token>>1)&1);
    return (c/8)*8*width+l*(width/4)+(token/8)*2+(token&1);
}
template<bool Pair,uint Tiles,int W,uint Groups>
kernel void loaded4421_2_8_2(constant Params& p [[buffer(0)]], device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;

    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];

    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 v[2];
            half2 z0=((device const half2*)x)[((base/8+2*j+0)*32+lane)];
            v[0].thread_elements()[0]=z0[0];
            v[0].thread_elements()[1]=z0[1];
            half2 z1=((device const half2*)x)[((base/8+2*j+1)*32+lane)];
            v[1].thread_elements()[0]=z1[0];
            v[1].thread_elements()[1]=z1[1];
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                half4 ga=lut[c];
                half4 ua=0.h;
                if(Pair)ua=lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[Tiles][1][64];
    #pragma unroll
    for(uint t=0;t<Tiles;t++){
        #pragma unroll
        for(uint j=0;j<1;j++){
            float4 a=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
                            u[t].thread_elements()[0],u[t].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                #pragma unroll
                for(uint j=0;j<1;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_coef442G8v1")]] kernel void loaded4421_2_8_2<true,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_coef442D8v1")]] kernel void loaded4421_2_8_2<false,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template<bool Pair,uint T,int W,uint Groups>
kernel void loaded4421_2_16_2(constant Params& p [[buffer(0)]],device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 v[2][2];
            half4 z0=((device const half4*)x)[((k/8+2*j+0)*32+lane)];
            v[0][0].thread_elements()[0]=z0[0];
            v[0][0].thread_elements()[1]=z0[1];
            v[0][1].thread_elements()[0]=z0[2];
            v[0][1].thread_elements()[1]=z0[3];
            half4 z1=((device const half4*)x)[((k/8+2*j+1)*32+lane)];
            v[1][0].thread_elements()[0]=z1[0];
            v[1][0].thread_elements()[1]=z1[1];
            v[1][1].thread_elements()[0]=z1[2];
            v[1][1].thread_elements()[1]=z1[3];
            #pragma unroll
            for(uint t=0;t<T;t++){
                half4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:half4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[T][2][64];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint j=0;j<2;j++){
            float4 a=float4(g[t][j].thread_elements()[0],g[t][j].thread_elements()[1],
                            u[t][j].thread_elements()[0],u[t][j].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<T;t++){
                #pragma unroll
                for(uint j=0;j<2;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_coef442G16v1")]] kernel void loaded4421_2_16_2<true,3,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_coef442D16v1")]] kernel void loaded4421_2_16_2<false,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
kernel void packedGate442v1(constant Params& p [[buffer(0)]],device const float *a [[buffer(1)]],
 device const float *res [[buffer(2)]],device const ushort *g0 [[buffer(3)]],
 device const ushort *g1 [[buffer(4)]],device float *h [[buffer(5)]],device half *rot [[buffer(6)]],
 uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    uint offset=group.y*6656+tid;
    float u=0;
    for(uint j=0;j<26;j++){
        float v=a[offset+j*256];
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[26];u=0;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint i=offset+j*256;
        float v=(a[i]*factor)*(1.f+bf(g0[tid+j*256]))+res[i];
        h[i]=v;
        values[j]=v;
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        float v=(values[j]*factor)*(1.f+bf(g1[tid+j*256]));
        for(ushort k=1;k<32;k*=2){
            float w=simd_shuffle_xor(v,k);
            v=(lane&k)?w-v:v+w;
        }
        rot[idx442v1(tid+j*256,group.y,p.n)]=v*0.17677669529663687f;
    }
}

kernel void packedDown442v1(constant Params& p [[buffer(0)]],device const float4* a [[buffer(1)]],
    device half* out [[buffer(2)]],device const half* s [[buffer(3)]],
    device const half* u [[buffer(4)]],uint2 pos [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]){
    constexpr uint R=19968;
    uint off=pos.y*R+pos.x,step=R*(p.n/2);
    float4 z=a[off]+a[off+step];
    
    float2 v=z.xy*float(s[pos.x]);
    v=v/(1.f+exp(-v))*(z.zw*float(u[pos.x]));
    for(ushort k=1;k<32;k*=2){
        float2 t=simd_shuffle_xor(v,k);
        v=(lane&k)?t-v:v+t;
    }
    uint i=idx442v1(pos.x,pos.y*2,p.n);
    ((device half2*)out)[i/2]=half2(v*0.17677669529663687f);
}


inline uint idx442v2(uint c,uint token,uint width){
    uint l=((c&4)*4)+((c&3)*2)+((token&4)*2)+((token>>1)&1);
    return (c/16)*16*width+l*(width/2)+((c/8)%2)*(width/4)+(token/8)*2+(token&1);
}
template<bool Pair,uint Tiles,int W,uint Groups>
kernel void loaded4422_2_8_2(constant Params& p [[buffer(0)]], device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]], device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]], device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;

    uint tile=group*Tiles;
    simdgroup_float8x8 g[Tiles],u[Tiles];

    #pragma unroll
    for(uint t=0;t<Tiles;t++){g[t]=simdgroup_float8x8(0.f);u[t]=simdgroup_float8x8(0.f);}
    for(uint base=part*64;base<cols;base+=256) {
        uint a[Tiles],b[Tiles];
        #pragma unroll
        for(uint t=0;t<Tiles;t++){
            uint i=((tile+t)*(cols/64)+base/64)*32+lane;
            a[t]=codes[i];b[t]=Pair ? codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 v[2];
            half2 z0=((device const half2*)x)[((base/16+j)*64+lane*2+0)];
            v[0].thread_elements()[0]=z0[0];
            v[0].thread_elements()[1]=z0[1];
            half2 z1=((device const half2*)x)[((base/16+j)*64+lane*2+1)];
            v[1].thread_elements()[0]=z1[0];
            v[1].thread_elements()[1]=z1[1];
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                uint c=(a[t]>>(j*8))&255,d=(b[t]>>(j*8))&255;
                half4 ga=lut[c];
                half4 ua=0.h;
                if(Pair)ua=lut[d];
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h]; w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t],w,v[h],g[t]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t],w,v[h],u[t]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[Tiles][1][64];
    #pragma unroll
    for(uint t=0;t<Tiles;t++){
        #pragma unroll
        for(uint j=0;j<1;j++){
            float4 a=float4(g[t].thread_elements()[0],g[t].thread_elements()[1],
                            u[t].thread_elements()[0],u[t].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<Tiles;t++){
                #pragma unroll
                for(uint j=0;j<1;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(1*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_coef442G8v2")]] kernel void loaded4422_2_8_2<true,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_coef442D8v2")]] kernel void loaded4422_2_8_2<false,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template<bool Pair,uint T,int W,uint Groups>
kernel void loaded4422_2_16_2(constant Params& p [[buffer(0)]],device const half* x [[buffer(1)]],
    device const uint* codes [[buffer(2)]],device const half* scale [[buffer(3)]],
    device const half* other [[buffer(4)]],device const half4* lut [[buffer(5)]],
    device float* y [[buffer(6)]],uint index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint cols=Pair?6656:19968,rows=Pair?19968:6656;
    constexpr uint P=4/Groups;
    uint group=index/Groups,bank=index%Groups,part=bank*P+sg;
    uint m=(lane/4&4)+((lane/2)%4),n=(lane/4&2)*2+(lane%2)*2;
    uint tile=group*T;
    simdgroup_float8x8 g[T][2],u[T][2];
    #pragma unroll
    for(uint t=0;t<T;t++){
        g[t][0]=g[t][1]=simdgroup_float8x8(0.f);
        u[t][0]=u[t][1]=simdgroup_float8x8(0.f);
    }
    for(uint k=64*part;k<cols;k+=256){
        uint a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint i=((tile+t)*(cols/64)+k/64)*32+lane;
            a[t]=codes[i];b[t]=Pair?codes[i+8306688]:0;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 v[2][2];
            half4 z0=((device const half4*)x)[((k/16+j)*64+lane*2+0)];
            v[0][0].thread_elements()[0]=z0[0];
            v[0][0].thread_elements()[1]=z0[1];
            v[0][1].thread_elements()[0]=z0[2];
            v[0][1].thread_elements()[1]=z0[3];
            half4 z1=((device const half4*)x)[((k/16+j)*64+lane*2+1)];
            v[1][0].thread_elements()[0]=z1[0];
            v[1][0].thread_elements()[1]=z1[1];
            v[1][1].thread_elements()[0]=z1[2];
            v[1][1].thread_elements()[1]=z1[3];
            #pragma unroll
            for(uint t=0;t<T;t++){
                half4 ga=lut[(a[t]>>(j*8))&255],ua=Pair?lut[(b[t]>>(j*8))&255]:half4(0);
                #pragma unroll
                for(uint h=0;h<2;h++){
                    simdgroup_half8x8 w;
                    w.thread_elements()[0]=ga[2*h];w.thread_elements()[1]=ga[2*h+1];
                    simdgroup_multiply_accumulate(g[t][0],w,v[h][0],g[t][0]);
                    simdgroup_multiply_accumulate(g[t][1],w,v[h][1],g[t][1]);
                    if(Pair){
                        w.thread_elements()[0]=ua[2*h];w.thread_elements()[1]=ua[2*h+1];
                        simdgroup_multiply_accumulate(u[t][0],w,v[h][0],u[t][0]);
                        simdgroup_multiply_accumulate(u[t][1],w,v[h][1],u[t][1]);
                    }
                }
            }
        }
    }
    threadgroup float4 tmp[T][2][64];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint j=0;j<2;j++){
            float4 a=float4(g[t][j].thread_elements()[0],g[t][j].thread_elements()[1],
                            u[t][j].thread_elements()[0],u[t][j].thread_elements()[1]);
            if(P==2) tmp[t][j][sg*32+lane]=a;
            else{
                uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                if(Pair)((device float4*)y)[off]=a;
                else ((device float2*)y)[off]=a.xy;
            }
        }
    }
    if(P==2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            #pragma unroll
            for(uint t=0;t<T;t++){
                #pragma unroll
                for(uint j=0;j<2;j++){
                    float4 a=(tmp[t][j][lane]+tmp[t][j][32+lane])*.25761067867279053f;
                    uint off=(bank*(2*4)+n/2+4*j)*rows+(tile+t)*8+m;
                    if(Pair)((device float4*)y)[off]=a;
                    else ((device float2*)y)[off]=a.xy;
                }
            }
        }
    }
}
template [[host_name("mma_coef442G16v2")]] kernel void loaded4422_2_16_2<true,3,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
template [[host_name("mma_coef442D16v2")]] kernel void loaded4422_2_16_2<false,2,1,2>(constant Params&,device const half*,device const uint*,device const half*,device const half*,device const half4*,device float*,uint,ushort,ushort);
kernel void packedGate442v2(constant Params& p [[buffer(0)]],device const float *a [[buffer(1)]],
 device const float *res [[buffer(2)]],device const ushort *g0 [[buffer(3)]],
 device const ushort *g1 [[buffer(4)]],device float *h [[buffer(5)]],device half *rot [[buffer(6)]],
 uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float sums[8],factor;
    uint offset=group.y*6656+tid;
    float u=0;
    for(uint j=0;j<26;j++){
        float v=a[offset+j*256];
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[26];u=0;
    #pragma unroll
    for(uint j=0;j<26;j++){
        uint i=offset+j*256;
        float v=(a[i]*factor)*(1.f+bf(g0[tid+j*256]))+res[i];
        h[i]=v;
        values[j]=v;
        u=fma(v,v,u);
    }
    u=simd_sum(u);
    if(!lane)sums[sg]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float norm=simd_sum(lane<8?sums[lane]:0.f);
        if(!lane)factor=rsqrt(norm/6656.f+1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<26;j++){
        float v=(values[j]*factor)*(1.f+bf(g1[tid+j*256]));
        for(ushort k=1;k<32;k*=2){
            float w=simd_shuffle_xor(v,k);
            v=(lane&k)?w-v:v+w;
        }
        rot[idx442v2(tid+j*256,group.y,p.n)]=v*0.17677669529663687f;
    }
}

kernel void packedDown442v2(constant Params& p [[buffer(0)]],device const float4* a [[buffer(1)]],
    device half* out [[buffer(2)]],device const half* s [[buffer(3)]],
    device const half* u [[buffer(4)]],uint2 pos [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]){
    constexpr uint R=19968;
    uint off=pos.y*R+pos.x,step=R*(p.n/2);
    float4 z=a[off]+a[off+step];
    
    float2 v=z.xy*float(s[pos.x]);
    v=v/(1.f+exp(-v))*(z.zw*float(u[pos.x]));
    for(ushort k=1;k<32;k*=2){
        float2 t=simd_shuffle_xor(v,k);
        v=(lane&k)?t-v:v+t;
    }
    uint i=idx442v2(pos.x,pos.y*2,p.n);
    ((device half2*)out)[i/2]=half2(v*0.17677669529663687f);
}

// === end r444/Bank.metal ===
