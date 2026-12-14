#include <metal_stdlib>
using namespace metal;

// The four target taps are contiguous token matrices, not interleaved.
kernel void ds_mix(device const float4 *a [[buffer(0)]], device const float4 *b [[buffer(1)]],
                   device const float4 *c [[buffer(2)]], device const float4 *d [[buffer(3)]],
                   device const float *w [[buffer(4)]], device float4 *out [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    out[i] = a[i]*w[0] + b[i]*w[1] + c[i]*w[2] + d[i]*w[3];
}

// One warp per head. NeoX pairs the two halves of a 128-channel head.
kernel void ds_rope(device float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                    constant uint &pos [[buffer(2)]], constant uint &heads [[buffer(3)]],
                    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint j = 2*lane;
    device float *p = x + (g.y*heads + g.x)*128;
    float2 a = float2(p[j],p[j+1]), b = float2(p[j+64],p[j+65]);
    float inv = rsqrt(simd_sum(dot(a,a)+dot(b,b))/128.f + 1e-6f);
    a *= inv*float2(w[j],w[j+1]);
    b *= inv*float2(w[j+64],w[j+65]);
    float2 theta = float(pos+g.y)*exp(float2(j,j+1)*(-log(1000000.f)/64.f));
    float2 u = a*cos(theta)-b*sin(theta), v = b*cos(theta)+a*sin(theta);
    p[j]=u.x; p[j+1]=u.y; p[j+64]=v.x; p[j+65]=v.y;
}

// All noise queries see the same context window and the entire draft block.
// No relative bias, causal mask, or sink from the target attention applies.
kernel void ds_attention(device const float4 *q [[buffer(0)]], device const float4 *k [[buffer(1)]],
                         device const float4 *v [[buffer(2)]], device float4 *out [[buffer(3)]],
                         constant uint &begin [[buffer(4)]], constant uint &end [[buffer(5)]],
                         uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i = (g.y*24+g.x)*32+lane;
    float4 query=q[i], acc=0;
    float peak=-INFINITY, sum=0;
    for (uint t=begin; t<end; ++t) {
        uint j = (t*8+g.x/3)*32+lane;
        float score=simd_sum(dot(query,k[j]))*0.088388347648f;
        float next=max(peak,score);
        float old=t==begin ? 0.f : exp(peak-next), weight=exp(score-next);
        acc=old*acc+weight*v[j];
        sum=old*sum+weight;
        peak=next;
    }
    out[i]=acc/sum;
}

kernel void ds_swiglu(device float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    gate[i] = up[i]*gate[i]/(1.f+exp(-gate[i]));
}

inline float ds_bf(ushort x) { return as_type<float>(uint(x)<<16); }

// Joint input: recurrent state, previous token embedding, normalized
// draft hidden state, and the last committed target context mix.
kernel void ds_joint(device const uint *ids [[buffer(0)]], device const ushort *w1 [[buffer(1)]],
                     device const float *hidden [[buffer(2)]], device const float *ctx [[buffer(3)]],
                     device float *x [[buffer(4)]], constant uint &step [[buffer(5)]],
                     constant uint &anchor [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i < 256) {
        if (!step) x[i]=0.f;
        uint prev=step ? ids[step-1] : anchor;
        x[256+i]=ds_bf(w1[min(prev,200057u)*256+i]);
    }
    x[512+i]=hidden[(step+1)*2304+i];
    x[2816+i]=ctx[i];
}

kernel void ds_update(device const float *z [[buffer(0)]], device const float *bias [[buffer(1)]],
                      device float *x [[buffer(2)]], device float *markov [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    float gate = 1.f/(1.f+exp(-z[i]-bias[i]));
    float cand = tanh(z[i+256]+bias[i+256]);
    x[i] = cand+gate*(x[i]-cand);
    markov[i]=tanh(z[i+512]+bias[i+512]);
}

kernel void ds_logits(device const ushort4 *w2 [[buffer(0)]], device const float *bias [[buffer(1)]],
                      device const float4 *markov [[buffer(2)]], device const float *base [[buffer(3)]],
                      device float *out [[buffer(4)]], constant uint &step [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float dotp=0.f;
    for (uint j=lane; j<64; j+=32) {
        float4 v=as_type<float4>(uint4(w2[row*64+j])<<16);
        dotp+=dot(v,markov[j]);
    }
    float val=simd_sum(dotp);
    if (lane==0) out[row]=30.f*tanh((base[step*200058+row]+val+bias[row])/30.f);
}
