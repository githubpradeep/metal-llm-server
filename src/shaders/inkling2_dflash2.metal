// DFlash 2 draft kernels for Inkling 2 Mini.
#include <metal_stdlib>
using namespace metal;

constant uint H = 2304;
constant uint GROUPS = 144;
constant uint PROJECTED = 576;
constant uint RANK = 256;
constant uint TOPK_THREADS = 1024;

static inline uint coeff_index(uint t, uint c, uint tap, uint side) {
    return t * PROJECTED + c / 16 + GROUPS * (tap + 2 * side);
}

// Interleave target features and optionally normalize each target layer with
// its own fc_norm column. One threadgroup handles one (token, target layer).
kernel void df2_features(device const float *tap0 [[buffer(0)]],
                         device const float *tap1 [[buffer(1)]],
                         device const float *tap2 [[buffer(2)]],
                         device const float *tap3 [[buffer(3)]],
                         device const float *norm [[buffer(4)]],
                         device float *out [[buffer(5)]],
                         constant uint &normalize [[buffer(6)]],
                         constant float &eps [[buffer(7)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    device const float *inputs[4] = {tap0, tap1, tap2, tap3};
    device const float *x = inputs[group.y] + group.x * H;
    device float *y = out + (group.x * 4 + group.y) * H;
    threadgroup float partial[8];
    threadgroup float inverse[1];
    float sum = 0.0f;
    if (normalize != 0) {
        for (uint i = tid; i < H; i += 256) sum += x[i] * x[i];
        const float total = simd_sum(sum);
        if (lane == 0) partial[simdgroup] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float value = 0.0f;
            for (uint i = 0; i < 8; ++i) value += partial[i];
            inverse[0] = rsqrt(value / H + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < H; i += 256) {
        y[i] = normalize != 0 ? x[i] * inverse[0] * norm[group.y * H + i] : x[i];
    }
}

kernel void df2_scale(device float *x [[buffer(0)]],
                      constant uint &n [[buffer(1)]],
                      constant float &scale [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] *= scale;
}

// Causal two-tap convolution inside one independent noise block.
kernel void df2_conv(device const float *x [[buffer(0)]],
                     device const float *dynamic [[buffer(1)]],
                     device const float *base [[buffer(2)]],
                     device float *out [[buffer(3)]],
                     constant uint &n_tok [[buffer(4)]],
                     constant uint &side [[buffer(5)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    const uint t = group.y;
    const uint c = group.x * 128 + lane;
    if (t >= n_tok || c >= H) return;
    float sum = 0.0f;
    for (uint tap = 0; tap < 2 && tap <= t; ++tap) {
        const float w = dynamic[coeff_index(t, c, tap, side)] + base[c + H * (tap + 2 * side)];
        sum += w * x[(t - tap) * H + c];
    }
    out[t * H + c] = sum;
}

static inline float q8_at(device const uchar *w, uint row, uint col) {
    device const uchar *p = w + (size_t)row * (RANK / 32) * 34 + (col / 32) * 34;
    return (float)*(device const half *)p * (float)*(device const char *)(p + 2 + col % 32);
}

// score[j,k] = successor[k] . (predecessor[j] * gate) + unary[k].
kernel void df2_selector(device const uchar *successor [[buffer(0)]],
                         device const uchar *predecessor [[buffer(1)]],
                         device const uint *candidates [[buffer(2)]],
                         device const float *unary [[buffer(3)]],
                         device const float *gate [[buffer(4)]],
                         device const uint *previous [[buffer(5)]],
                         device float *scores [[buffer(6)]],
                         constant uint &pos [[buffer(7)]],
                         constant uint &n_previous [[buffer(8)]],
                         constant uint &top_k [[buffer(9)]],
                         constant float &softcap [[buffer(10)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup float conditions[2 * RANK];
    for (uint j = simdgroup; j < n_previous; j += 2) {
        threadgroup float *condition = conditions + simdgroup * RANK;
        const uint id = previous[pos * top_k + j];
        for (uint r = lane; r < RANK; r += 32) {
            condition[r] = q8_at(predecessor, id, r) * gate[pos * RANK + r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float partial[16] = {};
        for (uint r = lane; r < RANK; r += 32) {
            for (uint k = 0; k < top_k; ++k) {
                partial[k] += q8_at(successor, candidates[pos * top_k + k], r) * condition[r];
            }
        }
        for (uint k = 0; k < top_k; ++k) {
            float score = simd_sum(partial[k]) + unary[pos * top_k + k];
            if (softcap > 0.0f) score = softcap * tanh(score / softcap);
            if (lane == 0) scores[(pos * top_k + j) * top_k + k] = score;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Weighted per-head RMS norm and NeoX RoPE for a row-major token matrix.
kernel void df2_rope(device float *x [[buffer(0)]],
                     device const float *weight [[buffer(1)]],
                     constant uint &pos0 [[buffer(2)]],
                     constant uint &heads [[buffer(3)]],
                     constant float &freq_base [[buffer(4)]],
                     constant float &eps [[buffer(5)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint j = 2 * lane;
    device float *p = x + (group.y * heads + group.x) * 128;
    float2 a = float2(p[j], p[j + 1]);
    float2 b = float2(p[j + 64], p[j + 65]);
    const float inv = rsqrt(simd_sum(dot(a, a) + dot(b, b)) / 128.0f + eps);
    a *= inv * float2(weight[j], weight[j + 1]);
    b *= inv * float2(weight[j + 64], weight[j + 65]);
    const float2 theta = float2(pos0 + group.y) * exp(float2(j, j + 1) * (-log(freq_base) / 64.0f));
    const float2 c = cos(theta);
    const float2 s = sin(theta);
    p[j] = a.x * c.x - b.x * s.x;
    p[j + 1] = a.y * c.y - b.y * s.y;
    p[j + 64] = b.x * c.x + a.x * s.x;
    p[j + 65] = b.y * c.y + a.y * s.y;
}

// Non-causal attention over the injected prefix and the complete noise block.
kernel void df2_attention(device const float4 *q [[buffer(0)]],
                          device const float4 *k [[buffer(1)]],
                          device const float4 *v [[buffer(2)]],
                          device float4 *out [[buffer(3)]],
                          constant uint &pos0 [[buffer(4)]],
                          constant uint &end [[buffer(5)]],
                          constant uint &window [[buffer(6)]],
                          constant float &kq_scale [[buffer(7)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint token = group.y;
    const uint head = group.x;
    const uint qi = (token * 32 + head) * 32 + lane;
    const float4 query = q[qi];
    float4 acc = 0.0f;
    float peak = -INFINITY;
    float sum = 0.0f;
    const uint begin = window > 0 ? (pos0 + token + 1 > window ? pos0 + token + 1 - window : 0) : 0;
    for (uint t = begin; t < end; ++t) {
        const uint ki = (t * 8 + head / 4) * 32 + lane;
        const float score = simd_sum(dot(query, k[ki])) * kq_scale;
        const float next_peak = max(peak, score);
        const float old_weight = t == begin ? 0.0f : exp(peak - next_peak);
        const float new_weight = exp(score - next_peak);
        acc = old_weight * acc + new_weight * v[ki];
        sum = old_weight * sum + new_weight;
        peak = next_peak;
    }
    out[qi] = acc / sum;
}

kernel void df2_swiglu(device float *gate [[buffer(0)]],
                       device const float *up [[buffer(1)]],
                       constant uint &n [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float x = gate[i];
    gate[i] = up[i] * x / (1.0f + exp(-x));
}

// Select the sixteen largest logits after the output transforms.
kernel void df2_topk(device float *logits [[buffer(0)]],
                     device uint *ids [[buffer(1)]],
                     device float *values [[buffer(2)]],
                     constant uint &vocab [[buffer(3)]],
                     constant uint &top_k [[buffer(4)]],
                     uint pos [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint threads [[threads_per_threadgroup]]) {
    threadgroup float best[TOPK_THREADS];
    threadgroup uint best_id[TOPK_THREADS];
    device float *row = logits + (size_t)pos * vocab;
    for (uint pass = 0; pass < top_k; ++pass) {
        float value = -INFINITY;
        uint id = 0;
        for (uint i = tid; i < vocab; i += threads) {
            const float x = row[i];
            if (x > value) {
                value = x;
                id = i;
            }
        }
        best[tid] = value;
        best_id[tid] = id;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float maximum = -INFINITY;
            uint selected = 0;
            for (uint i = 0; i < threads; ++i) {
                if (best[i] > maximum || (best[i] == maximum && best_id[i] < selected)) {
                    maximum = best[i];
                    selected = best_id[i];
                }
            }
            ids[pos * top_k + pass] = selected;
            values[pos * top_k + pass] = maximum;
            row[selected] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
