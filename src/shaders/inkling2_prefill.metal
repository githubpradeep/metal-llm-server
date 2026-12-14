// Compacted expert tiles, following llama.cpp's MIT-licensed mul_mm_id_map0
// (ggml-metal/kernels/mul_mm.metal). The indexed GEMMs share this map.
kernel void ink2_prefill_map(
    device const int *ids [[buffer(0)]],
    device uint *entries [[buffer(1)]],
    device uint *tiles [[buffer(2)]],
    constant uint &tokens [[buffer(3)]],
    uint expert [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[N_EXPERT];
    threadgroup uint offsets[N_EXPERT];
    uint count = 0;
    for (uint i = 0; i < tokens * N_TOPK; ++i)
        count += ids[i] == int(expert);
    counts[expert] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert == 0) {
        uint offset = 0, tile = 0;
        for (uint e = 0; e < N_EXPERT; ++e) {
            offsets[e] = offset;
            for (uint i = 0; i < counts[e]; i += 32) {
                tiles[1 + 3 * tile] = e;
                tiles[2 + 3 * tile] = offset + i;
                tiles[3 + 3 * tile] = min(32u, counts[e] - i);
                ++tile;
            }
            offset += counts[e];
        }
        tiles[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint entry = offsets[expert];
    for (uint i = 0; i < tokens * N_TOPK; ++i)
        if (ids[i] == int(expert)) entries[entry++] = i;
}

kernel void ink2_prefill_conv(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *dyn [[buffer(2)]],
    device float *state [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint &ch [[buffer(5)]],
    constant uint &offset [[buffer(6)]],
    constant uint &heads [[buffer(7)]],
    constant float &scale [[buffer(8)]],
    constant uint &tokens [[buffer(9)]],
    constant uint &commit [[buffer(10)]],
    uint2 index [[thread_position_in_grid]])
{
    const uint c = index.x, t = index.y;
    if (c >= ch) return;
    device float *history = state + (offset + c) * 3;
    if (commit) {
        // This mode is dispatched separately, after every reader has finished.
        float tail[3];
        for (uint i = 0; i < 3; ++i)
            tail[i] = tokens + i < 3 ? history[tokens + i] : x[(tokens + i - 3) * ch + c];
        for (uint i = 0; i < 3; ++i) history[i] = tail[i];
        return;
    }
    float v[4];
    for (uint i = 0; i < 4; ++i)
        v[i] = t + i < 3 ? history[t + i] : x[(t + i - 3) * ch + c];
    device const float *tap = w + c * 4;
    float sum = tap[0] * v[0] + tap[1] * v[1] + tap[2] * v[2] + tap[3] * v[3];
    if (heads) {
        device const float *dt = dyn + (t * heads + c * heads / ch) * 4;
        for (uint i = 0; i < 4; ++i) sum += dt[3 - i] * v[i];
    }
    out[t * ch + c] = (v[3] + sum) * scale;
}

// Each prefill SIMD group walks one KV head once for all three query
// heads. Decode uses one group per query head to keep enough work in flight.
// The new rows are staged in their cache representation until all queries
// finish, since a later ring write can overwrite an earlier query's history.
template <uint Heads, uint Splits>
kernel void ink2_causal(
    device const float *q [[buffer(0)]],
    device const float *old_k [[buffer(1)]],
    device const float *old_v [[buffer(2)]],
    device const float *new_k [[buffer(3)]],
    device const float *new_v [[buffer(4)]],
    device const float *table [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant uint &pos0 [[buffer(7)]],
    constant uint &cap [[buffer(8)]],
    constant uint &window [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = (tg.x / Splits) * Heads, token = tg.y, pos = pos0 + token;
    const uint qoff = (token * N_HEAD + head) * HEAD_DIM + lane * 4;
    const uint koff = (head / (N_HEAD / N_HEAD_KV)) * HEAD_DIM + lane * 4;
    float4 query[Heads], acc[Heads];
    float max_score[Heads], denominator[Heads];
    for (uint h = 0; h < Heads; ++h) {
        query[h] = *(device const float4 *)(q + qoff + h * HEAD_DIM);
        acc[h] = 0.0f;
        max_score[h] = -INFINITY;
        denominator[h] = 0.0f;
    }
    device const float *bias = table + (token * N_HEAD + head) * (EXTENT + 1);
    const uint start = window && pos + 1 > window ? pos + 1 - window : 0;
    const uint span = (pos + 1 - start + Splits - 1) / Splits;
    const uint begin = start + (tg.x % Splits) * span;
    const uint end = min(pos + 1, begin + span);
    for (uint p = begin; p < end; ++p) {
        bool staged = p >= pos0;
        uint row = staged ? p - pos0 : (window ? p % cap : p);
        uint offset = row * KV_DIM + koff;
        float4 key = float4(*(device const float4 *)((staged ? new_k : old_k) + offset));
        float4 value = float4(*(device const float4 *)((staged ? new_v : old_v) + offset));
        for (uint h = 0; h < Heads; ++h) {
            float score = simd_sum(dot(query[h], key)) * kAttnScale
                        + bias[h * (EXTENT + 1) + min(pos - p, uint(EXTENT))];
            float next_max = max(max_score[h], score);
            float old_weight = max_score[h] == -INFINITY ? 0.0f : exp(max_score[h] - next_max);
            float weight = exp(score - next_max);
            denominator[h] = denominator[h] * old_weight + weight;
            acc[h] = acc[h] * old_weight + value * weight;
            max_score[h] = next_max;
        }
    }
    // Verification uses the decode merge with (token, head) flattened.
    // Store raw partials; only the merge may add the sink.
    if (Splits > 1) {
        device float *dst = out + ((token*N_HEAD + head)*Splits + tg.x%Splits) * (4 + HEAD_DIM);
        if (lane == 0) { dst[0] = max_score[0]; dst[1] = denominator[0]; }
        *(device float4 *)(dst + 4 + lane*4) = acc[0];
        return;
    }
    // Apply the sink after accumulating KV, as in the decode kernel.
    for (uint h = 0; h < Heads; ++h) {
        float with_sink = max(max_score[h], 0.0f);
        float kv_weight = exp(max_score[h] - with_sink);
        denominator[h] = denominator[h] * kv_weight + exp(-with_sink);
        *(device float4 *)(out + qoff + h * HEAD_DIM) = (acc[h] * kv_weight) / denominator[h];
    }
}

template [[host_name("ink2_prefill_attn")]] kernel decltype(ink2_causal<1,1>) ink2_causal<1,1>;
template [[host_name("ink2_prefill_gqa")]] kernel decltype(ink2_causal<3,1>) ink2_causal<3,1>;
template [[host_name("ink2_verify_split")]] kernel decltype(ink2_causal<1,8>) ink2_causal<1,8>;

kernel void ink2_prefill_commit_kv(
    device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
    device float *cache_k [[buffer(2)]], device float *cache_v [[buffer(3)]],
    constant uint &pos [[buffer(4)]], constant uint &cap [[buffer(5)]],
    constant uint &tokens [[buffer(6)]], constant uint &ring [[buffer(7)]],
    uint2 index [[thread_position_in_grid]])
{
    if (index.y + cap < tokens) return; // only the newest write for a ring row
    uint row = ring ? (pos + index.y) % cap : pos + index.y;
    cache_k[row * KV_DIM + index.x] = k[index.y * KV_DIM + index.x];
    cache_v[row * KV_DIM + index.x] = v[index.y * KV_DIM + index.x];
}

kernel void ink2_prefill_residual(
    device float *cur [[buffer(0)]], device const float *out [[buffer(1)]],
    device float *blocks [[buffer(2)]], constant uint &push [[buffer(3)]],
    uint2 i [[thread_position_in_grid]])
{
    if (i.x >= N_EMBD) return;
    uint row = i.y * N_EMBD + i.x;
    if (push < 4) {
        blocks[(i.y * 4 + push) * N_EMBD + i.x] = cur[row];
        cur[row] = out[row];
    } else {
        cur[row] += out[row];
    }
}

kernel void ink2_prefill_bank(
    device const float *blocks [[buffer(0)]], device float *bank [[buffer(1)]],
    uint2 i [[thread_position_in_grid]])
{
    if (i.x < N_EMBD)
        bank[i.y * N_EMBD + i.x] = blocks[(i.y * 4 + 2) * N_EMBD + i.x];
}

kernel void ink2_prefill_clip(
    device float *q [[buffer(0)]], device const float *q_scale [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    device float *stage_k [[buffer(4)]], device float *stage_v [[buffer(5)]],
    device float *r [[buffer(6)]], device const float *r_scale [[buffer(7)]],
    constant uint &pos [[buffer(8)]], constant float &floor_pos [[buffer(9)]],
    constant float &alpha [[buffer(10)]], constant float &eps [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint h = tg.x, t = tg.y;
    if (h < N_HEAD) {
        uint i = (t * N_HEAD + h) * HEAD_DIM + lane * 4;
        float4 x = *(device float4 *)(q + i) *
                   *(device const float4 *)(q_scale + h * HEAD_DIM + lane * 4);
        float tau = 1.0f + alpha * log(max(1.0f, float(pos + t + 1) / floor_pos));
        float f = kQkClip / max(sqrt(simd_sum(dot(x, x))), kQkClip) * tau;
        *(device float4 *)(q + i) = x * f;
        uint j = (t * N_HEAD + h) * N_REL + lane * 2;
        float2 rel = 0.0f;
        if (lane < N_REL / 2)
            rel = *(device float2 *)(r + j) * *(device const float2 *)(r_scale + h * N_REL + lane * 2);
        float rf = kRelClip / max(sqrt(simd_sum(dot(rel, rel))), kRelClip) * tau;
        if (lane < N_REL / 2) *(device float2 *)(r + j) = rel * rf;
    } else {
        uint i = (t * N_HEAD_KV + h - N_HEAD) * HEAD_DIM + lane * 4;
        float4 key = *(device const float4 *)(k + i);
        float4 value = *(device const float4 *)(v + i);
        float kf = kQkClip / max(sqrt(simd_sum(dot(key, key))), kQkClip);
        float vf = rsqrt(simd_sum(dot(value, value)) / float(HEAD_DIM) + eps);
        *(device float4 *)(stage_k + i) = key * kf;
        *(device float4 *)(stage_v + i) = value * vf;
    }
}

kernel void ink2_prefill_control_input(
    device const float *cur [[buffer(0)]], device const float *msg [[buffer(1)]],
    device float *joined [[buffer(2)]],
    constant uint &stride [[buffer(3)]], constant uint &channel [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    cur += t * stride;
    msg += (t * 4 + channel) * N_EMBD;
    joined += t * 2 * N_EMBD;
    threadgroup float sums[8];
    float ss = 0;
    for (uint i = tid; i < N_EMBD; i += 256) ss += cur[i] * cur[i] + msg[i] * msg[i];
    ss = simd_sum(ss);
    if (lane == 0) sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < 8; ++i) total += sums[i];
    float inv = rsqrt(total / (2 * N_EMBD) + RMS_EPS);
    for (uint i = tid; i < N_EMBD; i += 256) {
        joined[i] = cur[i] * inv;
        joined[N_EMBD + i] = msg[i] * inv;
    }
}

kernel void ink2_prefill_control_output(
    device const float *cur [[buffer(0)]], device const float *msg [[buffer(1)]],
    device const float *gain [[buffer(2)]], device const float *forget [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint &stride [[buffer(5)]], constant uint &channel [[buffer(6)]],
    constant uint &offset [[buffer(7)]],
    uint2 i [[thread_position_in_grid]])
{
    if (i.x >= N_EMBD) return;
    uint row = i.y * N_EMBD + i.x;
    out[row] = cur[i.y * stride + offset + i.x] * (1.0f - tanh(forget[row]))
             + msg[(i.y * 4 + channel) * N_EMBD + i.x] * tanh(gain[row]);
}

kernel void ink2_prefill_router(
    device const float *scores [[buffer(0)]], device const float *bias [[buffer(1)]],
    device int *ids [[buffer(2)]], device float *weights [[buffer(3)]],
    constant float &scale [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]], uint e [[thread_index_in_threadgroup]])
{
    threadgroup float sig[N_EXPERT], sel[N_EXPERT];
    sig[e] = 1.0f / (1.0f + exp(-scores[t * N_EXPERT + e]));
    sel[e] = sig[e] + bias[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e != 0) return;
    float total = 0;
    for (uint slot = 0; slot < N_TOPK; ++slot) {
        uint best = 0;
        for (uint j = 1; j < N_EXPERT; ++j)
            if (sel[j] > sel[best]) best = j;
        ids[t * N_TOPK + slot] = int(best);
        weights[t * N_TOPK + slot] = sig[best];
        total += sig[best];
        sel[best] = -INFINITY;
    }
    float factor = scale / (total + 1e-20f);
    for (uint slot = 0; slot < N_TOPK; ++slot)
        weights[t * N_TOPK + slot] *= factor;
}
