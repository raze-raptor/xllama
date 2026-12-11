// ggml backend d3d12 (segment, #753): FLASH_ATTN_EXT for one query token
// (decode), split-KV ("flash decoding"). F16 K/V read in place from a
// host-visible buffer, F32 Q and output.
// pass 0: group (head, chunk of 256 cells). Thread j scores cell j (K row read
//   16 bytes at a time, Q in groupshared), then the chunk's max m, sum l and
//   unnormalised P*V o[D] go to the partials buffer (u0).
// pass 1: group = head; thread d merges the chunks of dim d into Y (u0).
// Root signature: b0 constants, t0 K (raw), u0 partials | Y, u1 staged block
// (raw: uint params[16], Q heads packed, mask halves) | partials, u2 V (raw).

#define NUM_THREADS 256

cbuffer Params : register(b0) {
    uint D;        // head size, 32..256, power of two
    uint n_kv;
    uint gqa;      // query heads per KV head
    uint y_stride; // floats between output heads
    uint pass;     // 0 chunks, 1 merge
    uint nchunk;
    uint pad0, pad1;
};

ByteAddressBuffer K : register(t0);
RWByteAddressBuffer O : register(u0);
RWByteAddressBuffer S : register(u1);
RWByteAddressBuffer V : register(u2);
groupshared float qs[256];
groupshared float ps[NUM_THREADS];
groupshared float red[NUM_THREADS];

float hv(uint off) { const uint w = V.Load(off & ~3u); return f16tof32((off & 2u) ? (w >> 16) : (w & 0xffffu)); }

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    const uint head = gid.x;
    const uint pstride = (2 + D) * 4; // bytes per partial
    if (pass == 1) {
        if (tid >= D) return;
        float M = -3.402823466e+38f;
        for (uint c = 0; c < nchunk; ++c) M = max(M, asfloat(S.Load((head * nchunk + c) * pstride)));
        float L = 0.0f, acc = 0.0f;
        for (uint c2 = 0; c2 < nchunk; ++c2) {
            const uint b = (head * nchunk + c2) * pstride;
            const float m = asfloat(S.Load(b));
            const float f = m > -3.0e+38f ? exp(m - M) : 0.0f;
            L += asfloat(S.Load(b + 4)) * f;
            acc += asfloat(S.Load(b + 8 + tid * 4)) * f;
        }
        O.Store((head * y_stride + tid) * 4, asuint(L > 0.0f ? acc / L : 0.0f));
        return;
    }
    const uint chunk = gid.y;
    const uint k_nb1 = S.Load(0), k_nb2 = S.Load(4), v_nb1 = S.Load(8), v_nb2 = S.Load(12);
    const float scale = asfloat(S.Load(16));
    const uint m_off = S.Load(20);
    const uint kvh = head / gqa;
    if (tid < D) qs[tid] = asfloat(S.Load(64 + (head * D + tid) * 4));
    GroupMemoryBarrierWithGroupSync();
    const uint j = chunk * NUM_THREADS + tid;
    float s = -3.402823466e+38f;
    if (j < n_kv) {
        const uint kb = kvh * k_nb2 + j * k_nb1;
        float dot = 0.0f;
        for (uint d = 0; d < D; d += 8) {
            const uint4 w = K.Load4(kb + d * 2);
            dot += qs[d + 0] * f16tof32(w.x & 0xffffu) + qs[d + 1] * f16tof32(w.x >> 16) +
                   qs[d + 2] * f16tof32(w.y & 0xffffu) + qs[d + 3] * f16tof32(w.y >> 16) +
                   qs[d + 4] * f16tof32(w.z & 0xffffu) + qs[d + 5] * f16tof32(w.z >> 16) +
                   qs[d + 6] * f16tof32(w.w & 0xffffu) + qs[d + 7] * f16tof32(w.w >> 16);
        }
        const uint mw = S.Load(m_off + ((j * 2) & ~3u));
        s = dot * scale + f16tof32(((j * 2) & 2u) ? (mw >> 16) : (mw & 0xffffu));
    }
    red[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint w1 = NUM_THREADS / 2; w1 > 0; w1 >>= 1) {
        if (tid < w1) red[tid] = max(red[tid], red[tid + w1]);
        GroupMemoryBarrierWithGroupSync();
    }
    const float m = red[0];
    GroupMemoryBarrierWithGroupSync();
    const float p = (j < n_kv && m > -3.0e+38f) ? exp(s - m) : 0.0f;
    ps[tid] = p;
    red[tid] = p;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint w2 = NUM_THREADS / 2; w2 > 0; w2 >>= 1) {
        if (tid < w2) red[tid] += red[tid + w2];
        GroupMemoryBarrierWithGroupSync();
    }
    const float l = red[0];
    // P * V over this chunk: thread t owns dim t % D, cells t / D, + parts, ...
    const uint d0 = tid % D, part = tid / D, parts = NUM_THREADS / D;
    const uint cells = min(NUM_THREADS, n_kv - chunk * NUM_THREADS);
    float o = 0.0f;
    for (uint c = part; c < cells; c += parts)
        o += ps[c] * hv(kvh * v_nb2 + (chunk * NUM_THREADS + c) * v_nb1 + d0 * 2);
    GroupMemoryBarrierWithGroupSync();
    red[tid] = o;
    GroupMemoryBarrierWithGroupSync();
    const uint pb = (head * nchunk + chunk) * pstride;
    if (part == 0) {
        float t = 0.0f;
        for (uint q = 0; q < parts; ++q) t += red[q * D + d0];
        O.Store(pb + 8 + d0 * 4, asuint(t));
    }
    if (tid == 0) { O.Store(pb, asuint(m)); O.Store(pb + 4, asuint(l)); }
}
