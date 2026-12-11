// ggml backend d3d12 (segment, #753): SET_ROWS F32 -> F16 (the KV cache write),
//   Y[idx[r]][2p..2p+1] = f16(X[r][2p..2p+1]).
// Two elements per thread, so each thread owns one 32-bit word of Y.
// SV_GroupID.y is the source row. Root signature: b0 constants, u0 Y (raw),
// u1 X (f32 rows), u2 row ids (uint, staged).

#define NUM_THREADS 256

cbuffer Params : register(b0) {
    uint pairs;    // ne0 / 2
    uint x_stride; // floats between source rows
    uint y_nb1;    // bytes between destination rows
    uint pad0, pad1, pad2, pad3, pad4;
};

RWByteAddressBuffer Y : register(u0);
RWStructuredBuffer<float> X : register(u1);
RWStructuredBuffer<uint> I : register(u2);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    const uint p = gid.x * NUM_THREADS + tid;
    if (p >= pairs)
        return;
    const uint xb = gid.y * x_stride + 2 * p;
    const uint lo = f32tof16(X[xb]) & 0xffffu;
    const uint hi = f32tof16(X[xb + 1]) & 0xffffu;
    Y.Store(I[gid.y] * y_nb1 + p * 4, lo | (hi << 16));
}
