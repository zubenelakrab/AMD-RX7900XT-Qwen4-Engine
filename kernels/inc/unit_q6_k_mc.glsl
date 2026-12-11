// Q6_K multi-column decode-once unit decoder (bit-identical per column to unit_q6_k.glsl).
#include "wbuf.glsl"
uint ld4(W16 w, uint byte) { return uint(w.v[byte >> 1]) | (uint(w.v[(byte >> 1) + 1u]) << 16); }
void unit_dots(uint64_t ra, uint u) {
    uint sb = u >> 4, t = u & 15u, n = t >> 3, l0 = (t & 7u) * 4u;
    W16 w = W16(ra + uint64_t(210u * sb));
    uint qa = ld4(w, 64u * n + l0), qb = ld4(w, 64u * n + 32u + l0), qh = ld4(w, 128u + 32u * n + l0);
    uint is = l0 >> 4;
    uint s01 = ld4(w, 192u + 8u * n), s23 = ld4(w, 196u + 8u * n);
    uint scw[2] = uint[2](s01, s23);
    float d = unpackHalf2x16(uint(w.v[104])).x;
    uint e0 = (256u * sb + 128u * n + l0) >> 2;
    float r[NCOL];
    [[unroll]] for (uint c = 0u; c < NCOL; c++) r[c] = 0.0;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uint sidx = is + 2u * k;
        float s = float(bitfieldExtract(int(scw[sidx >> 2]), int(8u * (sidx & 3u)), 8));
        uint ql = (k & 1u) == 0u ? qa : qb;
        uint sh = (k >> 1) * 4u;
        vec4 q;
        [[unroll]] for (uint i = 0u; i < 4u; i++)
            q[i] = float(int(((ql >> (8u * i + sh)) & 15u) | (((qh >> (8u * i + 2u * k)) & 3u) << 4)) - 32);
        [[unroll]] for (uint c = 0u; c < NCOL; c++)
            r[c] += s * dot(q, x4c(c, e0 + 8u * k));
    }
    [[unroll]] for (uint c = 0u; c < NCOL; c++) ud[c] = d * r[c];
}
