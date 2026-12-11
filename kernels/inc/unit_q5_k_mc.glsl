// Q5_K multi-column decode-once unit decoder (bit-identical per column to unit_q5_k.glsl).
#include "wbuf.glsl"
#include "kquant.glsl"
void unit_dots(uint64_t ra, uint u) {
    uint sb = u >> 2, P = u & 3u;
    W128 w = W128(ra + uint64_t(176u * sb));
    uvec4 h = w.v[0];
    vec2 dm = unpackHalf2x16(h.x);
    uint sc[3] = uint[3](h.y, h.z, h.w);
    uvec4 qh0 = w.v[1], qh1 = w.v[2], q0 = w.v[3u + 2u * P], q1 = w.v[4u + 2u * P];
    uint qd[8] = uint[8](q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
    uint hd[8] = uint[8](qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w);
    uvec2 sm1 = scale_min_k4(2u * P, sc), sm2 = scale_min_k4(2u * P + 1u, sc);
    uint e0 = (256u * sb + 64u * P) >> 2;
    uint bl = 2u * P, bh = 2u * P + 1u;
    float s1[NCOL], s2[NCOL], x1[NCOL], x2[NCOL];
    [[unroll]] for (uint c = 0u; c < NCOL; c++) { s1[c] = 0.0; s2[c] = 0.0; x1[c] = 0.0; x2[c] = 0.0; }
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        vec4 lo, hi;
        [[unroll]] for (uint b = 0u; b < 4u; b++) {
            lo[b] = float(((qd[i] >> (8u * b)) & 15u) | (((hd[i] >> (8u * b + bl)) & 1u) << 4));
            hi[b] = float(((qd[i] >> (8u * b + 4u)) & 15u) | (((hd[i] >> (8u * b + bh)) & 1u) << 4));
        }
        [[unroll]] for (uint c = 0u; c < NCOL; c++) {
            vec4 xl = x4c(c, e0 + i), xh = x4c(c, e0 + 8u + i);
            s1[c] += dot(lo, xl);
            s2[c] += dot(hi, xh);
            x1[c] += dot(vec4(1.0), xl);
            x2[c] += dot(vec4(1.0), xh);
        }
    }
    float fsm1x = float(sm1.x), fsm2x = float(sm2.x), fsm1y = float(sm1.y), fsm2y = float(sm2.y);
    [[unroll]] for (uint c = 0u; c < NCOL; c++)
        ud[c] = dm.x * (fsm1x * s1[c] + fsm2x * s2[c]) - dm.y * (fsm1y * x1[c] + fsm2y * x2[c]);
}
