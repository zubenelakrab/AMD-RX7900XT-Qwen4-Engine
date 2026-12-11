// IQ4_XS multi-column decode-once unit decoder (bit-identical per column to unit_iq4_xs.glsl).
#include "wbuf.glsl"
const float KV[16] = float[16](-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.);
void unit_dots(uint64_t ra, uint u) {
    uint sb = u >> 4, t = u & 15u, ib = t >> 1, j0 = (t & 1u) * 8u;
    W32 w = W32(ra + uint64_t(136u * sb));
    uint h = w.v[0], sl = w.v[1];
    uint qi = (8u + 16u * ib + j0) >> 2;
    uint qa = w.v[qi], qb = w.v[qi + 1u];
    uint ls = ((sl >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((h >> (16u + 2u * ib)) & 3u) << 4);
    float dl = unpackHalf2x16(h).x * float(int(ls) - 32);
    uint e0 = (256u * sb + 32u * ib + j0) >> 2;
    vec4 lo0, lo1, hi0, hi1;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        lo0[i] = KV[(qa >> (8u * i)) & 15u];
        lo1[i] = KV[(qb >> (8u * i)) & 15u];
        hi0[i] = KV[(qa >> (8u * i + 4u)) & 15u];
        hi1[i] = KV[(qb >> (8u * i + 4u)) & 15u];
    }
    [[unroll]] for (uint c = 0u; c < NCOL; c++)
        ud[c] = dl * (dot(lo0, x4c(c, e0)) + dot(lo1, x4c(c, e0 + 1u)) + dot(hi0, x4c(c, e0 + 4u)) + dot(hi1, x4c(c, e0 + 5u)));
}
