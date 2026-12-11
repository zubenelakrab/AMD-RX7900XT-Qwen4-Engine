// IQ2_XS (74 B / 256): f16 d, u16 qs[32], u8 scales[8].
#include "iq_lut.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    U8Buf b = U8Buf(ra + uint64_t(74u * sb));
    float d = unpackHalf2x16(iq_u16(b, 0u)).x;
    uint scb = uint(b.v[66u + is]);
    uint sc = half_ == 0u ? (scb & 15u) : (scb >> 4);
    precise float db = d * (0.5 + float(sc)) * 0.25;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint q = iq_u16(b, 2u + 2u * (4u * is + l));
        uint sign7 = q >> 9;
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uvec2 gr = iq_lut_u64(p.lut, IQ2XS_GRID_OFFSET, q & 511u);
        vec4 v0 = iq_unpack_signed4(gr.x, sign8 & 15u);
        vec4 v1 = iq_unpack_signed4(gr.y, sign8 >> 4);
        wq[8u * k + 0u] = db * v0.x; wq[8u * k + 1u] = db * v0.y;
        wq[8u * k + 2u] = db * v0.z; wq[8u * k + 3u] = db * v0.w;
        wq[8u * k + 4u] = db * v1.x; wq[8u * k + 5u] = db * v1.y;
        wq[8u * k + 6u] = db * v1.z; wq[8u * k + 7u] = db * v1.w;
    }
}
