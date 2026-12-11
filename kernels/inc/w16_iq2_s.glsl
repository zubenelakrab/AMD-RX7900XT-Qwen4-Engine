// IQ2_S (82 B / 256): f16 d, u8 qs[32], u8 signs[32], u8 qh[8], u8 scales[8].
#include "iq_lut.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    U8Buf b = U8Buf(ra + uint64_t(82u * sb));
    float d = unpackHalf2x16(iq_u16(b, 0u)).x;
    uint scb = uint(b.v[74u + is]);
    uint sc = half_ == 0u ? (scb & 15u) : (scb >> 4);
    precise float db = d * (0.5 + float(sc)) * 0.25;
    uint qh = uint(b.v[66u + is]);
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint gidx = uint(b.v[2u + 4u * is + l]) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sign8 = uint(b.v[34u + 4u * is + l]);
        uvec2 gr = iq_lut_u64(p.lut, IQ2S_GRID_OFFSET, gidx);
        vec4 v0 = iq_unpack_signed4(gr.x, sign8 & 15u);
        vec4 v1 = iq_unpack_signed4(gr.y, sign8 >> 4);
        wq[8u * k + 0u] = db * v0.x; wq[8u * k + 1u] = db * v0.y;
        wq[8u * k + 2u] = db * v0.z; wq[8u * k + 3u] = db * v0.w;
        wq[8u * k + 4u] = db * v1.x; wq[8u * k + 5u] = db * v1.y;
        wq[8u * k + 6u] = db * v1.z; wq[8u * k + 7u] = db * v1.w;
    }
}
