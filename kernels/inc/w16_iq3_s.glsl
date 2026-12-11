// IQ3_S (110 B / 256): f16 d, u8 qs[64], u8 qh[8], u8 signs[32], u8 scales[4].
#include "iq_lut.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    U8Buf b = U8Buf(ra + uint64_t(110u * sb));
    float d = unpackHalf2x16(iq_u16(b, 0u)).x;
    uint sc = (uint(b.v[106u + (is >> 1)]) >> (4u * (is & 1u))) & 15u;
    precise float db = d * float(1u + 2u * sc);
    uint qh = uint(b.v[66u + is]);
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uint l = half_ * 4u + k;
        uint iqs = 8u * is + l;
        uint qs = uint(b.v[2u + iqs]);
        uint gidx = qs | ((qh << (8u - l)) & 256u);
        uint s4 = (uint(b.v[74u + (iqs >> 1)]) >> (4u * (l & 1u))) & 15u;
        vec4 v = iq_unpack_signed4(iq_lut_u32(p.lut, IQ3S_GRID_OFFSET, gidx), s4);
        wq[4u * k + 0u] = db * v.x;
        wq[4u * k + 1u] = db * v.y;
        wq[4u * k + 2u] = db * v.z;
        wq[4u * k + 3u] = db * v.w;
    }
}
