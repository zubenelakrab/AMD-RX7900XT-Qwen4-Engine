// IQ2_XXS (66 B / 256): f16 d, u8 qs[64].
#include "iq_lut.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    U8Buf b = U8Buf(ra + uint64_t(66u * sb));
    float d = unpackHalf2x16(iq_u16(b, 0u)).x;
    uint ss = iq_u32(b, 2u + 8u * is + 4u);
    precise float db = d * (0.5 + float(ss >> 28)) * 0.25;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs = uint(b.v[2u + 8u * is + l]);
        uvec2 gr = iq_lut_u64(p.lut, IQ2XXS_GRID_OFFSET, qs);
        vec4 v0 = iq_unpack_signed4(gr.x, sign8 & 15u);
        vec4 v1 = iq_unpack_signed4(gr.y, sign8 >> 4);
        wq[8u * k + 0u] = db * v0.x; wq[8u * k + 1u] = db * v0.y;
        wq[8u * k + 2u] = db * v0.z; wq[8u * k + 3u] = db * v0.w;
        wq[8u * k + 4u] = db * v1.x; wq[8u * k + 5u] = db * v1.y;
        wq[8u * k + 6u] = db * v1.z; wq[8u * k + 7u] = db * v1.w;
    }
}
