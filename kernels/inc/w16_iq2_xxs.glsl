// IQ2_XXS (66 B / 256): f16 d, u8 qs[64].
#include "iq_lut.glsl"
#ifdef W16_RAW
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, is0 = (g0 & 15u) >> 1;
    uint64_t base = ra + uint64_t(66u * sb);
    r[0] = uint(W16(base).v[0]);
    uvec4 q4 = W128A2(base + uint64_t(2u + 8u * is0)).v[0];
    r[1] = q4.x; r[2] = q4.y; r[3] = q4.z; r[4] = q4.w;
}
void w16_from(uint r[W16_RAW], uint g) {
    uint sub = g & 3u, is_odd = sub >> 1, half_ = sub & 1u;
    float d = unpackHalf2x16(r[0]).x;
    uint qw = is_odd == 0u ? r[1] : r[3];
    uint ss = is_odd == 0u ? r[2] : r[4];
    precise float db = d * (0.5 + float(ss >> 28)) * 0.25;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs = bitfieldExtract(qw, 8 * int(l), 8);
        uvec2 gr = iq_lut_u64(p.lut, IQ2XXS_GRID_OFFSET, qs);
        vec4 v0 = iq_unpack_signed4(gr.x, sign8 & 15u);
        vec4 v1 = iq_unpack_signed4(gr.y, sign8 >> 4);
        wq[8u * k + 0u] = db * v0.x; wq[8u * k + 1u] = db * v0.y;
        wq[8u * k + 2u] = db * v0.z; wq[8u * k + 3u] = db * v0.w;
        wq[8u * k + 4u] = db * v1.x; wq[8u * k + 5u] = db * v1.y;
        wq[8u * k + 6u] = db * v1.z; wq[8u * k + 7u] = db * v1.w;
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    uint64_t base = ra + uint64_t(66u * sb);
    float d = unpackHalf2x16(uint(W16(base).v[0])).x;
    uvec2 q2 = W64A2(base + uint64_t(2u + 8u * is)).v[0];
    uint qw = q2.x, ss = q2.y;
    precise float db = d * (0.5 + float(ss >> 28)) * 0.25;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs = bitfieldExtract(qw, 8 * int(l), 8);
        uvec2 gr = iq_lut_u64(p.lut, IQ2XXS_GRID_OFFSET, qs);
        vec4 v0 = iq_unpack_signed4(gr.x, sign8 & 15u);
        vec4 v1 = iq_unpack_signed4(gr.y, sign8 >> 4);
        wq[8u * k + 0u] = db * v0.x; wq[8u * k + 1u] = db * v0.y;
        wq[8u * k + 2u] = db * v0.z; wq[8u * k + 3u] = db * v0.w;
        wq[8u * k + 4u] = db * v1.x; wq[8u * k + 5u] = db * v1.y;
        wq[8u * k + 6u] = db * v1.z; wq[8u * k + 7u] = db * v1.w;
    }
}
