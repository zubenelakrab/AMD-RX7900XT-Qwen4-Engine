// IQ3_XXS (98 B / 256): f16 d, u8 qs[64], u8 signs_and_scales[32].
#include "iq_lut.glsl"
#ifdef W16_RAW
// Prefetch the words needed for 4 consecutive groups g0 .. g0 + 3 (g0 multiple of 4: one super-block
// header + two consecutive sub-blocks is0, is0 + 1) using 3 align-2 vector loads instead of 40 byte loads.
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, is0 = (g0 & 15u) >> 1;
    uint64_t base = ra + uint64_t(98u * sb);
    r[0] = uint(W16(base).v[0]);
    uvec4 q4 = W128A2(base + uint64_t(2u + 8u * is0)).v[0];
    r[1] = q4.x; r[2] = q4.y; r[3] = q4.z; r[4] = q4.w;
    uvec2 ss01 = W64A2(base + uint64_t(66u + 4u * is0)).v[0];
    r[5] = ss01.x; r[6] = ss01.y;
}
void w16_from(uint r[W16_RAW], uint g) {
    uint sub = g & 3u, half_ = sub & 1u;
    float d = unpackHalf2x16(r[0]).x;
    uint ss = (sub >> 1) == 0u ? r[5] : r[6];
    uint qw = r[1u + sub];
    precise float db = d * (0.5 + float(ss >> 28)) * 0.5;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs0 = bitfieldExtract(qw, 16 * int(k), 8);
        uint qs1 = bitfieldExtract(qw, 16 * int(k) + 8, 8);
        vec4 v0 = iq_unpack_signed4(iq_lut_u32(p.lut, IQ3XXS_GRID_OFFSET, qs0), sign8 & 15u);
        vec4 v1 = iq_unpack_signed4(iq_lut_u32(p.lut, IQ3XXS_GRID_OFFSET, qs1), sign8 >> 4);
        wq[8u * k + 0u] = db * v0.x; wq[8u * k + 1u] = db * v0.y;
        wq[8u * k + 2u] = db * v0.z; wq[8u * k + 3u] = db * v0.w;
        wq[8u * k + 4u] = db * v1.x; wq[8u * k + 5u] = db * v1.y;
        wq[8u * k + 6u] = db * v1.z; wq[8u * k + 7u] = db * v1.w;
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    uint64_t base = ra + uint64_t(98u * sb);
    float d = unpackHalf2x16(uint(W16(base).v[0])).x;
    uint ss = W32A2(base + uint64_t(66u + 4u * is)).v[0];
    uint qw = W32A2(base + uint64_t(2u + 8u * is + 4u * half_)).v[0];
    precise float db = d * (0.5 + float(ss >> 28)) * 0.5;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs0 = bitfieldExtract(qw, 16 * int(k), 8);
        uint qs1 = bitfieldExtract(qw, 16 * int(k) + 8, 8);
        vec4 v0 = iq_unpack_signed4(iq_lut_u32(p.lut, IQ3XXS_GRID_OFFSET, qs0), sign8 & 15u);
        vec4 v1 = iq_unpack_signed4(iq_lut_u32(p.lut, IQ3XXS_GRID_OFFSET, qs1), sign8 >> 4);
        wq[8u * k + 0u] = db * v0.x; wq[8u * k + 1u] = db * v0.y;
        wq[8u * k + 2u] = db * v0.z; wq[8u * k + 3u] = db * v0.w;
        wq[8u * k + 4u] = db * v1.x; wq[8u * k + 5u] = db * v1.y;
        wq[8u * k + 6u] = db * v1.z; wq[8u * k + 7u] = db * v1.w;
    }
}
