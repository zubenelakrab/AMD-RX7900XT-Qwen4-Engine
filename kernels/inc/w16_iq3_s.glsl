// IQ3_S (110 B / 256): f16 d, u8 qs[64], u8 qh[8], u8 signs[32], u8 scales[4].
#include "iq_lut.glsl"
#ifdef W16_RAW
// Prefetch the words needed for 4 consecutive groups g0 .. g0 + 3 (g0 multiple of 4: one super-block
// header + two consecutive sub-blocks is0, is0 + 1).
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, is0 = (g0 & 15u) >> 1;
    uint64_t base = ra + uint64_t(110u * sb);
    uint d16 = uint(W16(base).v[0]);
    uint sc = uint(U8Buf(base).v[106u + (is0 >> 1)]);
    r[0] = d16 | (sc << 16);
    uvec4 q4 = W128A2(base + uint64_t(2u + 8u * is0)).v[0];
    r[1] = q4.x; r[2] = q4.y; r[3] = q4.z; r[4] = q4.w;
    uvec2 sg = W64A2(base + uint64_t(74u + 4u * is0)).v[0];
    r[5] = sg.x; r[6] = sg.y;
    r[7] = uint(W16(base + uint64_t(66u + is0)).v[0]);
}
void w16_from(uint r[W16_RAW], uint g) {
    uint sub = g & 3u, is_odd = sub >> 1, half_ = sub & 1u;
    float d = unpackHalf2x16(r[0] & 0xFFFFu).x;
    uint sc = (r[0] >> (16u + 4u * is_odd)) & 15u;
    precise float db = d * float(1u + 2u * sc);
    uint qh = (r[7] >> (8u * is_odd)) & 255u;
    uint qw = r[1u + sub];
    uint sw = ((is_odd == 0u ? r[5] : r[6]) >> (16u * half_)) & 0xFFFFu;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uint l = half_ * 4u + k;
        uint qs = bitfieldExtract(qw, 8 * int(k), 8);
        uint gidx = qs | ((qh << (8u - l)) & 256u);
        uint s4 = (sw >> (4u * k)) & 15u;
        vec4 v = iq_unpack_signed4(iq_lut_u32(p.lut, IQ3S_GRID_OFFSET, gidx), s4);
        wq[4u * k + 0u] = db * v.x;
        wq[4u * k + 1u] = db * v.y;
        wq[4u * k + 2u] = db * v.z;
        wq[4u * k + 3u] = db * v.w;
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    uint64_t base = ra + uint64_t(110u * sb);
    U8Buf b = U8Buf(base);
    float d = unpackHalf2x16(uint(W16(base).v[0])).x;
    uint sc = (uint(b.v[106u + (is >> 1)]) >> (4u * (is & 1u))) & 15u;
    precise float db = d * float(1u + 2u * sc);
    uint qh = uint(b.v[66u + is]);
    uint qw = W32A2(base + uint64_t(2u + 8u * is + 4u * half_)).v[0];
    uint sw = uint(W16(base + uint64_t(74u + 4u * is + 2u * half_)).v[0]);
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uint l = half_ * 4u + k;
        uint qs = bitfieldExtract(qw, 8 * int(k), 8);
        uint gidx = qs | ((qh << (8u - l)) & 256u);
        uint s4 = (sw >> (4u * k)) & 15u;
        vec4 v = iq_unpack_signed4(iq_lut_u32(p.lut, IQ3S_GRID_OFFSET, gidx), s4);
        wq[4u * k + 0u] = db * v.x;
        wq[4u * k + 1u] = db * v.y;
        wq[4u * k + 2u] = db * v.z;
        wq[4u * k + 3u] = db * v.w;
    }
}
