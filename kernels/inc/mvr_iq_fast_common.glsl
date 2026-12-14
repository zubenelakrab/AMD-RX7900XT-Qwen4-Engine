// Shared helpers for fast wide-load + branchless-sign + AHEAD=2 routed IQ kernels (AMD_ENGINE_MVR_IQ_FAST=1).
// Uses align-2 64-bit (U32V2A2) and 32-bit (U32A2) loads to cut IQ memory instructions by 44-60% bit-identically.
#ifndef MVR_IQ_FAST_COMMON_GLSL
#define MVR_IQ_FAST_COMMON_GLSL

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer U32A2 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer U32V2A2 { uvec2 v[]; };

// Pre-unpacked f16x4 lattice LUT (uvec2) + packed f16x4 sign-mask table (128 B).
// Integer lattice values 0..255 are exact in IEEE-754 binary16; XORing sign bits before
// unpackHalf2x16 lets RDNA 3 emit fused v_fma_mix_f32 (eliminating all v_cvt_f32_ubyte and >600 VALUs).
shared uvec2 iq_lds[IQ_LUT_WORDS];
shared uvec2 iq_sign16_lds[16];

void iq_init_lds(uint64_t lut, uint t) {
    W32 lsrc = W32(lut + IQ_LUT_OFF);
    for (uint i = t; i < IQ_LUT_WORDS; i += 256u) {
        uint g = lsrc.v[i];
        iq_lds[i] = uvec2(
            packHalf2x16(vec2(float(g & 255u), float((g >> 8) & 255u))),
            packHalf2x16(vec2(float((g >> 16) & 255u), float(g >> 24)))
        );
    }
    if (t < 16u) {
        iq_sign16_lds[t] = uvec2(
            ((t & 1u) << 15) | ((t & 2u) << 30),
            ((t & 4u) << 13) | ((t & 8u) << 28)
        );
    }
}

vec4 iq_unpack_signed4_fast(uvec2 u, uint s4) {
    uvec2 m = u ^ iq_sign16_lds[s4];
    return vec4(unpackHalf2x16(m.x), unpackHalf2x16(m.y));
}

#if IQ_KIND == 1 // IQ3_S (110 B = 55 u16): 5 loads instead of 9
struct IqRaw { uint d; uvec2 q; uint qh; uint s32; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d   = uint(w.v[0]);
    r.q   = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    r.qh  = uint(w.v[33u + (is >> 1)]);
    r.s32 = U32A2(addr + uint64_t(74u + 4u * is)).v[0];
    r.sc  = uint(w.v[53u + (is >> 2)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint sc = (r.sc >> (4u * (is & 3u))) & 15u;
    float db = d * float(1u + 2u * sc);
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint s32 = r.s32;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint l0 = 2u * j, l1 = l0 + 1u;
        uint g0 = (qw[j] & 255u) | ((qh << (8u - l0)) & 256u);
        uint g1 = (qw[j] >> 8)   | ((qh << (8u - l1)) & 256u);
        sm += dot(iq_unpack_signed4_fast(iq_lds[g0], (s32 >> (4u * l0)) & 15u), xr[l0]);
        sm += dot(iq_unpack_signed4_fast(iq_lds[g1], (s32 >> (4u * l1)) & 15u), xr[l1]);
    }
    return db * sm;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint sc = (r.sc >> (4u * (is & 3u))) & 15u;
    float db = d * float(1u + 2u * sc);
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint s32 = r.s32;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint l0 = 2u * j, l1 = l0 + 1u;
        uint g0 = (qw[j] & 255u) | ((qh << (8u - l0)) & 256u);
        uint g1 = (qw[j] >> 8)   | ((qh << (8u - l1)) & 256u);
        vec4 w0 = iq_unpack_signed4_fast(iq_lds[g0], (s32 >> (4u * l0)) & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds[g1], (s32 >> (4u * l1)) & 15u);
        sm0 += dot(w0, x0[l0]);
        sm0 += dot(w1, x0[l1]);
        sm1 += dot(w0, x1[l0]);
        sm1 += dot(w1, x1[l1]);
    }
    v0 = db * sm0;
    v1 = db * sm1;
}
#elif IQ_KIND == 2 // IQ3_XXS (98 B = 49 u16): 3 loads instead of 7
struct IqRaw { uint d; uvec2 q; uint ss; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    IqRaw r;
    r.d  = uint(W16(addr).v[0]);
    r.q  = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    r.ss = U32A2(addr + uint64_t(66u + 4u * is)).v[0];
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint ss = r.ss;
    float db = d * (0.5 + float(ss >> 28)) * 0.5;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs0 = qw[l] & 255u;
        uint qs1 = qw[l] >> 8;
        sm += dot(iq_unpack_signed4_fast(iq_lds[qs0], sign8 & 15u), xr[2u * l])
            + dot(iq_unpack_signed4_fast(iq_lds[qs1], sign8 >> 4), xr[2u * l + 1u]);
    }
    return db * sm;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint ss = r.ss;
    float db = d * (0.5 + float(ss >> 28)) * 0.5;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs0 = qw[l] & 255u;
        uint qs1 = qw[l] >> 8;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds[qs0], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds[qs1], sign8 >> 4);
        sm0 += dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        sm1 += dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
    }
    v0 = db * sm0;
    v1 = db * sm1;
}
#elif IQ_KIND == 3 // IQ2_S (82 B = 41 u16): 5 loads instead of 7
struct IqRaw { uint d; uint q32; uint s32; uint qh; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d   = uint(w.v[0]);
    r.q32 = U32A2(addr + uint64_t(2u + 4u * is)).v[0];
    r.s32 = U32A2(addr + uint64_t(34u + 4u * is)).v[0];
    r.qh  = uint(w.v[33u + (is >> 1)]);
    r.sc  = uint(w.v[37u + (is >> 1)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint q32 = r.q32;
    uint s32 = r.s32;
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint gidx = ((q32 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sign8 = (s32 >> (8u * l)) & 255u;
        float dd = dot(iq_unpack_signed4_fast(iq_lds[2u * gidx], sign8 & 15u), xr[2u * l])
                 + dot(iq_unpack_signed4_fast(iq_lds[2u * gidx + 1u], sign8 >> 4), xr[2u * l + 1u]);
        if (l < 2u) sm0 += dd; else sm1 += dd;
    }
    return db0 * sm0 + db1 * sm1;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint q32 = r.q32;
    uint s32 = r.s32;
    float sm0a = 0.0, sm1a = 0.0, sm0b = 0.0, sm1b = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint gidx = ((q32 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sign8 = (s32 >> (8u * l)) & 255u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds[2u * gidx], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds[2u * gidx + 1u], sign8 >> 4);
        float d0 = dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        float d1 = dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
        if (l < 2u) { sm0a += d0; sm0b += d1; } else { sm1a += d0; sm1b += d1; }
    }
    v0 = db0 * sm0a + db1 * sm1a;
    v1 = db0 * sm0b + db1 * sm1b;
}
#elif IQ_KIND == 4 // IQ2_XS (74 B = 37 u16): 3 loads instead of 6
struct IqRaw { uint d; uvec2 q; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d  = uint(w.v[0]);
    r.q  = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    r.sc = uint(w.v[33u + (is >> 1)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint q = qw[l];
        uint sign7 = q >> 9;
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint gidx = q & 511u;
        float dd = dot(iq_unpack_signed4_fast(iq_lds[2u * gidx], sign8 & 15u), xr[2u * l])
                 + dot(iq_unpack_signed4_fast(iq_lds[2u * gidx + 1u], sign8 >> 4), xr[2u * l + 1u]);
        if (l < 2u) sm0 += dd; else sm1 += dd;
    }
    return db0 * sm0 + db1 * sm1;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0a = 0.0, sm1a = 0.0, sm0b = 0.0, sm1b = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint q = qw[l];
        uint sign7 = q >> 9;
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint gidx = q & 511u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds[2u * gidx], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds[2u * gidx + 1u], sign8 >> 4);
        float d0 = dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        float d1 = dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
        if (l < 2u) { sm0a += d0; sm0b += d1; } else { sm1a += d0; sm1b += d1; }
    }
    v0 = db0 * sm0a + db1 * sm1a;
    v1 = db0 * sm0b + db1 * sm1b;
}
#elif IQ_KIND == 5 // IQ2_XXS (66 B = 33 u16): ONLY 2 loads instead of 5!
struct IqRaw { uint d; uvec2 qs; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    IqRaw r;
    r.d  = uint(W16(addr).v[0]);
    r.qs = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint q32 = r.qs.x;
    uint ss  = r.qs.y;
    float db = d * (0.5 + float(ss >> 28)) * 0.25;
    float sm = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs = (q32 >> (8u * l)) & 255u;
        sm += dot(iq_unpack_signed4_fast(iq_lds[2u * qs], sign8 & 15u), xr[2u * l])
            + dot(iq_unpack_signed4_fast(iq_lds[2u * qs + 1u], sign8 >> 4), xr[2u * l + 1u]);
    }
    return db * sm;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint q32 = r.qs.x;
    uint ss  = r.qs.y;
    float db = d * (0.5 + float(ss >> 28)) * 0.25;
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs = (q32 >> (8u * l)) & 255u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds[2u * qs], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds[2u * qs + 1u], sign8 >> 4);
        sm0 += dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        sm1 += dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
    }
    v0 = db * sm0;
    v1 = db * sm1;
}
#endif
#endif
