// Shared helpers for fast W16 + branchless-sign + AHEAD=2 routed IQ kernels (AMD_ENGINE_MVR_IQ_FAST=1).
#ifndef MVR_IQ_FAST_COMMON_GLSL
#define MVR_IQ_FAST_COMMON_GLSL

// Bit-exact IEEE-754 branchless sign flip: float(b) * (sign ? -1.0 : 1.0) == xor sign bit.
vec4 iq_unpack_signed4_fast(uint g, uint s4) {
    return vec4(
        uintBitsToFloat(floatBitsToUint(float(g & 255u)) ^ ((s4 & 1u) << 31)),
        uintBitsToFloat(floatBitsToUint(float((g >> 8) & 255u)) ^ ((s4 & 2u) << 30)),
        uintBitsToFloat(floatBitsToUint(float((g >> 16) & 255u)) ^ ((s4 & 4u) << 29)),
        uintBitsToFloat(floatBitsToUint(float(g >> 24)) ^ ((s4 & 8u) << 28))
    );
}

#if IQ_KIND == 1 // IQ3_S (110 B = 55 u16)
struct IqRaw { uint d; uint q0; uint q1; uint q2; uint q3; uint qh; uint s0; uint s1; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d  = uint(w.v[0]);
    uint qi = 1u + 4u * is;
    r.q0 = uint(w.v[qi]);
    r.q1 = uint(w.v[qi + 1u]);
    r.q2 = uint(w.v[qi + 2u]);
    r.q3 = uint(w.v[qi + 3u]);
    r.qh = uint(w.v[33u + (is >> 1)]);
    uint si = 37u + 2u * is;
    r.s0 = uint(w.v[si]);
    r.s1 = uint(w.v[si + 1u]);
    r.sc = uint(w.v[53u + (is >> 2)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint sc = (r.sc >> (4u * (is & 3u))) & 15u;
    float db = d * float(1u + 2u * sc);
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint s32 = r.s0 | (r.s1 << 16);
    uint qw[4] = uint[4](r.q0, r.q1, r.q2, r.q3);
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
#elif IQ_KIND == 2 // IQ3_XXS (98 B = 49 u16)
struct IqRaw { uint d; uint q0; uint q1; uint q2; uint q3; uint ss0; uint ss1; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d   = uint(w.v[0]);
    uint qi = 1u + 4u * is;
    r.q0  = uint(w.v[qi]);
    r.q1  = uint(w.v[qi + 1u]);
    r.q2  = uint(w.v[qi + 2u]);
    r.q3  = uint(w.v[qi + 3u]);
    r.ss0 = uint(w.v[33u + 2u * is]);
    r.ss1 = uint(w.v[34u + 2u * is]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint ss = r.ss0 | (r.ss1 << 16);
    float db = d * (0.5 + float(ss >> 28)) * 0.5;
    uint qw[4] = uint[4](r.q0, r.q1, r.q2, r.q3);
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
#elif IQ_KIND == 3 // IQ2_S (82 B = 41 u16)
struct IqRaw { uint d; uint q0; uint q1; uint s0; uint s1; uint qh; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d  = uint(w.v[0]);
    r.q0 = uint(w.v[1u + 2u * is]);
    r.q1 = uint(w.v[2u + 2u * is]);
    r.s0 = uint(w.v[17u + 2u * is]);
    r.s1 = uint(w.v[18u + 2u * is]);
    r.qh = uint(w.v[33u + (is >> 1)]);
    r.sc = uint(w.v[37u + (is >> 1)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint q32 = r.q0 | (r.q1 << 16);
    uint s32 = r.s0 | (r.s1 << 16);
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
#elif IQ_KIND == 4 // IQ2_XS (74 B = 37 u16)
struct IqRaw { uint d; uint q0; uint q1; uint q2; uint q3; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d  = uint(w.v[0]);
    uint qi = 1u + 4u * is;
    r.q0 = uint(w.v[qi]);
    r.q1 = uint(w.v[qi + 1u]);
    r.q2 = uint(w.v[qi + 2u]);
    r.q3 = uint(w.v[qi + 3u]);
    r.sc = uint(w.v[33u + (is >> 1)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qw[4] = uint[4](r.q0, r.q1, r.q2, r.q3);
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
#elif IQ_KIND == 5 // IQ2_XXS (66 B = 33 u16)
struct IqRaw { uint d; uint q0; uint q1; uint ss0; uint ss1; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d   = uint(w.v[0]);
    uint qi = 1u + 4u * is;
    r.q0  = uint(w.v[qi]);
    r.q1  = uint(w.v[qi + 1u]);
    r.ss0 = uint(w.v[qi + 2u]);
    r.ss1 = uint(w.v[qi + 3u]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8]) {
    float d = unpackHalf2x16(r.d).x;
    uint ss = r.ss0 | (r.ss1 << 16);
    float db = d * (0.5 + float(ss >> 28)) * 0.25;
    uint q32 = r.q0 | (r.q1 << 16);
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
#endif
#endif
