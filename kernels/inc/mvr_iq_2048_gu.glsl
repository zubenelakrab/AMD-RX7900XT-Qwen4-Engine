// Fused MoE gate + up + swiglu rows-walking kernel for K = 2048 (AMD_ENGINE_MVR_IQ_FUSED_GU=1).
// Supports multi-column expert deduplication when NCOL > 1 (AMD_ENGINE_MVR_IQ_DEDUP=1):
// duplicate expert slots return before touching iq_lds or weights; shared experts decode each
// IQ sub-block ONCE and dot-product against 2 columns in registers (bit-exact with NCOL == 1).
#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
#define ITER_MAX 16u
layout(constant_id = 0) const uint NCOL = 1u;
layout(constant_id = 1) const uint OVERLAP_GU = 0u;
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    uint64_t w_gate;
    uint64_t w_up;
    uint64_t x;
    uint64_t y;
    uint row_bytes;
    uint rows;
    uint x_div;
    uint pad;
    uint64_t ids;
    uint64_t w_gate_stride;
    uint64_t w_up_stride;
    uint x_stride;
    uint y_stride;
    uint64_t lut;
} p;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer XV4 { vec4 v[]; };
shared float pwg[(NCOL > 1u ? 2u : 1u) * ITER_MAX * 8];
shared float pwu[(NCOL > 1u ? 2u : 1u) * ITER_MAX * 8];
#include "expert_slots.glsl"
#include "mvr_iq_fast_common.glsl"

void walk1(uint e, uint bslot) {
    uint t = gl_LocalInvocationIndex;
    uint sbk = t & 63u, stream = t >> 6, wave = t >> 5;
    vec4 xr[8];
    uint64_t xa = p.x + uint64_t(4u * (bslot / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[8u * sbk + g];

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 3u) / 4u;
    uint sb = sbk >> 3, is = sbk & 7u;
    uint64_t wag = p.w_gate + uint64_t(e) * p.w_gate_stride + uint64_t(IQ_BLK_BYTES * sb);
    uint64_t wau = p.w_up   + uint64_t(e) * p.w_up_stride   + uint64_t(IQ_BLK_BYTES * sb);

    for (uint i = 0u; i < iters; i++) {
        uint row = r0 + stream + 4u * i;
        uint64_t roff = uint64_t(min(row, p.rows - 1u)) * uint64_t(p.row_bytes);

        if (OVERLAP_GU >= 1u) {
            float vg = 0.0, vu = 0.0;
            if (row < rend) {
                IqRaw rg = iq_load_sub32(wag + roff, is);
                IqRaw ru = iq_load_sub32(wau + roff, is);
                vg = iq_eval_sub32(rg, is, xr);
                vu = iq_eval_sub32(ru, is, xr);
            }
            for (uint o = 16u; o > 0u; o >>= 1u) {
                vg += subgroupShuffleXor(vg, o);
                vu += subgroupShuffleXor(vu, o);
            }
            if ((t & 31u) == 0u) {
                pwg[i * 8u + wave] = vg;
                pwu[i * 8u + wave] = vu;
            }
        } else {
            float vg = 0.0;
            if (row < rend) {
                IqRaw rg = iq_load_sub32(wag + roff, is);
                vg = iq_eval_sub32(rg, is, xr);
            }
            for (uint o = 16u; o > 0u; o >>= 1u) vg += subgroupShuffleXor(vg, o);
            if ((t & 31u) == 0u) pwg[i * 8u + wave] = vg;

            float vu = 0.0;
            if (row < rend) {
                IqRaw ru = iq_load_sub32(wau + roff, is);
                vu = iq_eval_sub32(ru, is, xr);
            }
            for (uint o = 16u; o > 0u; o >>= 1u) vu += subgroupShuffleXor(vu, o);
            if ((t & 31u) == 0u) pwu[i * 8u + wave] = vu;
        }
    }
    barrier();
    uint row = r0 + t;
    if (row < rend) {
        uint off = (t / 4u) * 8u + 2u * (t & 3u);
        float g = pwg[off] + pwg[off + 1u];
        float u = pwu[off] + pwu[off + 1u];
        F32Buf(p.y).v[bslot * p.y_stride + row] = g / (1.0 + exp(-g)) * u;
    }
}

void walk2(uint e, uint s0, uint s1) {
    uint t = gl_LocalInvocationIndex;
    uint sbk = t & 63u, stream = t >> 6, wave = t >> 5;
    vec4 x0[8], x1[8];
    uint64_t xa0 = p.x + uint64_t(4u * (s0 / max(p.x_div, 1u)) * p.x_stride);
    uint64_t xa1 = p.x + uint64_t(4u * (s1 / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) x0[g] = XV4(xa0).v[8u * sbk + g];
    [[unroll]] for (uint g = 0u; g < 8u; g++) x1[g] = XV4(xa1).v[8u * sbk + g];

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 3u) / 4u;
    uint sb = sbk >> 3, is = sbk & 7u;
    uint64_t wag = p.w_gate + uint64_t(e) * p.w_gate_stride + uint64_t(IQ_BLK_BYTES * sb);
    uint64_t wau = p.w_up   + uint64_t(e) * p.w_up_stride   + uint64_t(IQ_BLK_BYTES * sb);
    const uint STR = ITER_MAX * 8u;

    for (uint i = 0u; i < iters; i++) {
        uint row = r0 + stream + 4u * i;
        uint64_t roff = uint64_t(min(row, p.rows - 1u)) * uint64_t(p.row_bytes);

        if (OVERLAP_GU >= 2u) {
            float vg0 = 0.0, vg1 = 0.0, vu0 = 0.0, vu1 = 0.0;
            if (row < rend) {
                IqRaw rg = iq_load_sub32(wag + roff, is);
                IqRaw ru = iq_load_sub32(wau + roff, is);
                iq_eval_sub32_2(rg, is, x0, x1, vg0, vg1);
                iq_eval_sub32_2(ru, is, x0, x1, vu0, vu1);
            }
            for (uint o = 16u; o > 0u; o >>= 1u) {
                vg0 += subgroupShuffleXor(vg0, o);
                vg1 += subgroupShuffleXor(vg1, o);
                vu0 += subgroupShuffleXor(vu0, o);
                vu1 += subgroupShuffleXor(vu1, o);
            }
            if ((t & 31u) == 0u) {
                pwg[i * 8u + wave] = vg0;
                pwg[STR + i * 8u + wave] = vg1;
                pwu[i * 8u + wave] = vu0;
                pwu[STR + i * 8u + wave] = vu1;
            }
        } else {
            float vg0 = 0.0, vg1 = 0.0;
            if (row < rend) {
                IqRaw rg = iq_load_sub32(wag + roff, is);
                iq_eval_sub32_2(rg, is, x0, x1, vg0, vg1);
            }
            for (uint o = 16u; o > 0u; o >>= 1u) {
                vg0 += subgroupShuffleXor(vg0, o);
                vg1 += subgroupShuffleXor(vg1, o);
            }
            if ((t & 31u) == 0u) {
                pwg[i * 8u + wave] = vg0;
                pwg[STR + i * 8u + wave] = vg1;
            }

            float vu0 = 0.0, vu1 = 0.0;
            if (row < rend) {
                IqRaw ru = iq_load_sub32(wau + roff, is);
                iq_eval_sub32_2(ru, is, x0, x1, vu0, vu1);
            }
            for (uint o = 16u; o > 0u; o >>= 1u) {
                vu0 += subgroupShuffleXor(vu0, o);
                vu1 += subgroupShuffleXor(vu1, o);
            }
            if ((t & 31u) == 0u) {
                pwu[i * 8u + wave] = vu0;
                pwu[STR + i * 8u + wave] = vu1;
            }
        }
    }
    barrier();
    uint row = r0 + t;
    if (row < rend) {
        uint off = (t / 4u) * 8u + 2u * (t & 3u);
        float g0 = pwg[off] + pwg[off + 1u];
        float u0 = pwu[off] + pwu[off + 1u];
        F32Buf(p.y).v[s0 * p.y_stride + row] = g0 / (1.0 + exp(-g0)) * u0;
        float g1 = pwg[STR + off] + pwg[STR + off + 1u];
        float u1 = pwu[STR + off] + pwu[STR + off + 1u];
        F32Buf(p.y).v[s1 * p.y_stride + row] = g1 / (1.0 + exp(-g1)) * u1;
    }
}

void main() {
    uint bslot = gl_WorkGroupID.y;
    uint e = p.ids != 0ul ? U32Buf(p.ids).v[bslot] : bslot;
    uint slots[4];
    uint hits = collect_slots(bslot, e, slots);
    if (hits == 0u) return;

    uint t = gl_LocalInvocationIndex;
    iq_init_lds(p.lut, t);
    barrier();

    if (NCOL == 1u || hits == 1u) {
        walk1(e, slots[0]);
        return;
    }
    walk2(e, slots[0], slots[1]);
    if (NCOL >= 3u && hits >= 3u) {
        barrier();
        if (NCOL >= 4u && hits >= 4u) walk2(e, slots[2], slots[3]);
        else walk1(e, slots[2]);
    }
}
