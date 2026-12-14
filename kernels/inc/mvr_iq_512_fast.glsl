#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
// Fast rows-walking routed expert kernel for K = 512 with W16 loads, branchless sign-XOR, AHEAD=2,
// and optional multi-column expert deduplication when NCOL > 1 (AMD_ENGINE_MVR_IQ_DEDUP=1).
layout(constant_id = 0) const uint NCOL = 1u;
layout(constant_id = 1) const uint FORM = 0u;
layout(constant_id = 2) const uint AHEAD = 2u;
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    uint64_t w;
    uint64_t x;
    uint64_t y;
    uint row_bytes;
    uint units;
    uint rows;
    uint x_div;
    uint64_t ids;
    uint64_t w_stride;
    uint x_stride;
    uint y_stride;
    uint x_col;
    uint y_col;
    uint64_t lut;
} p;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer XV4 { vec4 v[]; };
#include "expert_slots.glsl"
#include "mvr_iq_fast_common.glsl"

void walk1(uint e, uint bslot) {
    uint t = gl_LocalInvocationIndex;
    uint j16 = t & 15u, stream = t >> 4;
    vec4 xr[8];
    uint64_t xa = p.x + uint64_t(4u * (bslot / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[8u * j16 + g];

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 15u) / 16u;
    uint sb = j16 >> 3, is = j16 & 7u;
    uint64_t wa = p.w + uint64_t(e) * p.w_stride + uint64_t(IQ_BLK_BYTES * sb);

    for (uint i0 = 0u; i0 < iters; i0 += 2u) {
        uint row0 = r0 + stream + 16u * i0;
        uint row1 = row0 + 16u;
        uint rc0 = min(row0, p.rows - 1u);
        uint rc1 = min(row1, p.rows - 1u);
        IqRaw raw0 = iq_load_sub32(wa + uint64_t(rc0) * uint64_t(p.row_bytes), is);
        IqRaw raw1 = iq_load_sub32(wa + uint64_t(rc1) * uint64_t(p.row_bytes), is);

        float v0 = row0 < rend ? iq_eval_sub32(raw0, is, xr) : 0.0;
        for (uint o = 8u; o > 0u; o >>= 1u) v0 += subgroupShuffleXor(v0, o);
        if (j16 == 0u && row0 < rend) F32Buf(p.y).v[bslot * p.y_stride + row0] = v0;

        if (i0 + 1u < iters) {
            float v1 = row1 < rend ? iq_eval_sub32(raw1, is, xr) : 0.0;
            for (uint o = 8u; o > 0u; o >>= 1u) v1 += subgroupShuffleXor(v1, o);
            if (j16 == 0u && row1 < rend) F32Buf(p.y).v[bslot * p.y_stride + row1] = v1;
        }
    }
}

void walk2(uint e, uint s0, uint s1) {
    uint t = gl_LocalInvocationIndex;
    uint j16 = t & 15u, stream = t >> 4;
    vec4 x0[8], x1[8];
    uint64_t xa0 = p.x + uint64_t(4u * (s0 / max(p.x_div, 1u)) * p.x_stride);
    uint64_t xa1 = p.x + uint64_t(4u * (s1 / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) x0[g] = XV4(xa0).v[8u * j16 + g];
    [[unroll]] for (uint g = 0u; g < 8u; g++) x1[g] = XV4(xa1).v[8u * j16 + g];

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 15u) / 16u;
    uint sb = j16 >> 3, is = j16 & 7u;
    uint64_t wa = p.w + uint64_t(e) * p.w_stride + uint64_t(IQ_BLK_BYTES * sb);

    for (uint i0 = 0u; i0 < iters; i0 += 2u) {
        uint row0 = r0 + stream + 16u * i0;
        uint row1 = row0 + 16u;
        uint rc0 = min(row0, p.rows - 1u);
        uint rc1 = min(row1, p.rows - 1u);
        IqRaw raw0 = iq_load_sub32(wa + uint64_t(rc0) * uint64_t(p.row_bytes), is);
        IqRaw raw1 = iq_load_sub32(wa + uint64_t(rc1) * uint64_t(p.row_bytes), is);

        float a0 = 0.0, b0 = 0.0;
        if (row0 < rend) iq_eval_sub32_2(raw0, is, x0, x1, a0, b0);
        for (uint o = 8u; o > 0u; o >>= 1u) {
            a0 += subgroupShuffleXor(a0, o);
            b0 += subgroupShuffleXor(b0, o);
        }
        if (j16 == 0u && row0 < rend) {
            F32Buf(p.y).v[s0 * p.y_stride + row0] = a0;
            F32Buf(p.y).v[s1 * p.y_stride + row0] = b0;
        }

        if (i0 + 1u < iters) {
            float a1 = 0.0, b1 = 0.0;
            if (row1 < rend) iq_eval_sub32_2(raw1, is, x0, x1, a1, b1);
            for (uint o = 8u; o > 0u; o >>= 1u) {
                a1 += subgroupShuffleXor(a1, o);
                b1 += subgroupShuffleXor(b1, o);
            }
            if (j16 == 0u && row1 < rend) {
                F32Buf(p.y).v[s0 * p.y_stride + row1] = a1;
                F32Buf(p.y).v[s1 * p.y_stride + row1] = b1;
            }
        }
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
        if (NCOL >= 4u && hits >= 4u) walk2(e, slots[2], slots[3]);
        else walk1(e, slots[2]);
    }
}
