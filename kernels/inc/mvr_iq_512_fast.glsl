#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
// Fast rows-walking routed expert kernel for K = 512 with W16 loads, branchless sign-XOR, AHEAD=2.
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
shared uint iq_lds[IQ_LUT_WORDS];
#include "mvr_iq_fast_common.glsl"

void main() {
    uint t = gl_LocalInvocationIndex;
    W32 lsrc = W32(p.lut + IQ_LUT_OFF);
    for (uint i = t; i < IQ_LUT_WORDS; i += 256u) iq_lds[i] = lsrc.v[i];

    uint bslot = gl_WorkGroupID.y;
    uint e = p.ids != 0ul ? U32Buf(p.ids).v[bslot] : bslot;
    uint j16 = t & 15u, stream = t >> 4;
    vec4 xr[8];
    uint64_t xa = p.x + uint64_t(4u * (bslot / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[8u * j16 + g];

    barrier();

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
