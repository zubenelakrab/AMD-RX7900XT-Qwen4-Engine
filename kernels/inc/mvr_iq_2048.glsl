// Rows-walking routed expert kernel for 256-weight IQ types with K = 2048 (64 sub-blocks of 32).
// 256 threads = 4 row streams × 64 lanes (2 waves per row). Activations stay in registers; IQ LUT in LDS.
#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#define ITER_MAX 32u
layout(constant_id = 0) const uint NCOL = 1u;
layout(constant_id = 1) const uint FORM = 0u;
layout(constant_id = 2) const uint AHEAD = 0u;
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
shared float pw[ITER_MAX * 8];
shared uint iq_lds[IQ_LUT_WORDS];

float iq_sub32_dot(U8Buf b, uint is, vec4 xr[8]);

void main() {
    uint t = gl_LocalInvocationIndex;
    W32 lsrc = W32(p.lut + IQ_LUT_OFF);
    for (uint i = t; i < IQ_LUT_WORDS; i += 256u) iq_lds[i] = lsrc.v[i];
    barrier();

    uint bslot = gl_WorkGroupID.y;
    uint e = p.ids != 0ul ? U32Buf(p.ids).v[bslot] : bslot;
    uint sbk = t & 63u, stream = t >> 6, wave = t >> 5;
    vec4 xr[8];
    uint64_t xa = p.x + uint64_t(4u * (bslot / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[8u * sbk + g];

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 3u) / 4u;
    uint sb = sbk >> 3, is = sbk & 7u;
    uint64_t wa = p.w + uint64_t(e) * p.w_stride + uint64_t(IQ_BLK_BYTES * sb);

    for (uint i = 0u; i < iters; i++) {
        uint row = r0 + stream + 4u * i;
        float v = 0.0;
        if (row < rend) {
            v = iq_sub32_dot(U8Buf(wa + uint64_t(row) * uint64_t(p.row_bytes)), is, xr);
        }
        for (uint o = 16u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
        if ((t & 31u) == 0u) pw[i * 8u + wave] = v;
    }
    barrier();
    uint row = r0 + t;
    if (row < rend) {
        uint off = (t / 4u) * 8u + 2u * (t & 3u);
        F32Buf(p.y).v[bslot * p.y_stride + row] = pw[off] + pw[off + 1u];
    }
}
