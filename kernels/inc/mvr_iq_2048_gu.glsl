// Fused MoE gate + up + swiglu rows-walking kernel for K = 2048 (AMD_ENGINE_MVR_IQ_FUSED_GU=1, opt-in).
// Loads iq_lds and activations xr[8] ONCE, evaluates gate then up sequentially per row (zero extra VGPR pressure),
// and writes silu(gate)*up directly to s.h, eliminating 39 dispatches + 39 swiglu + 39 barriers.
#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#define ITER_MAX 16u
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
shared float pwg[ITER_MAX * 8];
shared float pwu[ITER_MAX * 8];
shared uint iq_lds[IQ_LUT_WORDS];
#include "mvr_iq_fast_common.glsl"

void main() {
    uint t = gl_LocalInvocationIndex;
    W32 lsrc = W32(p.lut + IQ_LUT_OFF);
    for (uint i = t; i < IQ_LUT_WORDS; i += 256u) iq_lds[i] = lsrc.v[i];

    uint bslot = gl_WorkGroupID.y;
    uint e = p.ids != 0ul ? U32Buf(p.ids).v[bslot] : bslot;
    uint sbk = t & 63u, stream = t >> 6, wave = t >> 5;
    vec4 xr[8];
    uint64_t xa = p.x + uint64_t(4u * (bslot / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[8u * sbk + g];

    barrier();

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 3u) / 4u;
    uint sb = sbk >> 3, is = sbk & 7u;
    uint64_t wag = p.w_gate + uint64_t(e) * p.w_gate_stride + uint64_t(IQ_BLK_BYTES * sb);
    uint64_t wau = p.w_up   + uint64_t(e) * p.w_up_stride   + uint64_t(IQ_BLK_BYTES * sb);

    for (uint i = 0u; i < iters; i++) {
        uint row = r0 + stream + 4u * i;
        uint64_t roff = uint64_t(min(row, p.rows - 1u)) * uint64_t(p.row_bytes);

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
    barrier();
    uint row = r0 + t;
    if (row < rend) {
        uint off = (t / 4u) * 8u + 2u * (t & 3u);
        float g = pwg[off] + pwg[off + 1u];
        float u = pwu[off] + pwu[off + 1u];
        F32Buf(p.y).v[bslot * p.y_stride + row] = g / (1.0 + exp(-g)) * u;
    }
}
