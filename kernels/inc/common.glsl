// Shared declarations for all engine kernels. Every buffer is passed as a 64-bit device address
// in the push-constant block (no descriptor sets anywhere).
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32Buf { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Buf { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16Buf { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8Buf { uint8_t v[]; };

uvec2 pack_f16v4(vec4 v) {
    return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}
float fma_f16v4(float acc, vec4 w, uvec2 xh) {
    f16vec2 w0 = f16vec2(w.xy);
    f16vec2 w1 = f16vec2(w.zw);
    f16vec2 x0 = unpackFloat2x16(xh.x);
    f16vec2 x1 = unpackFloat2x16(xh.y);
    acc += float(w0.x) * float(x0.x) + float(w0.y) * float(x0.y);
    acc += float(w1.x) * float(x1.x) + float(w1.y) * float(x1.y);
    return acc;
}
