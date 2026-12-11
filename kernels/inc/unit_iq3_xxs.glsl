// IQ3_XXS unit decoder (unit = 16 consecutive weights). Decodes once for all NCOL columns.
float wq[16];
#include "w16_iq3_xxs.glsl"
void unit_dots(uint64_t ra, uint u) {
    w16(ra, u);
    vec4 v0 = vec4(wq[0], wq[1], wq[2], wq[3]);
    vec4 v1 = vec4(wq[4], wq[5], wq[6], wq[7]);
    vec4 v2 = vec4(wq[8], wq[9], wq[10], wq[11]);
    vec4 v3 = vec4(wq[12], wq[13], wq[14], wq[15]);
    uint e0 = 4u * u;
    [[unroll]] for (uint c = 0u; c < NCOL; c++) {
        ud[c] = dot(v0, x4c(c, e0)) + dot(v1, x4c(c, e0 + 1u))
              + dot(v2, x4c(c, e0 + 2u)) + dot(v3, x4c(c, e0 + 3u));
    }
}
