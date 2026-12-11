// IQ1_M (56 B / 256): u8 qs[32], u8 qh[16], u16 scales[4].
#include "iq_lut.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib16 = g & 15u, ib64 = ib16 >> 2;
    U8Buf b = U8Buf(ra + uint64_t(56u * sb));
    uint s0 = iq_u16(b, 48u), s1 = iq_u16(b, 50u), s2 = iq_u16(b, 52u), s3 = iq_u16(b, 54u);
    uint dbits = ((s0 >> 12) & 15u) | (((s1 >> 12) & 15u) << 4)
               | (((s2 >> 12) & 15u) << 8) | (((s3 >> 12) & 15u) << 12);
    float d = unpackHalf2x16(dbits).x;
    uint scw = iq_u16(b, 48u + 2u * ib64);
    precise float dl = d * float(2u * bitfieldExtract(scw, 3 * int(ib16 & 3u), 3) + 1u);
    uint qhb = uint(b.v[32u + ib16]);
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint qn = (qhb >> (4u * k)) & 15u;
        float delta = (qn & 8u) != 0u ? -0.125 : 0.125;
        uint gidx = uint(b.v[2u * ib16 + k]) | ((qn & 7u) << 8);
        uint pk = iq_lut_u32(p.lut, IQ1S_GRID_OFFSET, gidx >> 1);
        int g16 = int((pk >> (16u * (gidx & 1u))) & 0xffffu);
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            wq[8u * k + j] = dl * (float(bitfieldExtract(g16, 2 * int(j), 2)) + delta);
        }
    }
}
