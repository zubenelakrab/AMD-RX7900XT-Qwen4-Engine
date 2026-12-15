// Each verification column routes eight distinct experts. The first slot for
// each expert owns all its products. Wave32 ballots give every lane the same
// ordered list of output slots, even when the expert has a different rank in
// each column. Ordinary row matvecs specialize to a single slot.
// The hit count is the same in every wave of the workgroup: the kernels branch on it once, outside their
// row loop (TODO K3; a per-column test inside the loop is turned into selects by the compiler, and then
// every workgroup computes NCOL columns whatever it serves).
uint collect_slots(uint b, uint expert, out uint slots[12]) {
    slots = uint[12](b, b, b, b, b, b, b, b, b, b, b, b);
    if (expert == 0xffffffffu) return 0u;
    if (NCOL == 1u) return 1u;
    uint lane = gl_SubgroupInvocationID;
    uint nwg = gl_NumWorkGroups.y;
    uint id0 = lane < nwg ? U32Buf(p.ids).v[lane] : ~0u;
    uint m0 = subgroupBallot(id0 == expert).x;
    uint m1 = 0u, m2 = 0u, m3 = 0u;
    if (nwg > 32u) {
        uint id1 = (lane + 32u) < nwg ? U32Buf(p.ids).v[lane + 32u] : ~0u;
        m1 = subgroupBallot(id1 == expert).x;
    }
    if (nwg > 64u) {
        uint id2 = (lane + 64u) < nwg ? U32Buf(p.ids).v[lane + 64u] : ~0u;
        m2 = subgroupBallot(id2 == expert).x;
    }
    if (nwg > 96u) {
        uint id3 = (lane + 96u) < nwg ? U32Buf(p.ids).v[lane + 96u] : ~0u;
        m3 = subgroupBallot(id3 == expert).x;
    }
    uint first = m0 != 0u ? uint(findLSB(m0))
               : (m1 != 0u ? (32u + uint(findLSB(m1)))
               : (m2 != 0u ? (64u + uint(findLSB(m2)))
                           : (96u + uint(findLSB(m3)))));
    if (first != b) return 0u;
    uint n = 0u;
    while (m0 != 0u && n < 12u) { slots[n++] = uint(findLSB(m0)); m0 &= m0 - 1u; }
    while (m1 != 0u && n < 12u) { slots[n++] = 32u + uint(findLSB(m1)); m1 &= m1 - 1u; }
    while (m2 != 0u && n < 12u) { slots[n++] = 64u + uint(findLSB(m2)); m2 &= m2 - 1u; }
    while (m3 != 0u && n < 12u) { slots[n++] = 96u + uint(findLSB(m3)); m3 &= m3 - 1u; }
    return n;
}
