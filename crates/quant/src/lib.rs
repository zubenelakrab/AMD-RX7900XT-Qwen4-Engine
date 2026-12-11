//! Dequantisation of the ggml block formats present in the model:
//! F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL.
//!
//! Every function mirrors the scalar reference in llama.cpp `ggml/src/ggml-quants.c`
//! (`dequantize_row_*`), operation for operation, so results are bit-identical
//! (verified against `ggml_get_type_traits(t)->to_float` in `tests/vs_ggml.rs`).

pub mod iq_tables;

use gguf::GgmlType;

pub const QK_K: usize = 256;

/// Non-linear 4-bit grid shared by IQ4_NL and IQ4_XS (`kvalues_iq4nl` in ggml-common.h).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact IEEE half → single conversion (same result as `GGML_FP16_TO_FP32`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // subnormal: normalise
            let shift = man.leading_zeros() - 21; // man has at most 10 significant bits
            let man = (man << shift) & 0x3ff;
            let exp = 127 - 15 + 1 - shift;
            sign | (exp << 23) | (man << 13)
        }
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Q8_0 block: f16 d, 32 × i8.
pub fn deq_q8_0(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(34).zip(y.chunks_exact_mut(32)) {
        let d = f16_to_f32(rd16(blk, 0));
        for j in 0..32 {
            out[j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
}

/// Q4_K block (144 B): f16 d, f16 dmin, 12 B packed 6-bit scales/mins, 128 B nibbles.
pub fn deq_q4_k(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(144).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let min = f16_to_f32(rd16(blk, 2));
        let scales = &blk[4..16];
        let q = &blk[16..144];
        for j in 0..4 {
            let (sc, m) = get_scale_min_k4(2 * j, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = get_scale_min_k4(2 * j + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            let qq = &q[32 * j..32 * j + 32];
            let o = &mut out[64 * j..64 * j + 64];
            for l in 0..32 {
                o[l] = d1 * (qq[l] & 0xf) as f32 - m1;
                o[32 + l] = d2 * (qq[l] >> 4) as f32 - m2;
            }
        }
    }
}

/// Q5_K block (176 B): f16 d, f16 dmin, 12 B scales, 32 B high bits, 128 B nibbles.
pub fn deq_q5_k(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(176).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let min = f16_to_f32(rd16(blk, 2));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let ql = &blk[48..176];
        let (mut u1, mut u2) = (1u8, 2u8);
        for j in 0..4 {
            let (sc, m) = get_scale_min_k4(2 * j, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = get_scale_min_k4(2 * j + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            let q = &ql[32 * j..32 * j + 32];
            let o = &mut out[64 * j..64 * j + 64];
            for l in 0..32 {
                let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                o[l] = d1 * ((q[l] & 0xf) + h1) as f32 - m1;
                o[32 + l] = d2 * ((q[l] >> 4) + h2) as f32 - m2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/// Q6_K block (210 B): 128 B low nibbles, 64 B high 2-bit pairs, 16 × i8 scales, f16 d (at the end).
pub fn deq_q6_k(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(210).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 208));
        for n in 0..2 {
            let ql = &blk[64 * n..64 * n + 64];
            let qh = &blk[128 + 32 * n..128 + 32 * n + 32];
            let sc = &blk[192 + 8 * n..192 + 8 * n + 8];
            let o = &mut out[128 * n..128 * n + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 - 32;
                let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// IQ4_NL block (18 B): f16 d, 16 B nibbles; first 16 outputs from low nibbles, next 16 from high.
pub fn deq_iq4_nl(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(18).zip(y.chunks_exact_mut(32)) {
        let d = f16_to_f32(rd16(blk, 0));
        for j in 0..16 {
            out[j] = d * KVALUES_IQ4NL[(blk[2 + j] & 0xf) as usize] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as f32;
        }
    }
}

/// IQ4_XS block (136 B): f16 d, u16 scales_h, 4 B scales_l, 128 B nibbles; 8 sub-blocks of 32 with 6-bit scales.
pub fn deq_iq4_xs(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(136).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let scales_h = rd16(blk, 2);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let q = &qs[16 * ib..16 * ib + 16];
            let o = &mut out[32 * ib..32 * ib + 32];
            for j in 0..16 {
                o[j] = dl * KVALUES_IQ4NL[(q[j] & 0xf) as usize] as f32;
                o[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
}


#[inline]
fn rd32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// IQ3_S block (110 B): f16 d, 64 B qs, 8 B qh, 32 B signs, 4 B scales.
pub fn deq_iq3_s(b: &[u8], y: &mut [f32]) {
    use iq_tables::IQ3S_GRID;
    for (blk, out) in b.chunks_exact(110).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        for ib32 in 0..8usize {
            let sc = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0xf;
            let db = d * (1 + 2 * sc as i32) as f32;
            let qhb = qh[ib32] as usize;
            let o = &mut out[32 * ib32..32 * ib32 + 32];
            for l in 0..8usize {
                let iqs = 8 * ib32 + l;
                let gidx = (qs[iqs] as usize) | ((qhb << (8 - l)) & 256);
                let g = IQ3S_GRID[gidx].to_le_bytes();
                let sbyte = signs[iqs / 2] >> (4 * (l & 1));
                for k in 0..4usize {
                    let s = if (sbyte & (1 << k)) != 0 { -1.0f32 } else { 1.0f32 };
                    o[4 * l + k] = db * (g[k] as f32) * s;
                }
            }
        }
    }
}

/// IQ3_XXS block (98 B): f16 d, 64 B qs, 32 B signs_and_scales.
pub fn deq_iq3_xxs(b: &[u8], y: &mut [f32]) {
    use iq_tables::IQ3XXS_GRID;
    for (blk, out) in b.chunks_exact(98).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let qs = &blk[2..66];
        let ss = &blk[66..98];
        for ib32 in 0..8usize {
            let aux32 = rd32(ss, 4 * ib32);
            let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
            let o = &mut out[32 * ib32..32 * ib32 + 32];
            for l in 0..4usize {
                let sign7 = (aux32 >> (7 * l)) & 127;
                let sign8 = (sign7 as u8) | (((sign7.count_ones() & 1) as u8) << 7);
                let g0 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                for k in 0..4usize {
                    let s0 = if (sign8 & (1 << k)) != 0 { -1.0f32 } else { 1.0f32 };
                    let s1 = if (sign8 & (1 << (k + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                    o[8 * l + k] = db * (g0[k] as f32) * s0;
                    o[8 * l + 4 + k] = db * (g1[k] as f32) * s1;
                }
            }
        }
    }
}

/// IQ2_S block (82 B): f16 d, 32 B qs, 32 B signs, 8 B qh, 8 B scales.
pub fn deq_iq2_s(b: &[u8], y: &mut [f32]) {
    use iq_tables::IQ2S_GRID;
    for (blk, out) in b.chunks_exact(82).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        for ib32 in 0..8usize {
            let db0 = d * (0.5f32 + (scales[ib32] & 0xf) as f32) * 0.25f32;
            let db1 = d * (0.5f32 + (scales[ib32] >> 4) as f32) * 0.25f32;
            let qhb = qh[ib32] as usize;
            let o = &mut out[32 * ib32..32 * ib32 + 32];
            for l in 0..4usize {
                let db = if l < 2 { db0 } else { db1 };
                let gidx = (qs[4 * ib32 + l] as usize) | ((qhb << (8 - 2 * l)) & 0x300);
                let g = IQ2S_GRID[gidx].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for k in 0..8usize {
                    let s = if (sbyte & (1 << k)) != 0 { -1.0f32 } else { 1.0f32 };
                    o[8 * l + k] = db * (g[k] as f32) * s;
                }
            }
        }
    }
}

/// IQ2_XS block (74 B): f16 d, 32 x u16 qs, 8 B scales.
pub fn deq_iq2_xs(b: &[u8], y: &mut [f32]) {
    use iq_tables::IQ2XS_GRID;
    for (blk, out) in b.chunks_exact(74).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let scales = &blk[66..74];
        for ib32 in 0..8usize {
            let db0 = d * (0.5f32 + (scales[ib32] & 0xf) as f32) * 0.25f32;
            let db1 = d * (0.5f32 + (scales[ib32] >> 4) as f32) * 0.25f32;
            let o = &mut out[32 * ib32..32 * ib32 + 32];
            for l in 0..4usize {
                let db = if l < 2 { db0 } else { db1 };
                let q = rd16(blk, 2 + 2 * (4 * ib32 + l));
                let sign7 = (q >> 9) as u32;
                let sign8 = (sign7 as u8) | (((sign7.count_ones() & 1) as u8) << 7);
                let g = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                for k in 0..8usize {
                    let s = if (sign8 & (1 << k)) != 0 { -1.0f32 } else { 1.0f32 };
                    o[8 * l + k] = db * (g[k] as f32) * s;
                }
            }
        }
    }
}

/// IQ2_XXS block (66 B): f16 d, 64 B qs (8 sub-blocks of 4 B grid + 4 B signscale).
pub fn deq_iq2_xxs(b: &[u8], y: &mut [f32]) {
    use iq_tables::IQ2XXS_GRID;
    for (blk, out) in b.chunks_exact(66).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let qs = &blk[2..66];
        for ib32 in 0..8usize {
            let aux32 = rd32(qs, 8 * ib32 + 4);
            let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.25f32;
            let o = &mut out[32 * ib32..32 * ib32 + 32];
            for l in 0..4usize {
                let sign7 = (aux32 >> (7 * l)) & 127;
                let sign8 = (sign7 as u8) | (((sign7.count_ones() & 1) as u8) << 7);
                let g = IQ2XXS_GRID[qs[8 * ib32 + l] as usize].to_le_bytes();
                for k in 0..8usize {
                    let s = if (sign8 & (1 << k)) != 0 { -1.0f32 } else { 1.0f32 };
                    o[8 * l + k] = db * (g[k] as f32) * s;
                }
            }
        }
    }
}

/// IQ1_M block (56 B): 32 B qs, 16 B qh, 4 x u16 scales (top nibbles form f16 d).
pub fn deq_iq1_m(b: &[u8], y: &mut [f32]) {
    use iq_tables::IQ1S_GRID;
    const IQ1M_DELTA: f32 = 0.125;
    for (blk, out) in b.chunks_exact(56).zip(y.chunks_exact_mut(QK_K)) {
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let sc = [rd16(blk, 48), rd16(blk, 50), rd16(blk, 52), rd16(blk, 54)];
        let d_bits = ((sc[0] >> 12) & 0xf)
            | (((sc[1] >> 12) & 0xf) << 4)
            | (((sc[2] >> 12) & 0xf) << 8)
            | (((sc[3] >> 12) & 0xf) << 12);
        let d = f16_to_f32(d_bits);
        for ib16 in 0..16usize {
            let ib64 = ib16 / 4;
            let s3 = (sc[ib64] >> (3 * (ib16 & 3))) & 7;
            let dl = d * (2 * s3 as i32 + 1) as f32;
            let qhb = qh[ib16];
            let o = &mut out[16 * ib16..16 * ib16 + 16];
            for l in 0..2usize {
                let qn = (qhb >> (4 * l)) & 0xf;
                let delta = if (qn & 8) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA };
                let gidx = (qs[2 * ib16 + l] as usize) | (((qn & 7) as usize) << 8);
                let g = IQ1S_GRID[gidx].to_le_bytes();
                for k in 0..8usize {
                    o[8 * l + k] = dl * (g[k] as i8 as f32 + delta);
                }
            }
        }
    }
}

/// Dequantise `y.len()` elements of type `ty` from `b`. `y.len()` must be a multiple of the block size and
/// `b` must hold exactly those blocks.
pub fn dequantize(ty: GgmlType, b: &[u8], y: &mut [f32]) {
    let n = y.len() as u64;
    assert_eq!(
        n % ty.block_size(),
        0,
        "{ty}: {n} not a multiple of the block size"
    );
    assert_eq!(
        b.len() as u64,
        ty.row_bytes(n),
        "{ty}: byte length mismatch"
    );
    match ty {
        GgmlType::F32 => {
            for (o, c) in y.iter_mut().zip(b.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (o, c) in y.iter_mut().zip(b.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::BF16 => {
            for (o, c) in y.iter_mut().zip(b.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q8_0 => deq_q8_0(b, y),
        GgmlType::Q4_K => deq_q4_k(b, y),
        GgmlType::Q5_K => deq_q5_k(b, y),
        GgmlType::Q6_K => deq_q6_k(b, y),
        GgmlType::IQ4_NL => deq_iq4_nl(b, y),
        GgmlType::IQ4_XS => deq_iq4_xs(b, y),
        GgmlType::IQ3_S => deq_iq3_s(b, y),
        GgmlType::IQ3_XXS => deq_iq3_xxs(b, y),
        GgmlType::IQ2_S => deq_iq2_s(b, y),
        GgmlType::IQ2_XS => deq_iq2_xs(b, y),
        GgmlType::IQ2_XXS => deq_iq2_xxs(b, y),
        GgmlType::IQ1_M => deq_iq1_m(b, y),
        t => panic!("dequantize: type {t} is not used by this model"),
    }
}

/// Convenience: dequantise rows `[r0, r0 + n)` of a model tensor.
pub fn dequantize_rows(m: &gguf::Model, t: &gguf::TensorInfo, r0: u64, n: u64) -> Vec<f32> {
    let mut y = vec![0f32; (t.row_len() * n) as usize];
    dequantize(t.ty, m.rows(t, r0, n), &mut y);
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_conversion_all_values() {
        // compare against a straightforward formula for every finite half
        for h in 0u16..=0xffff {
            let e = (h >> 10) & 0x1f;
            let m = (h & 0x3ff) as f64;
            let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
            let v = f16_to_f32(h);
            if e == 31 {
                assert!(if m == 0.0 {
                    v.is_infinite()
                } else {
                    v.is_nan()
                });
                continue;
            }
            let want = if e == 0 {
                s * m * 2f64.powi(-24)
            } else {
                s * (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15)
            };
            assert_eq!(v as f64, want, "h={h:#06x}");
            assert_eq!(v.is_sign_negative(), s < 0.0);
        }
    }
}
