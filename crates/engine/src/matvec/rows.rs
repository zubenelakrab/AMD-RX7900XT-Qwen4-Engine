//! Which shapes run on a rows-walking kernel (`kernels/mvr_*.comp`, `mvd_*.comp`) instead of the skeleton,
//! and the shape knobs of every mat-vec kernel ([`Shapes`]).

use gguf::GgmlType;
use gpu::kernels;

/// Shape knobs of the mat-vec kernels. [`Shapes::from_env`] is what the engine runs: the defaults below
/// unless an environment variable says otherwise (A/B runs and sweeps; `--test matvec mv_shapes` walks
/// them in one process). None of them changes a result bit except where noted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shapes {
    /// `MVR=0`: routed experts on the skeleton (sums in another order).
    pub mvr: bool,
    /// Rows per workgroup of `mvr_iq4_xs` and `mvr_q4_k` (`MVR_RPG` sets both, `MVR_RPG_IQ4` /
    /// `MVR_RPG_Q4K` one).
    pub mvr_rpg: [u32; 2],
    /// `MVR_DEDUP=1`: one workgroup serves every window column that picked an expert
    /// (`inc/expert_slots.glsl`; the kernels at `NCOL` = columns pick a row walk for one or two columns by
    /// the hit count, `inc/mvr_*_walk.glsl`). Off by default: every column reads its eight experts itself,
    /// the 1-column kernel on 8 · columns slots. The shared read is the same bits (`mv_cols`) but not
    /// faster in the window: +0.1 … +0.2 ms at 3 columns, −0.04 … −0.08 at 4 (TODO K3; its first form,
    /// which computed all NCOL columns in every workgroup, cost +0.43 / +0.57 ms, TODO K6).
    pub dedup: bool,
    /// Codebook lookup of `mvr_iq4_xs` (`MVR_LUT`, TODO K10): 0 = the constant array, which the compiler
    /// puts in memory (one vector memory load per weight), 1 = in workgroup-shared memory (default: 8.4 →
    /// 7.2 µs per gate matrix in cold chains, a 3-column window −2.7 … −3.0 %), 2 = a shared table of all
    /// 256 bytes, both nibbles per lookup (fewer instructions, but slower than 1 at 2+ slots). The same
    /// bits in every form.
    pub mvr_lut: u32,
    /// `MVR_Q4B=0`: `mvr_q4_k` extracts each nibble before converting it instead of masking a word's four
    /// at once and converting bytes (TODO K10). The same bits.
    pub mvr_q4b: bool,
    /// `MVD`: which dense shapes run on a rows-walking kernel — unset or `1` = both, `0` = none (the
    /// skeleton, which sums in another order), else a list of types (`q5_k,q8_0`).
    pub mvd_q5_k: bool,
    pub mvd_q8_0: bool,
    /// Rows per workgroup of `mvd_q5_k` (`MVD_RPG`; the kernel keeps its partial sums of at most 32
    /// iterations of 4 row streams).
    pub mvd_rpg: u32,
    /// Rows per workgroup and threads per workgroup of `mvd_q8_0` (`MVD8_RPG`: 8, 16, 32 or 64, the
    /// kernel keeps the wave sums of at most 64 rows; `MVD8_WG`: 128 or 256 = one or two row streams).
    /// 16 rows give 128 workgroups for the 2048 rows of `ssm_out`; in the window 8 / 128, 16 / 128 and
    /// 16 / 256 are within 0.4 % of each other, 8 / 256 is 1.4 % slower.
    pub mvd8: (u32, u32),
    /// Wave size of every mat-vec pipeline (`MV_WAVE`: 32 or 64). The kernels reduce inside 32-lane
    /// halves either way.
    pub wave: u32,
    /// Wave size of `mvd_q5_k` (`MVD_WAVE`) and `mvd_q8_0` (`MVD8_WAVE`) where it is not [`Shapes::wave`].
    pub mvd_wave: [Option<u32>; 2],
    /// `MV_WAVE4` (TODO Z4): wave size of every mat-vec in a 4-column window (routed: 32 slots), over
    /// [`Shapes::wave`] and [`Shapes::mvd_wave`]. Default 64 since Z4 (the same bits: `mv_cols`,
    /// `window_vs_steps`; a 4-column window −75 … −126 µs, suffix rounds ≈ 1 % shorter); `MV_WAVE4=32` = the
    /// form before. At 3 columns wave64 costs ≈ 200 µs (Z1), so the other widths keep their wave size.
    pub wave4: Option<u32>,
    /// `MV_WG`: threads per workgroup of the skeleton (64, 128 or 256) instead of its rule.
    pub wg: Option<u32>,
    /// `MV_RULES`: skeleton shapes for single matrices, `type/K/rows=lanes x threads` separated by
    /// commas (`q8_0/2048/8192=32x256,f32/2048/256=16x64`), instead of `default_lpr` and the workgroup
    /// rule. Other lanes per row sum in another order.
    pub rules: [Option<Rule>; 8],
    /// `MV_NARROW` (same syntax as `MV_RULES`): from `narrow_cols` columns on (`MV_NARROW_COLS`, default
    /// 4) these skeleton shapes run with the lanes and threads named here, each lane standing in for the
    /// lanes of the shape's own form (`VLPR` in `inc/matvec.glsl`): the same bits as at fewer columns.
    /// The lanes must divide the own form's lanes.
    pub narrow: [Option<Rule>; 8],
    pub narrow_cols: u32,
    /// `AMD_ENGINE_MVR_IQ_FAST=1` (opt-in, default off): W16 wide loads + branchless sign-XOR + AHEAD=2 + tuned rpg for SC117 mvr_iq*.
    pub mvr_iq_fast: bool,
    pub mvr_iq_rpg: [u32; 2],
    /// `AMD_ENGINE_MVD_Q6_K` (`1` | `2048` | `4096`, default off): rows-walking wide-load Q6_K kernel.
    pub mvd_q6_k: (bool, bool),
    pub mvd6_rpg: u32,
    /// `AMD_ENGINE_MVD_Q4_K` (`1` | `2048` | `4096`, default off): rows-walking wide-load Q4_K kernel.
    pub mvd_q4_k: (bool, bool),
    /// `AMD_ENGINE_MVD_IQ4_XS` (`1` | `2048` | `4096`, default off): rows-walking LDS-LUT wide-load IQ4_XS kernel.
    pub mvd_iq4_xs: (bool, bool),
    /// `AMD_ENGINE_MVD_Q5_K_4096=1` (default off): extend mvd_q5_k to K=4096 (ssm_out).
    pub mvd_q5_k_4096: bool,
    /// `AMD_ENGINE_MVD_Q8_512=1` (default off): half-wave rows-walking Q8_0 for K=512 (sh_down).
    pub mvd_q8_512: bool,
    /// `AMD_ENGINE_MVD_BF16=1` (default off): rows-walking BF16 for K=2048 (beta_alpha, attn_k/v, indexer).
    pub mvd_bf16: bool,
    pub mvd_d_rpg: u32,
    pub mvd_d2048_rpg: u32,
    pub mvd_d2048_8k_rpg: Option<u32>,
    pub mvd_d4096_rpg: u32,
    pub mvd6_rpg_1: u32,
}

/// The default of [`Shapes::narrow`] (TODO K5, second run: −1.1 … −2.0 % of a 4-column window; `attn_q` 16 →
/// 4 lanes, the Q8_0 matrices with K 2048 and 512 rows 32 → 8, the shared down 8 → 4). `MV_NARROW=` (empty)
/// turns it off.
const NARROW: [Option<Rule>; 8] = [
    q8_rule(2048, 8192, 4, 256),
    q8_rule(2048, 512, 8, 64),
    q8_rule(512, 2048, 4, 256),
    None, None, None, None, None,
];

const NARROW_SC117: [Option<Rule>; 8] = [
    Some(Rule { ty: GgmlType::Q4_K, k: 2048, rows: 12288, lpr: 16, wg: 256 }),
    Some(Rule { ty: GgmlType::Q4_K, k: 2048, rows: 8192, lpr: 16, wg: 256 }),
    Some(Rule { ty: GgmlType::Q4_K, k: 4096, rows: 2048, lpr: 16, wg: 256 }),
    None, None, None, None, None,
];

const fn q8_rule(k: u64, rows: u32, lpr: u32, wg: u32) -> Option<Rule> {
    Some(Rule {
        ty: GgmlType::Q8_0,
        k,
        rows,
        lpr,
        wg,
    })
}

/// A skeleton shape for one matrix shape ([`Shapes::rules`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub ty: GgmlType,
    pub k: u64,
    pub rows: u32,
    /// Lanes per row.
    pub lpr: u32,
    /// Threads per workgroup.
    pub wg: u32,
}

/// Parses an `MV_RULES` / `MV_NARROW` list (`type/K/rows=lanes x threads`, comma-separated).
pub fn parse_rules<const N: usize>(list: &str) -> [Option<Rule>; N] {
    let mut rules = [None; N];
    let num = |v: &str| -> u32 { v.parse().unwrap_or_else(|_| panic!("MV_RULES: {v}")) };
    for (i, item) in list.split(',').filter(|i| !i.is_empty()).enumerate() {
        let (shape, form) = item
            .split_once('=')
            .unwrap_or_else(|| panic!("MV_RULES: {item}"));
        let s: Vec<&str> = shape.split('/').collect();
        let (lpr, wg) = form
            .split_once('x')
            .unwrap_or_else(|| panic!("MV_RULES: {item}"));
        assert_eq!(s.len(), 3, "MV_RULES: {item}");
        let ty = (crate::matvec::TYPES.into_iter())
            .find(|t| t.to_string().eq_ignore_ascii_case(s[0]))
            .unwrap_or_else(|| panic!("MV_RULES: type {}", s[0]));
        let r = Rule {
            ty,
            k: num(s[1]) as u64,
            rows: num(s[2]),
            lpr: num(lpr),
            wg: num(wg),
        };
        assert!(
            matches!(r.lpr, 4 | 8 | 16 | 32) && matches!(r.wg, 64 | 128 | 256),
            "MV_RULES: {item}"
        );
        *rules.get_mut(i).expect("MV_RULES / MV_NARROW: too many") = Some(r);
    }
    rules
}

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .map(|v| v.parse().unwrap_or_else(|_| panic!("{name}={v}")))
}

impl Shapes {
    pub const DEFAULT: Shapes = Shapes {
        mvr: true,
        mvr_rpg: [32, 64],
        dedup: false,
        mvr_lut: 1,
        mvr_q4b: true,
        mvd_q5_k: true,
        mvd_q8_0: true,
        mvd_rpg: 64,
        mvd8: (16, 256),
        wave: 32,
        mvd_wave: [None; 2],
        wave4: Some(64),
        wg: None,
        rules: [None; 8],
        narrow: NARROW,
        narrow_cols: 4,
        mvr_iq_fast: false,
        mvr_iq_rpg: [32, 128],
        mvd_q6_k: (false, false),
        mvd6_rpg: 16,
        mvd_q4_k: (false, false),
        mvd_iq4_xs: (false, false),
        mvd_q5_k_4096: false,
        mvd_q8_512: false,
        mvd_bf16: false,
        mvd_d_rpg: 16,
        mvd_d2048_rpg: 16,
        mvd_d2048_8k_rpg: None,
        mvd_d4096_rpg: 16,
        mvd6_rpg_1: 16,
    };

    /// The defaults with the environment's overrides, read once per process.
    pub fn from_env() -> Shapes {
        static ENV: std::sync::OnceLock<Shapes> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| {
            let d = Shapes::DEFAULT;
            let mvd = std::env::var("MVD").ok();
            let mvd_on = |ty: &str| match mvd.as_deref() {
                None | Some("1") => true,
                Some(list) => list.split(',').any(|t| t == ty),
            };
            let both = env_u32("MVR_RPG");
            let s = Shapes {
                mvr: std::env::var("MVR").map_or(true, |v| v != "0"),
                mvr_rpg: [
                    env_u32("MVR_RPG_IQ4").or(both).unwrap_or(d.mvr_rpg[0]),
                    env_u32("MVR_RPG_Q4K").or(both).unwrap_or(d.mvr_rpg[1]),
                ],
                dedup: std::env::var("MVR_DEDUP").map_or(d.dedup, |v| v != "0"),
                mvr_lut: env_u32("MVR_LUT").unwrap_or(d.mvr_lut),
                mvr_q4b: std::env::var("MVR_Q4B").map_or(d.mvr_q4b, |v| v != "0"),
                mvd_q5_k: mvd_on("q5_k"),
                mvd_q8_0: mvd_on("q8_0"),
                mvd_rpg: env_u32("MVD_RPG").unwrap_or(d.mvd_rpg),
                mvd8: (
                    env_u32("MVD8_RPG").unwrap_or(d.mvd8.0),
                    env_u32("MVD8_WG").unwrap_or(d.mvd8.1),
                ),
                wave: env_u32("MV_WAVE").unwrap_or(d.wave),
                mvd_wave: [env_u32("MVD_WAVE"), env_u32("MVD8_WAVE")],
                wave4: env_u32("MV_WAVE4").or(d.wave4),
                wg: env_u32("MV_WG"),
                rules: parse_rules(&std::env::var("MV_RULES").unwrap_or_default()),
                narrow: match std::env::var("MV_NARROW") {
                    Ok(v) => parse_rules(&v),
                    Err(_) if std::env::var("AMD_ENGINE_DENSE_VLPR").as_deref() == Ok("1") => NARROW_SC117,
                    Err(_) => d.narrow,
                },
                narrow_cols: env_u32("MV_NARROW_COLS").unwrap_or(
                    if std::env::var("AMD_ENGINE_DENSE_VLPR").as_deref() == Ok("1") { 2 } else { d.narrow_cols }
                ),
                mvr_iq_fast: std::env::var("AMD_ENGINE_MVR_IQ_FAST").as_deref() == Ok("1"),
                mvr_iq_rpg: [
                    env_u32("MVR_IQ_RPG_2048").unwrap_or(d.mvr_iq_rpg[0]),
                    env_u32("MVR_IQ_RPG_512").unwrap_or(d.mvr_iq_rpg[1]),
                ],
                mvd_q6_k: match std::env::var("AMD_ENGINE_MVD_Q6_K").as_deref() {
                    Ok("1") | Ok("both") => (true, true),
                    Ok("2048") => (true, false),
                    Ok("4096") => (false, true),
                    _ => (false, false),
                },
                mvd6_rpg: env_u32("MVD6_RPG").unwrap_or(d.mvd6_rpg),
                mvd_q4_k: match std::env::var("AMD_ENGINE_MVD_Q4_K").as_deref() {
                    Ok("1") | Ok("both") => (true, true),
                    Ok("2048") => (true, false),
                    Ok("4096") => (false, true),
                    _ => (false, false),
                },
                mvd_iq4_xs: match std::env::var("AMD_ENGINE_MVD_IQ4_XS").as_deref() {
                    Ok("1") | Ok("both") => (true, true),
                    Ok("2048") => (true, false),
                    Ok("4096") => (false, true),
                    _ => (false, false),
                },
                mvd_q5_k_4096: std::env::var("AMD_ENGINE_MVD_Q5_K_4096").as_deref() == Ok("1"),
                mvd_q8_512: std::env::var("AMD_ENGINE_MVD_Q8_512").as_deref() == Ok("1"),
                mvd_bf16: std::env::var("AMD_ENGINE_MVD_BF16").as_deref() == Ok("1"),
                mvd_d_rpg: env_u32("MVDD_RPG").unwrap_or(d.mvd_d_rpg),
                mvd_d2048_rpg: env_u32("MVD_D2048_RPG")
                    .or_else(|| env_u32("MVDD_RPG"))
                    .unwrap_or(d.mvd_d2048_rpg),
                mvd_d2048_8k_rpg: env_u32("MVD_D2048_8K_RPG"),
                mvd_d4096_rpg: env_u32("MVD_D4096_RPG")
                    .or_else(|| env_u32("MVDD_RPG"))
                    .unwrap_or(d.mvd_d4096_rpg),
                mvd6_rpg_1: env_u32("MVD6_RPG_1").unwrap_or(d.mvd6_rpg_1),
            };
            s.check();
            s
        })
    }

    /// Panics on a shape a kernel cannot take.
    pub fn check(&self) {
        let s = self;
        // `mvr_iq4_xs` keeps the partial sums of at most 32 iterations of 4 row streams
        assert!(
            (4..=128).contains(&s.mvr_rpg[0]),
            "MVR_RPG_IQ4 {}",
            s.mvr_rpg[0]
        );
        assert!(s.mvr_lut <= 2, "MVR_LUT {}", s.mvr_lut);
        assert!(
            (16..=2048).contains(&s.mvr_rpg[1]),
            "MVR_RPG_Q4K {}",
            s.mvr_rpg[1]
        );
        assert!(
            (4..=128).contains(&s.mvd_rpg) && s.mvd_rpg.is_multiple_of(4),
            "MVD_RPG {}",
            s.mvd_rpg
        );
        assert!(
            matches!(s.mvd8.0, 8 | 16 | 32 | 64),
            "MVD8_RPG {}",
            s.mvd8.0
        );
        assert!(matches!(s.mvd8.1, 128 | 256), "MVD8_WG {}", s.mvd8.1);
        assert!(matches!(s.wave, 32 | 64), "MV_WAVE {}", s.wave);
        assert!(
            s.mvd_wave.iter().all(|w| matches!(w, None | Some(32 | 64))),
            "MVD_WAVE / MVD8_WAVE {:?}",
            s.mvd_wave
        );
        assert!(
            matches!(s.wave4, None | Some(32 | 64)),
            "MV_WAVE4 {:?}",
            s.wave4
        );
        assert!(
            matches!(s.wg, None | Some(64 | 128 | 256)),
            "MV_WG {:?}",
            s.wg
        );
    }

    /// The skeleton shape `MV_RULES` names for a matrix shape, if any.
    pub(super) fn rule(&self, ty: GgmlType, k: u64, rows: u32) -> Option<Rule> {
        (self.rules.iter().flatten().copied()).find(|r| (r.ty, r.k, r.rows) == (ty, k, rows))
    }

    /// The narrower skeleton shape `MV_NARROW` names for a matrix shape at `cols` columns, if any.
    pub(super) fn narrow(&self, ty: GgmlType, k: u64, rows: u32, cols: u32) -> Option<Rule> {
        (self.narrow.iter().flatten().copied())
            .find(|r| (r.ty, r.k, r.rows) == (ty, k, rows))
            .filter(|_| cols >= self.narrow_cols)
    }

    /// The rows-walking kernel for a routed-expert shape, with its rows per workgroup and the form of
    /// its decoder (its constant 1: [`Shapes::mvr_lut`] or [`Shapes::mvr_q4b`]).
    pub(super) fn rows_kernel(
        &self,
        ty: GgmlType,
        k: u64,
        rows: u32,
    ) -> Option<(&'static str, &'static [u8], u32, u32)> {
        if !self.mvr {
            return None;
        }
        match (ty, k) {
            (GgmlType::IQ4_XS, 2048) if rows >= 64 => Some((
                "mvr_iq4_xs",
                kernels::MVR_IQ4_XS,
                self.mvr_rpg[0],
                self.mvr_lut,
            )),
            (GgmlType::Q4_K, 512) if rows >= 64 => Some((
                "mvr_q4_k",
                kernels::MVR_Q4_K,
                self.mvr_rpg[1],
                self.mvr_q4b as u32,
            )),
            (GgmlType::IQ3_S, 2048) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq3_s_2048_fast", kernels::MVR_IQ3_S_2048_FAST, self.mvr_iq_rpg[0], 2)),
            (GgmlType::IQ3_S, 512) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq3_s_512_fast", kernels::MVR_IQ3_S_512_FAST, self.mvr_iq_rpg[1], 3)),
            (GgmlType::IQ3_XXS, 2048) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq3_xxs_2048_fast", kernels::MVR_IQ3_XXS_2048_FAST, self.mvr_iq_rpg[0], 2)),
            (GgmlType::IQ3_XXS, 512) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq3_xxs_512_fast", kernels::MVR_IQ3_XXS_512_FAST, self.mvr_iq_rpg[1], 3)),
            (GgmlType::IQ2_S, 2048) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq2_s_2048_fast", kernels::MVR_IQ2_S_2048_FAST, self.mvr_iq_rpg[0], 2)),
            (GgmlType::IQ2_S, 512) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq2_s_512_fast", kernels::MVR_IQ2_S_512_FAST, self.mvr_iq_rpg[1], 3)),
            (GgmlType::IQ2_XS, 2048) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq2_xs_2048_fast", kernels::MVR_IQ2_XS_2048_FAST, self.mvr_iq_rpg[0], 2)),
            (GgmlType::IQ2_XS, 512) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq2_xs_512_fast", kernels::MVR_IQ2_XS_512_FAST, self.mvr_iq_rpg[1], 3)),
            (GgmlType::IQ2_XXS, 2048) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq2_xxs_2048_fast", kernels::MVR_IQ2_XXS_2048_FAST, self.mvr_iq_rpg[0], 2)),
            (GgmlType::IQ2_XXS, 512) if rows >= 64 && !self.dedup && self.mvr_iq_fast => Some(("mvr_iq2_xxs_512_fast", kernels::MVR_IQ2_XXS_512_FAST, self.mvr_iq_rpg[1], 3)),
            (GgmlType::IQ3_S, 2048) if rows >= 64 && !self.dedup => Some(("mvr_iq3_s_2048", kernels::MVR_IQ3_S_2048, self.mvr_rpg[0], 0)),
            (GgmlType::IQ3_S, 512) if rows >= 64 && !self.dedup => Some(("mvr_iq3_s_512", kernels::MVR_IQ3_S_512, self.mvr_rpg[1], 1)),
            (GgmlType::IQ3_XXS, 2048) if rows >= 64 && !self.dedup => Some(("mvr_iq3_xxs_2048", kernels::MVR_IQ3_XXS_2048, self.mvr_rpg[0], 0)),
            (GgmlType::IQ3_XXS, 512) if rows >= 64 && !self.dedup => Some(("mvr_iq3_xxs_512", kernels::MVR_IQ3_XXS_512, self.mvr_rpg[1], 1)),
            (GgmlType::IQ2_S, 2048) if rows >= 64 && !self.dedup => Some(("mvr_iq2_s_2048", kernels::MVR_IQ2_S_2048, self.mvr_rpg[0], 0)),
            (GgmlType::IQ2_S, 512) if rows >= 64 && !self.dedup => Some(("mvr_iq2_s_512", kernels::MVR_IQ2_S_512, self.mvr_rpg[1], 1)),
            (GgmlType::IQ2_XS, 2048) if rows >= 64 && !self.dedup => Some(("mvr_iq2_xs_2048", kernels::MVR_IQ2_XS_2048, self.mvr_rpg[0], 0)),
            (GgmlType::IQ2_XS, 512) if rows >= 64 && !self.dedup => Some(("mvr_iq2_xs_512", kernels::MVR_IQ2_XS_512, self.mvr_rpg[1], 1)),
            (GgmlType::IQ2_XXS, 2048) if rows >= 64 && !self.dedup => Some(("mvr_iq2_xxs_2048", kernels::MVR_IQ2_XXS_2048, self.mvr_rpg[0], 0)),
            (GgmlType::IQ2_XXS, 512) if rows >= 64 && !self.dedup => Some(("mvr_iq2_xxs_512", kernels::MVR_IQ2_XXS_512, self.mvr_rpg[1], 1)),
            _ => None,
        }
    }

    /// The rows-walking kernel for a dense shape with 1..=4 real columns (TODO K2): the GDN projection
    /// `attn_qkv_gate`, the only Q5_K matrix with K = 2048 that is multiplied, and the Q8_0 matrices with
    /// K = 4096, `ssm_out` and `attn_output`.
    pub fn dense_rows_kernel(&self, ty: GgmlType, k: u64, rows: u32) -> Option<DenseRows> {
        match (ty, k) {
            (GgmlType::Q5_K, 2048) if rows >= 64 && self.mvd_q5_k => Some(DenseRows {
                name: "mvd_q5_k",
                spv: kernels::MVD_Q5_K,
                rpg: self.mvd_rpg,
                wg: 0,
                wave: self.mvd_wave[0].unwrap_or(self.wave),
            }),
            (GgmlType::Q5_K, 4096) if rows >= 64 && self.mvd_q5_k_4096 => Some(DenseRows {
                name: "mvd_q5_k",
                spv: kernels::MVD_Q5_K,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::Q8_0, 4096) if rows >= 64 && self.mvd_q8_0 => Some(DenseRows {
                name: "mvd_q8_0",
                spv: kernels::MVD_Q8_0,
                rpg: self.mvd8.0,
                wg: self.mvd8.1,
                wave: self.mvd_wave[1].unwrap_or(self.wave),
            }),
            (GgmlType::Q8_0, 512) if rows >= 64 && self.mvd_q8_512 => Some(DenseRows {
                name: "mvd_q8_0_512",
                spv: kernels::MVD_Q8_0_512,
                rpg: 26, // 79 WGs + 4 moe_route WGs = 83 <= 84 CUs (1 wave!)
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::Q6_K, 2048) if rows >= 64 && self.mvd_q6_k.0 => Some(DenseRows {
                name: "mvd_q6_k",
                spv: kernels::MVD_Q6_K,
                rpg: self.mvd6_rpg.min(rows.div_ceil(84).next_multiple_of(4).max(4)),
                wg: 64,
                wave: self.wave,
            }),
            (GgmlType::Q6_K, 4096) if rows >= 64 && self.mvd_q6_k.1 => Some(DenseRows {
                name: "mvd_q6_k",
                spv: kernels::MVD_Q6_K,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::Q6_K, 6144) if rows >= 64 && self.mvd_q6_k.1 => Some(DenseRows {
                name: "mvd_q6_k_wide",
                spv: kernels::MVD_Q6_K_WIDE,
                rpg: 16,
                wg: 192,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 2048) if rows >= 64 && self.mvd_q4_k.0 => Some(DenseRows {
                name: "mvd_q4_k",
                spv: kernels::MVD_Q4_K,
                rpg: if rows == 6144 {
                    // 6144 / 76 = 81 WGs <= 84 CUs: fits gate + up in 2.0 exact waves (zero tail wave).
                    76
                } else {
                    (if rows <= 8192 {
                        self.mvd_d2048_8k_rpg.unwrap_or(self.mvd_d2048_rpg)
                    } else {
                        self.mvd_d2048_rpg
                    })
                    .min(rows.div_ceil(84).next_multiple_of(4).max(4))
                },
                wg: 64,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 4096) if rows >= 64 && self.mvd_q4_k.1 => Some(DenseRows {
                name: "mvd_q4_k",
                spv: kernels::MVD_Q4_K,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 6144) if rows >= 64 && self.mvd_q4_k.1 => Some(DenseRows {
                name: "mvd_q4_k_wide",
                spv: kernels::MVD_Q4_K_WIDE,
                rpg: 16,
                wg: 192,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 10240) if rows >= 64 && self.mvd_q4_k.1 => Some(DenseRows {
                name: "mvd_q4_k_wide",
                spv: kernels::MVD_Q4_K_WIDE,
                rpg: 16,
                wg: 320,
                wave: self.wave,
            }),
            (GgmlType::IQ4_XS, 2048) if rows >= 64 && self.mvd_iq4_xs.0 => Some(DenseRows {
                name: "mvd_iq4_xs",
                spv: kernels::MVD_IQ4_XS,
                rpg: if rows <= 8192 {
                    self.mvd_d2048_8k_rpg.unwrap_or(self.mvd_d2048_rpg)
                } else {
                    self.mvd_d2048_rpg
                },
                wg: 64,
                wave: self.wave,
            }),
            (GgmlType::IQ4_XS, 4096) if rows >= 64 && self.mvd_iq4_xs.1 => Some(DenseRows {
                name: "mvd_iq4_xs",
                spv: kernels::MVD_IQ4_XS,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::BF16, 2048) if rows >= 64 && self.mvd_bf16 => Some(DenseRows {
                name: "mvd_bf16",
                spv: kernels::MVD_BF16,
                rpg: if rows <= 256 { 4 } else { 8 },
                wg: 0,
                wave: self.wave,
            }),
            _ => None,
        }
    }
}

/// A rows-walking kernel with real columns (`kernels/mvd_*.comp`) and its shape.
#[derive(Clone, Copy)]
pub struct DenseRows {
    pub name: &'static str,
    pub spv: &'static [u8],
    /// Rows per workgroup.
    pub rpg: u32,
    /// Threads per workgroup where the kernel takes them as its constant 1, else 0.
    pub wg: u32,
    /// Wave size of its pipeline.
    pub wave: u32,
}

/// [`Shapes::dense_rows_kernel`] of the process's shapes ([`Shapes::from_env`]).
pub fn dense_rows_kernel(ty: GgmlType, k: u64, rows: u32) -> Option<DenseRows> {
    Shapes::from_env().dense_rows_kernel(ty, k, rows)
}

/// Shader specialization and dispatch depth for a skeleton mat-vec.
pub(super) struct Columns {
    pub unroll: bool,
    pub ncol: u32,
    pub wave: u32,
    pub groups_z: u32,
}

/// Issue #13: unrolling changes the addition tree, so keep it identical at every width.
/// Give each column its own workgroup in Z and reuse the step pipeline, including its
/// wave size. Grid Y remains available for indexed batches.
pub(super) fn skeleton_columns(
    ty: GgmlType,
    units_per_lane: u32,
    cols: u32,
    step_wave: u32,
    window_wave: u32,
) -> Columns {
    let unroll =
        units_per_lane >= 8 && matches!(ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::Q8_0);
    if unroll {
        Columns {
            unroll,
            ncol: 1,
            wave: step_wave,
            groups_z: cols,
        }
    } else {
        Columns {
            unroll,
            ncol: cols,
            wave: window_wave,
            groups_z: 1,
        }
    }
}
