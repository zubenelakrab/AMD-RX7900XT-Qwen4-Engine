//! Generation loop with MTP speculation (TODO 6.1 / 6.5), the driver of research/01 §9.3 on the GPU:
//!
//! ```text
//! round:  drafts d_1..d_n = Decoder::draft(id_last, pos0, n)          (MTP block, greedy, chained)
//!         window [id_last, d_1..d_n] at pos0                          (trunk, one sample per column)
//!         accept: walk the columns; column i's sample t_i is taken; stop when t_i != d_{i+1} or t_i ends
//!         the generation; if every draft matched, the last column's sample is taken too
//!         id_last = the last taken sample, pos0 += columns accepted
//! ```
//! The trunk verifies by "sample and compare" (llama.cpp's greedy-draft rule), and every window column is
//! bit-identical to a plain step, so the produced tokens are the same with speculation on and off — for
//! greedy decoding and for sampling with the same random stream (one draw per produced token: the draws
//! of rejected columns are handed back).

use crate::decode::{CKPT_SLOTS, Decoder, MAX_COLS, Parked};
use crate::sample::N_VOCAB;
use crate::sample::{Mt19937, SampleParams};
use gpu::Result;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

/// Live position of the running prompt feed, for monitors (the server's /metrics): the prompt index the
/// prefill loop has reached and the index it started from (the part a kept state already held).
/// Written by [`generate_in`] only; nothing reads them inside the engine.
pub static LIVE_PREFILL_POS: AtomicU64 = AtomicU64::new(0);
pub static LIVE_PREFILL_START: AtomicU64 = AtomicU64::new(0);

mod chunks;
use chunks::{CHUNK_MIN, Chunks};
mod generate;
mod images;
pub use images::ImageCells;
mod resume;
pub use generate::*;
use resume::resume;
mod timeline;
pub use timeline::Timeline;
mod stats;
pub use stats::*;
mod adaptive;
pub use adaptive::Ctrl;
mod depth;
pub use depth::Depth;
mod accept;
pub use accept::{Verdict, column_draws, commit_draws, verdict};
mod session;
pub mod suffix;
pub use session::{PrefixCacheConfig, Session};
use session::{SWAP_MIN, Shelved, checkpoint, checkpoint_pinned};
use timeline::{Probe, Side};

/// Token ids ranked by frequency in local source code and documentation (`data/draft_vocab.u32`, made by
/// the `draft_vocab` example): the static part of the draft-head shortlist.
static DRAFT_VOCAB: &[u8] = include_bytes!("../../../data/draft_vocab.u32");

/// Calibrated 40,960-token q4x-pl draft shortlist (`data/draft_vocab_pl_q4x.u32`, K-285):
/// all special ids (>= 248,044), all 256 single-byte tokens, BPE merge-rank prior + corpus
/// frequency across Polish, English technical docs, code and JSON. Opt-in via `--draft-vocab q4x-pl`
/// or `AMD_ENGINE_DRAFT_VOCAB=q4x-pl`.
static DRAFT_VOCAB_Q4X_PL: &[u8] = include_bytes!("../../../data/draft_vocab_pl_q4x.u32");

/// Multilingual BPE + code 40,960-token draft shortlist (`data/draft_vocab_bpe_code.u32`):
/// all special ids (>= 248,044), Qwen4's top-32K multilingual BPE merge-rank tokens (bytes, English,
/// Spanish, European, code, math), plus top code/JSON corpus tokens. Opt-in via `--draft-vocab bpe-code`
/// or `AMD_ENGINE_DRAFT_VOCAB=bpe-code`.
static DRAFT_VOCAB_BPE_CODE: &[u8] = include_bytes!("../../../data/draft_vocab_bpe_code.u32");

/// The default draft shortlist (TODO 6.2): every control token (`special`, e.g. the end-of-turn and
/// thinking / tool tags — the frequency list comes from plain text and has none), then the `n` most
/// frequent tokens. Give it to [`Decoder::set_shortlist`].
pub fn draft_vocab(special: &[u32], n: usize) -> Vec<u32> {
    if let Ok(spec) = std::env::var("AMD_ENGINE_DRAFT_VOCAB") {
        let spec = spec.trim();
        if !spec.is_empty() && !spec.eq_ignore_ascii_case("stock") {
            if spec.eq_ignore_ascii_case("q4x-pl") {
                return draft_vocab_q4x_pl(special, n);
            }
            if spec.eq_ignore_ascii_case("bpe-code") {
                return draft_vocab_bpe_code(special, n);
            }
            let b = std::fs::read(spec)
                .unwrap_or_else(|e| panic!("AMD_ENGINE_DRAFT_VOCAB={spec}: {e}"));
            let ids = parse_draft_vocab_bytes(&b)
                .unwrap_or_else(|e| panic!("AMD_ENGINE_DRAFT_VOCAB={spec}: {e}"));
            return draft_vocab_from_ids(special, &ids, n);
        }
    }
    let mut v: Vec<u32> = special.iter().copied().filter(|&t| t < N_VOCAB).collect();
    v.extend(
        DRAFT_VOCAB
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .take(n),
    );
    v
}

/// Deduplicated draft shortlist built from `special` followed by `ranked` ids, capped at `limit`
/// unique valid token ids (`< N_VOCAB`). Preserves exact `limit` static capacity when `ranked`
/// supplies enough unique ids so sampler-slice rounding never drops a 4,096-token slice.
pub fn draft_vocab_from_ids(special: &[u32], ranked: &[u32], limit: usize) -> Vec<u32> {
    let mut seen = vec![false; N_VOCAB as usize];
    let mut out = Vec::with_capacity(limit);
    for &t in special.iter().chain(ranked.iter()) {
        if out.len() >= limit {
            break;
        }
        if t < N_VOCAB && !seen[t as usize] {
            seen[t as usize] = true;
            out.push(t);
        }
    }
    out
}

/// Parses a little-endian `.u32` draft shortlist file.
pub fn parse_draft_vocab_bytes(raw: &[u8]) -> std::result::Result<Vec<u32>, String> {
    if raw.is_empty() || raw.len() % 4 != 0 {
        return Err(format!(
            "draft vocab file size {} is empty or not a multiple of 4 bytes",
            raw.len()
        ));
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Opt-in calibrated q4x-pl draft shortlist (K-285), capped at `limit` unique tokens.
pub fn draft_vocab_q4x_pl(special: &[u32], limit: usize) -> Vec<u32> {
    let ids = parse_draft_vocab_bytes(DRAFT_VOCAB_Q4X_PL).expect("embedded q4x-pl draft vocab");
    draft_vocab_from_ids(special, &ids, limit)
}

/// Opt-in multilingual BPE + code 40,960-token draft shortlist, capped at `limit` unique tokens.
pub fn draft_vocab_bpe_code(special: &[u32], limit: usize) -> Vec<u32> {
    let ids = parse_draft_vocab_bytes(DRAFT_VOCAB_BPE_CODE).expect("embedded bpe-code draft vocab");
    draft_vocab_from_ids(special, &ids, limit)
}

/// `p` for the token that follows `seq` and then `more`, with the draw `rnd`: `hist` = their last
/// `p.n_hist` tokens. With neutral penalties the history stays empty (llama.cpp leaves the penalties
/// sampler out then).
fn with_hist(mut p: SampleParams, rnd: f64, seq: &[u32], more: &[u32]) -> SampleParams {
    p.rnd = rnd;
    let want = if p.penalties_on() {
        p.n_hist as usize
    } else {
        0
    };
    let n = want.min(seq.len() + more.len());
    let from_seq = n.saturating_sub(more.len());
    let tail = seq[seq.len() - from_seq..]
        .iter()
        .chain(&more[more.len() - (n - from_seq)..]);
    for (h, &t) in p.hist.iter_mut().zip(tail) {
        *h = t;
    }
    p.n_hist = n as u32;
    p
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// Test hook of [`Config`]: gets the round index and may change that round's drafts.
pub type Tamper<'a> = &'a mut dyn FnMut(usize, &mut Vec<u32>);

/// Streaming hook of [`Config`].
pub type OnTokens<'a> = &'a mut dyn FnMut(&[u32]) -> bool;

/// What [`generate`] needs besides the prompt.
pub struct Config<'a> {
    /// Tokens to produce at most.
    pub n: usize,
    /// Drafts per round and how many of them to verify ([`Depth`]; [`Depth::Off`] = plain decoding,
    /// no MTP at all).
    pub depth: Depth,
    /// Sampler settings; `rnd` is replaced per token from `rng` (0 without one). `n_hist` = how many
    /// of the last tokens (prompt included, as llama-server counts them) the penalties see, at most
    /// [`crate::sample::MAX_HIST`]; `hist` is filled per token, and per window column with the drafts
    /// before it, so speculation does not change the result.
    pub params: SampleParams,
    pub eog: &'a [u32],
    /// Test hook: may change the drafts of a round (round index, drafts) before they are verified.
    pub tamper: Option<Tamper<'a>>,
    /// Download the logits behind the first produced token (1 MB; for tests).
    pub first_logits: bool,
    /// Feed the prompt through quiet windows of [`MAX_COLS`] tokens instead of single steps.
    pub prompt_window: bool,
    /// Feed the prompt through prefill chunks of 512 / 64 tokens where possible (TODO 7.1). Unlike the
    /// windows this is not bit-identical to steps: the chunk GEMMs round their operands to f16.
    pub prefill: bool,
    /// Take a checkpoint about every this many prompt tokens (0 = only at the prompt end), so a request
    /// whose history was edited resumes near the edit (TODO 7.6).
    pub ckpt_every: usize,
    /// The same every this many produced tokens (0 = never): the next request renders the answer as
    /// history, which leaves the produced sequence somewhere inside it.
    pub ckpt_gen: usize,
    /// Sequences kept in host memory besides the live one (0 = none; see [`Session`]).
    pub park: usize,
    /// Gets the produced tokens as they are taken (one call per step or round, 1 … `depth` + 1
    /// tokens, the end-of-generation token included). `false` ends the generation after them (a stop
    /// string, a client that went away); the session then holds the sequence up to these tokens.
    pub on_tokens: Option<OnTokens<'a>>,
    /// Set from another thread to give up: checked before every prompt chunk / window / step and
    /// before every round. Cancelling leaves the last completed prefix available for reuse.
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
    /// Keep a [`RoundLog`] of every round in [`Stats::log`] (TODO B6).
    pub round_log: bool,
    /// Suffix drafts (TODO C3 / C4): when the sequence's last k tokens occurred earlier in it and k
    /// reaches the policy's minimum for the current region, a round verifies the tokens that followed (up
    /// to `MAX_COLS - 1`) instead of MTP drafts. Only with speculation on; `None` = off. Like any draft
    /// source it cannot change the tokens.
    pub suffix: Option<suffix::SuffixPolicy>,
    /// The prompt's images (TODO V6), in order; their cells hold `<|image_pad|>` in the prompt. Needs a
    /// decoder built with vision ([`Decoder::with_vision`]) and `prefill`.
    pub images: &'a [ImageCells<'a>],
}

impl Config<'_> {
    /// Defaults for serving: prompt checkpoints every 2,048 tokens, generation checkpoints every 256,
    /// up to three parked sequences within the 4 GiB shelf budget (and one of them handed over
    /// with its host blocks, see [`Session`]).
    pub const CKPT_EVERY: usize = 2048;
    pub const CKPT_GEN: usize = 256;
    pub const PARK: usize = 3;
}

/// Feeds `prompt` from an empty sequence (token by token: there is no prefill path yet) and produces up
/// to `cfg.n` tokens.
pub fn generate(
    w: &model::Weights,
    dec: &mut Decoder,
    prompt: &[u32],
    rng: Option<&mut Mt19937>,
    cfg: Config,
) -> Result<Generated> {
    generate_in(w, dec, &mut Session::default(), prompt, rng, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_history() {
        let on = SampleParams {
            present: 1.5,
            n_hist: 4,
            ..SampleParams::bench()
        };
        let hist = |p: SampleParams| p.hist[..p.n_hist as usize].to_vec();
        // the last four of sequence + drafts, whichever part they come from
        assert_eq!(
            hist(with_hist(on, 0.5, &[1, 2, 3, 4, 5, 6], &[])),
            [3, 4, 5, 6]
        );
        assert_eq!(
            hist(with_hist(on, 0.5, &[1, 2, 3, 4, 5, 6], &[7])),
            [4, 5, 6, 7]
        );
        assert_eq!(
            hist(with_hist(on, 0.5, &[1], &[7, 8, 9, 10, 11])),
            [8, 9, 10, 11]
        );
        // shorter than the window
        assert_eq!(hist(with_hist(on, 0.5, &[1, 2], &[7])), [1, 2, 7]);
        // the full window
        let seq: Vec<u32> = (0..200).collect();
        let full = SampleParams { n_hist: 64, ..on };
        assert_eq!(hist(with_hist(full, 0.5, &seq, &[900, 901])).len(), 64);
        assert_eq!(
            hist(with_hist(full, 0.5, &seq, &[900, 901]))[..2],
            [138, 139]
        );
        assert_eq!(
            hist(with_hist(full, 0.5, &seq, &[900, 901]))[62..],
            [900, 901]
        );
        // neutral penalties or no window: off
        let off = SampleParams { present: 0.0, ..on };
        assert_eq!(with_hist(off, 0.5, &seq, &[]).n_hist, 0);
        assert_eq!(
            with_hist(SampleParams { n_hist: 0, ..on }, 0.5, &seq, &[]).n_hist,
            0
        );
    }
}

#[cfg(test)]
mod draft_vocab_tests {
    use super::*;

    #[test]
    fn q4x_pl_shortlist_is_valid_exact_40960() {
        let raw_ids = parse_draft_vocab_bytes(DRAFT_VOCAB_Q4X_PL).unwrap();
        assert_eq!(raw_ids.len(), 40960);
        let mut seen = vec![false; N_VOCAB as usize];
        for &id in &raw_ids {
            assert!(id < N_VOCAB, "token id {id} out of vocab range");
            assert!(!seen[id as usize], "duplicate token id {id} in q4x-pl");
            seen[id as usize] = true;
        }
        // All special ids >= 248_044 must be present (q4x recipe)
        for id in 248_044..N_VOCAB {
            assert!(seen[id as usize], "missing special token id {id}");
        }
        // All 256 low byte ids 0..256 must be present
        for id in 0..256u32 {
            assert!(seen[id as usize], "missing byte token id {id}");
        }
        // Combining with control tokens still yields exact 40960 unique ids aligned with SLICE
        let special: Vec<u32> = (248_044..248_070).collect();
        let merged = draft_vocab_q4x_pl(&special, 40960);
        assert_eq!(merged.len(), 40960);
        assert_eq!((merged.len() as u32 + 8192) % crate::sample::SLICE, 0);
    }

    #[test]
    fn bpe_code_shortlist_is_valid_exact_40960() {
        let raw_ids = parse_draft_vocab_bytes(DRAFT_VOCAB_BPE_CODE).unwrap();
        assert_eq!(raw_ids.len(), 40960);
        let mut seen = vec![false; N_VOCAB as usize];
        for &id in &raw_ids {
            assert!(id < N_VOCAB, "token id {id} out of vocab range");
            assert!(!seen[id as usize], "duplicate token id {id} in bpe-code");
            seen[id as usize] = true;
        }
        for id in 248_044..N_VOCAB {
            assert!(seen[id as usize], "missing special token id {id}");
        }
        for id in 0..32_768u32 {
            assert!(seen[id as usize], "missing multilingual BPE token id {id}");
        }
    }

    #[test]
    fn custom_shortlist_parse_and_dedup() {
        assert!(parse_draft_vocab_bytes(&[]).is_err());
        assert!(parse_draft_vocab_bytes(&[1, 2, 3]).is_err());
        let ids = draft_vocab_from_ids(&[10, 20, N_VOCAB + 5], &[20, 30, 10, 40, 50], 4);
        assert_eq!(ids, vec![10, 20, 30, 40]);
    }
}
