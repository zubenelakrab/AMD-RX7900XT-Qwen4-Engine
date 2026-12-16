//! Request-local suffix index (TODO C2): proposes the continuation of the longest earlier occurrence of
//! the sequence's last 3–8 tokens, for the trunk to verify like MTP drafts.
//!
//! Fed with prompt tokens and committed tokens only — never with drafts that were not accepted (there is
//! no API for them). One hash map per gram length from the hash of the gram to the position of its last
//! token, most recent occurrence wins. Bounded by the sequence: at most one entry per position and gram
//! length; a proposal costs one lookup per gram length plus a comparison of at most [`KMAX`] tokens.
//! The grams ending at the last position are indexed lazily, so the sequence never matches itself.

use std::collections::HashMap;

/// Shortest and longest gram looked up.
pub const KMIN: usize = 3;
pub const KMAX: usize = 8;

/// A proposal: the matched gram length and the tokens that followed its earlier occurrence.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub k: usize,
    pub tokens: Vec<u32>,
}

#[derive(Default)]
pub struct SuffixIndex {
    toks: Vec<u32>,
    /// `maps[k - KMIN]`: hash of the k tokens ending at e → e.
    maps: [HashMap<u64, u32>; KMAX - KMIN + 1],
    /// Grams ending before this position are in the maps.
    done: usize,
}

fn hash(t: &[u32]) -> u64 {
    t.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl SuffixIndex {
    /// An index over `toks` with the work of its first proposal done (TODO C7: for a prompt, on a host
    /// thread beside the GPU). Proposals are those of an index fed the same tokens.
    pub fn over(toks: Vec<u32>) -> SuffixIndex {
        let mut s = SuffixIndex {
            toks,
            ..Default::default()
        };
        s.catch_up(s.toks.len().saturating_sub(1));
        s
    }

    /// Appends tokens that are part of the sequence (prompt or committed).
    pub fn feed(&mut self, toks: &[u32]) {
        self.toks.extend_from_slice(toks);
    }

    /// The sequence indexed so far.
    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// Cuts the sequence back to `len` tokens (a request that resumes inside the old one). The maps are
    /// rebuilt on the next proposal.
    pub fn truncate(&mut self, len: usize) {
        if len < self.toks.len() {
            self.toks.truncate(len);
            if self.done > len.saturating_sub(1) {
                for m in &mut self.maps {
                    m.clear();
                }
                self.done = 0;
            }
        }
    }

    /// Indexes the grams ending at positions `done .. upto`.
    fn catch_up(&mut self, upto: usize) {
        for e in self.done..upto {
            for k in KMIN..=KMAX.min(e + 1) {
                self.maps[k - KMIN].insert(hash(&self.toks[e + 1 - k..=e]), e as u32);
            }
        }
        self.done = self.done.max(upto);
    }

    /// Up to `max` tokens that followed the most recent earlier occurrence of the longest suffix of
    /// at least [`KMIN`] tokens; `None` without one. Match length capped at [`KMAX`].
    pub fn propose(&mut self, max: usize) -> Option<Proposal> {
        self.propose_until(max, KMAX)
    }

    // Do not rescan the entire prefix at every step of a long copy. Only a
    // threshold beyond the indexed grams needs extra comparisons.
    pub(super) fn propose_until(&mut self, max: usize, threshold: usize) -> Option<Proposal> {
        let n = self.toks.len();
        if n < KMIN + 1 || max == 0 {
            return None;
        }
        // everything but the grams ending at the last token, which would match themselves
        self.catch_up(n - 1);
        for k in (KMIN..=KMAX.min(n - 1)).rev() {
            let gram = &self.toks[n - k..];
            if let Some(&e) = self.maps[k - KMIN].get(&hash(gram)) {
                let e = e as usize;
                if self.toks[e + 1 - k..=e] == *gram {
                    let mut exact_k = k;
                    if k == KMAX {
                        while exact_k < threshold && exact_k <= e
                            && self.toks[e - exact_k] == self.toks[n - 1 - exact_k]
                        {
                            exact_k += 1;
                        }
                    }
                    let end = (e + 1 + max).min(n);
                    return Some(Proposal {
                        k: exact_k,
                        tokens: self.toks[e + 1..end].to_vec(),
                    });
                }
            }
        }
        None
    }

    /// Read-only DraftBridge lookup (arXiv:2612.23924): searches for an earlier occurrence of the
    /// virtual suffix formed by appending unverified MTP draft tokens `extra` to the committed
    /// sequence `self.toks`, without mutating `self.toks` or polluting `self.maps`.
    ///
    /// When `allow_gap` is true and the contiguous match length `exact_k` is below `threshold`,
    /// verifies whether a small 1-to-2 token edit gap immediately precedes the matched gram with
    /// at least 4 contiguous pre-edit tokens (`pre_k >= 4`) anchored inside the prompt/history
    /// (`e < gap_max_e`), enabling single-round re-entry into context copying right after an
    /// edited symbol or literal while preventing false-positive self-matches during pure generation.
    pub fn propose_bridged(
        &mut self,
        extra: &[u32],
        max: usize,
        threshold: usize,
        allow_gap: bool,
        gap_max_e: usize,
    ) -> Option<Proposal> {
        let n = self.toks.len();
        let m = extra.len();
        if m == 0 || n < KMIN + 1 || max == 0 {
            return None;
        }
        // Only index committed grams ending strictly before `n - 1` so every hit has at least one
        // committed continuation token in `self.toks[e + 1..n]`.
        self.catch_up(n - 1);
        let vlen = n + m;
        let k_hi = KMAX.min(vlen).min(n - 1);
        let vtok = |idx: usize| -> u32 {
            if idx < n {
                self.toks[idx]
            } else {
                extra[idx - n]
            }
        };
        const GAPS: [(usize, usize); 6] = [
            (1, 1),
            (2, 2),
            (1, 2),
            (2, 1),
            (0, 1),
            (1, 0),
        ];
        // Require at least 4 contiguous pre-edit tokens before a 1-2 token edit gap so random
        // short phrases in free-form prose/math never trigger false-positive W12 bridges.
        const GAP_MIN_PRE: usize = 4;
        let mut best: Option<Proposal> = None;
        let mut gram = [0u32; KMAX];
        for k in (KMIN..=k_hi).rev() {
            let start = vlen - k;
            for (slot, i) in gram[..k].iter_mut().zip(start..vlen) {
                *slot = vtok(i);
            }
            if let Some(&e) = self.maps[k - KMIN].get(&hash(&gram[..k])) {
                let e = e as usize;
                if e + 1 < n && self.toks[e + 1 - k..=e] == gram[..k] {
                    let mut exact_k = k;
                    if k == KMAX {
                        while exact_k < threshold
                            && exact_k <= e
                            && exact_k < vlen
                            && self.toks[e - exact_k] == vtok(vlen - 1 - exact_k)
                        {
                            exact_k += 1;
                        }
                    }
                    let mut eff_k = exact_k;
                    if allow_gap && eff_k < threshold && e < gap_max_e {
                        for (ge, gv) in GAPS {
                            if exact_k + ge > e || exact_k + gv >= vlen {
                                continue;
                            }
                            let pe = e - exact_k - ge;
                            let pv = vlen - 1 - exact_k - gv;
                            // Strictly earlier position prevents self-alignment on indels.
                            if pe >= pv {
                                continue;
                            }
                            let mut pre_k = 0usize;
                            while exact_k + pre_k < threshold
                                && pre_k <= pe
                                && pre_k <= pv
                                && self.toks[pe - pre_k] == vtok(pv - pre_k)
                            {
                                pre_k += 1;
                            }
                            if pre_k >= GAP_MIN_PRE {
                                eff_k = eff_k.max(exact_k + pre_k);
                                if eff_k >= threshold {
                                    break;
                                }
                            }
                        }
                    }
                    let end = (e + 1 + max).min(n);
                    let cand = Proposal {
                        k: eff_k,
                        tokens: self.toks[e + 1..end].to_vec(),
                    };
                    if eff_k >= threshold {
                        return Some(cand);
                    }
                    if best.as_ref().is_none_or(|b| cand.k > b.k) {
                        best = Some(cand);
                    }
                }
            }
        }
        best
    }
}

/// Where the next token falls (TODO C4): copies pay off inside tool calls, rarely in thinking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Think = 0,
    Answer = 1,
    Call = 2,
}

impl Region {
    pub fn as_str(self) -> &'static str {
        match self {
            Region::Think => "think",
            Region::Answer => "answer",
            Region::Call => "call",
        }
    }
}

/// DraftBridge policy (arXiv:2612.23924): extends MTP drafts with a read-only suffix-index
/// continuation into the remaining columns of the verify window (`MAX_COLS - 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BridgePolicy {
    /// Minimum effective match length per [`Region`] (thinking, answer, tool call); `None` = off.
    pub min_k: [Option<usize>; 3],
    /// Minimum extra continuation tokens required to widen an MTP window (`>= 1`).
    pub min_ext: usize,
    /// Rounds to pause bridging after a bridged tail gets 0 extra accepted tokens.
    pub reject_cooldown: u8,
    /// Allow corroborating borderline MTP drafts past `Depth::verify` when they align with an
    /// exact context match (`k >= min_k`).
    pub corroborate: bool,
    /// Allow gapped 1-to-3 token post-edit anchor verification (`pre_k >= 3`).
    pub allow_gap: bool,
}

impl BridgePolicy {
    /// Default RX 7900 XT tuned DraftBridge policy: off in thinking, `k >= 8` in answer text
    /// (matching `SuffixPolicy::AUTO`), `k >= 6` in tool calls, requiring at least 3 extra
    /// continuation tokens so we only pay a wide verify window (`W6..W12`) when the expected
    /// speedup decisively beats `W4` (`s256x4`) with near-zero spurious triggers on pure prose.
    pub const DEFAULT: BridgePolicy = BridgePolicy {
        min_k: [None, Some(8), Some(6)],
        min_ext: 3,
        reject_cooldown: 2,
        corroborate: true,
        allow_gap: true,
    };
}

/// When a suffix proposal replaces the MTP drafts of a round (TODO C4 / K-289).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuffixPolicy {
    /// Shortest match that is used, per [`Region`] (thinking, answer, tool call); `None` = never.
    pub min_k: [Option<usize>; 3],
    /// Token ids of `<think>`, `</think>`, `<tool_call>`, `</tool_call>`; without them every position is
    /// [`Region::Answer`].
    pub marks: Option<[u32; 4]>,
    /// Depth policy of MTP rounds inside a tool call ([`Region::Call`]) instead of the request's (TODO Z6);
    /// `None` = the same everywhere. Z5: depth 3 + 0.5 / 1 / 2 commits 9.8–9.9 % more tokens per ms than
    /// depth 2 + 0.5 / 1 in MTP rounds of tool calls, −1 … +0.2 % in thinking, −2.5 % in answer text.
    pub call_depth: Option<super::Depth>,
    /// Minimum continuation tokens required to replace MTP (`0` = any non-empty proposal, stock `sc117`;
    /// `3` in K-289 `hybrid` mode so short 1–2 token tails fall back to MTP2).
    pub min_draft: usize,
    /// Rounds to fall back to MTP after a suffix round with 0 accepted drafts (`0` = stock `sc117`;
    /// `2` in K-289 `hybrid` mode to avoid repeated misses across an edit hunk).
    pub reject_cooldown: u8,
    /// Optional DraftBridge policy extending MTP drafts via the suffix index (`None` = off).
    pub bridge: Option<BridgePolicy>,
}

/// Parsed CLI / `AMD_ENGINE_SUFFIX` specification (K-289).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuffixSpec {
    Off,
    Auto,
    Uniform(usize),
    /// Opt-in K-289 long-match hybrid policy (`hybrid[:K]`, default `K = 10`).
    Hybrid(usize),
}

impl SuffixSpec {
    pub const DEFAULT_HYBRID_K: usize = 10;

    pub fn parse(raw: &str) -> Result<SuffixSpec, String> {
        let s = raw.trim();
        let low = s.to_ascii_lowercase();
        match low.as_str() {
            "off" | "none" | "0" | "false" => Ok(SuffixSpec::Off),
            "auto" => Ok(SuffixSpec::Auto),
            "hybrid" => Ok(SuffixSpec::Hybrid(Self::DEFAULT_HYBRID_K)),
            _ if low.starts_with("hybrid:") => {
                let k_str = &s[7..];
                let k = k_str
                    .parse::<usize>()
                    .ok()
                    .filter(|&k| k >= KMIN)
                    .ok_or_else(|| {
                        format!("suffix {s:?}: hybrid:K requires K >= {KMIN}")
                    })?;
                Ok(SuffixSpec::Hybrid(k))
            }
            _ => {
                let k = s
                    .parse::<usize>()
                    .ok()
                    .filter(|&k| k >= KMIN)
                    .ok_or_else(|| {
                        format!(
                            "suffix {s:?}: expected off, auto, hybrid[:K], or a match length >= {KMIN}"
                        )
                    })?;
                Ok(SuffixSpec::Uniform(k))
            }
        }
    }
}

impl SuffixPolicy {
    /// Thinking never, answer text from 8 matched tokens, tool calls from 6. First from C1's replay and
    /// C3's costs (a 3-draft suffix round must commit more tokens than MTP does in the same ≈ 11 ms), then
    /// measured per class against the MTP time of the same tokens on the MTP block of 2026-12-07 (TODO M2,
    /// `bench/results/M2-20261207/`): tool calls from 6 take 0.86–0.90 of MTP's time, 4 ties, 3 and 5
    /// lose; thinking loses at every length. Answer text had too few rounds to move its bar.
    pub const AUTO: [Option<usize>; 3] = [None, Some(8), Some(6)];

    /// The same match length everywhere, no regions (`--suffix K`).
    pub fn uniform(k: usize) -> SuffixPolicy {
        SuffixPolicy {
            min_k: [Some(k); 3],
            marks: None,
            call_depth: None,
            min_draft: 0,
            reject_cooldown: 0,
            bridge: None,
        }
    }

    /// Inside a tool call MTP rounds draft 3 and verify them by these margins (TODO Z6, part of `auto`
    /// since 2026-12-10): through the endpoint qwen-toolcall +1.6 %, qwen-patch +0.9 %, prose unchanged,
    /// the same text (`bench/results/Z6-20261210/`).
    pub const CALL_MARGINS: [f32; 3] = [0.5, 1.0, 2.0];

    /// [`SuffixPolicy::AUTO`] and [`SuffixPolicy::CALL_MARGINS`] with the marker ids.
    pub fn auto(marks: [u32; 4]) -> SuffixPolicy {
        SuffixPolicy {
            min_k: Self::AUTO,
            marks: Some(marks),
            call_depth: Some(super::Depth::Margins3(Self::CALL_MARGINS)),
            min_draft: 0,
            reject_cooldown: 0,
            bridge: None,
        }
    }

    /// Opt-in K-289 long-match hybrid policy (`--suffix hybrid[:K]` / `AMD_ENGINE_SUFFIX=hybrid[:K]`):
    /// copies from the prompt/history ONLY on a long match (`k >= k_long` in answer text, `>= 6` in
    /// tool calls, never in thinking), requires a full 3-token continuation (`min_draft = 3` when
    /// window capacity allows) to beat MTP2's 2-token draft, and backs off to MTP2 for 2 rounds after
    /// a 0-accept suffix miss (e.g. across an edited hunk).
    pub fn hybrid(marks: [u32; 4], k_long: usize) -> SuffixPolicy {
        SuffixPolicy {
            min_k: [None, Some(k_long.max(KMIN)), Some(6.min(k_long.max(KMIN)))],
            marks: Some(marks),
            call_depth: Some(super::Depth::Margins3(Self::CALL_MARGINS)),
            min_draft: 3,
            reject_cooldown: 2,
            bridge: None,
        }
    }

    /// Enables DraftBridge on top of this suffix policy.
    pub fn with_bridge(mut self, bridge: BridgePolicy) -> SuffixPolicy {
        self.bridge = Some(bridge);
        self
    }

    /// Decides whether `p` should replace MTP given window draft capacity `cap` and active cooldown.
    #[inline]
    pub fn accept_proposal(&self, region: Region, p: &Proposal, cap: usize, cooldown: u8) -> bool {
        if cooldown > 0 {
            return false;
        }
        let Some(kmin) = self.min_k[region as usize] else {
            return false;
        };
        let need_len = self.min_draft.min(cap).max(1);
        p.k >= kmin && p.tokens.len() >= need_len
    }

    /// The depth policy of an MTP round in `region` ([`SuffixPolicy::call_depth`] inside a tool call, TODO
    /// Z6), else `base`.
    pub fn depth(&self, region: Region, base: super::Depth) -> super::Depth {
        self.call_depth
            .filter(|_| region == Region::Call)
            .unwrap_or(base)
    }

    /// The region after `toks`, starting from `r`.
    pub fn track(&self, mut r: Region, toks: &[u32]) -> Region {
        if let Some([think, think_end, call, call_end]) = self.marks {
            for &t in toks {
                if t == think {
                    r = Region::Think;
                } else if t == call {
                    r = Region::Call;
                } else if t == think_end || t == call_end {
                    r = Region::Answer;
                }
            }
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions() {
        let p = SuffixPolicy::auto([10, 11, 12, 13]);
        let r = |toks: &[u32]| p.track(Region::Answer, toks);
        // a thinking prompt ends inside <think>; thinking off renders an empty block
        assert_eq!(r(&[1, 10, 2]), Region::Think);
        assert_eq!(r(&[1, 10, 11, 2]), Region::Answer);
        assert_eq!(r(&[10, 11, 5, 12, 6, 6]), Region::Call);
        assert_eq!(r(&[10, 11, 12, 6, 13, 7]), Region::Answer);
        // earlier turns do not count, the last marker does
        assert_eq!(r(&[12, 13, 10]), Region::Think);
        assert_eq!(p.min_k[Region::Think as usize], None);
        assert_eq!(p.min_k[Region::Call as usize], Some(6));
        let u = SuffixPolicy::uniform(5);
        assert_eq!(u.track(Region::Answer, &[10, 12]), Region::Answer);
        assert_eq!(u.min_k, [Some(5); 3]);
    }

    #[test]
    fn longest_most_recent_match() {
        let mut s = SuffixIndex::default();
        // "1 2 3 4 9" then "5 2 3 4 7", then "2 3 4": the 3-gram 2 3 4 last continued with 7
        s.feed(&[1, 2, 3, 4, 9, 5, 2, 3, 4, 7, 6, 2, 3, 4]);
        assert_eq!(
            s.propose(3),
            Some(Proposal {
                k: 3,
                tokens: vec![7, 6, 2]
            })
        );
        // a longer suffix wins over a more recent short one: "1 2 3 4" only occurs at the start
        let mut s = SuffixIndex::default();
        s.feed(&[1, 2, 3, 4, 9, 8, 5, 2, 3, 4, 7, 0, 1, 2, 3, 4]);
        assert_eq!(
            s.propose(2),
            Some(Proposal {
                k: 4,
                tokens: vec![9, 8]
            })
        );
    }

    #[test]
    fn no_self_match_and_bounds() {
        let mut s = SuffixIndex::default();
        s.feed(&[1, 2, 3]);
        assert_eq!(s.propose(4), None);
        s.feed(&[4]);
        assert_eq!(
            s.propose(4),
            None,
            "the suffix itself is not an earlier occurrence"
        );
        // a repeated token: 5 5 5 5 → the gram 5 5 5 ending at position 2 continues with one 5
        let mut s = SuffixIndex::default();
        s.feed(&[5, 5, 5, 5]);
        assert_eq!(
            s.propose(8),
            Some(Proposal {
                k: 3,
                tokens: vec![5]
            })
        );
        assert_eq!(s.propose(0), None);
    }

    /// Cost at the serving context: 131,072 tokens of a repetitive stream fed one by one with a
    /// proposal after each (`--release -- --ignored --nocapture`).
    #[test]
    #[ignore = "timing"]
    fn cost_at_full_context() {
        let n = 131_072usize;
        let toks: Vec<u32> = (0..n as u64)
            .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 4000)
            .collect();
        let mut s = SuffixIndex::default();
        let t = std::time::Instant::now();
        let mut hits = 0;
        for &x in &toks {
            s.feed(&[x]);
            hits += s.propose(8).is_some() as usize;
        }
        let per = t.elapsed().as_secs_f64() / n as f64;
        for m in [12_557, n] {
            let t = std::time::Instant::now();
            let ix = SuffixIndex::over(toks[..m].to_vec());
            let ms = 1e3 * t.elapsed().as_secs_f64();
            println!("index over {} tokens: {ms:.2} ms", ix.len());
        }
        let t = std::time::Instant::now();
        s.truncate(n / 2);
        s.propose(8);
        println!(
            "{:.2} µs per token (feed + propose), {hits} hits; rebuild of {} tokens after a cut {:.1} ms",
            1e6 * per,
            n / 2,
            1e3 * t.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn over_equals_feed() {
        let toks: Vec<u32> = (0..3000u64)
            .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 12)
            .collect();
        for cut in [0, 1, 3, 4, 9, 1500, 2999] {
            let (mut a, mut b) = (
                SuffixIndex::over(toks[..cut].to_vec()),
                SuffixIndex::default(),
            );
            b.feed(&toks[..cut]);
            let mut hits = 0;
            for &t in &toks[cut..] {
                let (pa, pb) = (a.propose(3), b.propose(3));
                assert_eq!(pa, pb, "cut {cut}, length {}", a.len());
                hits += pa.is_some() as usize;
                a.feed(&[t]);
                b.feed(&[t]);
            }
            assert!(cut > 2000 || hits > 1000, "cut {cut}: {hits} proposals");
        }
    }

    #[test]
    fn feed_after_propose_and_truncate() {
        let mut s = SuffixIndex::default();
        s.feed(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(s.propose(2), None);
        s.feed(&[1, 2, 3]);
        assert_eq!(
            s.propose(2),
            Some(Proposal {
                k: 3,
                tokens: vec![4, 5]
            })
        );
        s.feed(&[4]);
        assert_eq!(
            s.propose(9),
            Some(Proposal {
                k: 4,
                tokens: vec![5, 6, 1, 2, 3, 4]
            })
        );
        // back to before the repeat: nothing to match, and the old grams are gone
        s.truncate(6);
        assert_eq!(s.propose(2), None);
        s.feed(&[9, 1, 2, 3]);
        assert_eq!(
            s.propose(1),
            Some(Proposal {
                k: 3,
                tokens: vec![4]
            })
        );
    }

    #[test]
    fn long_match_extends_past_kmax_and_hybrid_gating() {
        let mut s = SuffixIndex::default();
        // Prompt: 20-token file prefix + unique edit marker + tail
        let file_a: Vec<u32> = (100..120).collect();
        let mut seq = file_a.clone();
        seq.extend([999, 998, 997]);
        // Model starts rewriting the same file: first 12 tokens match
        seq.extend(&file_a[..12]);
        s.feed(&seq);
        let p = s.propose_until(3, 12).expect("should match 12-token suffix");
        assert_eq!(s.propose_until(3, 10).unwrap().k, 10);
        assert_eq!(s.propose(3).unwrap().k, KMAX);
        assert_eq!(p.k, 12, "match length must extend past KMAX=8");
        assert_eq!(p.tokens, vec![112, 113, 114]);

        let pol = SuffixPolicy::hybrid([10, 11, 12, 13], 10);
        assert!(pol.accept_proposal(Region::Answer, &p, 3, 0));
        assert!(!pol.accept_proposal(Region::Answer, &p, 3, 1), "cooldown blocks suffix");
        assert!(!pol.accept_proposal(Region::Think, &p, 3, 0), "think never uses suffix");

        // Short 8-token match rejected by hybrid(10), accepted by auto(8)
        let short_p = Proposal { k: 8, tokens: vec![1, 2, 3] };
        assert!(!pol.accept_proposal(Region::Answer, &short_p, 3, 0));
        let auto_pol = SuffixPolicy::auto([10, 11, 12, 13]);
        assert!(auto_pol.accept_proposal(Region::Answer, &short_p, 3, 0));

        // 1-token tail rejected by hybrid(min_draft=3) when cap=3, accepted by stock auto
        let tail_p = Proposal { k: 12, tokens: vec![42] };
        assert!(!pol.accept_proposal(Region::Answer, &tail_p, 3, 0));
        assert!(auto_pol.accept_proposal(Region::Answer, &tail_p, 3, 0));
    }

    #[test]
    fn suffix_spec_parsing() {
        assert_eq!(SuffixSpec::parse("off").unwrap(), SuffixSpec::Off);
        assert_eq!(SuffixSpec::parse("0").unwrap(), SuffixSpec::Off);
        assert_eq!(SuffixSpec::parse("auto").unwrap(), SuffixSpec::Auto);
        assert_eq!(SuffixSpec::parse("12").unwrap(), SuffixSpec::Uniform(12));
        assert_eq!(SuffixSpec::parse("hybrid").unwrap(), SuffixSpec::Hybrid(10));
        assert_eq!(SuffixSpec::parse("hybrid:14").unwrap(), SuffixSpec::Hybrid(14));
        assert!(SuffixSpec::parse("2").is_err());
        assert!(SuffixSpec::parse("hybrid:2").is_err());
        assert!(SuffixSpec::parse("bad").is_err());
    }

    #[test]
    fn bridged_contiguous_and_no_mutation() {
        let mut s = SuffixIndex::default();
        // Original passage: 100..120, followed by separator, then first 5 tokens committed
        let passage: Vec<u32> = (100..120).collect();
        let mut seq = passage.clone();
        seq.extend([999, 998, 997]);
        seq.extend(&passage[..5]); // only 5 tokens committed -> below AUTO k=8
        s.feed(&seq);
        let len_before = s.len();
        assert_eq!(s.propose_until(8, 8).unwrap().k, 5);

        // MTP predicts the next 3 tokens [105, 106, 107]: contiguous match reaches k=8 and extends!
        let p = s
            .propose_bridged(&[105, 106, 107], 8, 8, false, s.len())
            .expect("contiguous bridge across committed+draft boundary");
        assert_eq!(p.k, 8);
        assert_eq!(p.tokens, vec![108, 109, 110, 111, 112, 113, 114, 115]);
        // Index must NOT have been mutated with unverified draft tokens
        assert_eq!(s.len(), len_before);
        assert_eq!(s.tokens(), seq.as_slice());

        // Match extending beyond KMAX=8 up to threshold=10
        let mut s2 = SuffixIndex::default();
        let mut seq2 = passage.clone();
        seq2.extend([999, 998, 997]);
        seq2.extend(&passage[..7]);
        s2.feed(&seq2);
        let p2 = s2
            .propose_bridged(&[107, 108, 109], 5, 10, false, s2.len())
            .expect("bridge past KMAX");
        assert_eq!(p2.k, 10);
        assert_eq!(p2.tokens, vec![110, 111, 112, 113, 114]);
    }

    #[test]
    fn bridged_post_edit_gap_and_no_self_alignment() {
        let mut s = SuffixIndex::default();
        // Original code (prompt len = 14): [10, 11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, 900, 901]
        // Output replaces 50 -> 77 (1-token rename) and MTP predicts [20, 21, 22]
        s.feed(&[
            10, 11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, // original (indices 0..12)
            900, 901, // separator (prompt ends at 14)
            10, 11, 12, 13, 77, // edited prefix committed
        ]);
        // Without gap, only the 3-gram [20, 21, 22] matches -> k=3
        let p_nogap = s
            .propose_bridged(&[20, 21, 22], 4, 7, false, 14)
            .expect("3-gram match");
        assert_eq!(p_nogap.k, 3);
        // With gap enabled (anchored inside prompt 0..14), pre-edit [10, 11, 12, 13] adds pre_k=4 -> eff_k=7!
        let p_gap = s
            .propose_bridged(&[20, 21, 22], 4, 7, true, 14)
            .expect("gapped post-edit bridge");
        assert_eq!(p_gap.k, 7);
        assert_eq!(p_gap.tokens, vec![23, 24, 25, 26]);
        // When the earlier occurrence is outside the prompt (e >= gap_max_e), gapped match stays disabled!
        let p_gen_only = s
            .propose_bridged(&[20, 21, 22], 4, 7, true, 5)
            .expect("3-gram outside prompt gap bound");
        assert_eq!(p_gen_only.k, 3, "gapped match must only anchor inside prompt (e < gap_max_e)");

        // Only 3 pre-edit tokens before gap must NOT trigger (requires GAP_MIN_PRE = 4)
        let mut s_short_pre = SuffixIndex::default();
        s_short_pre.feed(&[
            11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, // only 3 pre-edit tokens
            900, 901,
            11, 12, 13, 77,
        ]);
        let p_short = s_short_pre
            .propose_bridged(&[20, 21, 22], 4, 7, true, 13)
            .expect("bare 3-gram without 4-token pre-edit anchor");
        assert_eq!(p_short.k, 3);

        // Unrelated 3-gram without pre-edit anchor must NOT get boosted
        let mut s_noise = SuffixIndex::default();
        s_noise.feed(&[
            10, 11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, // original
            900, 901, 902, 903, 904, 905, // unrelated context
        ]);
        let p_noise = s_noise
            .propose_bridged(&[20, 21, 22], 4, 7, true, 14)
            .expect("bare 3-gram");
        assert_eq!(p_noise.k, 3, "no pre-edit anchor must stay k=3");

        // Guard against indel self-alignment when e is right next to the tail
        let mut s_self = SuffixIndex::default();
        s_self.feed(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(s_self.propose_bridged(&[9], 4, 7, true, 9), None);
        // Repeated short tail at end: [5, 5, 5, 5] + [5] -> only 1 committed token after e=2
        let mut s_rep = SuffixIndex::default();
        s_rep.feed(&[1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 99]);
        // Only one occurrence of [20, 21, 22], at e=9 (end=10 -> token [99]);
        // gv=1 would align pv with pe if pe < pv guard were missing!
        let p_self = s_rep.propose_bridged(&[20, 21, 22], 4, 7, true, 11);
        assert!(
            p_self.as_ref().is_none_or(|p| p.k == 3),
            "must never self-align pre-gap tokens: got {p_self:?}"
        );
    }
}
