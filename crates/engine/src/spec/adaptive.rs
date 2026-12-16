//! The online depth cap of a generation: the measured acceptance of every draft position, and how
//! deep it lets a round draft. Like any [`Depth`] choice this cannot change the produced tokens —
//! every draft is verified — it only stops paying draft and window columns for positions whose
//! drafts barely ever survive (the citron / PolyStrata spec-controller idea, without its cost model).
//!
//! The state lives in [`Stats`], so it is measured per generation: a request starts optimistic and
//! learns from its own rounds. A position whose moving acceptance falls under `LO` stops being
//! drafted; a probe round every `PROBE` rounds re-measures the first position past the cap, so a
//! position that recovers comes back.

use super::*;

/// Rounds a position must be seen in before its acceptance gets a say (optimistic until then).
const WARM: u32 = 24;
/// MTP rounds between probes: one of them may draft past the cap to re-measure a cut position.
const PROBE: u32 = 96;
/// Moving acceptance under which a position inside the fast `W<=4` (`s256x4`) sweet spot stops being drafted.
const LO: f32 = 0.10;
/// Weight of one observation in the moving acceptance.
const A: f32 = 0.125;
/// Cost-aware cliff guard for draft positions `>= 3` (`W>=5`, past the RX 7900 XT `s256x4` &
/// `attn_score_win` cliff): only unlock position `k >= 3` once unconditional average confirmed
/// drafts per MTP round reaches `CLIFF_AVG_ACC` (separates high-predictability code/JSON/math/edits
/// from hard prose where `W4` is strictly faster), and require `>= CLIFF_LO` survival on `k`.
const CLIFF_POS: usize = 3;
const CLIFF_WARM: u32 = 12;
const CLIFF_AVG_ACC: f32 = 1.90;
const CLIFF_LO: f32 = 0.45;

/// What one generation has measured of its draft positions ([`Stats::adapt`]).
#[derive(Default, Clone, Debug)]
pub struct Ctrl {
    /// Moving average of "draft i + 1 was confirmed", over the rounds that reached it.
    rate: [f32; MAX_COLS - 1],
    /// Rounds that reached position i + 1 (drafted it, margin gate aside).
    seen: [u32; MAX_COLS - 1],
    /// Unconditional EMA of confirmed MTP drafts per round (gates the `W4 -> W5` cliff).
    avg_confirmed: f32,
    /// MTP rounds observed, for the probe cadence.
    rounds: u32,
}

impl Ctrl {
    /// Books one MTP round: `drafted` drafts were reached and the trunk confirmed the first
    /// `confirmed` of them (the accept rule's own counts, [`Stats::drafted_at`] and `accepted_at`).
    pub(super) fn observe(&mut self, drafted: usize, confirmed: usize) {
        self.rounds = self.rounds.wrapping_add(1);
        self.avg_confirmed += A * (confirmed as f32 - self.avg_confirmed);
        for (i, r) in self
            .rate
            .iter_mut()
            .enumerate()
            .take(drafted.min(MAX_COLS - 1))
        {
            self.seen[i] = self.seen[i].saturating_add(1);
            *r += A * (f32::from(i < confirmed) - *r);
        }
    }

    /// The most drafts to ask for this round, at most `max`.
    pub(super) fn cap(&self, max: usize) -> usize {
        let n = max.min(MAX_COLS - 1);
        let mut k = 0;
        // Positions 0..3 (W2..W4, inside the s256x4 sweet spot): optimistic warm-up, low cut floor.
        let fast_n = n.min(CLIFF_POS);
        while k < fast_n && (self.seen[k] < WARM || self.rate[k] >= LO) {
            k += 1;
        }
        if k < fast_n {
            // A probe round tests the first cut position inside W<=4.
            if self.rounds.is_multiple_of(PROBE) {
                k += 1;
            }
            return k;
        }
        // Positions >= 3 (W5+, crossing the s256x4 + FP16-pack cliff): cautious start; unlock only
        // when unconditional average confirmed drafts/round is high (structured code/JSON/math/edits).
        while k < n {
            let hot = self.rounds >= CLIFF_WARM && self.avg_confirmed >= CLIFF_AVG_ACC;
            if !hot {
                break;
            }
            if self.seen[k] < 8 || self.rate[k] >= CLIFF_LO {
                k += 1;
            } else {
                if self.rounds.is_multiple_of(PROBE) {
                    k += 1;
                }
                break;
            }
        }
        k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_is_full() {
        let c = Ctrl::default();
        assert_eq!(c.cap(3), 3);
        assert_eq!(c.cap(2), 2);
        assert_eq!(c.cap(0), 0);
    }

    #[test]
    fn a_dead_position_is_cut_and_stays_cut() {
        let mut c = Ctrl::default();
        // position 1 almost never survives: the round reaches two drafts, confirms the first
        for _ in 0..WARM + 8 {
            c.observe(2, 1);
        }
        assert_eq!(c.cap(3), 1);
        // nothing drafts it any more, so its rate cannot recover on its own
        assert_eq!(c.cap(3), 1);
    }

    #[test]
    fn a_live_position_keeps_the_round_full() {
        let mut c = Ctrl::default();
        for _ in 0..4 * WARM {
            c.observe(3, 3);
        }
        assert_eq!(c.cap(3), 3);
    }

    #[test]
    fn a_partial_position_is_cut_once_it_falls_under() {
        let mut c = Ctrl::default();
        // position 1 survives a third of the rounds: over LO, the round stays full
        for _ in 0..WARM {
            c.observe(2, if c.seen[0] % 3 == 0 { 2 } else { 1 });
        }
        assert_eq!(c.cap(3), 3);
        // then it dies
        for _ in 0..2 * WARM {
            c.observe(2, 1);
        }
        assert_eq!(c.cap(3), 1);
    }

    #[test]
    fn a_probe_revives_a_cut_position() {
        let mut c = Ctrl::default();
        for _ in 0..WARM {
            c.observe(2, 1);
        }
        assert_eq!(c.cap(3), 1);
        // the cut rounds draft one; run to the next probe
        while !c.rounds.is_multiple_of(PROBE) {
            c.observe(1, 1);
        }
        assert_eq!(c.cap(3), 2, "the probe round drafts past the cap");
        // the probe's draft is confirmed: the position is over LO again
        c.observe(2, 2);
        assert_eq!(c.cap(3), 3);
    }

    #[test]
    fn a_missed_probe_leaves_it_cut() {
        let mut c = Ctrl::default();
        for _ in 0..WARM {
            c.observe(2, 1);
        }
        while !c.rounds.is_multiple_of(PROBE) {
            c.observe(1, 1);
        }
        assert_eq!(c.cap(3), 2);
        c.observe(2, 1);
        assert_eq!(c.cap(3), 1);
    }

    #[test]
    fn cliff_position_stays_capped_on_prose_and_unlocks_on_high_accept() {
        let mut prose = Ctrl::default();
        // Cold start for spec=4 stays at 3 (W4 sweet spot) until pos 2 proves high acceptance
        assert_eq!(prose.cap(4), 3);
        // Low-acceptance prose (~25% on pos 2): never pays W5 cliff!
        for i in 0..120 {
            prose.observe(3, if i % 4 == 0 { 3 } else { 1 });
            assert_eq!(prose.cap(4), 3, "prose must stay on W4 at round {i}");
        }

        // High-acceptance structured code (~85% on pos 2): unlocks pos 3 after warm-up
        let mut code = Ctrl::default();
        for _ in 0..16 {
            code.observe(3, 3);
        }
        assert_eq!(code.cap(4), 4, "high-accept code unlocks spec=4");
        // If pos 3 itself turns out to miss (< 0.42), it cuts back to 3 cleanly
        for _ in 0..16 {
            code.observe(4, 3);
        }
        assert_eq!(code.cap(4), 3, "weak pos 3 cuts back to W4");
    }
}
