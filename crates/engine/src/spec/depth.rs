//! How many drafts a round makes and verifies (TODO S1): one type instead of a draft count plus an
//! optional margin pair.

use super::*;

/// Depth policy of [`Config`]. Whatever it picks, every draft that is used is verified by the trunk, so
/// the produced tokens do not depend on it; it only trades draft and window cost against acceptance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Depth {
    /// Plain decoding: no MTP at all.
    Off,
    /// `n` drafts every round, all verified (1 ..= `MAX_COLS - 1`).
    Fixed(usize),
    /// Two drafts; the second is verified only when the top-2 logit margins of draft 1 and draft 2 reach
    /// `[m1, m2]`, else the round verifies draft 1 alone (TODO 6.6).
    Margins([f32; 2]),
    /// Three drafts with the same rule one stage further (TODO S2): draft 2 is verified when the margins
    /// of drafts 1 and 2 reach `m1`, `m2`; draft 3 when, in addition, draft 3's reaches `m3`.
    Margins3([f32; 3]),
    /// [`Depth::Margins`] with the online cap of [`Ctrl`]: a position whose measured acceptance falls
    /// under its floor stops being drafted. Same tokens either way; only the cost follows.
    MarginsA([f32; 2]),
    /// [`Depth::Margins3`] with the same online cap.
    Margins3A([f32; 3]),
    /// General `k` drafts (2 ..= `MAX_COLS - 1`) gated by per-draft logit margins.
    MarginsN(usize, [f32; MAX_COLS - 1]),
    /// [`Depth::MarginsN`] with the online cap of [`Ctrl`].
    MarginsNA(usize, [f32; MAX_COLS - 1]),
}

impl Depth {
    /// The serving default (B7: best on every workload at today's costs).
    pub const SERVING: Depth = Depth::Margins([0.5, 1.0]);
    /// Phase 1 RX 7900 XT adaptive 4-draft MTP serving policy (`--spec 4 --margins 0.5,1,2,3.5 --spec-adaptive`),
    /// used when hybrid DFlash2 routes a turn to native MTP or when DFlash2 falls back due to VRAM budget.
    pub const SERVING_MTP4: Depth = Depth::MarginsNA(4, [0.5, 1.0, 2.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    /// What runs when a policy cannot be used: two drafts, both verified.
    pub const FALLBACK: Depth = Depth::Fixed(2);

    /// `n` drafts every round; 0 = [`Depth::Off`].
    pub fn fixed(n: usize) -> Depth {
        if n == 0 { Depth::Off } else { Depth::Fixed(n) }
    }

    /// From the command-line pair `--spec n` + `--margins m1,m2[,...]`: `n` thresholds gate `n` drafts;
    /// any other combination ignores the margins.
    pub fn from_parts(n: usize, margins: Option<&[f32]>) -> Depth {
        match (n, margins) {
            (2, Some(&[a, b])) => Depth::Margins([a, b]),
            (3, Some(&[a, b, c])) => Depth::Margins3([a, b, c]),
            (k, Some(ms)) if (2..MAX_COLS).contains(&k) && ms.len() == k => {
                let mut arr = [0.0f32; MAX_COLS - 1];
                arr[..k].copy_from_slice(ms);
                Depth::MarginsN(k, arr)
            }
            _ => Depth::fixed(n),
        }
    }

    /// Drafts the MTP head makes per round (0 = plain decoding).
    pub fn drafts(self) -> usize {
        match self {
            Depth::Off => 0,
            Depth::Fixed(n) => n,
            Depth::Margins(_) | Depth::MarginsA(_) => 2,
            Depth::Margins3(_) | Depth::Margins3A(_) => 3,
            Depth::MarginsN(k, _) | Depth::MarginsNA(k, _) => k,
        }
    }

    /// The margin thresholds, if any (one per draft).
    pub fn margins(self) -> Option<Vec<f32>> {
        match self {
            Depth::Margins(m) | Depth::MarginsA(m) => Some(m.to_vec()),
            Depth::Margins3(m) | Depth::Margins3A(m) => Some(m.to_vec()),
            Depth::MarginsN(k, m) | Depth::MarginsNA(k, m) => Some(m[..k].to_vec()),
            _ => None,
        }
    }

    /// The policy with the online depth cap ([`Ctrl`]) turned on, or off again (`false`); the plain
    /// policies are returned as they are.
    pub fn adaptive(self, on: bool) -> Depth {
        match (self, on) {
            (Depth::Margins(m), true) => Depth::MarginsA(m),
            (Depth::Margins3(m), true) => Depth::Margins3A(m),
            (Depth::MarginsN(k, m), true) => Depth::MarginsNA(k, m),
            (Depth::MarginsA(m), false) => Depth::Margins(m),
            (Depth::Margins3A(m), false) => Depth::Margins3(m),
            (Depth::MarginsNA(k, m), false) => Depth::MarginsN(k, m),
            (d, _) => d,
        }
    }

    /// Whether the online cap decides how deep a round drafts on top of the margins.
    pub fn is_adaptive(self) -> bool {
        matches!(
            self,
            Depth::MarginsA(_) | Depth::Margins3A(_) | Depth::MarginsNA(_, _)
        )
    }

    /// Drafts of this round to verify, given the margins of the drafts made (as many as were made:
    /// fewer than [`Depth::drafts`] near the end of the generation or the context).
    pub fn verify(self, margins: &[f32]) -> usize {
        let t: &[f32] = match &self {
            Depth::Margins(t) | Depth::MarginsA(t) => t,
            Depth::Margins3(t) | Depth::Margins3A(t) => t,
            Depth::MarginsN(k, t) | Depth::MarginsNA(k, t) => &t[..*k],
            _ => return margins.len(),
        };
        // draft j (j ≥ 1) is verified while the margins of drafts 0 ..= j all reach their thresholds
        let mut n = margins.len().min(1);
        while n < margins.len() && (0..=n).all(|i| margins[i] >= t[i]) {
            n += 1;
        }
        n
    }

    /// Panics unless the policy fits the window.
    pub(super) fn check(self) {
        assert!(
            self.drafts() < MAX_COLS && self != Depth::Fixed(0),
            "{self:?}: 1 ≤ drafts ≤ {}",
            MAX_COLS - 1
        );
    }
}

/// Per request. The first prediction remains observable even in shallow mode.
#[derive(Default)]
pub(super) struct DraftHistory {
    hits: u16,
    seen: u8,
    shallow: bool,
}

impl DraftHistory {
    pub(super) fn observe(&mut self, hit: bool) {
        self.hits = self.hits << 1 | u16::from(hit);
        self.seen = (self.seen + 1).min(16);
        if self.seen == 16 {
            match self.hits.count_ones() {
                0..=6 => self.shallow = true,
                10.. => self.shallow = false,
                _ => {}
            }
        }
    }

    pub(super) fn limit(&self, drafts: usize) -> usize {
        if self.shallow { drafts.min(1) } else { drafts }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shallow_mode_warms_up_and_recovers() {
        let mut h = DraftHistory::default();
        for i in 0..16 {
            assert_eq!(h.limit(3), 3);
            h.observe(i >= 10);
        }
        assert_eq!(h.limit(3), 1);
        assert_eq!(h.limit(0), 0);
        for _ in 0..3 {
            h.observe(true);
            assert_eq!(h.limit(3), 1);
        }
        h.observe(true);
        assert_eq!(h.limit(3), 3);
        for _ in 0..9 {
            h.observe(false);
            assert_eq!(h.limit(2), 2);
        }
        h.observe(false);
        assert_eq!(h.limit(2), 1);
    }

    #[test]
    fn policies() {
        assert_eq!(Depth::fixed(0), Depth::Off);
        assert_eq!(Depth::from_parts(2, Some(&[0.5, 1.0])), Depth::SERVING);
        assert_eq!(Depth::from_parts(3, Some(&[0.5, 1.0])), Depth::Fixed(3));
        assert_eq!(
            Depth::from_parts(3, Some(&[0.5, 1.0, 2.0])),
            Depth::Margins3([0.5, 1.0, 2.0])
        );
        assert_eq!(Depth::from_parts(2, None), Depth::FALLBACK);
        assert_eq!(Depth::from_parts(0, Some(&[0.5, 1.0])), Depth::Off);
        assert_eq!(
            [Depth::Off, Depth::Fixed(3), Depth::SERVING].map(Depth::drafts),
            [0, 3, 2]
        );
        let m = Depth::SERVING;
        // both margins reached: two; either one short: one
        assert_eq!(m.verify(&[0.5, 1.0]), 2);
        assert_eq!(m.verify(&[0.4, 9.0]), 1);
        assert_eq!(m.verify(&[9.0, 0.9]), 1);
        // fewer drafts made (end of generation / context): all of them
        assert_eq!(m.verify(&[0.1]), 1);
        assert_eq!(m.verify(&[]), 0);
        assert_eq!(Depth::Fixed(3).verify(&[0.0, 0.0, 0.0]), 3);
        assert_eq!(m.margins(), Some(vec![0.5, 1.0]));
        assert_eq!(Depth::Fixed(2).margins(), None);
        // three stages: each needs all margins before it
        let m3 = Depth::Margins3([0.5, 1.0, 2.0]);
        assert_eq!(m3.drafts(), 3);
        assert_eq!(m3.verify(&[0.5, 1.0, 2.0]), 3);
        assert_eq!(m3.verify(&[0.5, 1.0, 1.9]), 2);
        assert_eq!(m3.verify(&[0.5, 0.9, 9.0]), 1);
        assert_eq!(m3.verify(&[0.4, 9.0, 9.0]), 1);
        assert_eq!(m3.verify(&[0.5, 1.0]), 2);
        // the two-stage rule is the three-stage rule cut at two drafts
        for a in [0.0f32, 0.5, 2.0] {
            for b in [0.0f32, 1.0, 3.0] {
                assert_eq!(m.verify(&[a, b]), m3.verify(&[a, b]));
            }
        }
        // general N-draft margins + adaptive wrapping
        let m4 = Depth::from_parts(4, Some(&[0.5, 1.0, 2.0, 3.0]));
        assert_eq!(m4.drafts(), 4);
        assert!(!m4.is_adaptive());
        assert_eq!(m4.margins(), Some(vec![0.5, 1.0, 2.0, 3.0]));
        assert_eq!(m4.verify(&[0.5, 1.0, 2.0, 3.0]), 4);
        assert_eq!(m4.verify(&[0.5, 1.0, 2.0, 2.9]), 3);
        let m4a = m4.adaptive(true);
        assert!(m4a.is_adaptive());
        assert_eq!(m4a.drafts(), 4);
        assert_eq!(m4a.margins(), Some(vec![0.5, 1.0, 2.0, 3.0]));
        assert_eq!(m4a.verify(&[0.5, 1.0, 2.0, 3.0]), 4);
        assert_eq!(m4a.verify(&[0.5, 1.0, 1.9, 9.0]), 2);
        assert_eq!(m4a.adaptive(false), m4);
    }
}
