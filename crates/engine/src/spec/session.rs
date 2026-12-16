//! What the decoder holds between requests: the live sequence, its checkpoints, parked sequences.

use super::*;

/// What the decoder still holds from the last requests (TODO 7.0 / 7.6): give the same one to every
/// [`generate_in`] call on a decoder and a request whose prompt starts like an earlier one only decodes
/// the rest.
///
/// A request resumes from the end of the last sequence (prompt + produced tokens) when its prompt
/// contains all of it, otherwise from the latest of the decoder's checkpoints inside the common prefix.
/// Checkpoints are taken at the end of every prompt (all but its final token), every
/// [`Config::ckpt_every`] prompt tokens and every [`Config::ckpt_gen`] produced tokens. They matter
/// because the recurrent state (GDN, conv windows, PLE history) cannot be cut back, and the normal next
/// request does leave the old sequence early: the chat template re-renders an assistant turn with its
/// thinking and content trimmed.
///
/// Besides the live sequence the session keeps up to [`Config::park`] older ones in host memory
/// ([`Decoder::park`]): when a request shares little with the live sequence (another conversation, a
/// sub-agent, a rewritten history) the live one is parked instead of lost, and a request that
/// continues a parked one gets it back for the cost of a copy.
///
/// With a tiered K/V cache (contexts above 131072) a live sequence longer than the ring is not
/// copied: it takes the decoder's host blocks along and gives them back when it returns (TODO T5,
/// [`Decoder::park`]), for the cost of a ring refill. Such blocks are whole planes (2,992 MiB for
/// the 11 caches at 262144) whatever the sequence's length, so the shelf holds one sequence of this
/// kind at most, outside the byte budget below: the engine then has two sets of host blocks, the
/// decoder's and the parked one's (or a spare set once the parked one is back).
/// Opt-in configuration for the two-level VRAM + Host RAM prefix cache with pinned system+tools
/// prefix (K-291, lxe: `multi-session-prefix-cache-host-parking`, `protected-lru-prefix-cache-segment`).
/// When `Session::prefix_cache` is `None` (default), behaviour is bit-for-bit identical to `sc117`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixCacheConfig {
    /// Total host-RAM budget in bytes for L2 parked sessions + pinned system+tools prefix.
    pub budget_bytes: u64,
    /// Maximum number of unprotected L2 parked sequences on the LRU shelf.
    pub park_slots: usize,
    /// Minimum system+tools prefix length (tokens) eligible for L2 pinning.
    pub pin_min_tokens: usize,
}

impl PrefixCacheConfig {
    /// Standard K-291 two-level cache configuration for a `mib`-MiB host RAM L2 budget:
    /// 8 LRU shelf slots, protected pinned prefix capped at 50% of budget, minimum 64 tokens.
    pub fn from_mib(mib: u64) -> Self {
        Self {
            budget_bytes: mib << 20,
            park_slots: 8,
            pin_min_tokens: 64,
        }
    }

    /// Protected segment cap (50% of L2 host-RAM budget, per `protected-lru-prefix-cache-segment`).
    pub fn pin_budget_bytes(&self) -> u64 {
        self.budget_bytes / 2
    }
}

/// Context-aware coupled linear latency model and per-position Bayesian confidence calibration
/// for DFlash2 expected-value (EV) verify depth stopping across `0..=128K` context.
///
/// Models `verify_ms(k) = base_ms + slope_ms * k` (strictly monotone in `k`) so measuring any
/// verify depth immediately updates all depths `0..=7` — avoiding the stale-bucket bug where
/// unvisited high `k` buckets stayed frozen at 0K-context latencies during 32K–128K chats.
#[derive(Clone, Debug)]
pub(super) struct DflashEvState {
    pub(super) initialized: bool,
    pub(super) last_pos_k: f32,
    pub(super) draft_ms: f32,
    pub(super) base_ms: f32,
    pub(super) slope_ms: f32,
    pub(super) cal_pred: [f32; crate::dflash2::MAX_DRAFTS],
    pub(super) cal_hits: [f32; crate::dflash2::MAX_DRAFTS],
}

impl Default for DflashEvState {
    fn default() -> Self {
        Self {
            initialized: false,
            last_pos_k: 0.0,
            draft_ms: 0.92,
            base_ms: 5.10,
            slope_ms: 0.88,
            cal_pred: [4.0; crate::dflash2::MAX_DRAFTS],
            cal_hits: [4.0 * 0.92; crate::dflash2::MAX_DRAFTS],
        }
    }
}

impl DflashEvState {
    /// Initializes or smoothly adapts the linear latency curve and confidence calibration for a
    /// new request starting at context position `pos0` with sampling temperature `temp`.
    pub(super) fn prepare_for_request(&mut self, pos0: usize, temp: f32, alpha: f32) {
        let pos_k = pos0 as f32 / 1024.0;
        let prior_draft = if pos0 >= crate::dflash2::WINDOW as usize {
            1.15
        } else {
            0.92
        };
        // Empirical RX 7900 XT (IQ3_XXS / 84-CU) linear context slope across 0K..128K.
        let prior_base = (5.10 + 0.055 * pos_k).clamp(3.0, 50.0);
        let prior_slope = (0.88 + 0.010 * pos_k).clamp(0.35, 5.0);
        let eff_alpha = (alpha / (1.0 + 0.65 * temp.max(0.0))).clamp(0.42, 1.0);
        if !self.initialized {
            self.draft_ms = prior_draft;
            self.base_ms = prior_base;
            self.slope_ms = prior_slope;
            self.cal_pred = [4.0; crate::dflash2::MAX_DRAFTS];
            self.cal_hits = [4.0 * eff_alpha; crate::dflash2::MAX_DRAFTS];
            self.last_pos_k = pos_k;
            self.initialized = true;
        } else {
            let dk = pos_k - self.last_pos_k;
            self.base_ms = (self.base_ms + 0.055 * dk).clamp(3.0, 50.0);
            self.slope_ms = (self.slope_ms + 0.010 * dk).clamp(0.35, 5.0);
            self.draft_ms = (0.65 * self.draft_ms + 0.35 * prior_draft).clamp(0.4, 10.0);
            // Softly blend calibration toward prior so new turns stay warm yet adapt fast on topic shifts.
            for j in 0..crate::dflash2::MAX_DRAFTS {
                let p = self.cal_pred[j].min(8.0);
                let h = self.cal_hits[j].min(p);
                self.cal_pred[j] = 0.55 * p + 0.45 * 4.0;
                self.cal_hits[j] = 0.55 * h + 0.45 * (4.0 * eff_alpha);
            }
            self.last_pos_k = pos_k;
        }
    }

    #[inline]
    pub(super) fn verify_ms(&self, k: usize) -> f32 {
        self.base_ms + self.slope_ms * (k as f32)
    }

    /// Selects the verify depth `k` in `min_keep..=picks.len()` maximizing expected accepted tokens/ms.
    pub(super) fn pick_depth(
        &self,
        picks: &[crate::dflash2::DflashPick],
        min_keep: usize,
        ev_cal: bool,
        alpha: f32,
    ) -> usize {
        let mut best_k = min_keep.min(picks.len());
        let mut best_rate = 0.0f32;
        let mut exp_tok = 1.0f32;
        let mut cum = 1.0f32;
        if min_keep == 0 {
            best_rate = 1.0 / (self.draft_ms + self.verify_ms(0));
        }
        for (j, o) in picks.iter().enumerate() {
            let alpha_j = if ev_cal {
                (self.cal_hits[j] / self.cal_pred[j].max(1e-3)).clamp(0.42, 1.0)
            } else {
                alpha
            };
            cum *= (o.conf * alpha_j).min(1.0);
            exp_tok += cum;
            let k = j + 1;
            if k >= min_keep {
                let rate = exp_tok / (self.draft_ms + self.verify_ms(k));
                if rate > best_rate {
                    best_rate = rate;
                    best_k = k;
                }
            }
        }
        best_k
    }

    /// Updates `(draft_ms, base_ms, slope_ms)` via coupled normalized LMS and updates per-position
    /// optional-stopping unbiased acceptance calibration.
    pub(super) fn observe(
        &mut self,
        depth: usize,
        draft_ms: f32,
        verify_ms: f32,
        accepted: usize,
        margins: &[f32],
        ev_cal: bool,
    ) {
        if draft_ms < 12.0 {
            self.draft_ms = (0.85 * self.draft_ms + 0.15 * draft_ms).clamp(0.4, 10.0);
        }
        if verify_ms < 65.0 {
            let kf = depth as f32;
            let pred = self.verify_ms(depth);
            let err = verify_ms - pred;
            let sw = 0.25f32;
            let norm = 1.0 + sw * kf * kf;
            let lr = 0.20f32;
            self.base_ms = (self.base_ms + lr * err / norm).clamp(3.0, 50.0);
            self.slope_ms = (self.slope_ms + lr * err * sw * kf / norm).clamp(0.35, 5.0);
        }
        if ev_cal && depth > 0 {
            let obs = (accepted + 1)
                .min(depth)
                .min(margins.len())
                .min(crate::dflash2::MAX_DRAFTS);
            for j in 0..obs {
                let hit = if j < accepted { 1.0 } else { 0.0 };
                self.cal_pred[j] = 0.90 * self.cal_pred[j] + margins[j];
                self.cal_hits[j] = 0.90 * self.cal_hits[j] + hit;
            }
        }
    }
}

/// Per-regime online throughput tracker for zero-overhead hybrid `DFlash2 <-> MTP` routing.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RegimeStats {
    pub(super) df_tps: f32,
    pub(super) df_acc: f32,
    pub(super) df_turns: u32,
    pub(super) mtp_tps: f32,
    pub(super) mtp_acc: f32,
    pub(super) mtp_turns: u32,
    pub(super) turns_since_probe: u32,
}

/// 4-regime adaptive bandit routing each generation turn to either DFlash2 or native MTP (`Depth::SERVING`),
/// stratified by `(deep_ctx, high_temp)` so DFlash2 wins on predictable code/math/JSON while native MTP
/// protects high-temperature sampling, fine-tuned models (e.g. Huihui-Swift), and deep 32K–128K contexts.
#[derive(Clone, Debug, Default)]
pub(super) struct DflashRouter {
    pub(super) regimes: [RegimeStats; 4],
}

impl DflashRouter {
    #[inline]
    fn idx(np: usize, temp: f32, deep_ctx: usize, temp_thresh: f32) -> usize {
        (usize::from(np >= deep_ctx) << 1) | usize::from(temp >= temp_thresh)
    }

    /// Returns `true` to use DFlash2 for this turn, or `false` to use native MTP (`Depth::SERVING`).
    pub(super) fn choose(&self, np: usize, temp: f32, deep_ctx: usize, temp_thresh: f32) -> bool {
        let r_idx = Self::idx(np, temp, deep_ctx, temp_thresh);
        let st = self.regimes[r_idx];
        if r_idx == 0 {
            // Short context + low temperature: favor DFlash2 unless it underperforms on this model/workload.
            if st.df_turns == 0 {
                return true;
            }
            if st.mtp_turns == 0 {
                return st.df_acc >= 1.85;
            }
            let prefer_df = st.df_tps >= st.mtp_tps * 0.99;
            if st.turns_since_probe >= 12 {
                !prefer_df
            } else {
                prefer_df
            }
        } else {
            // Deep context (>= 16K) or stochastic sampling (temp >= 0.35): favor native MTP first
            // (full 128K sparse KV visibility + fine-tune-matched MTP weights), probing DFlash2 when
            // acceptance indicates predictable structure.
            if st.mtp_turns == 0 {
                return false;
            }
            if st.df_turns == 0 {
                let high_temp = (r_idx & 1) != 0;
                let probe_acc = if high_temp { 2.6 } else { 2.1 };
                return st.mtp_acc >= probe_acc;
            }
            let prefer_df = st.df_tps >= st.mtp_tps * 1.02;
            if st.turns_since_probe >= 16 {
                !prefer_df
            } else {
                prefer_df
            }
        }
    }

    /// Records the measured throughput and draft acceptance of a completed turn.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe(
        &mut self,
        np: usize,
        temp: f32,
        deep_ctx: usize,
        temp_thresh: f32,
        used_df: bool,
        gen_tokens: usize,
        gen_s: f64,
        rounds: usize,
        accepted: usize,
    ) {
        if rounds < 4 || gen_s < 0.015 || gen_tokens < 8 {
            return;
        }
        let r_idx = Self::idx(np, temp, deep_ctx, temp_thresh);
        let st = &mut self.regimes[r_idx];
        let tps = (gen_tokens as f64 / gen_s) as f32;
        let acc = accepted as f32 / rounds as f32;
        let was_probe = st.df_turns > 0
            && st.mtp_turns > 0
            && ((used_df && st.df_tps < st.mtp_tps) || (!used_df && st.mtp_tps < st.df_tps));
        if used_df {
            if st.df_turns == 0 {
                st.df_tps = tps;
                st.df_acc = acc;
            } else {
                st.df_tps = 0.65 * st.df_tps + 0.35 * tps;
                st.df_acc = 0.65 * st.df_acc + 0.35 * acc;
            }
            st.df_turns += 1;
        } else {
            if st.mtp_turns == 0 {
                st.mtp_tps = tps;
                st.mtp_acc = acc;
            } else {
                st.mtp_tps = 0.65 * st.mtp_tps + 0.35 * tps;
                st.mtp_acc = 0.65 * st.mtp_acc + 0.35 * acc;
            }
            st.mtp_turns += 1;
        }
        if was_probe {
            st.turns_since_probe = 0;
        } else if st.df_turns > 0 && st.mtp_turns > 0 {
            st.turns_since_probe = st.turns_since_probe.saturating_add(1);
        }
    }
}

#[derive(Default)]
pub struct Session {
    /// Every token of the last sequence with a known id.
    pub(super) seq: Vec<u32>,
    /// The decoder holds the state of `seq[..fed]`.
    pub(super) fed: usize,
    /// The prompt checkpoints hold MTP cache state (speculation on).
    pub(super) spec: bool,
    /// Whether the live sequence's very end (`seq[..fed]`) also has its MTP cache up to date
    /// (`false` after a pure-DFlash2 generation turn whose prompt checkpoints still hold MTP).
    pub(super) end_mtp: bool,
    /// Length of the last prompt.
    pub(super) np: usize,
    pub(super) shelf: Vec<Shelved>,
    pub(super) clock: u64,
    /// Opt-in K-291 two-level prefix cache policy (`None` = stock `sc117`).
    pub(super) prefix_cache: Option<PrefixCacheConfig>,
    /// Dedicated protected L2 Host-RAM slot for the pinned `system+tools` prefix (never evicted by
    /// unprotected LRU shelf traffic).
    pub(super) pinned: Option<Shelved>,
    /// Token length of the `system+tools` prefix boundary for the next `generate_in` call (`0` = off).
    pub(super) next_pin_prefix: usize,
    /// Persisted context-aware coupled linear EV latency & calibration state for DFlash2.
    pub(super) df_ev: DflashEvState,
    /// Persisted 4-regime adaptive hybrid `DFlash2 <-> MTP` router.
    pub(super) df_router: DflashRouter,
}

/// A sequence in host memory.
pub(super) struct Shelved {
    /// The tokens whose state is parked.
    pub(super) seq: Vec<u32>,
    pub(super) spec: bool,
    /// Length of its last prompt: a request that leaves the sequence before that point is another
    /// branch of the conversation, not its continuation (see [`resume`]).
    pub(super) np: usize,
    pub(super) p: Parked,
    pub(super) used: u64,
}

impl Shelved {
    pub(super) fn bytes(&self) -> u64 {
        self.p.bytes() + self.seq.capacity() as u64 * 4
    }
}

/// A parked sequence must reach this much further into the prompt than the live one to be swapped in,
/// and a live sequence must lose this many tokens to be worth parking (a swap costs two copies of
/// 12.7 KB per token; a prefill chunk decodes about 2,400 tokens per second).
pub(super) const SWAP_MIN: usize = 1024;

// Includes parked token IDs, checkpoint buffers and the packed attention caches (of a handed-over
// sequence the pooled keys); not the host blocks of a handed-over sequence, of which the shelf
// holds one set.
const PARK_BUDGET: u64 = 4 << 30;

impl Session {
    /// Makes room on the shelf for the first `len` positions of the live sequence, which
    /// [`Decoder::park_for`] is about to move there: the least recently used sequences go until
    /// the count (`limit`) and the byte budget hold. `keep` = a parked sequence this request
    /// resumes: it is never released, and unless it `stays` (only a prefix of it is copied back)
    /// it leaves the shelf right after and gives a handed-over live sequence its host blocks.
    ///
    /// Returns `false` and releases nothing when the live sequence cannot be parked: the budget
    /// or the count cannot be met, or host memory would still be short after the releases.
    /// Creates a session with the opt-in K-291 two-level prefix cache enabled.
    pub fn with_prefix_cache(cfg: PrefixCacheConfig) -> Self {
        Self {
            prefix_cache: Some(cfg),
            ..Self::default()
        }
    }

    /// Sets the `system+tools` prefix boundary length (in tokens) for the next [`generate_in`] call.
    /// No-op when `prefix_cache` is `None`.
    pub fn set_pin_prefix(&mut self, len: usize) {
        self.next_pin_prefix = if self.prefix_cache.is_some() { len } else { 0 };
    }

    /// Length of the currently pinned L2 system+tools prefix (0 if none).
    pub fn pinned_len(&self) -> usize {
        self.pinned.as_ref().map_or(0, |s| s.seq.len())
    }

    /// Host bytes held by the pinned L2 system+tools prefix (0 if none).
    pub fn pinned_bytes(&self) -> u64 {
        self.pinned.as_ref().map_or(0, Shelved::bytes)
    }

    /// Active L2 host-RAM byte budget available to the unprotected LRU shelf.
    pub(super) fn shelf_budget(&self) -> u64 {
        match self.prefix_cache {
            Some(cfg) => cfg.budget_bytes.saturating_sub(self.pinned_bytes()),
            None => PARK_BUDGET,
        }
    }

    /// Active L2 LRU shelf slot limit (respecting `prefix_cache` when enabled).
    pub(super) fn effective_park_limit(&self, park: usize) -> usize {
        match self.prefix_cache {
            Some(cfg) if park > 0 => cfg.park_slots.max(park),
            _ => park,
        }
    }

    /// Pins `prefix` (must match a live checkpoint at `prefix.len()`) in the protected L2 Host-RAM
    /// slot if `prefix_cache` is enabled, `prefix.len() >= pin_min_tokens`, and it fits within
    /// `pin_budget_bytes`. Never evicts or disturbs the live sequence.
    pub(super) fn pin_prefix(
        &mut self,
        dec: &mut Decoder,
        prefix: &[u32],
        spec: bool,
    ) -> bool {
        let Some(cfg) = self.prefix_cache else {
            return false;
        };
        let len = prefix.len();
        if len < cfg.pin_min_tokens {
            return false;
        }
        if self
            .pinned
            .as_ref()
            .is_some_and(|p| p.spec == spec && p.seq.as_slice() == prefix)
        {
            return false;
        }
        let need = dec.park_prefix_size(len as u32) + (len as u64) * 4;
        if need > cfg.pin_budget_bytes() {
            return false;
        }
        // Evict unprotected LRU shelf entries first if needed so pinned + shelf stays within budget.
        let target_shelf_budget = cfg.budget_bytes.saturating_sub(need);
        while self.shelf.iter().map(Shelved::bytes).sum::<u64>() > target_shelf_budget {
            let Some(i) = (0..self.shelf.len()).min_by_key(|&i| self.shelf[i].used) else {
                break;
            };
            dec.unpark_drop(self.shelf.remove(i).p);
        }
        // Release previous pinned entry before allocating the new one so host memory is reused cleanly.
        let old = self.pinned.take();
        if let Some(old_pin) = old {
            dec.unpark_drop(old_pin.p);
        }
        match dec.park_prefix_copy(len as u32) {
            Ok(p) => {
                self.clock += 1;
                self.pinned = Some(Shelved {
                    seq: prefix.to_vec(),
                    spec,
                    np: len + 1,
                    p,
                    used: self.clock,
                });
                true
            }
            Err(_) => false,
        }
    }

    pub(super) fn make_room(
        &mut self,
        dec: &mut Decoder,
        limit: usize,
        len: u32,
        keep: Option<u64>,
        stays: bool,
    ) -> bool {
        let bytes = dec.park_size(len) + u64::from(len) * 4;
        let handed = dec.parks_handed(len);
        let budget = self.shelf_budget();
        let shelf: Vec<Entry> = (self.shelf.iter())
            .map(|s| Entry {
                bytes: s.bytes(),
                used: s.used,
                handed: s.p.handed(),
            })
            .collect();
        let Some(gone) = victims_with_budget(&shelf, limit, budget, bytes, keep, stays, handed) else {
            return false;
        };
        let kept = self.shelf.iter().find(|s| Some(s.used) == keep);
        let next = !stays && kept.is_some_and(|s| s.p.handed() && s.p.holds_host());
        let spare = gone.iter().any(|&i| self.shelf[i].p.handed());
        let freed = gone.iter().map(|&i| self.shelf[i].p.kv_bytes()).sum();
        if !dec.park_fits(len, next, spare, freed) {
            return false;
        }
        for i in gone.into_iter().rev() {
            dec.unpark_drop(self.shelf.remove(i).p);
        }
        true
    }

    /// Forgets the live sequence: the next request decodes its whole prompt (or resumes a parked one).
    pub fn clear(&mut self) {
        self.seq.clear();
        self.fed = 0;
        self.np = 0;
        self.end_mtp = false;
    }

    /// Moves the live sequence to host memory before a request that resets the decoder
    /// (`cache_prompt: false`) loses it: a later request sharing its prefix unparks it instead
    /// of re-prefilling. Returns whether the sequence was parked; the caller must
    /// [`Session::clear`] either way, because after the reset the bookkeeping no longer matches
    /// what the decoder holds.
    pub fn park_live(&mut self, dec: &mut Decoder, limit: usize) -> bool {
        let mut fed = self.fed;
        let mut st = Stats::default();
        if fed < SWAP_MIN {
            return false;
        }
        if self.spec && !self.end_mtp {
            // Pure-DFlash2 generation left `mtp_pos` at the prompt-end checkpoint: park up to
            // the latest MTP-synced checkpoint instead of calling `dec.draft()` at `fed`.
            let Some(sync_len) = dec.checkpoint_at_mtp(fed as u32) else {
                return false;
            };
            fed = sync_len as usize;
            if fed < SWAP_MIN {
                return false;
            }
        } else {
            // A parked sequence resumes at checkpoints only, so give its end one first.
            let mtp_tok = self.spec.then(|| self.seq[fed]);
            if checkpoint(dec, &mut st, fed, mtp_tok, fed).is_err() {
                return false;
            }
            if dec.checkpoint_at(fed as u32) != Some(fed as u32) {
                return false; // no host memory for the end checkpoint
            }
        }
        if !self.make_room(dec, limit, fed as u32, None, false) {
            return false;
        }
        self.clock += 1;
        match dec.park(fed as u32) {
            Ok(p) => {
                self.shelf.push(Shelved {
                    seq: self.seq[..fed].to_vec(),
                    spec: self.spec,
                    np: self.np.min(fed + 1),
                    p,
                    used: self.clock,
                });
                true
            }
            // No host memory (or another failure): the live sequence is lost as before.
            Err(_) => false,
        }
    }

    /// Releases the parked sequences and any pinned prefix. Call it before the decoder is destroyed.
    pub fn destroy(mut self, dec: &mut Decoder) {
        if let Some(pin) = self.pinned.take() {
            dec.unpark_drop(pin.p);
        }
        for s in self.shelf.drain(..) {
            dec.unpark_drop(s.p);
        }
    }

    /// Number of parked sequences.
    pub fn parked(&self) -> usize {
        self.shelf.len()
    }

    /// Host bytes of the parked sequences, without the host blocks of a handed-over one
    /// ([`Session::parked_host_bytes`]).
    pub fn parked_bytes(&self) -> u64 {
        self.shelf.iter().map(Shelved::bytes).sum::<u64>() + self.pinned_bytes()
    }

    /// Bytes of the host blocks that handed-over sequences hold (TODO T5).
    pub fn parked_host_bytes(&self) -> u64 {
        self.shelf.iter().map(|s| s.p.host_bytes()).sum()
    }
}

/// A parked sequence as [`victims`] sees it.
#[derive(Clone, Copy)]
struct Entry {
    bytes: u64,
    used: u64,
    handed: bool,
}

/// The shelf entries (ascending indices) that go so that a sequence of `bytes` (handed over:
/// `handed`) can be parked within `limit` sequences and the byte budget — the least recently used
/// first, never the one used at `keep` — or `None` if no choice of them makes room. `stays`: the
/// kept sequence remains on the shelf (otherwise it is about to leave and does not count).
#[cfg(test)]
fn victims(
    shelf: &[Entry],
    limit: usize,
    bytes: u64,
    keep: Option<u64>,
    stays: bool,
    handed: bool,
) -> Option<Vec<usize>> {
    victims_with_budget(shelf, limit, PARK_BUDGET, bytes, keep, stays, handed)
}

fn victims_with_budget(
    shelf: &[Entry],
    limit: usize,
    budget: u64,
    bytes: u64,
    keep: Option<u64>,
    stays: bool,
    handed: bool,
) -> Option<Vec<usize>> {
    let kept = shelf.iter().position(|s| Some(s.used) == keep);
    if bytes + kept.map_or(0, |i| shelf[i].bytes) > budget {
        return None;
    }
    let mut gone = Vec::new();
    if handed {
        // One handed-over sequence at most: an older one goes, and its host blocks are the spare
        // ones the decoder goes on with.
        if stays && kept.is_some_and(|i| shelf[i].handed) {
            return None;
        }
        gone.extend((0..shelf.len()).filter(|&i| Some(i) != kept && shelf[i].handed));
    }
    let cap = limit + usize::from(kept.is_some() && !stays);
    loop {
        let left = (0..shelf.len()).filter(|i| !gone.contains(i));
        let held: u64 = left.clone().map(|i| shelf[i].bytes).sum();
        if held + bytes <= budget && left.clone().count() < cap {
            break;
        }
        let i = left
            .filter(|&i| Some(i) != kept)
            .min_by_key(|&i| shelf[i].used)?;
        gone.push(i);
    }
    gone.sort_unstable();
    Some(gone)
}

/// [`Decoder::checkpoint`] with the bookkeeping; a checkpoint that finds no host memory is skipped.
/// When the slots are full, the checkpoint whose loss joins the two smallest neighbouring gaps makes
/// room — but never the one at `pin` (the end of this request's prompt: the most likely place for the
/// next request to resume) and never the newest.
/// Chooses the L1 checkpoint slot index to drop when full, protecting `pin` (prompt end),
/// `pin_prefix` (system+tools boundary, 0 = none), and the newest slot.
fn pick_ckpt_victim(l: &[u32], pin: usize, pin_prefix: usize) -> Option<usize> {
    if l.len() < 2 {
        return None;
    }
    (0..l.len() - 1)
        .filter(|&i| l[i] as usize != pin && (pin_prefix == 0 || l[i] as usize != pin_prefix))
        .min_by_key(|&i| l[i + 1] - if i == 0 { 0 } else { l[i - 1] })
}

pub(super) fn checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    pin: usize,
) -> Result<()> {
    checkpoint_pinned(dec, st, len, mtp_tok, pin, 0)
}

pub(super) fn checkpoint_pinned(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    pin: usize,
    pin_prefix: usize,
) -> Result<()> {
    let t = Instant::now();
    let l = dec.checkpoints();
    if l.len() >= CKPT_SLOTS && !l.contains(&(len as u32)) {
        if let Some(i) = pick_ckpt_victim(&l, pin, pin_prefix) {
            dec.checkpoint_drop(l[i]);
        }
    }
    match dec.checkpoint(len as u32, mtp_tok) {
        Ok(()) => st.ckpts += 1,
        Err(gpu::Error::OutOfBudget { .. }) => {}
        Err(e) => return Err(e),
    }
    st.ckpt_s += t.elapsed().as_secs_f64();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(gib: u64, used: u64, handed: bool) -> Entry {
        Entry {
            bytes: gib << 30,
            used,
            handed,
        }
    }

    #[test]
    fn room() {
        let shelf = [e(1, 1, false), e(1, 2, false), e(1, 3, false)];
        // full shelf: the least recently used goes
        assert_eq!(
            victims(&shelf, 3, 1 << 30, None, false, false),
            Some(vec![0])
        );
        // the sequence that comes back whole leaves the shelf: nothing has to go for the count
        assert_eq!(
            victims(&shelf, 3, 1 << 30, Some(1), false, false),
            Some(vec![])
        );
        // it stays (only a prefix is copied back): another one goes, never the kept one
        assert_eq!(
            victims(&shelf, 3, 1 << 30, Some(1), true, false),
            Some(vec![1])
        );
        assert_eq!(
            victims(&shelf, 3, 1 << 30, Some(3), true, false),
            Some(vec![0])
        );
        // the byte budget (4 GiB): two go for 3 GiB, the kept one is not among them
        assert_eq!(
            victims(&shelf, 3, 3 << 30, Some(2), true, false),
            Some(vec![0, 2])
        );
        // no room beside the kept one: nothing goes
        assert_eq!(victims(&shelf, 3, 4 << 30, Some(2), true, false), None);
        assert_eq!(victims(&shelf[..1], 1, 1 << 30, Some(1), true, false), None);
        assert_eq!(
            victims(&shelf[..1], 1, 1 << 30, Some(1), false, false),
            Some(vec![])
        );
        // handed over: an older handed-over sequence goes whatever the count ...
        let shelf = [e(0, 1, true), e(1, 2, false)];
        assert_eq!(
            victims(&shelf, 3, 1 << 20, None, false, true),
            Some(vec![0])
        );
        // ... unless it is the one that comes back (it gives its blocks) — and two cannot stay
        assert_eq!(
            victims(&shelf, 3, 1 << 20, Some(1), false, true),
            Some(vec![])
        );
        assert_eq!(victims(&shelf, 3, 1 << 20, Some(1), true, true), None);
        // a copied live sequence beside a handed-over one that stays
        assert_eq!(
            victims(&shelf, 3, 1 << 20, Some(1), true, false),
            Some(vec![])
        );
    }

    #[test]
    fn prefix_cache_protected_budget_and_ckpt_pin() {
        let cfg = PrefixCacheConfig::from_mib(8192);
        assert_eq!(cfg.budget_bytes, 8 << 30);
        assert_eq!(cfg.pin_budget_bytes(), 4 << 30);
        assert_eq!(cfg.park_slots, 8);
        assert_eq!(cfg.pin_min_tokens, 64);

        // Suppose 2 GiB is occupied by the pinned system+tools prefix, leaving 6 GiB for the LRU shelf.
        let shelf_budget = cfg.budget_bytes - (2 << 30);
        let shelf = [e(2, 1, false), e(2, 2, false), e(2, 3, false)];
        // Adding a 2 GiB session evicts only the oldest unprotected shelf entry (index 0)
        assert_eq!(
            victims_with_budget(&shelf, cfg.park_slots, shelf_budget, 2 << 30, None, false, false),
            Some(vec![0])
        );
        // A 7 GiB session cannot exceed the remaining 6 GiB shelf budget (pinned 2 GiB is never evicted)
        assert_eq!(
            victims_with_budget(&shelf, cfg.park_slots, shelf_budget, 7 << 30, None, false, false),
            None
        );

        // L1 checkpoint victim picker protects both prompt end (`pin`) and system+tools (`pin_prefix`)
        let slots = vec![500, 1024, 1500, 2200, 4096];
        // Neighbor gaps: idx0=1024, idx1=1000 (smallest!), idx2=1176, idx3=2596
        assert_eq!(pick_ckpt_victim(&slots, 4096, 0), Some(1));
        // Protecting pin_prefix=1024 skips idx1 and evicts idx0 instead
        assert_eq!(pick_ckpt_victim(&slots, 4096, 1024), Some(0));
    }

    #[test]
    fn dflash_ev_coupled_linear_stays_monotone_at_long_ctx() {
        let mut ev = DflashEvState::default();
        ev.prepare_for_request(65536, 0.7, 0.92);
        // Long context starts above 0K latency and strictly increasing in depth
        assert!(ev.verify_ms(0) > 8.0);
        for k in 0..crate::dflash2::MAX_DRAFTS {
            assert!(ev.verify_ms(k + 1) > ev.verify_ms(k));
        }
        // Measuring a single depth=2 verify at 15ms raises BOTH k=2 and unvisited k=7 monotonically
        let prev7 = ev.verify_ms(7);
        ev.observe(2, 1.2, 15.0, 1, &[0.8, 0.5], true);
        assert!(ev.verify_ms(7) > prev7);
        for k in 0..crate::dflash2::MAX_DRAFTS {
            assert!(ev.verify_ms(k + 1) > ev.verify_ms(k));
        }
    }

    #[test]
    fn dflash_router_protects_deep_ctx_and_high_temp_and_adapts() {
        let mut rt = DflashRouter::default();
        // Short + greedy starts on DFlash2
        assert!(rt.choose(512, 0.0, 16384, 0.35));
        // High temp or deep context starts on MTP
        assert!(!rt.choose(512, 0.7, 16384, 0.35));
        assert!(!rt.choose(49000, 0.0, 16384, 0.35));
        assert!(!rt.choose(64000, 0.7, 16384, 0.35));
        // On a deep deterministic coding chat where MTP gets high acceptance, turn 2 probes DFlash2
        rt.observe(49000, 0.0, 16384, 0.35, false, 400, 1.4, 120, 280);
        assert!(rt.choose(49000, 0.0, 16384, 0.35));
        // If DFlash2 turns out slower than MTP (e.g. Huihui-Swift), router locks back to MTP
        rt.observe(49000, 0.0, 16384, 0.35, true, 400, 1.6, 140, 260);
        assert!(!rt.choose(49000, 0.0, 16384, 0.35));
    }
}
