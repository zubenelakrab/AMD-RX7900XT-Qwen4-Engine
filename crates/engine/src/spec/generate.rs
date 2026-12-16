//! The generation loop.

use super::*;

/// [`generate`] that decodes only the part of `prompt` the decoder does not hold yet (see [`Session`]).
/// `sess` must be the session of the last call on `dec` (a fresh one = start from an empty sequence).
/// The result is the same as from an empty sequence: every resumed state is the state those tokens
/// leave behind.
pub fn generate_in(
    w: &model::Weights,
    dec: &mut Decoder,
    sess: &mut Session,
    prompt: &[u32],
    mut rng: Option<&mut Mt19937>,
    mut cfg: Config,
) -> Result<Generated> {
    let t0 = Instant::now();
    assert!(!prompt.is_empty() && cfg.n > 0);
    cfg.depth.check();
    assert!(cfg.params.n_hist as usize <= crate::sample::MAX_HIST);
    let ple_into = |seq: &[u32], cur: u32, dst: &mut [f32]| {
        let n = seq.len();
        let prev = [
            n.checked_sub(1).map(|i| seq[i]),
            n.checked_sub(2).map(|i| seq[i]),
        ];
        model::ple::embedding_into(w, &model::ple::rows(&w.cfg, cur, prev), dst);
    };
    let ple = |seq: &[u32], cur: u32| {
        let mut out = vec![0f32; 2048];
        ple_into(seq, cur, &mut out);
        out
    };
    let spec = cfg.depth.drafts() > 0;
    let use_dflash2 = spec && dec.has_dflash2();
    let df_min_conf: f32 = std::env::var("AMD_ENGINE_DFLASH2_MIN_CONF")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    // Default to self-calibrating EV stopping whenever DFlash2 is active and no explicit
    // fixed threshold was requested (`AMD_ENGINE_DFLASH2_CONF_MODE=none` disables gating).
    let df_conf_mode = match std::env::var("AMD_ENGINE_DFLASH2_CONF_MODE") {
        Ok(v) => v.to_ascii_lowercase(),
        Err(_) if df_min_conf > 0.0 => "cum".to_string(),
        Err(_) => "ev".to_string(),
    };
    let df_ev_alpha: f32 = std::env::var("AMD_ENGINE_DFLASH2_EV_ALPHA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.92);
    let df_ev_cal = std::env::var("AMD_ENGINE_DFLASH2_EV_CAL")
        .map_or(true, |v| v != "0");
    let df_min_keep: usize = std::env::var("AMD_ENGINE_DFLASH2_MIN_KEEP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let df_fallback = use_dflash2
        && std::env::var("AMD_ENGINE_DFLASH2_FALLBACK").as_deref() == Ok("1");
    let df_hybrid = use_dflash2
        && !df_fallback
        && !matches!(
            std::env::var("AMD_ENGINE_DFLASH2_HYBRID").as_deref(),
            Ok("0" | "off" | "false")
        );
    let df_deep_ctx: usize = std::env::var("AMD_ENGINE_DFLASH2_DEEP_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16384);
    let df_max_temp: f32 = std::env::var("AMD_ENGINE_DFLASH2_MAX_TEMP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.35);
    let turn_use_df = if !use_dflash2 {
        false
    } else if df_hybrid {
        sess.df_router
            .choose(prompt.len(), cfg.params.temp, df_deep_ctx, df_max_temp)
    } else {
        true
    };
    let need_mtp_prefill = spec && (!use_dflash2 || df_hybrid || df_fallback);
    let need_mtp_decode = spec && (!turn_use_df || df_fallback);
    let base_mtp_depth = if use_dflash2 {
        Depth::SERVING_MTP4
    } else {
        cfg.depth
    };
    let mut st = Stats::default();
    let mut drafts_log = Vec::new();
    let mut first_logits = None;
    let np = prompt.len();
    // TODO C2 / C3 / C7: request-local suffix index, built over the prompt beside the prompt's GPU work
    let index = cfg.suffix.map(|_| {
        let p = prompt.to_vec();
        std::thread::spawn(move || suffix::SuffixIndex::over(p))
    });
    let pin_prefix = std::mem::take(&mut sess.next_pin_prefix);
    let pin_prefix = if pin_prefix > 0 && pin_prefix < np - 1 && cfg.images.is_empty() {
        pin_prefix
    } else {
        0
    };
    let plan = images::Plan::new(prompt, cfg.images);
    let mut start = resume(dec, sess, &mut st, plan.ident(prompt), need_mtp_prefill, cfg.park)?;
    let ch = Chunks::new(np, dec.ctx as usize);
    // image cells that no chunk reaches from this start: the prompt is decoded from its beginning
    if start > 0 && cfg.prefill && (ch.end(start)..np - 1).any(|c| plan.is_image(c)) {
        dec.reset()?;
        (start, st.reused) = (0, 0);
    }
    plan.place(dec, start, np, cfg.prefill);
    // whatever is in the context is likely to be produced again: make it draftable
    for &t in prompt {
        dec.shortlist_add(t);
    }
    // No prediction is read from a prompt token but the last: no LM head, no sampler. Whole groups of
    // MAX_COLS tokens go through one quiet window (TODO 7.1: every weight read once per group, columns
    // bit-identical to steps); the rest, and always the last of them, through quiet steps, which leave
    // the state committed and the MTP cache level with the sequence for the checkpoint below.
    let mut pos = start;
    let mut last_ck = start;
    LIVE_PREFILL_START.store(start as u64, AtomicOrdering::Relaxed);
    LIVE_PREFILL_POS.store(start as u64, AtomicOrdering::Relaxed);
    let gather = |pos: usize, n: usize| -> Vec<f32> {
        let mut out = vec![0f32; n * 2048];
        out.par_chunks_exact_mut(2048)
            .enumerate()
            .for_each(|(k, dst)| {
                let i = pos + k;
                ple_into(&prompt[..i], prompt[i], dst);
            });
        out
    };
    // PLE rows of the next chunk, gathered on the host while the GPU runs the current one
    let mut ahead: Option<(usize, usize, Vec<f32>)> = None;
    let gone = || {
        cfg.cancel
            .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    };
    while pos < np - 1 {
        LIVE_PREFILL_POS.store(pos as u64, AtomicOrdering::Relaxed);
        if gone() {
            // The decoder stands at pos; the next token is kept too (catch-up when parking).
            plan.keep(sess, prompt, pos, need_mtp_prefill, dec.prefill_ready(pos as u32));
            st.prompt_s = t0.elapsed().as_secs_f64();
            return Ok(Generated {
                tokens: Vec::new(),
                eog: false,
                stats: st,
                drafts: drafts_log,
                first_logits,
                cancelled: true,
            });
        }
        // Prefill chunks first (TODO 7.1), of any size (7.7). A chunk with MTP cells needs the hidden
        // row of the position before it: after a window (a resumed sequence) one quiet step comes first.
        // K-291: when pinning a system+tools prefix, stop the chunk cleanly at `pin_prefix`.
        let cap_to_pin = pin_prefix > 0 && pos < pin_prefix;
        let left = if cap_to_pin { pin_prefix - pos } else { np - 1 - pos };
        let chunk = if cap_to_pin {
            ch.at(pos).min(pin_prefix - pos)
        } else {
            ch.at(pos)
        };
        let fits = cfg.prefill && dec.prefill_fits(pos as u32, chunk as u32);
        let (rows, want_chunk) = plan.chunk(pos, chunk, fits, ch.min(pos, chunk));
        if want_chunk && (!need_mtp_prefill || dec.prefill_ready(pos as u32)) {
            let ples = match ahead.take() {
                Some((p, n, v)) if p == pos && n == chunk => v,
                _ => gather(pos, chunk),
            };
            let next_pos = pos + chunk;
            let next_chunk = if pin_prefix > 0 && next_pos < pin_prefix {
                ch.at(next_pos).min(pin_prefix - next_pos)
            } else {
                ch.at(next_pos)
            };
            let next = (next_pos, next_chunk);
            let is_pin_chunk = pin_prefix > 0 && next_pos == pin_prefix;
            let tail_start = (np - 1).saturating_sub(crate::dflash2::WINDOW as usize);
            let df_take = if use_dflash2 {
                if is_pin_chunk {
                    chunk as u32
                } else if next_pos > tail_start {
                    (next_pos - tail_start.max(pos)).min(chunk) as u32
                } else {
                    0
                }
            } else {
                0
            };
            let (r, v) = std::thread::scope(|s| {
                let h = (next.1 >= CHUNK_MIN).then(|| s.spawn(|| gather(next.0, next.1)));
                let r = dec.prefill_cells_with_df(
                    &prompt[pos..pos + chunk],
                    pos as u32,
                    &ples,
                    need_mtp_prefill,
                    &rows,
                    df_take,
                );
                (r, h.map(|h| h.join().unwrap()))
            });
            r?;
            ahead = v.map(|v| (next.0, next.1, v));
            pos += chunk;
            if pin_prefix > 0 && pos == pin_prefix {
                if dec.checkpoint_at(pos as u32) != Some(pos as u32) {
                    checkpoint_pinned(dec, &mut st, pos, None, np - 1, pin_prefix)?;
                }
                if sess.pin_prefix(dec, &prompt[..pin_prefix], need_mtp_prefill) {
                    st.pinned_saved = true;
                }
                last_ck = pos;
            } else if plan.due(cfg.ckpt_every, pos, last_ck, np) {
                checkpoint_pinned(dec, &mut st, pos, None, np - 1, pin_prefix)?;
                last_ck = pos;
            }
            continue;
        }
        if need_mtp_prefill {
            dec.draft(prompt[pos], pos as u32, 0)?;
        }
        if cfg.prompt_window && !want_chunk && left > MAX_COLS {
            let mut ples = Vec::with_capacity(MAX_COLS * 2048);
            for i in pos..pos + MAX_COLS {
                ples.extend(ple(&prompt[..i], prompt[i]));
            }
            dec.window_quiet(&prompt[pos..pos + MAX_COLS], pos as u32, &ples)?;
            dec.accept(MAX_COLS as u32);
            pos += MAX_COLS;
        } else {
            dec.step_quiet(prompt[pos], pos as u32, &ple(&prompt[..pos], prompt[pos]))?;
            pos += 1;
        }
        if pin_prefix > 0 && pos == pin_prefix {
            if dec.checkpoint_at(pos as u32) != Some(pos as u32) {
                checkpoint_pinned(dec, &mut st, pos, need_mtp_prefill.then(|| prompt[pos]), np - 1, pin_prefix)?;
            }
            if sess.pin_prefix(dec, &prompt[..pin_prefix], need_mtp_prefill) {
                st.pinned_saved = true;
            }
            last_ck = pos;
        } else if plan.due(cfg.ckpt_every, pos, last_ck, np) {
            checkpoint_pinned(dec, &mut st, pos, need_mtp_prefill.then(|| prompt[pos]), np - 1, pin_prefix)?;
            last_ck = pos;
        }
    }
    // The next request's history will differ from this sequence somewhere after the prompt: keep the
    // state of this point (unless the request resumed exactly here from a checkpoint).
    if dec.checkpoint_at(np as u32 - 1) != Some(np as u32 - 1) {
        checkpoint_pinned(dec, &mut st, np - 1, need_mtp_prefill.then(|| prompt[np - 1]), np - 1, pin_prefix)?;
    }
    // committed tokens are fed before each proposal; the region starts where the prompt ends
    let mut index = index.map_or_else(Default::default, |h| h.join().unwrap());
    let mut region = cfg.suffix.map_or(suffix::Region::Answer, |p| {
        p.track(suffix::Region::Answer, prompt)
    });
    let mut suffix_cooldown = 0u8;
    let mut bridge_cooldown = 0u8;
    let mut df_ema: f32 = 3.0;
    let mut df_fallback_probe: u32 = 0;
    if turn_use_df {
        sess.df_ev.prepare_for_request(np - 1, cfg.params.temp, df_ev_alpha);
    }
    let mut history = (matches!(base_mtp_depth, Depth::Margins3(_))
        && std::env::var("AMD_ENGINE_ADAPT_MTP").as_deref() == Ok("1"))
        .then(depth::DraftHistory::default);
    st.prompt_s = t0.elapsed().as_secs_f64();
    LIVE_PREFILL_POS.store(np as u64, AtomicOrdering::Relaxed);

    // seq = every token with a known id; seq[pos0] = id_last is the next one the trunk decodes
    let mut seq = prompt.to_vec();
    let mut pos0 = np - 1;
    let mut eog = false;
    let t_gen = Instant::now();
    let mut last_ck = np - 1;
    let mut cancelled = false;
    // host timeline (TODO B4): decoder calls are booked by a Probe; `lap` = seconds since `t`,
    // restarting `t`
    let mut tl = Timeline::default();
    let lap = |t: &mut Instant| {
        let now = Instant::now();
        let d = (now - *t).as_secs_f64();
        *t = now;
        d
    };
    let mut ples_win = vec![0f32; MAX_COLS * 2048];
    while seq.len() - np < cfg.n && !eog {
        if cancelled || gone() {
            cancelled = true;
            break;
        }
        let t_round = Instant::now();
        let id_last = seq[pos0];
        // ... and somewhere inside the answer: keep points there too
        if cfg.ckpt_gen > 0 && pos0 - last_ck >= cfg.ckpt_gen {
            let t = Instant::now();
            checkpoint_pinned(dec, &mut st, pos0, need_mtp_decode.then_some(id_last), np - 1, pin_prefix)?;
            tl.ckpt_s += t.elapsed().as_secs_f64();
            last_ck = pos0;
        }
        let left = cfg.n - (seq.len() - np);
        let room = dec.ctx as usize - pos0;
        assert!(room > 0, "context full");
        let depth = cfg.depth.drafts().min(left - 1).min(room - 1);
        let mut gpu_us = 0f64;
        if depth == 0 {
            let mut draft_s = 0.0;
            if need_mtp_decode {
                let pr = Probe::start(dec);
                let (_, tm) = dec.draft(id_last, pos0 as u32, 0)?;
                draft_s = pr.end(dec, Side::Draft, &mut tl);
                st.draft_s += draft_s;
                gpu_us += tm.map_or(0.0, |t| t.total_us);
            }
            let mut t = Instant::now();
            let e = ple(&seq[..pos0], id_last);
            let d = lap(&mut t);
            st.ple_s += d;
            tl.ple_s += d;
            let rnd = rng.as_mut().map_or(0.0, |r| r.uniform());
            let p = with_hist(cfg.params, rnd, &seq, &[]);
            tl.params_s += lap(&mut t);
            let pr = Probe::start(dec);
            let (o, tm) = dec.step(id_last, pos0 as u32, &e, &p)?;
            let trunk_s = pr.end(dec, Side::Trunk, &mut tl);
            st.trunk_s += trunk_s;
            t = Instant::now();
            st.gpu_s += 1e-6 * (gpu_us + tm.map_or(0.0, |t| t.total_us));
            st.plain_steps += 1;
            if seq.len() == np {
                st.first_s = t0.elapsed().as_secs_f64();
                if cfg.first_logits {
                    first_logits = Some(dec.logits()?);
                }
                lap(&mut t);
            }
            if o.token >= crate::sample::N_VOCAB {
                eprintln!(
                    "engine: invalid sampled token {} at pos {pos0} (NaN logits); aborting request cleanly",
                    o.token
                );
                return Err(gpu::Error::Shader(format!(
                    "NaN logits at pos {pos0} (token={})",
                    o.token
                )));
            }
            seq.push(o.token);
            dec.shortlist_add(o.token);
            eog = cfg.eog.contains(&o.token);
            pos0 += 1;
            tl.commit_s += lap(&mut t);
            if let Some(f) = cfg.on_tokens.as_mut() {
                cancelled = !f(&[o.token]);
            }
            tl.stream_s += lap(&mut t);
            let round_s = t_round.elapsed().as_secs_f32();
            st.round_s.push(round_s);
            if cfg.round_log {
                st.log.push(RoundLog {
                    pos: (pos0 - 1) as u32,
                    source: DraftSource::None,
                    drafted: 0,
                    verified: 0,
                    accepted: 0,
                    match_k: 0,
                    region: None,
                    margins: Vec::new(),
                    short_miss: false,
                    draft_ms: (1e3 * draft_s) as f32,
                    verify_ms: (1e3 * trunk_s) as f32,
                    round_ms: 1e3 * round_s,
                });
            }
            continue;
        }
        // TODO C3 / K-289: a long enough earlier match proposes the drafts instead of the MTP block
        let proposal = cfg.suffix.and_then(|pol| {
            region = pol.track(region, &seq[index.len()..]);
            index.feed(&seq[index.len()..]);
            let kmin = pol.min_k[region as usize]?;
            if suffix_cooldown != 0 {
                return None;
            }
            let cap = (MAX_COLS - 1).min(left - 1).min(room - 1);
            index
                .propose_until(cap, kmin)
                .filter(|p| pol.accept_proposal(region, p, cap, suffix_cooldown))
        });
        let round_use_df = turn_use_df
            && proposal.is_none()
            && (!df_fallback
                || pos0 <= crate::dflash2::WINDOW as usize
                || df_ema >= 1.5
                || df_fallback_probe % 8 == 0);
        if turn_use_df && proposal.is_none() && !round_use_df {
            df_fallback_probe += 1;
        }
        let mut source = if proposal.is_some() {
            DraftSource::Suffix
        } else if round_use_df {
            DraftSource::Dflash2
        } else {
            DraftSource::Mtp
        };
        let was_dflash2 = source == DraftSource::Dflash2;
        let mut match_k = proposal.as_ref().map_or(0, |p| p.k.min(u8::MAX as usize) as u8);
        let dpol = cfg
            .suffix
            .map_or(base_mtp_depth, |p| p.depth(region, base_mtp_depth));
        let mut mg = [0f32; MAX_COLS - 1];
        let mut mtp_verified = 0usize;
        let (draft_s, mut drafts, mut drafted, n_margins, mut verify_depth) = if let Some(p) = proposal {
            let mut draft_s = 0.0;
            if need_mtp_decode {
                let pr = Probe::start(dec);
                let (_, tm) = dec.draft(id_last, pos0 as u32, 0)?;
                draft_s = pr.end(dec, Side::Draft, &mut tl);
                st.draft_s += draft_s;
                gpu_us += tm.map_or(0.0, |t| t.total_us);
            }
            let n = p.tokens.len();
            st.suffix_rounds += 1;
            (draft_s, p.tokens, n, 0, n)
        } else if round_use_df {
            let dcap = cfg
                .depth
                .drafts()
                .min(crate::dflash2::MAX_DRAFTS)
                .min(left - 1)
                .min(room - 1);
            let pr = Probe::start(dec);
            let (picks, tm) = dec.dflash2_propose(id_last, pos0 as u32, dcap)?;
            let mut draft_s = pr.end(dec, Side::Draft, &mut tl);
            gpu_us += tm.map_or(0.0, |t| t.total_us);
            if need_mtp_decode {
                let pr2 = Probe::start(dec);
                let (_, tm2) = dec.draft(id_last, pos0 as u32, 0)?;
                draft_s += pr2.end(dec, Side::Draft, &mut tl);
                gpu_us += tm2.map_or(0.0, |t| t.total_us);
            }
            st.draft_s += draft_s;
            st.dflash2_rounds += 1;
            let raw_drafts: Vec<u32> = picks.iter().map(|o| o.token).collect();
            drafts_log.push((pos0 as u32, raw_drafts.clone()));
            for (m, o) in mg.iter_mut().zip(&picks) {
                *m = o.conf;
            }
            let vlen = if df_conf_mode == "ev" {
                sess.df_ev
                    .pick_depth(&picks, df_min_keep, df_ev_cal, df_ev_alpha)
            } else if df_min_conf > 0.0 && df_conf_mode != "none" {
                let mut keep = df_min_keep.min(picks.len());
                let mut cum = 1.0f32;
                for (j, o) in picks.iter().enumerate() {
                    let score = if df_conf_mode == "cum" {
                        cum *= o.conf;
                        cum
                    } else {
                        o.conf
                    };
                    if j < df_min_keep || score >= df_min_conf {
                        keep = j + 1;
                    } else {
                        break;
                    }
                }
                keep.min(picks.len())
            } else {
                picks.len()
            };
            mtp_verified = vlen;
            (draft_s, raw_drafts, picks.len(), picks.len(), vlen)
        } else {
            let mut cap = dpol.drafts().min(left - 1).min(room - 1);
            // Online EMA cap (Stats::adapt): stop asking for MTP drafts whose positions barely survive;
            // suffix proposals keep their own W12 length, gated by the policy's minimum.
            if dpol.is_adaptive() {
                cap = cap.min(st.adapt.cap(cap));
            }
            let depth = history.as_ref().map_or(cap, |h| h.limit(cap));
            let pr = Probe::start(dec);
            let (d, tm) = dec.draft(id_last, pos0 as u32, depth)?;
            let draft_s = pr.end(dec, Side::Draft, &mut tl);
            st.draft_s += draft_s;
            gpu_us += tm.map_or(0.0, |t| t.total_us);
            let raw_drafts: Vec<u32> = d.iter().map(|o| o.token).collect();
            drafts_log.push((pos0 as u32, raw_drafts.clone()));
            for (m, o) in mg.iter_mut().zip(&d) {
                *m = o.margin;
            }
            // a doubtful draft is not worth its window column
            let vlen = dpol.verify(&mg[..d.len()]);
            mtp_verified = vlen;
            (draft_s, raw_drafts, depth, d.len(), vlen)
        };
        let mut t = Instant::now();
        let margins = &mg[..n_margins];
        // Sanitize invalid token ids before DraftBridge sees them.
        if let Some(bad) = drafts.iter().position(|&tk| tk >= crate::sample::N_VOCAB) {
            eprintln!("engine: dropping invalid draft token {} at pos {pos0}", drafts[bad]);
            drafts.truncate(bad);
            verify_depth = verify_depth.min(bad);
            mtp_verified = mtp_verified.min(bad);
        }
        // DraftBridge (arXiv:2612.23924): extend MTP or DFlash2 drafts with a read-only suffix-index
        // continuation into the remaining columns of the verify window (up to MAX_COLS - 1).
        if source == DraftSource::Mtp || source == DraftSource::Dflash2 {
            let win_cap = (MAX_COLS - 1).min(left - 1).min(room - 1);
            if let (Some(pol), Some(bp)) = (cfg.suffix, cfg.suffix.and_then(|p| p.bridge)) {
                let valid_len = drafts.len();
                if bridge_cooldown == 0 && valid_len > 0 && win_cap > verify_depth {
                    let max_j = if was_dflash2 {
                        verify_depth.max(1).min(valid_len)
                    } else if bp.corroborate {
                        valid_len
                    } else {
                        verify_depth
                    };
                    let mut bridged: Option<(usize, suffix::Proposal)> = None;
                    for j in (1..=max_j).rev() {
                        let room_ext = win_cap.saturating_sub(j);
                        if room_ext < bp.min_ext {
                            continue;
                        }
                        let vreg = pol.track(region, &drafts[..j]);
                        let Some(kmin) = bp.min_k[vreg as usize] else {
                            continue;
                        };
                        if let Some(p) =
                            index.propose_bridged(&drafts[..j], room_ext, kmin, bp.allow_gap, np)
                        {
                            // Ensure net window expansion over what the drafter would already verify
                            // (`j + p.tokens.len() >= verify_depth + bp.min_ext`).
                            let net_gain = (j + p.tokens.len()).saturating_sub(verify_depth);
                            if p.k < kmin || net_gain < bp.min_ext {
                                continue;
                            }
                            // If `j < verify_depth`, do not overwrite a high-confidence intentional
                            // edit unless the context agrees with `drafts[j]`.
                            if j < verify_depth {
                                let agrees = p.tokens.first().copied() == Some(drafts[j]);
                                let low_margin = if was_dflash2 {
                                    j < margins.len() && margins[j] < 0.92
                                } else {
                                    j < margins.len() && margins[j] < 3.5
                                };
                                if !agrees && !(low_margin && p.k > kmin) {
                                    continue;
                                }
                            }
                            bridged = Some((j, p));
                            break;
                        }
                    }
                    if let Some((j, p)) = bridged {
                        drafts.truncate(j);
                        drafts.extend_from_slice(&p.tokens);
                        verify_depth = drafts.len();
                        drafted = verify_depth;
                        mtp_verified = j;
                        match_k = p.k.min(u8::MAX as usize) as u8;
                        source = DraftSource::Bridge;
                        st.bridge_rounds += 1;
                    }
                }
            }
        }
        drafts.truncate(verify_depth);
        let depth = drafts.len();
        if let Some(f) = cfg.tamper.as_mut() {
            f(st.rounds, &mut drafts);
            assert_eq!(drafts.len(), depth);
        }
        tl.compare_s += lap(&mut t);
        // window [id_last, d_1..d_n]
        let mut toks = vec![id_last];
        toks.extend(&drafts);
        // the PLE lookup reads the two predecessors only: carry those, not a copy of the whole prefix
        let mut ctx_seq = seq[pos0.saturating_sub(2)..pos0].to_vec();
        let ples = &mut ples_win[..toks.len() * 2048];
        for (c, &tk) in toks.iter().enumerate() {
            ple_into(&ctx_seq, tk, &mut ples[c * 2048..(c + 1) * 2048]);
            ctx_seq.push(tk);
        }
        let dp = lap(&mut t);
        st.ple_s += dp;
        tl.ple_s += dp;
        // one random draw per column from a copy of the stream; only the taken ones are consumed
        // column c samples the token after toks[c]: its penalty history ends with the drafts before it
        let params: Vec<SampleParams> = column_draws(rng.as_deref(), toks.len())
            .into_iter()
            .enumerate()
            .map(|(c, rnd)| with_hist(cfg.params, rnd, &seq, &drafts[..c]))
            .collect();
        tl.params_s += lap(&mut t);
        let pr = Probe::start(dec);
        let (outs, tm) = dec.window(&toks, pos0 as u32, &ples, &params)?;
        let trunk_s = pr.end(dec, Side::Trunk, &mut tl);
        st.trunk_s += trunk_s;
        t = Instant::now();
        let experts = dec.take_expert_ids();
        st.gpu_s += 1e-6 * (gpu_us + tm.map_or(0.0, |t| t.total_us));
        if seq.len() == np {
            st.first_s = t0.elapsed().as_secs_f64();
            if cfg.first_logits {
                first_logits = Some(dec.window_logits(0)?);
            }
            lap(&mut t);
        }
        let samples: Vec<u32> = outs.iter().map(|o| o.token).collect();
        if let Some(&bad) = samples.iter().find(|&&tk| tk >= crate::sample::N_VOCAB) {
            eprintln!(
                "engine: invalid window sample {bad} at pos {pos0} (NaN logits); aborting request cleanly"
            );
            return Err(gpu::Error::Shader(format!(
                "NaN logits at pos {pos0} (token={bad})"
            )));
        }
        let v = verdict(&drafts, &samples, cfg.eog);
        for n in &mut st.drafted_at[..v.taken.len().min(depth)] {
            *n += 1;
        }
        for n in &mut st.accepted_at[..v.confirmed] {
            *n += 1;
        }
        if dpol.is_adaptive() {
            match source {
                DraftSource::Mtp => st.adapt.observe(v.taken.len().min(depth), v.confirmed),
                DraftSource::Bridge if !was_dflash2 => {
                    st.adapt.observe(
                        v.taken.len().min(mtp_verified),
                        v.confirmed.min(mtp_verified),
                    );
                }
                DraftSource::Bridge | DraftSource::Dflash2 | DraftSource::Suffix | DraftSource::None => {}
            }
        }
        // the shortlist is still the one the drafts came from: the ring takes new tokens below
        let short_miss = (source == DraftSource::Mtp
            || source == DraftSource::Dflash2
            || (source == DraftSource::Bridge && v.confirmed < mtp_verified))
            && v.rejected
                .is_some_and(|tk| dec.in_shortlist(tk) == Some(false));
        st.short_miss += short_miss as usize;
        let taken = v.taken;
        tl.compare_s += lap(&mut t);
        // columns that became part of the sequence: id_last and the confirmed drafts before the last sample
        let n_cols = taken.len();
        dec.accept(n_cols as u32);
        if use_dflash2 && !turn_use_df {
            // MTP-only turn: skip DFlash2 feature injection so MTP runs with zero DFlash2 overhead.
            dec.dflash2_drop_pending();
        }
        commit_draws(rng.as_deref_mut(), n_cols);
        st.rounds += 1;
        st.drafted += depth;
        st.accepted += n_cols - 1;
        if source == DraftSource::Suffix {
            st.suffix_accepted += n_cols - 1;
            if n_cols == 1 {
                suffix_cooldown = cfg.suffix.map_or(0, |p| p.reject_cooldown);
            } else {
                suffix_cooldown = 0;
            }
            bridge_cooldown = bridge_cooldown.saturating_sub(1);
        } else {
            suffix_cooldown = suffix_cooldown.saturating_sub(1);
            if source == DraftSource::Dflash2 {
                st.dflash2_accepted += n_cols - 1;
                if df_fallback {
                    df_ema = 0.75 * df_ema + 0.25 * (n_cols - 1) as f32;
                }
                if df_conf_mode == "ev" && depth <= crate::dflash2::MAX_DRAFTS {
                    sess.df_ev.observe(
                        depth,
                        (draft_s * 1e3) as f32,
                        (trunk_s * 1e3) as f32,
                        n_cols - 1,
                        margins,
                        df_ev_cal,
                    );
                }
            }
            if source == DraftSource::Bridge {
                let base_acc = v.confirmed.min(mtp_verified);
                let bridge_extra = v.confirmed.saturating_sub(mtp_verified);
                if was_dflash2 {
                    st.dflash2_accepted += base_acc;
                    if df_fallback {
                        df_ema = 0.75 * df_ema + 0.25 * base_acc as f32;
                    }
                }
                st.bridge_accepted += bridge_extra;
                if bridge_extra == 0 {
                    bridge_cooldown = cfg
                        .suffix
                        .and_then(|p| p.bridge)
                        .map_or(0, |b| b.reject_cooldown);
                } else {
                    bridge_cooldown = 0;
                }
            } else {
                bridge_cooldown = bridge_cooldown.saturating_sub(1);
            }
            if !was_dflash2 {
                if let Some(h) = &mut history {
                    h.observe(n_cols > 1);
                }
            }
        }
        eog = v.eog;
        for &t in &taken {
            dec.shortlist_add(t);
        }
        seq.extend(&taken);
        pos0 += n_cols;
        tl.commit_s += lap(&mut t);
        if let Some(f) = cfg.on_tokens.as_mut() {
            cancelled = !f(&taken);
        }
        tl.stream_s += lap(&mut t);
        let round_s = t_round.elapsed().as_secs_f32();
        st.round_s.push(round_s);
        if cfg.round_log {
            st.log.push(RoundLog {
                pos: (pos0 - n_cols) as u32,
                source,
                drafted: drafted as u8,
                verified: depth as u8,
                accepted: (n_cols - 1) as u8,
                match_k,
                region: cfg.suffix.map(|_| region),
                margins: margins.to_vec(),
                short_miss,
                draft_ms: (1e3 * draft_s) as f32,
                verify_ms: (1e3 * trunk_s) as f32,
                round_ms: 1e3 * round_s,
            });
        }
        if let Some(e) = experts {
            st.experts.push(ExpertRound {
                cols: e.cols as u8,
                taken: n_cols as u8,
                distinct: e.distinct(),
                trunk_s: trunk_s as f32,
                round_s,
            });
        }
    }
    st.gen_s = t_gen.elapsed().as_secs_f64();
    st.host = tl;
    if use_dflash2 && df_hybrid && !cancelled {
        sess.df_router.observe(
            np,
            cfg.params.temp,
            df_deep_ctx,
            df_max_temp,
            turn_use_df,
            seq.len() - np,
            st.gen_s,
            st.rounds,
            st.accepted,
        );
    }
    sess.fed = pos0;
    sess.seq = seq.clone();
    plan.mark(&mut sess.seq);
    sess.spec = need_mtp_prefill;
    sess.end_mtp = need_mtp_decode;
    sess.np = np;
    Ok(Generated {
        tokens: seq[np..].to_vec(),
        eog,
        stats: st,
        drafts: drafts_log,
        first_logits,
        cancelled,
    })
}
