//! Where a request starts: the state the decoder holds, a checkpoint of it, or a parked sequence.

use super::*;

/// Brings the decoder to the longest prefix of `prompt` whose state is still at hand — the live
/// sequence, one of its checkpoints, or a parked sequence (which is brought back, or whose prefix
/// is copied back when the request branches off it early) — and parks the live
/// sequence first when this request leaves it early and `park` > 0. Returns the number of prompt
/// tokens whose state is kept (0 = the decoder was reset); `sess` is cleared for the new sequence.
pub(super) fn resume(
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    spec: bool,
    park: usize,
) -> Result<usize> {
    let np = prompt.len();
    let park = sess.effective_park_limit(park);
    // Positions whose state can be kept: the common prefix with what the decoder holds, and never the
    // last prompt token (its step produces the first prediction). `r_live` = where the live sequence
    // can be resumed inside it.
    let same = common(prompt, &sess.seq[..sess.fed]).min(np - 1);
    let r_live = if sess.spec != spec {
        0
    } else if sess.fed > 0 && sess.fed <= same && (!spec || sess.end_mtp) {
        sess.fed
    } else if spec {
        dec.checkpoint_at_mtp(same as u32).map_or(0, |c| c as usize)
    } else {
        dec.checkpoint_at(same as u32).map_or(0, |c| c as usize)
    };
    // The same for the parked sequences: is one of them the better start?
    let mut best = sess
        .shelf
        .iter()
        .filter(|s| s.spec == spec)
        .filter_map(|s| {
            let c = common(prompt, &s.seq).min(np - 1) as u32;
            let ck = if spec {
                s.p.checkpoint_at_mtp(c)
            } else {
                s.p.checkpoint_at(c)
            };
            ck.map(|r| (r as usize, s.used))
        })
        .max()
        .filter(|&(r, _)| r >= r_live + SWAP_MIN);
    // K-291: also check the protected L2 pinned system+tools prefix slot (never evicted by LRU).
    let pinned_resume = sess.prefix_cache.and_then(|pc| {
        let pin = sess.pinned.as_ref()?;
        if pin.spec != spec {
            return None;
        }
        let plen = pin.seq.len();
        if plen < pc.pin_min_tokens || plen >= np || prompt[..plen] != pin.seq[..] {
            return None;
        }
        let pin_ck = if spec {
            pin.p.checkpoint_at_mtp(plen as u32)
        } else {
            pin.p.checkpoint_at(plen as u32)
        };
        if pin_ck != Some(plen as u32) {
            return None;
        }
        if plen >= r_live + pc.pin_min_tokens && best.map_or(true, |(r, _)| plen > r) {
            Some(plen)
        } else {
            None
        }
    });
    if pinned_resume.is_some() {
        best = None;
    }
    // A request that leaves the parked sequence before the end of that sequence's own prompt is
    // another branch of it (a sub-agent on the shared system prompt, an edited history): the
    // prefix is copied back and the sequence stays parked, so its own continuation still finds
    // all of it. A request that reaches the end of its prompt continues it: it comes back whole.
    // Two handed-over sequences cannot both stay (the shelf holds one set of host blocks): the
    // parked one then comes back whole as before.
    let stays = best.is_some_and(|(r, used)| {
        let s = sess.shelf.iter().find(|s| s.used == used).unwrap();
        common(prompt, &s.seq) + 1 < s.np
            && s.seq.len() >= r + SWAP_MIN
            && !(s.p.handed() && sess.fed > 0 && dec.parks_handed(sess.fed as u32))
    });
    // The live sequence goes to host memory when this request leaves it before the end of its own
    // prompt (not the usual case of a re-rendered answer) and that costs at least SWAP_MIN tokens of
    // state. Its end gets a checkpoint first: a parked sequence resumes at checkpoints only.
    let t_swap = Instant::now();
    let leaves = sess.fed > 0 && same + 1 < sess.np && sess.fed >= r_live + SWAP_MIN;
    if park > 0 && (leaves || ((best.is_some() || pinned_resume.is_some()) && sess.fed >= SWAP_MIN)) {
        let park_fed = if sess.spec && !sess.end_mtp {
            dec.checkpoint_at_mtp(sess.fed as u32).unwrap_or(0)
        } else {
            let fed = sess.fed as u32;
            checkpoint(
                dec,
                st,
                sess.fed,
                sess.spec.then(|| sess.seq[sess.fed]),
                r_live,
            )?;
            if dec.checkpoint_at(fed) == Some(fed) {
                fed
            } else {
                0
            }
        };
        let keep = best.map(|(_, used)| used);
        if park_fed >= SWAP_MIN as u32 && sess.make_room(dec, park, park_fed, keep, stays) {
            // the sequence that comes back whole below: a handed-over one gives its host blocks
            // at once
            let next = (sess.shelf.iter_mut())
                .find(|s| Some(s.used) == keep && !stays)
                .map(|s| &mut s.p);
            match dec.park_for(park_fed, next) {
                Ok(p) => {
                    sess.clock += 1;
                    sess.shelf.push(Shelved {
                        seq: sess.seq[..park_fed as usize].to_vec(),
                        spec: sess.spec,
                        np: sess.np.min(park_fed as usize + 1),
                        p,
                        used: sess.clock,
                    });
                    st.parked = true;
                }
                // no host memory: the live sequence is lost as before
                Err(gpu::Error::OutOfBudget { .. }) => {}
                Err(e) => return Err(e),
            }
        }
    }
    let restored_by_copy = stays || pinned_resume.is_some();
    let (same, r_live) = if let Some(resume) = pinned_resume {
        let pin = sess.pinned.as_mut().unwrap();
        sess.clock += 1;
        pin.used = sess.clock;
        dec.unpark_copy(&pin.p, resume as u32)?;
        st.unparked = true;
        st.pinned_hit = true;
        (resume, resume)
    } else {
        match best {
            Some((resume, used)) => {
                let i = sess.shelf.iter().position(|s| s.used == used).unwrap();
                if stays {
                    // used just now: the last to go when room is needed
                    sess.clock += 1;
                    sess.shelf[i].used = sess.clock;
                    dec.unpark_copy(&sess.shelf[i].p, resume as u32)?;
                } else {
                    let s = sess.shelf.remove(i);
                    dec.unpark_prefix(s.p, resume as u32)?;
                }
                st.unparked = true;
                (resume, resume)
            }
            None => (same, r_live),
        }
    };
    if st.parked || st.unparked {
        st.swap_s = t_swap.elapsed().as_secs_f64();
    }
    let at_end = !st.unparked && sess.fed > 0 && sess.fed == r_live;
    let start = if r_live == 0 {
        dec.reset()?;
        0
    } else {
        // later checkpoints are no prefixes of this prompt (none exist when resuming at the end)
        dec.checkpoint_trim(same as u32, false);
        if st.unparked && restored_by_copy {
            // the copy left the decoder at the parked checkpoint
        } else if st.parked && !st.unparked {
            // the live sequence was parked just now: the decoder still holds its cells, the
            // checkpoints went along with it
            dec.restore_from(&sess.shelf.last().unwrap().p, r_live as u32)?;
        } else if !at_end {
            dec.restore(r_live as u32)?;
        }
        r_live
    };
    // one sequence too many: the least recently used goes (after the restore above, which may read it)
    while sess.shelf.len() > park {
        let i = (0..sess.shelf.len())
            .min_by_key(|&i| sess.shelf[i].used)
            .unwrap();
        dec.unpark_drop(sess.shelf.remove(i).p);
    }
    sess.clear();
    st.reused = start;
    Ok(start)
}
