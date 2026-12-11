//! K-291 CPU/logic reference verification:
//! Restoring a pinned `system+tools` prefix from the L2 host-RAM byte snapshot after L1 clobbering
//! and LRU shelf churn produces a state (`attn` KV + `gdn` recurrent/conv + `ple_conv`) and final
//! logits/h_nextn that are 100% BYTE-IDENTICAL to a cold prefill from scratch on the real SC117 model.

use reference::prefix_cache::{StateSnapshot, TwoLevelCache, compare_state_bytes};
use reference::{Logits, Opts, Reference, State, Trace, dump};

#[test]
fn restored_pinned_prefix_matches_cold_prefill_byte_for_byte() {
    let mp = gguf::locate::model_path();
    if !mp.exists() {
        return eprintln!("model absent, skipped");
    }
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();

    // Realistic Qwen4 double-system (tools + system) prefix followed by distinct user turns
    let sys_tools = "<|im_start|>system\n# Tools\n<tools>\n{\"name\":\"read_file\",\"parameters\":{\"path\":\"string\"}}\n</tools><|im_end|>\n<|im_start|>system\nYou are a precise Rust systems assistant.<|im_end|>\n";
    let user_a = "<|im_start|>user\nExplain borrow checker rules briefly.<|im_end|>\n<|im_start|>assistant\n";
    let user_b = "<|im_start|>user\nSum 17 and 25 in Rust.<|im_end|>\n<|im_start|>assistant\n";
    let guest_c = "<|im_start|>user\nShort unrelated title query.<|im_end|>\n<|im_start|>assistant\n";

    let pin_ids = tok.encode(sys_tools, true);
    let prompt_a = tok.encode(&format!("{sys_tools}{user_a}"), true);
    let prompt_b = tok.encode(&format!("{sys_tools}{user_b}"), true);
    let prompt_c = tok.encode(guest_c, true);
    let pin_len = pin_ids.len();
    assert!(pin_len >= 20, "pin_len={pin_len}");
    assert_eq!(&prompt_a[..pin_len], pin_ids.as_slice());
    assert_eq!(&prompt_b[..pin_len], pin_ids.as_slice());

    let r = Reference::new(&w, Opts::default());

    // 1. Cold prefill of prompt_b from empty state
    let mut cold_state = State::new(&w);
    let cold_out = r.forward(&mut cold_state, &prompt_b, Logits::Last, &mut Trace::off());

    // 2. Two-level prefix cache workflow:
    //    - Prefill system+tools boundary, pin byte-serialized snapshot in L2 protected slot
    //    - Continue with user_a in L1
    //    - Run unrelated guest_c (clobbers L1) and churn L2 unprotected LRU shelf past its limit
    let mut l1_state = State::new(&w);
    let _ = r.forward(&mut l1_state, &prompt_a[..pin_len], Logits::None, &mut Trace::off());
    let pin_snap = StateSnapshot::capture(&l1_state);
    let snap_bytes = pin_snap.total_bytes();
    let mut cache = TwoLevelCache::new(snap_bytes * 4, 2);
    assert!(cache.pin(pin_snap.clone()), "pin must fit inside 50% protected budget");
    assert!(cache.has_pinned());

    // Continue request A on L1
    let _ = r.forward(&mut l1_state, &prompt_a[pin_len..], Logits::None, &mut Trace::off());

    // Unrelated guest C clobbers L1 and churns L2 LRU shelf (3 insertions into a 2-slot shelf)
    l1_state = State::new(&w);
    let _ = r.forward(&mut l1_state, &prompt_c, Logits::None, &mut Trace::off());
    let guest_snap = StateSnapshot::capture(&l1_state);
    for _ in 0..3 {
        let _ = cache.park_lru(guest_snap.clone());
    }
    assert!(cache.has_pinned(), "LRU churn must never evict pinned system+tools slot");
    assert!(cache.shelf_len() <= 2);

    // 3. Request B hits the pinned L2 host-RAM snapshot, restores into dirty L1, and prefills only suffix
    let hit = cache
        .lookup(&prompt_b)
        .expect("prompt_b must hit pinned system+tools snapshot")
        .clone();
    assert_eq!(hit.toks.len(), pin_len);

    // Deliberately restore onto the dirty L1 state from guest_c
    hit.restore(&mut l1_state);
    let warm_out = r.forward(&mut l1_state, &prompt_b[pin_len..], Logits::Last, &mut Trace::off());

    // 4. Byte-for-byte comparison of ALL KV caches, ALL 30 GDN states, PLE conv, logits & h_nextn
    let diff = compare_state_bytes(&cold_state, &l1_state);
    let kl = dump::kl_logits(&warm_out.logits, &cold_out.logits);
    let ldiff = dump::diff(&warm_out.logits, &cold_out.logits);
    let warm_h_last = &warm_out.h_nextn[warm_out.h_nextn.len() - 8192..];
    let cold_h_last = &cold_out.h_nextn[cold_out.h_nextn.len() - 8192..];
    let hdiff = dump::diff(warm_h_last, cold_h_last);

    eprintln!(
        "K-291 CPU reference byte parity (pin_len={pin_len}, suffix={}, total={}):\n\
         \x20 KV bytes checked:       {:>10}  diff={}\n\
         \x20 GDN s bytes checked:    {:>10}  diff={}\n\
         \x20 GDN conv bytes checked: {:>10}  diff={}\n\
         \x20 PLE conv bytes checked: {:>10}  diff={}\n\
         \x20 L2 snapshot total bytes:{:>10}\n\
         \x20 logits: {ldiff}; h_nextn max_abs={:.1e}; KL={kl:.1e}",
        prompt_b.len() - pin_len,
        prompt_b.len(),
        diff.kv_bytes_checked,
        diff.kv_bytes_diff,
        diff.gdn_s_bytes_checked,
        diff.gdn_s_bytes_diff,
        diff.gdn_conv_bytes_checked,
        diff.gdn_conv_bytes_diff,
        diff.ple_bytes_checked,
        diff.ple_bytes_diff,
        snap_bytes,
        hdiff.max_abs
    );

    assert!(diff.is_exact(), "state byte mismatch: {diff:?}");
    assert_eq!(warm_out.logits, cold_out.logits, "logits not bit-identical");
    assert_eq!(warm_h_last, cold_h_last, "last-token h_nextn not bit-identical");
    assert_eq!(kl, 0.0);
}
