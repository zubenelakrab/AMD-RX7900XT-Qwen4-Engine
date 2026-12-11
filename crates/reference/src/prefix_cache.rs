//! Reference CPU model of the K-291 two-level prefix cache (L1 active state + L2 host-RAM
//! byte-serialized snapshots + protected pinned `system+tools` slot).
//!
//! Mirrors `engine::decode::ckpt` + `engine::spec::Session` on `reference::State` so CPU tests can
//! verify bit-exact byte equality of all 10 attention KV caches and all 30 GDN recurrent states
//! between a cold prefill and a state restored from the pinned L2 host-RAM snapshot.

use crate::State;

fn f32s_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn le_bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    assert_eq!(b.len() % 4, 0);
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn push_blob(dst: &mut Vec<u8>, data: &[f32]) {
    dst.extend_from_slice(&(data.len() as u64).to_le_bytes());
    dst.extend_from_slice(&f32s_to_le_bytes(data));
}

fn read_blob(src: &[u8], off: &mut usize) -> Vec<f32> {
    let len = u64::from_le_bytes(src[*off..*off + 8].try_into().unwrap()) as usize;
    *off += 8;
    let byte_len = len * 4;
    let v = le_bytes_to_f32s(&src[*off..*off + byte_len]);
    *off += byte_len;
    v
}

/// Byte-serialized L2 host-RAM snapshot of a hybrid Qwen4 sequence state:
/// attention KV + indexer buffers (`kv_bytes`), all 30 GDN recurrent states + conv windows
/// (`gdn_bytes`), PLE conv history (`ple_conv_bytes`), and token/position metadata.
#[derive(Clone)]
pub struct StateSnapshot {
    pub toks: Vec<u32>,
    pub pos: Vec<[u32; 3]>,
    pub next_pos: u32,
    pub kv_bytes: Vec<u8>,
    pub gdn_bytes: Vec<u8>,
    pub ple_conv_bytes: Vec<u8>,
}

impl StateSnapshot {
    pub fn capture(st: &State) -> Self {
        let mut kv_bytes = Vec::new();
        for a in &st.attn {
            if let Some(c) = a {
                kv_bytes.push(1);
                push_blob(&mut kv_bytes, &c.k);
                push_blob(&mut kv_bytes, &c.v);
                push_blob(&mut kv_bytes, &c.idx_raw);
                push_blob(&mut kv_bytes, &c.idx_pooled);
            } else {
                kv_bytes.push(0);
            }
        }
        let mut gdn_bytes = Vec::new();
        for g in &st.gdn {
            if let Some(s) = g {
                gdn_bytes.push(1);
                push_blob(&mut gdn_bytes, &s.s);
                push_blob(&mut gdn_bytes, &s.conv);
            } else {
                gdn_bytes.push(0);
            }
        }
        let ple_conv_bytes = f32s_to_le_bytes(&st.ple_conv);
        Self {
            toks: st.toks.clone(),
            pos: st.pos.clone(),
            next_pos: st.next_pos,
            kv_bytes,
            gdn_bytes,
            ple_conv_bytes,
        }
    }

    pub fn restore(&self, st: &mut State) {
        st.toks.clone_from(&self.toks);
        st.pos.clone_from(&self.pos);
        st.next_pos = self.next_pos;
        st.ple_conv = le_bytes_to_f32s(&self.ple_conv_bytes);

        let mut off = 0usize;
        for slot in &mut st.attn {
            let present = self.kv_bytes[off];
            off += 1;
            if present == 1 {
                let c = slot.as_mut().expect("attn layer mismatch");
                c.k = read_blob(&self.kv_bytes, &mut off);
                c.v = read_blob(&self.kv_bytes, &mut off);
                c.idx_raw = read_blob(&self.kv_bytes, &mut off);
                c.idx_pooled = read_blob(&self.kv_bytes, &mut off);
            } else {
                assert!(slot.is_none(), "expected recurrent layer");
            }
        }
        assert_eq!(off, self.kv_bytes.len());

        let mut goff = 0usize;
        for slot in &mut st.gdn {
            let present = self.gdn_bytes[goff];
            goff += 1;
            if present == 1 {
                let g = slot.as_mut().expect("gdn layer mismatch");
                g.s = read_blob(&self.gdn_bytes, &mut goff);
                g.conv = read_blob(&self.gdn_bytes, &mut goff);
            } else {
                assert!(slot.is_none(), "expected attention layer");
            }
        }
        assert_eq!(goff, self.gdn_bytes.len());
    }

    pub fn total_bytes(&self) -> usize {
        self.kv_bytes.len()
            + self.gdn_bytes.len()
            + self.ple_conv_bytes.len()
            + self.toks.len() * 4
            + self.pos.len() * 12
    }
}

/// Byte-level comparison summary between two `reference::State` instances.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateByteDiff {
    pub kv_bytes_checked: usize,
    pub kv_bytes_diff: usize,
    pub gdn_s_bytes_checked: usize,
    pub gdn_s_bytes_diff: usize,
    pub gdn_conv_bytes_checked: usize,
    pub gdn_conv_bytes_diff: usize,
    pub ple_bytes_checked: usize,
    pub ple_bytes_diff: usize,
}

impl StateByteDiff {
    pub fn is_exact(&self) -> bool {
        self.kv_bytes_diff == 0
            && self.gdn_s_bytes_diff == 0
            && self.gdn_conv_bytes_diff == 0
            && self.ple_bytes_diff == 0
    }
}

fn diff_f32_bytes(a: &[f32], b: &[f32]) -> (usize, usize) {
    assert_eq!(a.len(), b.len(), "slice length mismatch: {} vs {}", a.len(), b.len());
    let mut diff = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let bx = x.to_le_bytes();
        let by = y.to_le_bytes();
        for i in 0..4 {
            if bx[i] != by[i] {
                diff += 1;
            }
        }
    }
    (a.len() * 4, diff)
}

/// Compares every byte of attention KV caches (K, V, idx_raw, idx_pooled), GDN states (`s` and
/// `conv`) and PLE conv history between two `State` values.
pub fn compare_state_bytes(a: &State, b: &State) -> StateByteDiff {
    assert_eq!(a.toks, b.toks);
    assert_eq!(a.pos, b.pos);
    assert_eq!(a.next_pos, b.next_pos);
    assert_eq!(a.attn.len(), b.attn.len());
    assert_eq!(a.gdn.len(), b.gdn.len());

    let (mut kv_chk, mut kv_diff) = (0usize, 0usize);
    for (la, lb) in a.attn.iter().zip(&b.attn) {
        if let (Some(ca), Some(cb)) = (la, lb) {
            for (va, vb) in [
                (&ca.k, &cb.k),
                (&ca.v, &cb.v),
                (&ca.idx_raw, &cb.idx_raw),
                (&ca.idx_pooled, &cb.idx_pooled),
            ] {
                let (c, d) = diff_f32_bytes(va, vb);
                kv_chk += c;
                kv_diff += d;
            }
        }
    }

    let (mut gs_chk, mut gs_diff) = (0usize, 0usize);
    let (mut gc_chk, mut gc_diff) = (0usize, 0usize);
    for (ga, gb) in a.gdn.iter().zip(&b.gdn) {
        if let (Some(sa), Some(sb)) = (ga, gb) {
            let (c1, d1) = diff_f32_bytes(&sa.s, &sb.s);
            let (c2, d2) = diff_f32_bytes(&sa.conv, &sb.conv);
            gs_chk += c1;
            gs_diff += d1;
            gc_chk += c2;
            gc_diff += d2;
        }
    }

    let (ple_chk, ple_diff) = diff_f32_bytes(&a.ple_conv, &b.ple_conv);

    StateByteDiff {
        kv_bytes_checked: kv_chk,
        kv_bytes_diff: kv_diff,
        gdn_s_bytes_checked: gs_chk,
        gdn_s_bytes_diff: gs_diff,
        gdn_conv_bytes_checked: gc_chk,
        gdn_conv_bytes_diff: gc_diff,
        ple_bytes_checked: ple_chk,
        ple_bytes_diff: ple_diff,
    }
}

/// Two-level prefix cache simulator (L2 LRU host shelf + protected pinned `system+tools` slot).
pub struct TwoLevelCache {
    budget_bytes: usize,
    shelf_limit: usize,
    clock: u64,
    pinned: Option<(StateSnapshot, u64)>,
    shelf: Vec<(StateSnapshot, u64)>,
}

impl TwoLevelCache {
    pub fn new(budget_bytes: usize, shelf_limit: usize) -> Self {
        Self {
            budget_bytes,
            shelf_limit,
            clock: 0,
            pinned: None,
            shelf: Vec::new(),
        }
    }

    pub fn pin(&mut self, snap: StateSnapshot) -> bool {
        let need = snap.total_bytes();
        if need > self.budget_bytes / 2 {
            return false;
        }
        let target_shelf = self.budget_bytes.saturating_sub(need);
        while self.shelf_bytes() > target_shelf {
            let Some(i) = (0..self.shelf.len()).min_by_key(|&i| self.shelf[i].1) else {
                break;
            };
            self.shelf.remove(i);
        }
        self.clock += 1;
        self.pinned = Some((snap, self.clock));
        true
    }

    pub fn park_lru(&mut self, snap: StateSnapshot) -> bool {
        let need = snap.total_bytes();
        let avail = self.budget_bytes.saturating_sub(self.pinned_bytes());
        if need > avail || self.shelf_limit == 0 {
            return false;
        }
        while self.shelf.len() >= self.shelf_limit || self.shelf_bytes() + need > avail {
            let Some(i) = (0..self.shelf.len()).min_by_key(|&i| self.shelf[i].1) else {
                return false;
            };
            self.shelf.remove(i);
        }
        self.clock += 1;
        self.shelf.push((snap, self.clock));
        true
    }

    pub fn lookup(&mut self, prompt: &[u32]) -> Option<&StateSnapshot> {
        let best_shelf = self
            .shelf
            .iter()
            .enumerate()
            .filter(|(_, (s, _))| {
                s.toks.len() < prompt.len() && prompt[..s.toks.len()] == s.toks[..]
            })
            .max_by_key(|(_, (s, _))| s.toks.len())
            .map(|(i, (s, _))| (i, s.toks.len()));

        let pinned_len = self
            .pinned
            .as_ref()
            .filter(|(s, _)| s.toks.len() < prompt.len() && prompt[..s.toks.len()] == s.toks[..])
            .map(|(s, _)| s.toks.len());

        if let Some(plen) = pinned_len {
            if best_shelf.map_or(true, |(_, slen)| plen >= slen) {
                self.clock += 1;
                let entry = self.pinned.as_mut().unwrap();
                entry.1 = self.clock;
                return Some(&entry.0);
            }
        }
        if let Some((i, _)) = best_shelf {
            self.clock += 1;
            self.shelf[i].1 = self.clock;
            return Some(&self.shelf[i].0);
        }
        None
    }

    pub fn pinned_bytes(&self) -> usize {
        self.pinned.as_ref().map_or(0, |(s, _)| s.total_bytes())
    }

    pub fn shelf_bytes(&self) -> usize {
        self.shelf.iter().map(|(s, _)| s.total_bytes()).sum()
    }

    pub fn shelf_len(&self) -> usize {
        self.shelf.len()
    }

    pub fn has_pinned(&self) -> bool {
        self.pinned.is_some()
    }
}
