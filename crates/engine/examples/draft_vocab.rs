//! Builds the static part of the draft-head shortlist (TODO 6.2): token ids ranked by how often they
//! occur in local text (source code, documentation), most frequent first. CPU only.
//!
//! Legacy mode:
//!   cargo run -p engine --release --example draft_vocab -- OUT.u32 DIR [DIR ...]
//!
//! Calibrated q4x mode (K-285, lxe: truncated-draft-vocabulary-head):
//!   cargo run -p engine --release --example draft_vocab -- --q4x [--size 40960] [--prior 24000] \
//!       [--cap-mb 16] [--eval-ref REF.json] OUT.u32 DIR [DIR ...]
//!
//! Every 10th chunk (8 KiB) is held out (90/10 deterministic split); held-out coverage is printed
//! per root and overall, side-by-side against stock `data/draft_vocab.u32` and pure BPE prefix.
//! A miss only costs a rejected draft (the trunk verifies every token), never a wrong token.
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const EXT: &[&str] = &[
    "rs", "c", "cc", "cpp", "h", "hpp", "py", "md", "txt", "toml", "json", "yaml", "yml", "sh",
    "js", "ts", "tsx", "html", "css", "go", "java", "cmake", "glsl", "comp", "rst", "tex", "lua",
    "zig",
];
/// Bytes read per root directory at most, and per file (legacy mode).
const ROOT_CAP: u64 = 96 << 20;
const FILE_CAP: u64 = 512 << 10;
const Q4X_FILE_CAP: u64 = 4 << 20;
const CHUNK_BYTES: usize = 8192;
const SPECIAL_START: u32 = 248_044;

fn walk(dir: &Path, out: &mut Vec<PathBuf>, left: &mut u64, file_cap: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut es: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    es.sort();
    for p in es {
        if *left == 0 {
            return;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let Ok(md) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if md.is_dir() {
            if !name.starts_with('.') && !matches!(name, "target" | "build" | "node_modules") {
                walk(&p, out, left, file_cap);
            }
        } else if md.is_file()
            && md.len() > 0
            && md.len() <= file_cap
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| EXT.contains(&e))
        {
            *left = left.saturating_sub(md.len());
            out.push(p);
        }
    }
}

fn split_chunks(s: &str, max_bytes: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < s.len() {
        let mut end = (start + max_bytes).min(s.len());
        while end < s.len() && !s.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            // Advance at least one char
            let ch_len = s[start..].chars().next().map_or(1, |c| c.len_utf8());
            end = (start + ch_len).min(s.len());
        }
        out.push(&s[start..end]);
        start = end;
    }
    out
}

fn coverage(set: &HashSet<u32>, counts: &[u64]) -> (u64, u64) {
    let total: u64 = counts.iter().sum();
    let hit: u64 = set.iter().map(|&t| counts.get(t as usize).copied().unwrap_or(0)).sum();
    (hit, total)
}

fn pct(hit: u64, total: u64) -> f64 {
    if total == 0 {
        100.0
    } else {
        100.0 * hit as f64 / total as f64
    }
}

fn run_q4x(args: &[String]) {
    let mut size: usize = 40_960;
    let mut prior: usize = 24_000;
    let mut cap_mb: u64 = 16;
    let mut eval_ref: Option<String> = None;
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--q4x" => i += 1,
            "--size" => {
                size = args[i + 1].parse().expect("--size u32");
                i += 2;
            }
            "--prior" => {
                prior = args[i + 1].parse().expect("--prior u32");
                i += 2;
            }
            "--cap-mb" => {
                cap_mb = args[i + 1].parse().expect("--cap-mb u64");
                i += 2;
            }
            "--eval-ref" => {
                eval_ref = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                pos.push(other.to_string());
                i += 1;
            }
        }
    }
    assert!(
        pos.len() >= 2,
        "usage: draft_vocab --q4x [--size 40960] [--prior 24000] [--cap-mb 16] [--eval-ref REF.json] OUT.u32 DIR [DIR ...]"
    );
    let out_path = &pos[0];
    let dirs = &pos[1..];
    let root_cap = cap_mb << 20;

    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let nv = w.cfg.vocab;
    let bpe_ranks = tok.bpe_ranks(&w.model).unwrap();
    let byte_ids = tok.byte_token_ids();
    let special_ids = tok.special_ids();
    assert_eq!(byte_ids.len(), 256, "expected 256 single-byte tokens");

    let mut root_files: Vec<(String, Vec<PathBuf>)> = Vec::new();
    for d in dirs {
        let mut files = Vec::new();
        let mut left = root_cap;
        walk(Path::new(d), &mut files, &mut left, Q4X_FILE_CAP);
        println!(
            "{d}: {} files, {:.2} MB",
            files.len(),
            (root_cap - left) as f64 / 1e6
        );
        root_files.push((d.clone(), files));
    }

    let t0 = std::time::Instant::now();
    // Deterministic 90/10 split by 8 KiB chunk index within each root
    let mut total_train = vec![0u64; nv];
    let mut total_held = vec![0u64; nv];
    let mut per_root_held: Vec<(String, Vec<u64>)> = Vec::new();
    let mut total_chunks = 0usize;

    for (label, files) in &root_files {
        let mut chunks: Vec<(usize, String)> = Vec::new();
        let mut idx = 0usize;
        for p in files {
            if let Ok(bytes) = std::fs::read(p) {
                if let Ok(s) = String::from_utf8(bytes) {
                    for c in split_chunks(&s, CHUNK_BYTES) {
                        chunks.push((idx, c.to_string()));
                        idx += 1;
                    }
                }
            }
        }
        total_chunks += chunks.len();
        let tokenized: Vec<(Vec<u32>, bool)> = chunks
            .par_iter()
            .map(|(ci, text)| (tok.encode(text, false), ci % 10 == 9))
            .collect();
        let mut r_train = vec![0u64; nv];
        let mut r_held = vec![0u64; nv];
        for (ids, is_held) in &tokenized {
            let dst = if *is_held { &mut r_held } else { &mut r_train };
            for &t in ids {
                if (t as usize) < nv {
                    dst[t as usize] += 1;
                }
            }
        }
        let nt: u64 = r_train.iter().sum();
        let nh: u64 = r_held.iter().sum();
        println!(
            "  root {label}: {} chunks, {nt} train tok, {nh} held-out tok",
            chunks.len()
        );
        for id in 0..nv {
            total_train[id] += r_train[id];
            total_held[id] += r_held[id];
        }
        per_root_held.push((label.clone(), r_held));
    }
    let nt: u64 = total_train.iter().sum();
    let nh: u64 = total_held.iter().sum();
    println!(
        "Tokenised {total_chunks} chunks in {:.1} s: {nt} train tokens, {nh} held-out tokens",
        t0.elapsed().as_secs_f64()
    );

    // Build BPE merge-rank ordering for all tokens
    let mut bpe_order: Vec<u32> = (0..nv as u32)
        .filter(|&id| bpe_ranks[id as usize] != u32::MAX)
        .collect();
    bpe_order.sort_by_key(|&id| (bpe_ranks[id as usize], id));

    // Assemble q4x list:
    // 1. All special ids (non-PAD control/user-defined first, then all >= 248_044)
    // 2. All 256 single-byte tokens
    // 3. Reserve up to `prior` total ids from Qwen4 BPE merge-rank order
    // 4. Fill remaining slots up to `size` by corpus frequency, ties broken by BPE rank then id
    let mut seen = vec![false; nv];
    let mut list: Vec<u32> = Vec::with_capacity(size);
    let push_id = |id: u32, seen: &mut [bool], list: &mut Vec<u32>| {
        let u = id as usize;
        if u < seen.len() && !seen[u] && list.len() < size {
            seen[u] = true;
            list.push(id);
        }
    };

    for &id in &special_ids {
        push_id(id, &mut seen, &mut list);
    }
    for id in SPECIAL_START..nv as u32 {
        push_id(id, &mut seen, &mut list);
    }
    let n_special = list.len();
    for &id in &byte_ids {
        push_id(id, &mut seen, &mut list);
    }
    let n_mandatory = list.len();
    for &id in &bpe_order {
        if list.len() >= prior.min(size) {
            break;
        }
        push_id(id, &mut seen, &mut list);
    }
    let n_after_prior = list.len();

    let mut rest: Vec<u32> = (0..nv as u32).filter(|&id| !seen[id as usize]).collect();
    rest.sort_by_key(|&id| (std::cmp::Reverse(total_train[id as usize]), bpe_ranks[id as usize], id));
    for id in rest {
        if list.len() >= size {
            break;
        }
        push_id(id, &mut seen, &mut list);
    }
    println!(
        "Built q4x shortlist: {} ids (special={n_special}, mandatory+bytes={n_mandatory}, after_bpe_prior={n_after_prior}, corpus_fill={})",
        list.len(),
        list.len() - n_after_prior
    );
    assert_eq!(list.len(), size);

    // Compare against stock data/draft_vocab.u32 and pure BPE prefix
    let stock_vec = engine::spec::draft_vocab(&special_ids, size.saturating_sub(special_ids.len()));
    let stock_set: HashSet<u32> = stock_vec.iter().copied().collect();
    let bpe_set: HashSet<u32> = special_ids
        .iter()
        .copied()
        .chain(bpe_order.iter().copied())
        .take(size)
        .collect();
    let q4x_set: HashSet<u32> = list.iter().copied().collect();

    println!("\n=== Held-out coverage (size={size}) ===");
    println!(
        "{:<42} {:>10} {:>10} {:>10}",
        "Dataset", "stock", "bpe-40k", "q4x-pl"
    );
    for (label, h) in &per_root_held {
        let (hs, tot) = coverage(&stock_set, h);
        let (hb, _) = coverage(&bpe_set, h);
        let (hq, _) = coverage(&q4x_set, h);
        println!(
            "{:<42} {:>9.3}% {:>9.3}% {:>9.3}%  ({tot} tok)",
            label,
            pct(hs, tot),
            pct(hb, tot),
            pct(hq, tot)
        );
    }
    let (hs, tot) = coverage(&stock_set, &total_held);
    let (hb, _) = coverage(&bpe_set, &total_held);
    let (hq, _) = coverage(&q4x_set, &total_held);
    println!(
        "{:<42} {:>9.3}% {:>9.3}% {:>9.3}%  ({tot} tok)",
        "OVERALL HELD-OUT",
        pct(hs, tot),
        pct(hb, tot),
        pct(hq, tot)
    );

    if let Some(ref_path) = eval_ref {
        if let Ok(s) = std::fs::read_to_string(&ref_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
                if let Some(map) = v.get("prompts_t0").and_then(|p| p.as_object()) {
                    println!("\n=== Out-of-sample qbench ref.json T=0 outputs ===");
                    println!(
                        "{:<20} {:>10} {:>10} {:>10}  (misses stock -> q4x-pl)",
                        "Prompt", "stock", "bpe-40k", "q4x-pl"
                    );
                    for (name, entry) in map {
                        let text = entry.get("text").and_then(|t| t.as_str()).unwrap_or("");
                        let ids = tok.encode(text, false);
                        let tot = ids.len() as u64;
                        let hs = ids.iter().filter(|t| stock_set.contains(t)).count() as u64;
                        let hb = ids.iter().filter(|t| bpe_set.contains(t)).count() as u64;
                        let hq = ids.iter().filter(|t| q4x_set.contains(t)).count() as u64;
                        let us: HashSet<u32> = ids.iter().copied().filter(|t| !stock_set.contains(t)).collect();
                        let uq: HashSet<u32> = ids.iter().copied().filter(|t| !q4x_set.contains(t)).collect();
                        println!(
                            "{:<20} {:>9.3}% {:>9.3}% {:>9.3}%  (static {}->{}, unique/ring {}->{} / {tot} tok)",
                            name,
                            pct(hs, tot),
                            pct(hb, tot),
                            pct(hq, tot),
                            tot - hs,
                            tot - hq,
                            us.len(),
                            uq.len()
                        );
                    }
                }
            }
        }
    }

    let bytes: Vec<u8> = list.iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(out_path, bytes).unwrap();
    println!("\nwrote {out_path} ({} ids, {} bytes)", list.len(), list.len() * 4);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.iter().any(|x| x == "--q4x") {
        run_q4x(&a[1..]);
        return;
    }
    assert!(a.len() >= 3, "usage: draft_vocab OUT.u32 DIR [DIR ...]");
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let nv = w.cfg.vocab;
    let mut files = Vec::new();
    for d in &a[2..] {
        let (n0, mut left) = (files.len(), ROOT_CAP);
        walk(Path::new(d), &mut files, &mut left, FILE_CAP);
        println!(
            "{d}: {} files, {:.1} MB",
            files.len() - n0,
            (ROOT_CAP - left) as f64 / 1e6
        );
    }
    let t0 = std::time::Instant::now();
    let counts: Vec<(Vec<u32>, bool)> = files
        .par_iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let s = String::from_utf8(std::fs::read(p).ok()?).ok()?;
            Some((tok.encode(&s, false), i % 10 == 9))
        })
        .collect();
    let (mut train, mut held) = (vec![0u64; nv], vec![0u64; nv]);
    for (ids, h) in &counts {
        let c = if *h { &mut held } else { &mut train };
        for &t in ids {
            c[t as usize] += 1;
        }
    }
    let (nt, nh): (u64, u64) = (train.iter().sum(), held.iter().sum());
    println!(
        "{} files tokenised in {:.1} s: {nt} training tokens, {nh} held out",
        counts.len(),
        t0.elapsed().as_secs_f64()
    );
    let mut order: Vec<u32> = (0..nv as u32).filter(|&t| train[t as usize] > 0).collect();
    order.sort_by_key(|&t| (std::cmp::Reverse(train[t as usize]), t));
    println!("{} distinct tokens seen", order.len());
    for n in [4096usize, 8192, 16384, 24576, 32768, 49152, 65536, 98304] {
        let n = n.min(order.len());
        let c: u64 = order[..n].iter().map(|&t| held[t as usize]).sum();
        println!(
            "  top {n:>6}: covers {:.3} % of the held-out tokens (misses 1 in {:.0})",
            100.0 * c as f64 / nh as f64,
            nh as f64 / (nh - c).max(1) as f64
        );
    }
    let bytes: Vec<u8> = order.iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(&a[1], bytes).unwrap();
    println!("wrote {} ({} ids)", a[1], order.len());
}
