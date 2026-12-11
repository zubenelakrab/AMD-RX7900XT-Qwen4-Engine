//! Exact KLD comparison of AMD-XTX-Qwen4-Engine against llama-perplexity `--kl-divergence-base` file.
//! Usage: kld_vs_llama <base.kld> [--kv q8|f16] [--limit N]
use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::fs::File;
use std::io::{BufReader, Read};
use std::time::Instant;

fn read_exact_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kld_path = args.first().expect("usage: kld_vs_llama <base.kld> [--kv q8|f16] [--limit N]");
    let kv_q8 = !args.windows(2).any(|w| w[0] == "--kv" && w[1] == "f16");
    let limit: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--limit")
        .map(|w| w[1].parse().unwrap());

    let mut f = BufReader::new(File::open(kld_path).expect("open base.kld"));
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).unwrap();
    assert_eq!(&magic, b"_logits_", "bad magic in base.kld");
    let n_ctx = read_exact_u32(&mut f) as usize;
    let n_vocab = read_exact_u32(&mut f) as usize;
    let n_chunk = read_exact_u32(&mut f) as usize;
    eprintln!("base.kld: n_ctx={n_ctx} n_vocab={n_vocab} n_chunk={n_chunk}");
    assert!(n_chunk >= 1);

    let mut tokens = vec![0u32; n_chunk * n_ctx];
    for t in &mut tokens {
        *t = read_exact_u32(&mut f);
    }
    let toks = &tokens[..n_ctx];
    let first = n_ctx / 2;
    let n_eval_total = n_ctx - 1 - first;
    let n_eval = limit.map_or(n_eval_total, |l| l.min(n_eval_total));
    let nv = 2 * ((n_vocab + 1) / 2) + 4;

    let model_path = model::gguf::locate::find_model().expect("find model");
    let w = model::Weights::open(&model_path).expect("open model");
    let gpu = Gpu::new().expect("gpu");
    let (dw, rep) = load(&gpu, &w.model, 0).expect("load weights");
    eprintln!(
        "loaded {} tensors ({:.2} GiB device, {:.2} GiB bar) in {:.2}s",
        rep.tensors,
        rep.device_bytes as f64 / 1073741824.0,
        rep.bar_bytes as f64 / 1073741824.0,
        rep.upload_s
    );
    let mut dec = Decoder::with_kv(
        &gpu,
        &dw,
        n_ctx as u32,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        kv_q8,
    )
    .expect("decoder");

    let t0 = Instant::now();
    // Precompute all PLE rows for chunk 0
    let ple_rows = model::ple::rows_for_sequence(&w.cfg, toks);
    let mut ple_buf = vec![0f32; 2048 * 1024];

    // Prefill 0..first in chunks of 1024
    let mut pos = 0usize;
    while pos < first {
        let max_chunk = if std::env::var("PF_EXACT").is_ok_and(|v| v == "1") { 64 } else { 1024 };
        let len = (first - pos).min(max_chunk);
        for i in 0..len {
            let emb = model::ple::embedding(&w, &ple_rows[pos + i]);
            ple_buf[i * 2048..(i + 1) * 2048].copy_from_slice(&emb);
        }
        dec.prefill(&toks[pos..pos + len], pos as u32, &ple_buf[..len * 2048], false)
            .expect("prefill");
        pos += len;
    }
    eprintln!("prefilled {first} tokens in {:.2}s", t0.elapsed().as_secs_f64());

    // Evaluate positions first .. first + n_eval using 4-token verify windows
    let t1 = Instant::now();
    let mut sum_kld = 0.0f64;
    let mut sum_kld2 = 0.0f64;
    let mut sum_nll = 0.0f64;
    let mut sum_nll_base = 0.0f64;
    let mut sum_p_diff = 0.0f64;
    let mut sum_p_diff2 = 0.0f64;
    let mut max_p_diff = 0.0f32;
    let mut n_same_top = 0usize;
    let mut count = 0usize;
    let mut kld_vals: Vec<f32> = Vec::with_capacity(n_eval);
    let mut raw_rec = vec![0u8; nv * 2];

    let mut done = 0usize;
    while done < n_eval {
        let cols = (n_eval - done).min(4);
        let p0 = first + done;
        let mut wple = vec![0f32; cols * 2048];
        for c in 0..cols {
            let emb = model::ple::embedding(&w, &ple_rows[p0 + c]);
            wple[c * 2048..(c + 1) * 2048].copy_from_slice(&emb);
        }
        let params = vec![SampleParams::greedy(); cols];
        dec.window(&toks[p0..p0 + cols], p0 as u32, &wple, &params)
            .expect("window");
        dec.accept(cols as u32);

        for c in 0..cols {
            let logits = dec.window_logits(c as u32).expect("window_logits");
            assert_eq!(logits.len(), n_vocab);
            f.read_exact(&mut raw_rec).expect("read base.kld record");
            let scale = f32::from_le_bytes(raw_rec[0..4].try_into().unwrap());
            let min_lp = f32::from_le_bytes(raw_rec[4..8].try_into().unwrap());
            let target_tok = toks[p0 + c + 1] as usize;

            let mut max_logit = logits[0];
            let mut imax = 0usize;
            for (i, &v) in logits.iter().enumerate().skip(1) {
                if v > max_logit {
                    max_logit = v;
                    imax = i;
                }
            }
            let mut sum_exp = 0.0f64;
            for &v in &logits {
                sum_exp += ((v - max_logit) as f32).exp() as f64;
            }
            let log_sum_exp = sum_exp.ln() as f32;
            let nll = max_logit + log_sum_exp - logits[target_tok];
            sum_nll += nll as f64;

            let base_q_at = |i: usize| -> u16 {
                let o = 8 + 2 * i;
                u16::from_le_bytes([raw_rec[o], raw_rec[o + 1]])
            };
            let nll_base = -(scale * base_q_at(target_tok) as f32 + min_lp);
            sum_nll_base += nll_base as f64;

            let mut imax_base = 0usize;
            let mut max_q = 0u16;
            let ml_lse = max_logit + log_sum_exp;
            let mut kld = 0.0f64;
            for i in 0..n_vocab {
                let q = base_q_at(i);
                if q > max_q {
                    max_q = q;
                    imax_base = i;
                }
                let p_log_base = scale * q as f32 + min_lp;
                if p_log_base > -16.0f32 {
                    let p_base = p_log_base.exp();
                    kld += (p_base * (p_log_base - logits[i] + ml_lse)) as f64;
                }
            }
            if count < 8 || kld > 1.0 {
                eprintln!("  pos={} tok_in={} tok_tgt={} kld={:.6} imax={} imax_base={} nll={:.3} nll_base={:.3}",
                    p0 + c, toks[p0 + c], target_tok, kld, imax, imax_base, nll, nll_base);
            }
            sum_kld += kld;
            sum_kld2 += kld * kld;
            kld_vals.push(kld as f32);
            if imax == imax_base {
                n_same_top += 1;
            }
            let p_base = (-nll_base).exp();
            let p = (-nll).exp();
            let pd = p - p_base;
            sum_p_diff += pd as f64;
            sum_p_diff2 += (pd as f64) * (pd as f64);
            if pd.abs() > max_p_diff {
                max_p_diff = pd.abs();
            }
            count += 1;
        }
        done += cols;
    }

    kld_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean_kld = sum_kld / count as f64;
    let var_kld = (sum_kld2 / count as f64 - mean_kld * mean_kld).max(0.0);
    let err_kld = (var_kld / (count.saturating_sub(1).max(1)) as f64).sqrt();
    let max_kld = *kld_vals.last().unwrap_or(&0.0);
    let p999_idx = ((count as f64) * 0.999) as usize;
    let p999_kld = kld_vals[p999_idx.min(kld_vals.len().saturating_sub(1))];
    let same_top_pct = 100.0 * n_same_top as f64 / count as f64;
    let rms_dp_pct = 100.0 * (sum_p_diff2 / count as f64).sqrt();
    let mean_dp_pct = 100.0 * sum_p_diff / count as f64;
    let ppl_q = (sum_nll / count as f64).exp();
    let ppl_base = (sum_nll_base / count as f64).exp();

    println!("Evaluated {count} positions in {:.2}s (kv_q8={kv_q8})", t1.elapsed().as_secs_f64());
    println!("Mean    PPL(Q)    : {ppl_q:.6} (base {ppl_base:.6})");
    println!("Mean    KLD       : {mean_kld:.6} +/- {err_kld:.6}");
    println!("Maximum KLD       : {max_kld:.6}");
    println!("99.9%   KLD       : {p999_kld:.6}");
    println!("Same top p        : {same_top_pct:.3}% ({n_same_top}/{count})");
    println!("Mean    Δp        : {mean_dp_pct:.4}%");
    println!("RMS     Δp        : {rms_dp_pct:.4}% (max {:.4}%)", 100.0 * max_p_diff);
}
