//! End-to-end 40-layer parity test of SC117 GPU Decoder vs CPU FP32 Reference (`crates/reference`).
use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::{Logits, Opts, Reference, State, Trace, ops::Act};

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}
fn kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum()
}
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n).sqrt()
}
fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

fn main() {
    let model_path = model::gguf::locate::find_model().expect("model");
    let w = model::Weights::open(&model_path).expect("open");
    // 16 deterministic tokens (English + Polish + code-like token IDs)
    let toks: Vec<u32> = vec![
        9707, 11, 1879, 0, 785, 3960, 1280, 315, 279, 1528, 374, 311, 2003, 264, 2182, 13
    ];
    let opts = Opts { act: Act::F32, kv_f16: true };
    let r = Reference::new(&w, opts);
    let mut st = State::new(&w);
    let cpu_out = r.forward(&mut st, &toks, Logits::All, &mut Trace::off());

    let gpu = Gpu::new().expect("gpu");
    let (dw, _) = load(&gpu, &w.model, 0).expect("load");
    let mut dec = Decoder::with_kv(&gpu, &dw, 16384, w.cfg.rms_eps, w.cfg.rope_freq_base as f32, false, false).expect("dec");
    let ple_rows = model::ple::rows_for_sequence(&w.cfg, &toks);

    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut max_rl2 = 0.0f64;
    let mut same_top = 0usize;
    // Run via 4-token windows (same path as verify windows & kld_vs_llama!)
    for chunk_start in (0..toks.len()).step_by(4) {
        let cols = (toks.len() - chunk_start).min(4);
        let mut wple = vec![0f32; cols * 2048];
        for c in 0..cols {
            let emb = model::ple::embedding(&w, &ple_rows[chunk_start + c]);
            wple[c * 2048..(c + 1) * 2048].copy_from_slice(&emb);
        }
        let params = vec![SampleParams::greedy(); cols];
        dec.window(&toks[chunk_start..chunk_start + cols], chunk_start as u32, &wple, &params).unwrap();
        dec.accept(cols as u32);
        for c in 0..cols {
            let pos = chunk_start + c;
            let gl = dec.window_logits(c as u32).unwrap();
            let cl = &cpu_out.logits[pos * w.cfg.vocab..(pos + 1) * w.cfg.vocab];
            let rl2 = rel_l2(&gl, cl);
            let k = kl(&softmax(cl), &softmax(&gl));
            let ga = argmax(&gl);
            let ca = argmax(cl);
            if ga == ca { same_top += 1; }
            sum_kl += k;
            max_kl = max_kl.max(k);
            max_rl2 = max_rl2.max(rl2);
            println!("pos={pos:2} tok={:6} argmax gpu={ga:6} cpu={ca:6} rel_l2={rl2:.3e} kl={k:.3e}", toks[pos]);
        }
    }
    println!("SUMMARY SC117 GPU vs CPU FP32 Oracle ({} pos): mean_kl={:.3e} max_kl={:.3e} max_rel_l2={:.3e} same_top={}/{}",
        toks.len(), sum_kl / toks.len() as f64, max_kl, max_rl2, same_top, toks.len());
    dw.free(&gpu);
}
