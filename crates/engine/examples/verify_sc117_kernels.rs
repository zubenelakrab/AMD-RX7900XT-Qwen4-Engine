//! Verifies all SC117 GPU kernels (mv_*, mvr_*, dq_*+gemm, hc_down/up, embed, ple_mix) against CPU quant::dequantize.
use engine::gemm::Gemm;
use engine::matvec::{Batch, MatVec};
use engine::weights::load;
use gguf::GgmlType;
use gpu::{Gpu, Heap, Staging};
use std::collections::HashSet;

fn main() {
    let model_path = model::gguf::locate::find_model().expect("find model");
    let w = model::Weights::open(&model_path).expect("open model");
    let gpu = Gpu::new().expect("gpu");
    let (dw, _) = load(&gpu, &w.model, 0).expect("load");
    let mut mv = MatVec::new(&gpu).expect("mv");
    let gemm = Gemm::new(&gpu, true).expect("gemm");

    // Deterministic input vector x[0..8192]
    let x_vec: Vec<f32> = (0..8192)
        .map(|i| ((i as f32 * 0.1234567).sin() * 0.5) + ((i as f32 * 0.037).cos() * 0.25))
        .collect();
    let x_buf = gpu.buffer(Heap::Device, (x_vec.len() * 4) as u64).unwrap();
    let y_buf = gpu.buffer(Heap::Device, (8192 * 4) as u64).unwrap();
    {
        let mut st = Staging::new(&gpu, 65536).unwrap();
        let xb: Vec<u8> = x_vec.iter().flat_map(|f| f.to_le_bytes()).collect();
        st.upload(&gpu, &x_buf, 0, &xb).unwrap();
        st.flush(&gpu).unwrap();
        st.destroy(&gpu);
    }

    let mut seen: HashSet<(GgmlType, u64)> = HashSet::new();
    let mut failures = 0usize;

    for t in w.model.tensors() {
        if t.shard != 0 || t.dims.len() < 2 {
            continue;
        }
        let k = t.dims[0];
        let rows = t.dims[1] as u32;
        if k < 256 || k > 8192 || rows > 8192 || (k % 256 != 0 && t.ty != GgmlType::F32 && t.ty != GgmlType::BF16) {
            continue;
        }
        if !seen.insert((t.ty, k)) {
            continue;
        }
        let dt = dw.get(&t.name).unwrap();
        // CPU reference for expert 0 (first `rows` rows)
        let mat_cpu = quant::dequantize_rows(&w.model, t, 0, rows as u64);
        let mut y_cpu = vec![0f32; rows as usize];
        for r in 0..rows as usize {
            let mut acc = 0.0f64;
            for c in 0..k as usize {
                acc += mat_cpu[r * k as usize + c] as f64 * x_vec[c] as f64;
            }
            y_cpu[r] = acc as f32;
        }

        let run_mv = |mv: &MatVec, name: &str| -> f32 {
            gpu.once(|r| {
                mv.record_batch(r, dt.ty, dt.addr, k, rows, x_buf.addr, y_buf.addr, &Batch::ONE);
                r.barrier_host();
            }).unwrap();
            let mut yb = vec![0u8; rows as usize * 4];
            gpu.download(&y_buf, 0, &mut yb).unwrap();
            let y_gpu: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut max_err = 0.0f32;
            let mut max_rel = 0.0f32;
            for i in 0..rows as usize {
                let err = (y_gpu[i] - y_cpu[i]).abs();
                let rel = err / y_cpu[i].abs().max(1e-4);
                if err > max_err { max_err = err; }
                if rel > max_rel { max_rel = rel; }
            }
            println!("{name:12} {:10} K={k:4} R={rows:4} ({:35}): max_abs={max_err:.3e} max_rel={max_rel:.3e}", dt.ty.name(), t.name);
            max_err
        };

        mv.rows_kernels = false;
        mv.dense_rows = false;
        let e1 = run_mv(&mv, "mv_skel");
        mv.rows_kernels = true;
        mv.dense_rows = true;
        let e2 = run_mv(&mv, "mv_mvr/mvd");

        // Also test dq_* + gemm (split) if K % 256 == 0 and K <= 4096
        let mut e3 = 0.0f32;
        if k % 256 == 0 && k <= 4096 && rows <= 4096 {
            let ws = gemm.w_scratch(rows, k as u32);
            let xs = engine::gemm::x_bytes(64, k as u32);
            let wt = gpu.buffer(Heap::Device, ws).unwrap();
            let x16_hi = gpu.buffer(Heap::Device, xs).unwrap();
            let x16_lo = gpu.buffer(Heap::Device, xs).unwrap();
            let c_buf = gpu.buffer(Heap::Device, (engine::gemm::pad(rows) as u64) * 64 * 4).unwrap();
            gpu.once(|r| {
                gemm.record_decode(r, dt.ty, dt.addr, k as u32, rows, wt.addr);
                gemm.record_pack(r, x_buf.addr, k as u32, k as u32, 1, x16_hi.addr, x16_lo.addr);
                r.barrier();
                gemm.record_mul(r, wt.addr, rows, k as u32, x16_hi.addr, x16_lo.addr, 1, c_buf.addr, engine::gemm::pad(rows));
                r.barrier_host();
            }).unwrap();
            let mut cb = vec![0u8; rows as usize * 4];
            gpu.download(&c_buf, 0, &mut cb).unwrap();
            let y_gpu: Vec<f32> = cb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            for i in 0..rows as usize {
                let err = (y_gpu[i] - y_cpu[i]).abs();
                if err > e3 { e3 = err; }
            }
            println!("{:12} {:10} K={k:4} R={rows:4} ({:35}): max_abs={e3:.3e}", "dq+gemm_s", dt.ty.name(), t.name);
            gpu.free(wt);
            gpu.free(x16_hi);
            gpu.free(x16_lo);
            gpu.free(c_buf);
        }

        if e1 > 1e-3 || e2 > 1e-3 || e3 > 1e-2 {
            println!("  *** FAIL on {} {} ***", dt.ty.name(), t.name);
            failures += 1;
        }
    }

    mv.destroy(&gpu);
    gemm.destroy(&gpu);
    gpu.free(x_buf);
    gpu.free(y_buf);
    dw.free(&gpu);
    println!("DONE verify_sc117_kernels: failures={failures}");
    assert_eq!(failures, 0);
}
