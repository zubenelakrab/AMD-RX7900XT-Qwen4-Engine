//! Mixture of experts, decode (one token) (TODO 4.8, `research/01` §7).
//!
//! logits = W_router x (256, f32);  p = softmax(logits);  top-8 by p (lower index on ties);
//! w_n = p_n / max(Σ p_sel, 2^-14);  y_n = W_down,e · (silu(W_gate,e x) ⊙ W_up,e x)
//! shared: s = W_sh_down · (silu(W_sh_gate x) ⊙ W_sh_up x);  out = Σ w_n y_n + sigmoid(w_sg · x) s
//!
//! The selected expert ids stay on the device: the expert mat-vecs read them as data
//! ([`crate::matvec::Batch`] with `ids`), so a recorded command buffer replays for every token.
//! v0 is unfused: 12 dispatches, 5 barriers.

use crate::matvec::{Batch, MatVec};
use crate::weights::{DeviceTensor, DeviceWeights};
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

pub const N_EXPERT: u64 = 256;
pub const N_USED: u32 = 8;
pub const FF: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RouteArgs {
    pub(crate) logits: u64,
    pub(crate) ids: u64,
    pub(crate) wts: u64,
    pub(crate) w_sg: u64,
    pub(crate) x: u64,
    pub(crate) sgate: u64,
}
unsafe impl Args for RouteArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SwigluArgs {
    pub(crate) g: u64,
    pub(crate) u: u64,
    pub(crate) h: u64,
    pub(crate) n: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for SwigluArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineArgs {
    pub(crate) ys: u64,
    pub(crate) wts: u64,
    pub(crate) sh: u64,
    pub(crate) sg: u64,
    pub(crate) out: u64,
    pub(crate) sg_stride: u32,
    pub(crate) pad: u32,
    /// u32 per slot: its row in `ys`, or 0 = in place.
    pub(crate) map: u64,
}
unsafe impl Args for CombineArgs {}

/// One weight matrix: type, address, and (for expert tensors) bytes per expert.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub addr: u64,
    pub stride: u64,
}

impl Mat {
    fn of(t: &DeviceTensor) -> Mat {
        let n = if t.dims.len() == 3 { t.dims[2] } else { 1 };
        assert_eq!(t.bytes % n, 0);
        Mat {
            ty: t.ty,
            addr: t.addr,
            stride: t.bytes / n,
        }
    }
}

/// Device addresses and types of one MoE layer's weights.
#[derive(Clone, Copy, Debug)]
pub struct MoeW {
    /// f32 256 × 2048.
    pub router: Mat,
    /// 256 experts × 512 × 2048.
    pub gate: Mat,
    pub up: Mat,
    /// 256 experts × 2048 × 512.
    pub down: Mat,
    /// 1 × 2048.
    pub sh_gate_inp: Mat,
    /// 512 × 2048.
    pub sh_gate: Mat,
    pub sh_up: Mat,
    /// 2048 × 512.
    pub sh_down: Mat,
}

impl MoeW {
    /// `prefix` = `blk.N`, N ≤ 40 (block 40 = the MTP block, same tensor names).
    pub fn from_weights(w: &DeviceWeights, prefix: &str) -> MoeW {
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("{prefix}.{s}.weight"))
                .unwrap_or_else(|| panic!("{prefix}.{s}"));
            assert_eq!(t.dims, dims, "{prefix}.{s}");
            Mat::of(t)
        };
        let router = get("ffn_gate_inp", &[2048, 256]);
        assert_eq!(router.ty, GgmlType::F32);
        MoeW {
            router,
            gate: get("ffn_gate_exps", &[2048, 512, 256]),
            up: get("ffn_up_exps", &[2048, 512, 256]),
            down: get("ffn_down_exps", &[512, 2048, 256]),
            sh_gate_inp: get("ffn_gate_inp_shexp", &[2048]),
            sh_gate: get("ffn_gate_shexp", &[2048, 512]),
            sh_up: get("ffn_up_shexp", &[2048, 512]),
            sh_down: get("ffn_down_shexp", &[512, 2048]),
        }
    }
}

/// Scratch for one MoE evaluation (device addresses, 16-byte aligned). For a window of `cols` columns
/// every buffer holds `cols` copies back to back (`sgate`: one float per column, 4 fit).
#[derive(Clone, Copy, Debug)]
pub struct MoeScratch {
    /// f32[256]
    pub logits: u64,
    /// u32[8]
    pub ids: u64,
    /// f32[8]
    pub wts: u64,
    /// f32[8 × 512] routed gate, up, and swiglu outputs
    pub g: u64,
    pub u: u64,
    pub h: u64,
    /// f32[8 × 2048] routed expert outputs
    pub ys: u64,
    /// f32[512] shared gate, up, swiglu
    pub sg: u64,
    pub su: u64,
    pub sh: u64,
    /// f32[2048] shared expert output
    pub sy: u64,
    /// f32[1] shared expert gate logit (16 bytes reserved)
    pub sgate: u64,
}

impl MoeScratch {
    pub const BYTES: [u64; 12] = [
        256 * 4,
        8 * 4,
        8 * 4,
        8 * 512 * 4,
        8 * 512 * 4,
        8 * 512 * 4,
        8 * 2048 * 4,
        512 * 4,
        512 * 4,
        512 * 4,
        2048 * 4,
        16,
    ];
}

pub struct MoeKernels {
    pub(crate) route: Kernel,
    pub(crate) route_sg: bool,
    pub(crate) swiglu: Kernel,
    /// `swiglu` writing f16 tiles for the prefill GEMM (`swiglu_pack16.comp`, TODO F11).
    pub(crate) swiglu_pack: Kernel,
    pub(crate) combine: Kernel,
    pub(crate) combine_fast: Option<Kernel>,
}

impl MoeKernels {
    pub fn new(gpu: &Gpu) -> Result<MoeKernels> {
        let route_fast = std::env::var("AMD_ENGINE_MOE_ROUTE_FAST").as_deref() == Ok("1");
        let route_sg = route_fast && std::env::var("AMD_ENGINE_MOE_ROUTE_SG").as_deref() == Ok("1");
        let combine_fast = std::env::var("AMD_ENGINE_MOE_COMBINE_FAST").as_deref() == Ok("1");
        Ok(MoeKernels {
            route: if route_fast {
                gpu.kernel("moe_route_fast", kernels::MOE_ROUTE_FAST, 32, &[])?
            } else {
                gpu.kernel("moe_route", kernels::MOE_ROUTE, 32, &[])?
            },
            route_sg,
            swiglu: gpu.kernel("swiglu", kernels::SWIGLU, 32, &[])?,
            swiglu_pack: gpu.kernel("swiglu_pack16", kernels::SWIGLU_PACK16, 32, &[])?,
            combine: gpu.kernel("moe_combine", kernels::MOE_COMBINE, 32, &[])?,
            combine_fast: if combine_fast {
                Some(gpu.kernel("moe_combine_fast", kernels::MOE_COMBINE_FAST, 32, &[])?)
            } else {
                None
            },
        })
    }

    fn swiglu(&self, r: &mut Recorder<'_>, g: u64, u: u64, h: u64, n: u32) {
        assert_eq!(n % 256, 0);
        r.dispatch(
            &self.swiglu,
            [n / 256, 1, 1],
            &SwigluArgs { g, u, h, n, pad: 0 },
        );
    }

    /// Records the MoE block for one token: reads `x` [2048], writes `out` [2048].
    /// Ends with the `out` write; the caller places the barrier before consumers.
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
    ) {
        self.record_cols(r, mv, w, s, x, out, 1)
    }

    /// [`MoeKernels::record`] for `cols` columns (1..=4, verify window, TODO 6.3): `x` and `out` are
    /// [cols][2048] and every scratch buffer holds `cols` copies back to back. The router and the shared
    /// expert use multi-column matvecs. The routed row kernels unpack each selected
    /// expert once for its matching columns, preserving each slot's dot-product order.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        self.record_parts(r, mv, w, s, x, out, cols, true, true)
    }

    /// [`MoeKernels::record_cols`] with either part left out (timing ablation, TODO B8): `routed` = router,
    /// routing and the routed experts, `shared` = the shared expert and its gate. Barriers and the
    /// combine stay; a left-out part's buffers keep their last values.
    #[allow(clippy::too_many_arguments)]
    pub fn record_parts(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
        cols: u32,
        routed: bool,
        shared: bool,
    ) {
        assert!((1..=crate::decode::MAX_COLS as u32).contains(&cols), "1..=MAX_COLS columns");
        // dense mat-vec for all columns: inputs k floats apart, outputs `rows` floats apart
        let one = |r: &mut Recorder<'_>, m: &Mat, k: u64, rows: u32, x: u64, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                k,
                rows,
                x,
                y,
                &Batch::cols(cols, k as u32, rows),
            )
        };
        // 1. everything that reads x
        if routed {
            one(r, &w.router, 2048, 256, x, s.logits);
        }
        let mut fused_sh = false;
        let fuse_sg = self.route_sg && routed && shared && w.sh_gate_inp.ty == GgmlType::F32;
        if shared {
            if w.sh_gate.ty == GgmlType::Q8_0
                && w.sh_up.ty == GgmlType::Q8_0
                && mv.record_mvd_q8_gu(r, w.sh_gate.addr, w.sh_up.addr, FF, x, s.sh, cols)
            {
                fused_sh = true;
            } else {
                one(r, &w.sh_gate, 2048, FF, x, s.sg);
                one(r, &w.sh_up, 2048, FF, x, s.su);
            }
            if !fuse_sg {
                one(r, &w.sh_gate_inp, 2048, 1, x, s.sgate);
            }
        }
        r.barrier();
        // 2. routing; shared expert activation
        if routed {
            r.dispatch(
                &self.route,
                [cols, 1, 1],
                &RouteArgs {
                    logits: s.logits,
                    ids: s.ids,
                    wts: s.wts,
                    w_sg: if fuse_sg { w.sh_gate_inp.addr } else { 0 },
                    x: if fuse_sg { x } else { 0 },
                    sgate: if fuse_sg { s.sgate } else { 0 },
                },
            );
        }
        if shared && !fused_sh {
            self.swiglu(r, s.sg, s.su, s.sh, cols * FF);
        } else if shared && fused_sh {
            // Overlap shared down (86 WGs) on the 80 idle CUs while `self.route` (4 WGs) runs!
            one(r, &w.sh_down, FF as u64, 2048, s.sh, s.sy);
        }
        r.barrier();
        // 3. routed gate/up over the hit list; shared down
        // slot b = column b / 8, hit b % 8: reads x[b / 8], writes [b][512]
        let gu = |m: &Mat| Batch {
            slots: cols * N_USED,
            expert_cols: cols,
            ids: s.ids,
            w_stride: m.stride,
            x_stride: 2048,
            y_stride: FF,
            x_div: N_USED,
            ..Batch::ONE
        };
        let mut fused_gu = false;
        if routed {
            if w.gate.ty == w.up.ty
                && mv.record_mvr_iq_gu(
                    r,
                    w.gate.ty,
                    w.gate.addr,
                    w.up.addr,
                    w.gate.stride,
                    w.up.stride,
                    FF,
                    x,
                    s.h,
                    &gu(&w.gate),
                )
            {
                fused_gu = true;
            } else {
                mv.record_batch(r, w.gate.ty, w.gate.addr, 2048, FF, x, s.g, &gu(&w.gate));
                mv.record_batch(r, w.up.ty, w.up.addr, 2048, FF, x, s.u, &gu(&w.up));
            }
        }
        if shared && !fused_sh {
            one(r, &w.sh_down, FF as u64, 2048, s.sh, s.sy);
        }
        r.barrier();
        // 4. routed activation (skipped when fused into gate+up)
        if !fused_gu {
            if routed {
                self.swiglu(r, s.g, s.u, s.h, cols * N_USED * FF);
            }
            r.barrier();
        }
        // 5. routed down
        if routed {
            mv.record_batch(
                r,
                w.down.ty,
                w.down.addr,
                FF as u64,
                2048,
                s.h,
                s.ys,
                &Batch {
                    slots: cols * N_USED,
                    expert_cols: cols,
                    ids: s.ids,
                    w_stride: w.down.stride,
                    x_stride: FF,
                    y_stride: 2048,
                    ..Batch::ONE
                },
            );
        }
        r.barrier();
        // 6. weighted sum + gated shared expert
        let cargs = CombineArgs {
            ys: s.ys,
            wts: s.wts,
            sh: s.sy,
            sg: s.sgate,
            out,
            sg_stride: 1,
            pad: 0,
            map: 0,
        };
        if let Some(cf) = &self.combine_fast {
            r.dispatch(cf, [16, cols, 1], &cargs);
        } else {
            r.dispatch(&self.combine, [8, cols, 1], &cargs);
        }
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in [self.route, self.swiglu, self.swiglu_pack, self.combine] {
            gpu.destroy_kernel(k);
        }
        if let Some(cf) = self.combine_fast {
            gpu.destroy_kernel(cf);
        }
    }
}
