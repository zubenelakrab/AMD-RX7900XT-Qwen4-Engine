//! DFlash2 parallel block-diffusion drafter for Qwen4-35B-A3B (`qwen4exp`).
//!
//! Architecture (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, 5 dense GQA layers):
//! - Captures target `hc_mixed` [2048] after `hc_attn` at trunk layers `[20, 24, 28, 32, 36]`,
//!   concatenated into [10240] feature vectors.
//! - Encodes committed target features via `fc.weight` ([10240 -> 2048]) + `enc.output_norm`,
//!   storing the F16 context rows in `ctx_ring` [2112][2048] (for checkpoint save/restore) and
//!   projecting per-layer F16 K/V context caches `k_ring[5]`, `v_ring[5]` [2112][256] with
//!   128-dim K RMSNorm + NeoX RoPE (theta = 1e7).
//! - Proposes up to 7 parallel draft tokens in a single 8-row block forward pass (row 0 = anchor
//!   token, rows 1..8 = `[MASK]` token 248077): grouped 2-tap dynamic convolutions, sliding-window
//!   (2048) causal block GQA attention, SwiGLU MLP, target LM head (shortlist or full vocab),
//!   batched Top-16 selection, and low-rank (rank=256) sequential path selector over Q4_K codebooks.

use crate::decode::MAX_COLS;
use crate::gemm::{self, Gemm};
use crate::matvec::{Batch, MatVec};
use crate::sample::{KEEP, N_VOCAB, groups as vocab_groups};
use gguf::{GgmlType, GgufFile, Value};
use gpu::{ALIGN, Arena, Args, Buffer, Commands, Error, Gpu, Heap, Kernel, Recorder, Result, Staging, kernels};
use std::collections::HashMap;
use std::path::Path;

pub const N_LAYERS: usize = 5;
pub const EMBD: u32 = 2048;
pub const FF: u32 = 6144;
pub const HEADS: u32 = 16;
pub const KV_HEADS: u32 = 2;
pub const HEAD_DIM: u32 = 128;
pub const BLOCK: u32 = 8;
pub const MAX_DRAFTS: usize = (BLOCK - 1) as usize;
pub const CONV_COEF: u32 = 512;
pub const RANK: u32 = 256;
pub const TOP_K: u32 = 16;
pub const WINDOW: u32 = 2048;
pub const RING_ROWS: u32 = 2112;
pub const N_TARGET_LAYERS: usize = 5;
pub const TARGET_LAYERS: [usize; N_TARGET_LAYERS] = [20, 24, 28, 32, 36];
pub const FEAT_DIM: u32 = EMBD * N_TARGET_LAYERS as u32;
/// Maximum rows per context injection slice (matches `MatVec`'s zero-spill `mvd_*` column cap).
pub const INJECT_CHUNK: u32 = 12;
const NSPLITS: u32 = 8;
const CTRL_BYTES: u64 = 256;

/// Target layer hook: returns the feature slot (0..5) for a 0-indexed trunk layer, if hooked.
#[inline]
pub fn target_slot(il: usize) -> Option<u32> {
    TARGET_LAYERS.iter().position(|&t| t == il).map(|i| i as u32)
}

/// Which feature capture buffer holds a pending injection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FeatSrc {
    Step,
    Win,
}

/// One proposed draft token and its selector top-1 confidence (softmax mass over the top-16).
#[derive(Clone, Copy, Debug)]
pub struct DflashPick {
    pub token: u32,
    pub conf: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CapArgs {
    src: u64,
    dst: u64,
    src_off: u32,
    slot: u32,
}
unsafe impl Args for CapArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct UnpackArgs {
    src: u64,
    dst: u64,
    src_off: u32,
    cols: u32,
}
unsafe impl Args for UnpackArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsArgs {
    x: u64,
    w: u64,
    outv: u64,
    ring: u64,
    pos_buf: u64,
    pos0: u32,
    ring_cap: u32,
    eps: f32,
    pad: u32,
}
unsafe impl Args for RmsArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvStoreArgs {
    kraw: u64,
    vraw: u64,
    knorm: u64,
    kring: u64,
    vring: u64,
    pos_buf: u64,
    pos0: u32,
    cap: u32,
    theta: f32,
    eps: f32,
}
unsafe impl Args for KvStoreArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedArgs {
    ctrl: u64,
    emb: u64,
    norm0: u64,
    x: u64,
    h: u64,
    mask_id: u32,
    eps: f32,
}
unsafe impl Args for EmbedArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct DynConvArgs {
    inp: u64,
    coef: u64,
    base: u64,
    x: u64,
    w: u64,
    outv: u64,
    eps: f32,
    pad: u32,
}
unsafe impl Args for DynConvArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkRopeArgs {
    ctrl: u64,
    q: u64,
    k: u64,
    qnorm: u64,
    knorm: u64,
    theta: f32,
    eps: f32,
}
unsafe impl Args for QkRopeArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnArgs {
    ctrl: u64,
    q: u64,
    bk: u64,
    bv: u64,
    kring: u64,
    vring: u64,
    part: u64,
    cap: u32,
    window: u32,
    causal: u32,
    scale: f32,
}
unsafe impl Args for AttnArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnCombArgs {
    part: u64,
    outv: u64,
}
unsafe impl Args for AttnCombArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluArgs {
    g: u64,
    u: u64,
    outv: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for SwigluArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Top16S1Args {
    logits: u64,
    cand: u64,
    ctrl: u64,
    n_vocab: u32,
    groups: u32,
}
unsafe impl Args for Top16S1Args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Top16S2Args {
    cand: u64,
    vals: u64,
    ids: u64,
    map: u64,
    n_cand: u32,
    pad: u32,
}
unsafe impl Args for Top16S2Args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct SelectArgs {
    ctrl: u64,
    vals: u64,
    ids: u64,
    hid: u64,
    pred_cb: u64,
    succ_cb: u64,
    softcap: f32,
    pad: u32,
}
unsafe impl Args for SelectArgs {}

#[derive(Clone, Copy)]
struct MatW {
    ty: GgmlType,
    addr: u64,
}

#[derive(Clone, Copy)]
struct LayerW {
    attn_norm: u64,
    ffn_norm: u64,
    q_norm: u64,
    k_norm: u64,
    attn_conv_base: u64,
    ffn_conv_base: u64,
    attn_conv_proj: MatW,
    ffn_conv_proj: MatW,
    wq: MatW,
    wk: MatW,
    wv: MatW,
    wo: MatW,
    wg: MatW,
    wu: MatW,
    wd: MatW,
}

struct Kernels {
    cap_f32: Kernel,
    cap_f16: Kernel,
    unpack_f16: Kernel,
    rms: Kernel,
    kv_store: Kernel,
    embed: Kernel,
    dynconv_pre: Kernel,
    dynconv_post: Kernel,
    qk_rope: Kernel,
    attn: Kernel,
    attn_comb: Kernel,
    swiglu: Kernel,
    top16_s1: Kernel,
    top16_s2: Kernel,
    select: Kernel,
}

#[derive(Clone, Copy)]
struct ScratchAddrs {
    x: u64,
    h: u64,
    a: u64,
    y: u64,
    coef: u64,
    q: u64,
    bk: u64,
    bv: u64,
    attn_part: u64,
    attn_out: u64,
    g: u64,
    u: u64,
    logits: u64,
    cand: u64,
    tk_vals: u64,
    tk_ids: u64,
    hid: u64,
    inj_f: u64,
    inj_c: u64,
    inj_c_norm: u64,
    inj_k: u64,
    inj_v: u64,
    step_feats: u64,
    win_feats: u64,
    pf_feats: u64,
}

/// Cached propose command key: (pending source, pending rows, head_w, head_rows, head_map).
type ProposeKey = (Option<FeatSrc>, u32, u64, u32, u64);

pub struct Dflash2<'g> {
    k: Kernels,
    weights: Arena,
    fc: MatW,
    enc_norm: u64,
    out_norm: u64,
    sel_hidden: MatW,
    pred_cb: u64,
    succ_cb: u64,
    layers: [LayerW; N_LAYERS],
    theta: f32,
    eps: f32,
    softcap: f32,
    causal: bool,
    mask_id: u32,
    /// Single device buffer holding `k_ring[5]`, `v_ring[5]`, and `ctx_ring`.
    ring: Buffer,
    k_ring: [u64; N_LAYERS],
    v_ring: [u64; N_LAYERS],
    ctx_ring: u64,
    ctx_ring_off: u64,
    ctx_ring_bytes: u64,
    scratch: Arena,
    s: ScratchAddrs,
    /// Host-mapped BAR control buffer (u32[32]):
    /// [0]=pos, [1]=first, [2]=anchor, [3]=n_drafts, [4..11]=out_tok, [11..18]=out_conf,
    /// [18]=active_vocab, [19]=inj_pos0.
    ctrl: Buffer,
    /// First and past-the-end positions currently valid in the context ring.
    pub first: u32,
    pub valid: u32,
    /// Cached fused (inject +) propose command buffers.
    cmd_propose: HashMap<ProposeKey, Commands<'g>>,
    /// Cached inject-only command buffers for Suffix rounds and pending flushes.
    cmd_inject: HashMap<(FeatSrc, u32), Commands<'g>>,
}

fn bad(msg: impl Into<String>) -> Error {
    Error::Io(format!("dflash2: {}", msg.into()))
}

impl<'g> Dflash2<'g> {
    /// Opens a DFlash2 GGUF file, validates its architecture metadata, and uploads its weights and
    /// runtime buffers to the GPU (checking device heap budget with `reserve` headroom).
    pub fn load(gpu: &'g Gpu, path: &Path, emb_ty: GgmlType, reserve: u64) -> Result<Dflash2<'g>> {
        let f = GgufFile::open(path, 0).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let kv_u64 = |k: &str| -> Result<u64> {
            f.kv.get(k)
                .and_then(Value::as_u64)
                .ok_or_else(|| bad(format!("missing integer metadata {k}")))
        };
        let kv_f32 = |k: &str, default: f32| -> f32 {
            f.kv.get(k)
                .and_then(Value::as_f64)
                .map_or(default, |v| v as f32)
        };
        let arch = f
            .kv
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        if arch != "dflash" {
            return Err(bad(format!("expected architecture \"dflash\", got {arch:?}")));
        }
        let checks = [
            ("dflash.block_count", N_LAYERS as u64),
            ("dflash.embedding_length", EMBD as u64),
            ("dflash.feed_forward_length", FF as u64),
            ("dflash.attention.head_count", HEADS as u64),
            ("dflash.attention.head_count_kv", KV_HEADS as u64),
            ("dflash.block_size", BLOCK as u64),
            ("dflash.conv_kernel_size", 2),
            ("dflash.conv_group_size", 16),
            ("dflash.selector_rank", RANK as u64),
            ("dflash.selector_top_k", TOP_K as u64),
            ("dflash.attention.sliding_window", WINDOW as u64),
        ];
        for (key, want) in checks {
            let got = kv_u64(key)?;
            if got != want {
                return Err(bad(format!("{key} = {got}, expected {want}")));
            }
        }
        let target_layers: Vec<usize> = f
            .kv
            .get("dflash.target_layers")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("missing dflash.target_layers"))?
            .iter()
            .filter_map(Value::as_u64)
            .map(|v| v as usize)
            .collect();
        if target_layers.as_slice() != TARGET_LAYERS {
            return Err(bad(format!(
                "dflash.target_layers = {target_layers:?}, expected {TARGET_LAYERS:?}"
            )));
        }
        let feat = f
            .kv
            .get("dflash.target_feature")
            .and_then(Value::as_str)
            .unwrap_or("");
        if feat != "hc_mixed" {
            return Err(bad(format!(
                "dflash.target_feature = {feat:?}, expected \"hc_mixed\""
            )));
        }
        let theta = kv_f32("dflash.rope.freq_base", 10_000_000.0);
        let eps = kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        let softcap = kv_f32("dflash.final_logit_softcapping", 0.0);
        let causal = f
            .kv
            .get("dflash.attention.causal")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mask_id = kv_u64("tokenizer.ggml.mask_token_id")? as u32;

        // Plan device memory sizes up front for a single atomic budget check.
        let mut weight_bytes = 0u64;
        for t in &f.tensors {
            weight_bytes = weight_bytes.next_multiple_of(ALIGN) + t.n_bytes();
        }
        weight_bytes = weight_bytes.next_multiple_of(ALIGN);

        let kv_plane_bytes = (RING_ROWS as u64 * (KV_HEADS * HEAD_DIM) as u64 * 2).next_multiple_of(ALIGN);
        let ctx_ring_bytes = RING_ROWS as u64 * EMBD as u64 * 2;
        let ring_total = (N_LAYERS as u64 * 2 * kv_plane_bytes + ctx_ring_bytes).next_multiple_of(ALIGN);

        let scratch_sizes: [u64; 25] = [
            BLOCK as u64 * EMBD as u64 * 4,                         // x
            BLOCK as u64 * EMBD as u64 * 4,                         // h
            BLOCK as u64 * EMBD as u64 * 4,                         // a
            BLOCK as u64 * EMBD as u64 * 4,                         // y
            BLOCK as u64 * CONV_COEF as u64 * 4,                    // coef
            BLOCK as u64 * EMBD as u64 * 4,                         // q
            BLOCK as u64 * (KV_HEADS * HEAD_DIM) as u64 * 4,        // bk
            BLOCK as u64 * (KV_HEADS * HEAD_DIM) as u64 * 4,        // bv
            HEADS as u64 * BLOCK as u64 * NSPLITS as u64 * 130 * 4, // attn_part
            BLOCK as u64 * EMBD as u64 * 4,                         // attn_out
            BLOCK as u64 * FF as u64 * 4,                           // g
            BLOCK as u64 * FF as u64 * 4,                           // u
            MAX_DRAFTS as u64 * N_VOCAB as u64 * 4,                 // logits
            MAX_DRAFTS as u64 * vocab_groups(N_VOCAB) as u64 * KEEP as u64 * 8, // cand
            MAX_DRAFTS as u64 * TOP_K as u64 * 4,                   // tk_vals
            MAX_DRAFTS as u64 * TOP_K as u64 * 4,                   // tk_ids
            MAX_DRAFTS as u64 * RANK as u64 * 4,                    // hid
            INJECT_CHUNK as u64 * FEAT_DIM as u64 * 4,              // inj_f
            INJECT_CHUNK as u64 * EMBD as u64 * 4,                  // inj_c
            INJECT_CHUNK as u64 * EMBD as u64 * 4,                  // inj_c_norm
            N_LAYERS as u64 * INJECT_CHUNK as u64 * (KV_HEADS * HEAD_DIM) as u64 * 4, // inj_k[5]
            N_LAYERS as u64 * INJECT_CHUNK as u64 * (KV_HEADS * HEAD_DIM) as u64 * 4, // inj_v[5]
            FEAT_DIM as u64 * 4,                                    // step_feats
            MAX_COLS as u64 * FEAT_DIM as u64 * 4,                  // win_feats
            RING_ROWS as u64 * FEAT_DIM as u64 * 2,                 // pf_feats (f16)
        ];
        let scratch_total: u64 = scratch_sizes.iter().map(|s| s.next_multiple_of(ALIGN)).sum();
        gpu.check_budget(Heap::Device, weight_bytes + ring_total + scratch_total, reserve)?;

        // Upload weights into one device arena.
        let mut weights = gpu.arena(Heap::Device, weight_bytes)?;
        let mut st = Staging::new(gpu, 32 << 20)?;
        let mut map: HashMap<String, (GgmlType, Vec<u64>, u64)> = HashMap::with_capacity(f.tensors.len());
        let upload_res: Result<()> = (|| {
            for t in &f.tensors {
                let nb = t.n_bytes();
                let sl = weights.alloc(nb)?;
                let start = (f.data_offset + t.offset) as usize;
                let data = &f.mmap[start..start + nb as usize];
                st.upload(gpu, &weights.buffer, sl.offset, data)?;
                map.insert(t.name.clone(), (t.ty, t.dims.clone(), sl.addr));
            }
            st.flush(gpu)?;
            Ok(())
        })();
        st.destroy(gpu);
        if let Err(e) = upload_res {
            gpu.free(weights.buffer);
            return Err(e);
        }

        let get_f32 = |name: &str, want_dims: &[u64]| -> Result<u64> {
            let (ty, dims, addr) = map
                .get(name)
                .ok_or_else(|| bad(format!("missing tensor {name}")))?;
            if *ty != GgmlType::F32 || dims.as_slice() != want_dims {
                return Err(bad(format!(
                    "{name}: expected F32 {want_dims:?}, got {ty} {dims:?}"
                )));
            }
            Ok(*addr)
        };
        let get_mat = |name: &str, k: u64, rows: u64| -> Result<MatW> {
            let (ty, dims, addr) = map
                .get(name)
                .ok_or_else(|| bad(format!("missing tensor {name}")))?;
            if dims.as_slice() != [k, rows] {
                return Err(bad(format!("{name}: expected [{k}, {rows}], got {dims:?}")));
            }
            Ok(MatW { ty: *ty, addr: *addr })
        };
        let get_cb = |name: &str| -> Result<u64> {
            let (ty, dims, addr) = map
                .get(name)
                .ok_or_else(|| bad(format!("missing tensor {name}")))?;
            if *ty != GgmlType::Q4_K || dims.as_slice() != [RANK as u64, N_VOCAB as u64] {
                return Err(bad(format!(
                    "{name}: expected Q4_K [{RANK}, {N_VOCAB}], got {ty} {dims:?}"
                )));
            }
            Ok(*addr)
        };

        let parsed = (|| -> Result<_> {
            let fc = get_mat("fc.weight", FEAT_DIM as u64, EMBD as u64)?;
            let enc_norm = get_f32("enc.output_norm.weight", &[EMBD as u64])?;
            let out_norm = get_f32("output_norm.weight", &[EMBD as u64])?;
            let sel_hidden = get_mat("selector_hidden.weight", EMBD as u64, RANK as u64)?;
            let pred_cb = get_cb("selector_predecessor.weight")?;
            let succ_cb = get_cb("selector_successor.weight")?;
            let mut lv = Vec::with_capacity(N_LAYERS);
            for l in 0..N_LAYERS {
                lv.push(LayerW {
                    attn_norm: get_f32(&format!("blk.{l}.attn_norm.weight"), &[EMBD as u64])?,
                    ffn_norm: get_f32(&format!("blk.{l}.ffn_norm.weight"), &[EMBD as u64])?,
                    q_norm: get_f32(&format!("blk.{l}.attn_q_norm.weight"), &[HEAD_DIM as u64])?,
                    k_norm: get_f32(&format!("blk.{l}.attn_k_norm.weight"), &[HEAD_DIM as u64])?,
                    attn_conv_base: get_f32(&format!("blk.{l}.attn_conv_base"), &[EMBD as u64, 2, 2])?,
                    ffn_conv_base: get_f32(&format!("blk.{l}.ffn_conv_base"), &[EMBD as u64, 2, 2])?,
                    attn_conv_proj: get_mat(&format!("blk.{l}.attn_conv_proj.weight"), EMBD as u64, CONV_COEF as u64)?,
                    ffn_conv_proj: get_mat(&format!("blk.{l}.ffn_conv_proj.weight"), EMBD as u64, CONV_COEF as u64)?,
                    wq: get_mat(&format!("blk.{l}.attn_q.weight"), EMBD as u64, EMBD as u64)?,
                    wk: get_mat(&format!("blk.{l}.attn_k.weight"), EMBD as u64, (KV_HEADS * HEAD_DIM) as u64)?,
                    wv: get_mat(&format!("blk.{l}.attn_v.weight"), EMBD as u64, (KV_HEADS * HEAD_DIM) as u64)?,
                    wo: get_mat(&format!("blk.{l}.attn_output.weight"), EMBD as u64, EMBD as u64)?,
                    wg: get_mat(&format!("blk.{l}.ffn_gate.weight"), EMBD as u64, FF as u64)?,
                    wu: get_mat(&format!("blk.{l}.ffn_up.weight"), EMBD as u64, FF as u64)?,
                    wd: get_mat(&format!("blk.{l}.ffn_down.weight"), FF as u64, EMBD as u64)?,
                });
            }
            let layers: [LayerW; N_LAYERS] = lv.try_into().ok().unwrap();
            Ok((fc, enc_norm, out_norm, sel_hidden, pred_cb, succ_cb, layers))
        })();
        let (fc, enc_norm, out_norm, sel_hidden, pred_cb, succ_cb, layers) = match parsed {
            Ok(v) => v,
            Err(e) => {
                gpu.free(weights.buffer);
                return Err(e);
            }
        };

        let ring = gpu.buffer(Heap::Device, ring_total)?;
        let mut k_ring = [0u64; N_LAYERS];
        let mut v_ring = [0u64; N_LAYERS];
        let mut off = 0u64;
        for l in 0..N_LAYERS {
            k_ring[l] = ring.addr + off;
            off += kv_plane_bytes;
        }
        for l in 0..N_LAYERS {
            v_ring[l] = ring.addr + off;
            off += kv_plane_bytes;
        }
        let ctx_ring_off = off;
        let ctx_ring = ring.addr + ctx_ring_off;

        let mut scratch = gpu.arena(Heap::Device, scratch_total)?;
        let mut alloc = |sz: u64| scratch.alloc(sz).map(|s| s.addr);
        let s = ScratchAddrs {
            x: alloc(scratch_sizes[0])?,
            h: alloc(scratch_sizes[1])?,
            a: alloc(scratch_sizes[2])?,
            y: alloc(scratch_sizes[3])?,
            coef: alloc(scratch_sizes[4])?,
            q: alloc(scratch_sizes[5])?,
            bk: alloc(scratch_sizes[6])?,
            bv: alloc(scratch_sizes[7])?,
            attn_part: alloc(scratch_sizes[8])?,
            attn_out: alloc(scratch_sizes[9])?,
            g: alloc(scratch_sizes[10])?,
            u: alloc(scratch_sizes[11])?,
            logits: alloc(scratch_sizes[12])?,
            cand: alloc(scratch_sizes[13])?,
            tk_vals: alloc(scratch_sizes[14])?,
            tk_ids: alloc(scratch_sizes[15])?,
            hid: alloc(scratch_sizes[16])?,
            inj_f: alloc(scratch_sizes[17])?,
            inj_c: alloc(scratch_sizes[18])?,
            inj_c_norm: alloc(scratch_sizes[19])?,
            inj_k: alloc(scratch_sizes[20])?,
            inj_v: alloc(scratch_sizes[21])?,
            step_feats: alloc(scratch_sizes[22])?,
            win_feats: alloc(scratch_sizes[23])?,
            pf_feats: alloc(scratch_sizes[24])?,
        };
        let ctrl = gpu.buffer(Heap::Bar, CTRL_BYTES)?;
        let emb_bf16 = u32::from(emb_ty == GgmlType::BF16);
        let k = Kernels {
            cap_f32: gpu.kernel("df_capture_f32", kernels::DF_CAPTURE, 32, &[0])?,
            cap_f16: gpu.kernel("df_capture_f16", kernels::DF_CAPTURE, 32, &[1])?,
            unpack_f16: gpu.kernel("df_unpack_f16", kernels::DF_UNPACK_F16, 32, &[])?,
            rms: gpu.kernel("df_rms", kernels::DF_RMS, 32, &[])?,
            kv_store: gpu.kernel("df_kv_store", kernels::DF_KV_STORE, 32, &[])?,
            embed: gpu.kernel("df_embed", kernels::DF_EMBED, 32, &[emb_bf16])?,
            dynconv_pre: gpu.kernel("df_dynconv_pre", kernels::DF_DYNCONV, 32, &[0])?,
            dynconv_post: gpu.kernel("df_dynconv_post", kernels::DF_DYNCONV, 32, &[1])?,
            qk_rope: gpu.kernel("df_qk_rope", kernels::DF_QK_ROPE, 32, &[])?,
            attn: gpu.kernel("df_attn", kernels::DF_ATTN, 32, &[])?,
            attn_comb: gpu.kernel("df_attn_combine", kernels::DF_ATTN_COMBINE, 32, &[])?,
            swiglu: gpu.kernel("df_swiglu", kernels::DF_SWIGLU, 32, &[])?,
            top16_s1: gpu.kernel("df_top16_s1", kernels::DF_TOP16_S1, 32, &[])?,
            top16_s2: gpu.kernel("df_top16_s2", kernels::DF_TOP16_S2, 32, &[])?,
            select: gpu.kernel("df_select", kernels::DF_SELECT, 32, &[])?,
        };
        Ok(Dflash2 {
            k,
            weights,
            fc,
            enc_norm,
            out_norm,
            sel_hidden,
            pred_cb,
            succ_cb,
            layers,
            theta,
            eps,
            softcap,
            causal,
            mask_id,
            ring,
            k_ring,
            v_ring,
            ctx_ring,
            ctx_ring_off,
            ctx_ring_bytes,
            scratch,
            s,
            ctrl,
            first: 0,
            valid: 0,
            cmd_propose: HashMap::new(),
            cmd_inject: HashMap::new(),
        })
    }

    pub fn reset(&mut self) {
        self.first = 0;
        self.valid = 0;
    }

    pub fn clear_cmds(&mut self) {
        self.cmd_propose.clear();
        self.cmd_inject.clear();
    }

    /// Checkpoint slice for `ctx_ring` (`2112 * 2048 * 2` = 8.25 MiB).
    pub fn ckpt_part(&self) -> (&Buffer, u64, u64) {
        (&self.ring, self.ctx_ring_off, self.ctx_ring_bytes)
    }

    /// Memory report rows for `Decoder::memory_report`.
    pub fn memory_rows(&self) -> [(&'static str, &Buffer); 4] {
        [
            ("dflash2 weights", &self.weights.buffer),
            ("dflash2 rings", &self.ring),
            ("dflash2 scratch", &self.scratch.buffer),
            ("dflash2 ctrl", &self.ctrl),
        ]
    }

    /// Records target `hc_mixed` feature capture for a decode step (`n=1`) or verify window (`n=cols`).
    pub fn record_capture_f32(
        &self,
        r: &mut Recorder<'_>,
        src_mixed: u64,
        n: u32,
        slot: u32,
        dst_kind: FeatSrc,
    ) {
        let dst = match dst_kind {
            FeatSrc::Step => self.s.step_feats,
            FeatSrc::Win => self.s.win_feats,
        };
        r.dispatch(
            &self.k.cap_f32,
            [EMBD / 256, n, 1],
            &CapArgs {
                src: src_mixed,
                dst,
                src_off: 0,
                slot,
            },
        );
    }

    /// Records target `hc_mixed` feature capture (F16) for the last `take` tokens of a prefill chunk
    /// (`nr` real tokens). No-op when `take == 0`.
    pub fn record_capture_prefill(
        &self,
        r: &mut Recorder<'_>,
        src_mixed: u64,
        nr: u32,
        take: u32,
        slot: u32,
    ) {
        let take = take.min(nr).min(RING_ROWS);
        if take == 0 {
            return;
        }
        let src_off = nr - take;
        r.dispatch(
            &self.k.cap_f16,
            [EMBD / 256, take, 1],
            &CapArgs {
                src: src_mixed,
                dst: self.s.pf_feats,
                src_off,
                slot,
            },
        );
    }

    /// Advances `(first, valid)` tracking when injecting `n` committed rows at `pos0`.
    pub(crate) fn advance_window(&mut self, pos0: u32, n: u32) {
        if n == 0 {
            return;
        }
        if pos0 > self.valid || pos0 < self.first || self.valid - pos0 > RING_ROWS - WINDOW {
            self.first = pos0;
        }
        self.valid = pos0 + n;
    }

    /// Records encoding `m` (`1..=INJECT_CHUNK`) F32 feature rows from `src_feats` into `ctx_ring`,
    /// `k_ring`, and `v_ring`. When `pos_buf != 0`, `df_rms` and `df_kv_store` read `pos0` dynamically
    /// from `ctrl[19]` (used by cached fused `inject + propose` command buffers).
    #[allow(clippy::too_many_arguments)]
    fn record_inject_slice(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        src_feats: u64,
        m: u32,
        pos_buf: u64,
        pos0: u32,
    ) {
        let s = &self.s;
        mv.record_batch(
            r,
            self.fc.ty,
            self.fc.addr,
            FEAT_DIM as u64,
            EMBD,
            src_feats,
            s.inj_c,
            &Batch::cols(m, FEAT_DIM, EMBD),
        );
        r.barrier();
        r.dispatch(
            &self.k.rms,
            [m, 1, 1],
            &RmsArgs {
                x: s.inj_c,
                w: self.enc_norm,
                outv: s.inj_c_norm,
                ring: self.ctx_ring,
                pos_buf,
                pos0,
                ring_cap: RING_ROWS,
                eps: self.eps,
                pad: 0,
            },
        );
        r.barrier();
        self.record_kv_store_slice(r, mv, s.inj_c_norm, m, pos_buf, pos0);
    }

    /// Projects `m` (`1..=INJECT_CHUNK`) encoded F32 context rows `[m][2048]` into `k_ring` and `v_ring`
    /// for all 5 DFlash2 layers in parallel (2 barriers instead of 10).
    #[allow(clippy::too_many_arguments)]
    fn record_kv_store_slice(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        c_rows: u64,
        m: u32,
        pos_buf: u64,
        pos0: u32,
    ) {
        let s = &self.s;
        let kv_dim = KV_HEADS * HEAD_DIM;
        let layer_bytes = INJECT_CHUNK as u64 * kv_dim as u64 * 4;
        for (l, lw) in self.layers.iter().enumerate() {
            let k_dst = s.inj_k + l as u64 * layer_bytes;
            let v_dst = s.inj_v + l as u64 * layer_bytes;
            mv.record_batch(
                r,
                lw.wk.ty,
                lw.wk.addr,
                EMBD as u64,
                kv_dim,
                c_rows,
                k_dst,
                &Batch::cols(m, EMBD, kv_dim),
            );
            mv.record_batch(
                r,
                lw.wv.ty,
                lw.wv.addr,
                EMBD as u64,
                kv_dim,
                c_rows,
                v_dst,
                &Batch::cols(m, EMBD, kv_dim),
            );
        }
        r.barrier();
        for (l, lw) in self.layers.iter().enumerate() {
            let k_src = s.inj_k + l as u64 * layer_bytes;
            let v_src = s.inj_v + l as u64 * layer_bytes;
            r.dispatch(
                &self.k.kv_store,
                [m, KV_HEADS, 1],
                &KvStoreArgs {
                    kraw: k_src,
                    vraw: v_src,
                    knorm: lw.k_norm,
                    kring: self.k_ring[l],
                    vring: self.v_ring[l],
                    pos_buf,
                    pos0,
                    cap: RING_ROWS,
                    theta: self.theta,
                    eps: self.eps,
                },
            );
        }
        r.barrier();
    }

    /// Flushes `n` (`1..=MAX_COLS`) committed F32 feature rows from `step_feats` or `win_feats`
    /// using cached command buffers (zero re-recording overhead on Suffix rounds).
    pub fn inject_f32(
        &mut self,
        gpu: &'g Gpu,
        mv: &MatVec,
        src: FeatSrc,
        pos0: u32,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        assert!(n <= INJECT_CHUNK);
        let key = (src, n);
        if !self.cmd_inject.contains_key(&key) {
            let src_addr = match src {
                FeatSrc::Step => self.s.step_feats,
                FeatSrc::Win => self.s.win_feats,
            };
            let mut r = gpu.record(false)?;
            self.record_inject_slice(&mut r, mv, src_addr, n, self.ctrl.addr, 0);
            self.cmd_inject.insert(key, r.finish()?);
        }
        // SAFETY: GPU is idle between submissions.
        {
            let b = unsafe { self.ctrl.bytes_mut() };
            b[4 * 19..4 * 20].copy_from_slice(&pos0.to_le_bytes());
        }
        gpu.run(&self.cmd_inject[&key])?;
        self.advance_window(pos0, n);
        Ok(())
    }

    /// Encodes `take` F32 context rows at `c_rows` (`[take][2048]`) into all 5 layers' `k_ring`/`v_ring`
    /// via parallel RDNA3 WMMA GEMMs using prefill scratch (`wbig` + `work[..work_bytes]`).
    #[allow(clippy::too_many_arguments)]
    fn record_kv_store_gemm(
        &self,
        r: &mut Recorder<'_>,
        gemm: &Gemm,
        wbig: u64,
        work: u64,
        work_bytes: u64,
        c_rows: u64,
        take: u32,
        pos0: u32,
    ) {
        let kv_dim = KV_HEADS * HEAD_DIM;
        let ws = if gemm.split { 2u64 } else { 1 };
        let w_step = gemm.w_scratch(kv_dim, EMBD).next_multiple_of(256);
        let pad_take = gemm::pad(take);
        let c16_bytes = gemm::x_bytes(take, EMBD).next_multiple_of(256);
        let kv_row_bytes = (pad_take as u64 * kv_dim as u64 * 4).next_multiple_of(256);
        let need_work = c16_bytes * ws + 2 * N_LAYERS as u64 * kv_row_bytes;
        assert!(
            need_work <= work_bytes,
            "dflash2 kv_store_gemm scratch {need_work} > {work_bytes}"
        );

        let c16 = work;
        let c16_lo = if gemm.split { c16 + c16_bytes } else { 0 };
        let kv_base = work + c16_bytes * ws;

        // Pack context rows + decode all 10 K/V projection matrices in parallel.
        gemm.record_pack(r, c_rows, EMBD, EMBD, take, c16, c16_lo);
        for (l, lw) in self.layers.iter().enumerate() {
            let wk_dst = wbig + (2 * l) as u64 * w_step;
            let wv_dst = wbig + (2 * l + 1) as u64 * w_step;
            gemm.record_decode(r, lw.wk.ty, lw.wk.addr, EMBD, kv_dim, wk_dst);
            gemm.record_decode(r, lw.wv.ty, lw.wv.addr, EMBD, kv_dim, wv_dst);
        }
        r.barrier();

        // Run all 10 WMMA GEMMs in parallel.
        for l in 0..N_LAYERS {
            let wk_dst = wbig + (2 * l) as u64 * w_step;
            let wv_dst = wbig + (2 * l + 1) as u64 * w_step;
            let k_out = kv_base + (2 * l) as u64 * kv_row_bytes;
            let v_out = kv_base + (2 * l + 1) as u64 * kv_row_bytes;
            gemm.record_mul(r, wk_dst, kv_dim, EMBD, c16, c16_lo, take, k_out, kv_dim);
            gemm.record_mul(r, wv_dst, kv_dim, EMBD, c16, c16_lo, take, v_out, kv_dim);
        }
        r.barrier();

        // K RMSNorm + f64 RoPE + F16 ring store across all 5 layers in parallel.
        for (l, lw) in self.layers.iter().enumerate() {
            let k_src = kv_base + (2 * l) as u64 * kv_row_bytes;
            let v_src = kv_base + (2 * l + 1) as u64 * kv_row_bytes;
            r.dispatch(
                &self.k.kv_store,
                [take, KV_HEADS, 1],
                &KvStoreArgs {
                    kraw: k_src,
                    vraw: v_src,
                    knorm: lw.k_norm,
                    kring: self.k_ring[l],
                    vring: self.v_ring[l],
                    pos_buf: 0,
                    pos0,
                    cap: RING_ROWS,
                    theta: self.theta,
                    eps: self.eps,
                },
            );
        }
        r.barrier();
    }

    /// Records encoding `take` captured F16 prefill feature rows (ending at `pos0 + nr`) inside the
    /// prefill command buffer, using RDNA3 WMMA GEMM (`pf.gemm`) when `take > INJECT_CHUNK` and
    /// `!exact`, or the decode `MatVec` slice path otherwise. Reuses `pf.a.wbig` and `pf.a.fam`
    /// (zero extra VRAM, zero extra Vulkan submission).
    #[allow(clippy::too_many_arguments)]
    pub fn record_inject_prefill_gemm(
        &self,
        r: &mut Recorder<'_>,
        gemm: &Gemm,
        mv: &MatVec,
        wbig: u64,
        fam: u64,
        fam_bytes: u64,
        pos0: u32,
        nr: u32,
        take: u32,
        exact: bool,
    ) {
        let take = take.min(nr).min(RING_ROWS);
        if take == 0 {
            return;
        }
        let start_pos = pos0 + (nr - take);
        let ws = if gemm.split { 2u64 } else { 1 };
        let c_norm_bytes = (take as u64 * EMBD as u64 * 4).next_multiple_of(256);
        let kv_dim = KV_HEADS * HEAD_DIM;
        let pad_take = gemm::pad(take);
        let phase_b_need = gemm::x_bytes(take, EMBD).next_multiple_of(256) * ws
            + 2 * N_LAYERS as u64 * (pad_take as u64 * kv_dim as u64 * 4).next_multiple_of(256);
        // Minimum Phase A tile (64 tokens): x32 + x16*ws + c_out
        let tile64_need = (64u64 * FEAT_DIM as u64 * 4).next_multiple_of(256)
            + gemm::x_bytes(64, FEAT_DIM).next_multiple_of(256) * ws
            + (64u64 * EMBD as u64 * 4).next_multiple_of(256);
        let use_gemm = !exact
            && take > INJECT_CHUNK
            && c_norm_bytes + phase_b_need.max(tile64_need) <= fam_bytes;

        if !use_gemm {
            let mut done = 0u32;
            while done < take {
                let m = (take - done).min(INJECT_CHUNK);
                r.dispatch(
                    &self.k.unpack_f16,
                    [FEAT_DIM / 256, m, 1],
                    &UnpackArgs {
                        src: self.s.pf_feats,
                        dst: self.s.inj_f,
                        src_off: done,
                        cols: FEAT_DIM,
                    },
                );
                r.barrier();
                self.record_inject_slice(r, mv, self.s.inj_f, m, 0, start_pos + done);
                done += m;
            }
            return;
        }

        let c_norm_all = fam;
        let work = fam + c_norm_bytes;
        let work_bytes = fam_bytes - c_norm_bytes;
        // Bytes per padded token in Phase A: x32 (40 KiB) + x16*ws (20*ws KiB) + c_out (8 KiB)
        let per_tok_a = FEAT_DIM as u64 * 4 + FEAT_DIM as u64 * 2 * ws + EMBD as u64 * 4;
        let max_tile = (((work_bytes.saturating_sub(1024)) / per_tok_a) as u32 & !63u32)
            .clamp(64, take.next_multiple_of(64));

        // Phase A: decode `fc.weight` ONCE into `wbig`, project all `take` rows -> `c_norm_all` + `ctx_ring`.
        let prev_corr = gemm.correction.replace(gemm::Correction::Both);
        gemm.record_decode(r, self.fc.ty, self.fc.addr, FEAT_DIM, EMBD, wbig);

        let mut done = 0u32;
        while done < take {
            let m = (take - done).min(max_tile);
            let m_pad = gemm::pad(m);
            let x32_bytes = (m as u64 * FEAT_DIM as u64 * 4).next_multiple_of(256);
            let x16_bytes = gemm::x_bytes(m, FEAT_DIM).next_multiple_of(256);
            let x32 = work;
            let x16 = x32 + x32_bytes;
            let x16_lo = if gemm.split { x16 + x16_bytes } else { 0 };
            let c_out = x16 + x16_bytes * ws;
            debug_assert!(
                c_out + m_pad as u64 * EMBD as u64 * 4 <= fam + fam_bytes,
                "dflash2 phase A scratch overflow"
            );

            r.dispatch(
                &self.k.unpack_f16,
                [FEAT_DIM / 256, m, 1],
                &UnpackArgs {
                    src: self.s.pf_feats,
                    dst: x32,
                    src_off: done,
                    cols: FEAT_DIM,
                },
            );
            r.barrier();
            gemm.record_pack(r, x32, FEAT_DIM, FEAT_DIM, m, x16, x16_lo);
            r.barrier();
            gemm.record_mul(r, wbig, EMBD, FEAT_DIM, x16, x16_lo, m, c_out, EMBD);
            r.barrier();
            r.dispatch(
                &self.k.rms,
                [m, 1, 1],
                &RmsArgs {
                    x: c_out,
                    w: self.enc_norm,
                    outv: c_norm_all + done as u64 * EMBD as u64 * 4,
                    ring: self.ctx_ring,
                    pos_buf: 0,
                    pos0: start_pos + done,
                    ring_cap: RING_ROWS,
                    eps: self.eps,
                    pad: 0,
                },
            );
            r.barrier();
            done += m;
        }

        // Phase B: project `c_norm_all` into all 5 layers' `k_ring`/`v_ring` in parallel.
        self.record_kv_store_gemm(r, gemm, wbig, work, work_bytes, c_norm_all, take, start_pos);
        gemm.correction.set(prev_corr);
    }

    /// Rebuilds per-layer F16 `k_ring`/`v_ring` from `ctx_ring` after a checkpoint restore,
    /// accelerating with RDNA3 WMMA GEMM (`pf.gemm`) when prefill scratch is available.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_from_ctx_gemm(
        &mut self,
        gpu: &Gpu,
        gemm: &Gemm,
        mv: &MatVec,
        wbig: u64,
        fam: u64,
        fam_bytes: u64,
        exact: bool,
    ) -> Result<()> {
        let lo = self.first.max(self.valid.saturating_sub(WINDOW));
        if lo >= self.valid {
            return Ok(());
        }
        let total = self.valid - lo;
        let ws = if gemm.split { 2u64 } else { 1 };
        let kv_dim = KV_HEADS * HEAD_DIM;
        let c_bytes = (total as u64 * EMBD as u64 * 4).next_multiple_of(256);
        let pad_total = gemm::pad(total);
        let phase_b_need = gemm::x_bytes(total, EMBD).next_multiple_of(256) * ws
            + 2 * N_LAYERS as u64 * (pad_total as u64 * kv_dim as u64 * 4).next_multiple_of(256);
        if exact || total <= INJECT_CHUNK || c_bytes + phase_b_need > fam_bytes {
            return self.rebuild_from_ctx(gpu, mv);
        }
        let prev_corr = gemm.correction.replace(gemm::Correction::Both);
        let res = gpu.once(|r| {
            let c_all = fam;
            let ring_off = lo % RING_ROWS;
            let m1 = total.min(RING_ROWS - ring_off);
            r.dispatch(
                &self.k.unpack_f16,
                [EMBD / 256, m1, 1],
                &UnpackArgs {
                    src: self.ctx_ring,
                    dst: c_all,
                    src_off: ring_off,
                    cols: EMBD,
                },
            );
            if m1 < total {
                let m2 = total - m1;
                r.dispatch(
                    &self.k.unpack_f16,
                    [EMBD / 256, m2, 1],
                    &UnpackArgs {
                        src: self.ctx_ring,
                        dst: c_all + m1 as u64 * EMBD as u64 * 4,
                        src_off: 0,
                        cols: EMBD,
                    },
                );
            }
            r.barrier();
            self.record_kv_store_gemm(
                r,
                gemm,
                wbig,
                fam + c_bytes,
                fam_bytes - c_bytes,
                c_all,
                total,
                lo,
            );
        });
        gemm.correction.set(prev_corr);
        res
    }

    /// Rebuilds per-layer F16 `k_ring`/`v_ring` from `ctx_ring` after a checkpoint restore (MatVec fallback).
    pub fn rebuild_from_ctx(&mut self, gpu: &Gpu, mv: &MatVec) -> Result<()> {
        let lo = self.first.max(self.valid.saturating_sub(WINDOW));
        if lo >= self.valid {
            return Ok(());
        }
        let end = self.valid;
        gpu.once(|r| {
            let mut p = lo;
            while p < end {
                let ring_off = p % RING_ROWS;
                let m = (end - p).min(INJECT_CHUNK).min(RING_ROWS - ring_off);
                r.dispatch(
                    &self.k.unpack_f16,
                    [EMBD / 256, m, 1],
                    &UnpackArgs {
                        src: self.ctx_ring,
                        dst: self.s.inj_c,
                        src_off: ring_off,
                        cols: EMBD,
                    },
                );
                r.barrier();
                self.record_kv_store_slice(r, mv, self.s.inj_c, m, 0, p);
                p += m;
            }
        })
    }

    /// Records the 5-layer DFlash2 forward pass + target LM head + Top-16 + low-rank path selector.
    #[allow(clippy::too_many_arguments)]
    fn record_propose_body(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        emb_addr: u64,
        head_ty: GgmlType,
        head_w: u64,
        head_rows: u32,
        head_map: u64,
    ) {
        let s = &self.s;
        let ctrl = self.ctrl.addr;
        let kv_dim = KV_HEADS * HEAD_DIM;

        // 1. Block embed (row 0 = anchor, rows 1..8 = mask_id) + layer-0 attn_norm
        r.dispatch(
            &self.k.embed,
            [BLOCK, 1, 1],
            &EmbedArgs {
                ctrl,
                emb: emb_addr,
                norm0: self.layers[0].attn_norm,
                x: s.x,
                h: s.h,
                mask_id: self.mask_id,
                eps: self.eps,
            },
        );
        r.barrier();

        // 2. Five dense GQA block-diffusion layers with grouped 2-tap dynamic convolutions
        for (l, lw) in self.layers.iter().enumerate() {
            // Pre-attention dynamic conv
            mv.record_batch(
                r,
                lw.attn_conv_proj.ty,
                lw.attn_conv_proj.addr,
                EMBD as u64,
                CONV_COEF,
                s.h,
                s.coef,
                &Batch::cols(BLOCK, EMBD, CONV_COEF),
            );
            r.barrier();
            r.dispatch(
                &self.k.dynconv_pre,
                [BLOCK, 1, 1],
                &DynConvArgs {
                    inp: s.h,
                    coef: s.coef,
                    base: lw.attn_conv_base,
                    x: 0,
                    w: 0,
                    outv: s.a,
                    eps: self.eps,
                    pad: 0,
                },
            );
            r.barrier();

            // Q, K, V projections
            mv.record_batch(
                r,
                lw.wq.ty,
                lw.wq.addr,
                EMBD as u64,
                EMBD,
                s.a,
                s.q,
                &Batch::cols(BLOCK, EMBD, EMBD),
            );
            mv.record_batch(
                r,
                lw.wk.ty,
                lw.wk.addr,
                EMBD as u64,
                kv_dim,
                s.a,
                s.bk,
                &Batch::cols(BLOCK, EMBD, kv_dim),
            );
            mv.record_batch(
                r,
                lw.wv.ty,
                lw.wv.addr,
                EMBD as u64,
                kv_dim,
                s.a,
                s.bv,
                &Batch::cols(BLOCK, EMBD, kv_dim),
            );
            r.barrier();

            // Per-head Q/K RMSNorm + NeoX RoPE
            r.dispatch(
                &self.k.qk_rope,
                [BLOCK, HEADS + KV_HEADS, 1],
                &QkRopeArgs {
                    ctrl,
                    q: s.q,
                    k: s.bk,
                    qnorm: lw.q_norm,
                    knorm: lw.k_norm,
                    theta: self.theta,
                    eps: self.eps,
                },
            );
            r.barrier();

            // Split-K sliding-window causal block GQA attention + split merge
            r.dispatch(
                &self.k.attn,
                [HEADS / 4, BLOCK, NSPLITS],
                &AttnArgs {
                    ctrl,
                    q: s.q,
                    bk: s.bk,
                    bv: s.bv,
                    kring: self.k_ring[l],
                    vring: self.v_ring[l],
                    part: s.attn_part,
                    cap: RING_ROWS,
                    window: WINDOW - 1,
                    causal: u32::from(self.causal),
                    scale: 1.0 / (HEAD_DIM as f32).sqrt(),
                },
            );
            r.barrier();
            r.dispatch(
                &self.k.attn_comb,
                [HEADS, BLOCK, 1],
                &AttnCombArgs {
                    part: s.attn_part,
                    outv: s.attn_out,
                },
            );
            r.barrier();

            // Output projection + post-attention dynamic conv + residual add + ffn_norm
            mv.record_batch(
                r,
                lw.wo.ty,
                lw.wo.addr,
                EMBD as u64,
                EMBD,
                s.attn_out,
                s.y,
                &Batch::cols(BLOCK, EMBD, EMBD),
            );
            r.barrier();
            r.dispatch(
                &self.k.dynconv_post,
                [BLOCK, 1, 1],
                &DynConvArgs {
                    inp: s.y,
                    coef: s.coef,
                    base: lw.attn_conv_base,
                    x: s.x,
                    w: lw.ffn_norm,
                    outv: s.h,
                    eps: self.eps,
                    pad: 0,
                },
            );
            r.barrier();

            // Pre-FFN dynamic conv
            mv.record_batch(
                r,
                lw.ffn_conv_proj.ty,
                lw.ffn_conv_proj.addr,
                EMBD as u64,
                CONV_COEF,
                s.h,
                s.coef,
                &Batch::cols(BLOCK, EMBD, CONV_COEF),
            );
            r.barrier();
            r.dispatch(
                &self.k.dynconv_pre,
                [BLOCK, 1, 1],
                &DynConvArgs {
                    inp: s.h,
                    coef: s.coef,
                    base: lw.ffn_conv_base,
                    x: 0,
                    w: 0,
                    outv: s.a,
                    eps: self.eps,
                    pad: 0,
                },
            );
            r.barrier();

            // SwiGLU MLP
            mv.record_batch(
                r,
                lw.wg.ty,
                lw.wg.addr,
                EMBD as u64,
                FF,
                s.a,
                s.g,
                &Batch::cols(BLOCK, EMBD, FF),
            );
            mv.record_batch(
                r,
                lw.wu.ty,
                lw.wu.addr,
                EMBD as u64,
                FF,
                s.a,
                s.u,
                &Batch::cols(BLOCK, EMBD, FF),
            );
            r.barrier();
            let swiglu_n = BLOCK * FF;
            r.dispatch(
                &self.k.swiglu,
                [swiglu_n.div_ceil(256), 1, 1],
                &SwigluArgs {
                    g: s.g,
                    u: s.u,
                    outv: s.g,
                    n: swiglu_n,
                    pad: 0,
                },
            );
            r.barrier();
            mv.record_batch(
                r,
                lw.wd.ty,
                lw.wd.addr,
                FF as u64,
                EMBD,
                s.g,
                s.y,
                &Batch::cols(BLOCK, FF, EMBD),
            );
            r.barrier();

            // Post-FFN dynamic conv + residual add + next layer attn_norm (or output_norm on last layer)
            let next_norm = if l + 1 < N_LAYERS {
                self.layers[l + 1].attn_norm
            } else {
                self.out_norm
            };
            r.dispatch(
                &self.k.dynconv_post,
                [BLOCK, 1, 1],
                &DynConvArgs {
                    inp: s.y,
                    coef: s.coef,
                    base: lw.ffn_conv_base,
                    x: s.x,
                    w: next_norm,
                    outv: s.h,
                    eps: self.eps,
                    pad: 0,
                },
            );
            r.barrier();
        }

        // 3. Shared target LM head + selector hidden projection on the 7 draft rows (rows 1..8)
        let h_draft = s.h + EMBD as u64 * 4;
        let nd = MAX_DRAFTS as u32;
        mv.record_batch(
            r,
            head_ty,
            head_w,
            EMBD as u64,
            head_rows,
            h_draft,
            s.logits,
            &Batch::cols(nd, EMBD, head_rows),
        );
        mv.record_batch(
            r,
            self.sel_hidden.ty,
            self.sel_hidden.addr,
            EMBD as u64,
            RANK,
            h_draft,
            s.hid,
            &Batch::cols(nd, EMBD, RANK),
        );
        r.barrier();

        // 4. Batched Top-16 over LM head logits (duplicate-free via ctrl[18] = active_vocab)
        let g = vocab_groups(head_rows);
        r.dispatch(
            &self.k.top16_s1,
            [g, nd, 1],
            &Top16S1Args {
                logits: s.logits,
                cand: s.cand,
                ctrl,
                n_vocab: head_rows,
                groups: g,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k.top16_s2,
            [nd, 1, 1],
            &Top16S2Args {
                cand: s.cand,
                vals: s.tk_vals,
                ids: s.tk_ids,
                map: head_map,
                n_cand: g * KEEP,
                pad: 0,
            },
        );
        r.barrier();

        // 5. Sequential low-rank path selector over Q4_K codebooks -> ctrl[4..18]
        r.dispatch(
            &self.k.select,
            [1, 1, 1],
            &SelectArgs {
                ctrl,
                vals: s.tk_vals,
                ids: s.tk_ids,
                hid: s.hid,
                pred_cb: self.pred_cb,
                succ_cb: self.succ_cb,
                softcap: self.softcap,
                pad: 0,
            },
        );
    }

    /// Optionally injects `pending` committed rows (`(FeatSrc, pos0, n)`) AND proposes `n_drafts`
    /// (`1..=7`) tokens in ONE single cached Vulkan submission.
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &mut self,
        gpu: &'g Gpu,
        mv: &MatVec,
        emb_addr: u64,
        head_ty: GgmlType,
        head_w: u64,
        head_rows: u32,
        head_map: u64,
        active_vocab: u32,
        anchor: u32,
        pos: u32,
        n_drafts: usize,
        pending: Option<(FeatSrc, u32, u32)>,
        timed: bool,
        span: bool,
    ) -> Result<(Vec<DflashPick>, Option<gpu::Timings>)> {
        let nd = n_drafts.clamp(1, MAX_DRAFTS) as u32;
        let (pend_src, inj_pos0, inj_n) = match pending {
            Some((src, p0, n)) if n > 0 => {
                assert!(n <= INJECT_CHUNK);
                self.advance_window(p0, n);
                (Some(src), p0, n)
            }
            _ => (None, 0, 0),
        };
        static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let profile = *PROFILE.get_or_init(|| {
            std::env::var("AMD_ENGINE_DFLASH2_PROFILE").as_deref() == Ok("1")
        });
        let timed_eff = timed || profile;
        let key: ProposeKey = (pend_src, inj_n, head_w, head_rows, head_map);
        if !self.cmd_propose.contains_key(&key) {
            let mut r: Recorder<'g> = if span && !timed_eff {
                gpu.record_span()?
            } else {
                gpu.record(timed_eff)?
            };
            if let Some(src) = pend_src {
                let src_addr = match src {
                    FeatSrc::Step => self.s.step_feats,
                    FeatSrc::Win => self.s.win_feats,
                };
                self.record_inject_slice(&mut r, mv, src_addr, inj_n, self.ctrl.addr, 0);
            }
            self.record_propose_body(&mut r, mv, emb_addr, head_ty, head_w, head_rows, head_map);
            r.barrier_host();
            self.cmd_propose.insert(key, r.finish()?);
        }

        // Write dynamic control words into host-mapped BAR memory before running the cached CB.
        // SAFETY: the GPU is idle between submissions.
        {
            let b = unsafe { self.ctrl.bytes_mut() };
            let put = |b: &mut [u8], idx: usize, v: u32| {
                b[4 * idx..4 * idx + 4].copy_from_slice(&v.to_le_bytes());
            };
            put(b, 0, pos);
            put(b, 1, self.first);
            put(b, 2, anchor);
            put(b, 3, nd);
            put(b, 18, active_vocab.min(head_rows));
            put(b, 19, inj_pos0);
        }

        let t = gpu.run(&self.cmd_propose[&key])?;
        if profile {
            static PRINTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = PRINTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n == 12 {
                if let Some(tm) = &t {
                    eprintln!("=== DFLASH2 PROFILE (total_us={:.1}, inj_n={inj_n}, head_rows={head_rows}) ===", tm.total_us);
                    let mut by_name: std::collections::BTreeMap<&str, (f64, usize)> = Default::default();
                    for (name, us) in &tm.each {
                        let e = by_name.entry(name).or_insert((0.0, 0));
                        e.0 += *us;
                        e.1 += 1;
                    }
                    let mut rows: Vec<_> = by_name.into_iter().collect();
                    rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                    for (name, (us, cnt)) in rows {
                        eprintln!("  {name:<26} {:7.1} us ({cnt:3}x, avg {:5.1} us)", us, us / cnt as f64);
                    }
                }
            }
        }

        // Read back the proposed tokens and confidences.
        // SAFETY: `gpu.run` waits for fence completion and the CB ended with `barrier_host`.
        let out = {
            let b = unsafe { self.ctrl.bytes_mut() };
            let get = |idx: usize| u32::from_le_bytes(b[4 * idx..4 * idx + 4].try_into().unwrap());
            (0..nd as usize)
                .map(|j| DflashPick {
                    token: get(4 + j),
                    conf: f32::from_bits(get(11 + j)),
                })
                .collect()
        };
        Ok((out, t))
    }

    pub fn destroy(mut self, gpu: &Gpu) {
        self.cmd_propose.clear();
        self.cmd_inject.clear();
        gpu.free(self.ctrl);
        gpu.free(self.scratch.buffer);
        gpu.free(self.ring);
        gpu.free(self.weights.buffer);
        let k = self.k;
        for kern in [
            k.cap_f32,
            k.cap_f16,
            k.unpack_f16,
            k.rms,
            k.kv_store,
            k.embed,
            k.dynconv_pre,
            k.dynconv_post,
            k.qk_rope,
            k.attn,
            k.attn_comb,
            k.swiglu,
            k.top16_s1,
            k.top16_s2,
            k.select,
        ] {
            gpu.destroy_kernel(kern);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn target_layer_hooks_and_push_constant_layouts() {
        assert_eq!(target_slot(20), Some(0));
        assert_eq!(target_slot(24), Some(1));
        assert_eq!(target_slot(28), Some(2));
        assert_eq!(target_slot(32), Some(3));
        assert_eq!(target_slot(36), Some(4));
        for il in 0..40usize {
            assert_eq!(target_slot(il).is_some(), TARGET_LAYERS.contains(&il));
        }
        // Verify exact push-constant struct sizes match GLSL scalar layout (<= 128 B).
        assert_eq!(size_of::<CapArgs>(), 24);
        assert_eq!(size_of::<UnpackArgs>(), 24);
        assert_eq!(size_of::<RmsArgs>(), 56);
        assert_eq!(size_of::<KvStoreArgs>(), 64);
        assert_eq!(size_of::<EmbedArgs>(), 48);
        assert_eq!(size_of::<DynConvArgs>(), 56);
        assert_eq!(size_of::<QkRopeArgs>(), 48);
        assert_eq!(size_of::<AttnArgs>(), 72);
        assert_eq!(size_of::<AttnCombArgs>(), 16);
        assert_eq!(size_of::<SwigluArgs>(), 32);
        assert_eq!(size_of::<Top16S1Args>(), 32);
        assert_eq!(size_of::<Top16S2Args>(), 40);
        assert_eq!(size_of::<SelectArgs>(), 56);
    }
}
