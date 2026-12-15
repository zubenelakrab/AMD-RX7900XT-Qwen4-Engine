# AMD-RX7900XT-Qwen4-Engine

<img width="1197" height="554" alt="image" src="https://github.com/user-attachments/assets/7d33e9c1-6c8a-43c1-92be-ec2b568c6ac9" />

A single-model Vulkan compute inference engine for **Qwen4-35B-A3B** (architecture `qwen4exp`, GGUF `IQ3_XXS` / `IQ2`–`IQ3` SC117 & `UD-IQ4_XS` quantizations) tuned specifically for the **AMD Radeon RX 7900 XT** (Navi 31, **84 Compute Units**, 20 GB GDDR6, 320-bit memory bus) on Linux with Mesa RADV.

Fork of [Maggus407/AMD-Engine](https://github.com/Maggus407/AMD-Engine) incorporating the SC117 `IQ2`/`IQ3` kernel support from [jarojarojaro-jaro/7900-xtx](https://github.com/jarojarojaro-jaro/7900-xtx), extended with 84-CU RDNA 3 compute kernels, wave-aligned workgroup scheduling, hardware `v_fma_mix_f32` dequantization, lossless `W4+W12` hybrid verification, narrow-grid `s256x4` sparse decode, online EMA adaptive draft depth (`--spec-adaptive`), fused `IQ3_XXS`/`IQ3_S` prefill expert GEMMs (`gemm_expgu_iq3_*`), align-2 `WAHEAD` prefetching, zero-allocation PLE lookups, and automatic RX 7900 XT preset detection.

---

## Performance Summary (Radeon RX 7900 XT, 84 CUs, 20 GB VRAM)

Measured on Linux (Mesa RADV, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `engram-Q8_0` PLE shard, `131072` context, `Q8_0` KV cache, `--spec 3 --margins 0.5,1,2 --suffix hybrid:12 --draft-vocab q4x-pl`, `temperature=0`, `cache_prompt=false`, 2-run average, 100% deterministic outputs):

### End-to-End Server Throughput (`amd-engine-server`)

| Workload | Stock GPU + Upstream Engine | Tuned Clocks + Upstream Engine | **RX 7900 XT Fork (Auto-Preset)** | Kernel Gain (Same Clocks) | Total Gain vs. Stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| `code` (Python LRU cache, 320 tok) | 266.1 tok/s | 287.8 tok/s | **368.5 tok/s** *(peak 372.4)* | **+28.05%** | **+38.5%** |
| `tech` (B+ tree explanation, 320 tok) | 200.4 tok/s | 235.9 tok/s | **281.5 tok/s** *(peak 281.7)* | **+19.31%** | **+40.4%** |
| `es` (Spanish Linux internals, 320 tok) | — | 244.6 tok/s | **319.3 tok/s** *(peak 322.4)* | **+30.55%** | — |
| `long` (Rust MPMC ring buffer, 512 tok) | — | 233.3 tok/s | **296.8 tok/s** *(peak 297.4)* | **+27.22%** | — |
| `12k` (12.4K ctx eBPF analysis, 320 tok) | 214.1 tok/s | 231.8 tok/s | **281.7 tok/s** *(peak 282.9, 4,568 pf)* | **+21.53%** | **+31.6%** |
| **Mean across all 5 workloads** | — | — | — | **+25.33%** | — |

### Per-Round Micro-Benchmark (`round_profile`, Warm Interleaved A/B/A)

| Configuration | Context Depth | 3-Col Round Wall | 4-Col Round Wall | 4-Col Window GPU | 4-Col Draft GPU | Window Dispatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream SC117 baseline | 1,000 | 9,317 µs | 11,313 µs | 9,997 µs | 1,082 µs | 875 |
| **RX 7900 XT tuned engine** | **1,000** | **7,268 µs** | **8,298 µs** | **7,274 µs** | **871 µs** | **755** |
| **RX 7900 XT tuned engine** | **16,000** | **7,341 µs** | **8,541 µs** | **7,410 µs** | **895 µs** | **755** |

At `1K` context depth, 4-column round wall time drops by **`-3,015 µs` (`+36.3%` faster rounds)** with **120 fewer GPU dispatches per round**. Dense rows-walking projections sustain **762–798 GB/s** (`88–92%` of the 864 GB/s peak GDDR6 bandwidth at 1350 MHz MCLK).

### Lossless `W4+W12` Hybrid Verification (`MAX_COLS = 12`, Same 265 W Power Cap)

Extending the decode window to 12 columns (`MAX_COLS = 12`) with zero-spill `uvec2` packed-f16 / RDNA 3 `v_pk_fma_f16` dense kernels, zero-LDS `gdn_delta_win_fast`, and batched MTP catch-up keeps `--spec 3 --margins 0.5,1,2` (W4) on regular MTP rounds while verifying up to 11 suffix-matched tokens in a single window (`--suffix auto`, 100% lossless 8/8 MoE, full 248,320-token LM head):

| Workload (`temperature=0`, `131072` ctx, 265 W) | Previous `W4` Fork (`50bd4eb`) | **Previous `W4+W12` (`a444932`)** | Delta | Parity |
| --- | ---: | ---: | ---: | --- |
| `code` (Python async rate limiter, thinking) | 296.7 tok/s | **335.3 tok/s** | **+13.0%** | 1-ULP FMA |
| `es_nt` (Spanish Linux internals, non-thinking) | 242.0 tok/s | **239.9 tok/s** | -0.9% | 1-ULP FMA |
| `edit_py_nt` (Python edit with suffix reuse) | 478.4 tok/s | **605.3 tok/s** | **+26.5%** | **Bit-exact** |
| `big_edit_nt` (large refactor with suffix reuse) | 478.0 tok/s | **639.1 tok/s** | **+33.7%** | **Bit-exact** |
| **9-task mixed suite mean (`265 W`)** | 367.9 tok/s | **398.4 tok/s** | **+8.3%** | Full 8/8 MoE, 248K vocab |

### Latest Lossless Serving & IQ3 Prefill Release (265 W Power Cap)

#### 1. Narrow-Grid `s256x4`, `--spec-adaptive`, Prefill Tail Trim & Token-ID Delimiters (`a444932 → 1bea08e`, 3-Run Median A/B)

Measured on Linux (Mesa RADV, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `engram-Q8_0` PLE shard, `Q8_0` KV cache, `--rx7900xt --spec 3 --margins 0.5,1,2 --spec-adaptive --suffix auto --draft-vocab q4x-pl --prefill f16`, `ATTN_SPARSE_WG=256` gated to `cols <= 4`, `AMD_ENGINE_CKPT_EVERY=4096`, 3-run median per workload, max junction `84 °C`):

| Workload | Previous `a444932` (Decode / Prefill) | **Release `1bea08e` (Decode / Prefill)** | Decode Delta | Prefill Delta | Parity (SHA-256) |
| --- | ---: | ---: | ---: | ---: | --- |
| `code` (77 tok prompt, thinking) | 312.1 / 924.0 tok/s | **313.1 / 1,089.6 tok/s** | +0.3% | **+17.9%** | **Bit-exact** |
| `es` (59 tok prompt, Spanish thinking) | 278.3 / 903.9 tok/s | **284.1 / 977.4 tok/s** | **+2.1%** | **+8.1%** | **Bit-exact** |
| `tech` (65 tok prompt, SPSC ring buffer) | 290.2 / 990.8 tok/s | **295.5 / 999.1 tok/s** | **+1.8%** | +0.8% | **Bit-exact** |
| `refactor` (317 tok prompt, thinking) | 329.1 / 2,465.4 tok/s | **331.9 / 2,516.8 tok/s** | **+0.9%** | +2.1% | **Bit-exact** |
| `es_t06` (48 tok prompt, `temp=0.6`, `seed=42`) | 252.3 / 725.0 tok/s | **257.1 / 795.5 tok/s** | **+1.9%** | **+9.7%** | **Bit-exact** |
| `code_nt` (81 tok prompt, non-thinking) | 390.8 / 956.1 tok/s | **394.4 / 1,111.9 tok/s** | **+0.9%** | **+16.3%** | **Bit-exact** |
| `refactor_nt` (320 tok prompt, non-thinking) | 485.1 / 2,505.7 tok/s | **488.9 / 2,520.4 tok/s** | **+0.8%** | +0.6% | **Bit-exact** |
| `edit_py_nt` (357 tok prompt, suffix edit) | 614.9 / 2,549.7 tok/s | **618.0 / 2,652.7 tok/s** | +0.5% | **+4.0%** | **Bit-exact** |
| `big_edit_nt` (528 tok prompt, suffix edit) | 652.6 / 2,958.2 tok/s | **653.8 / 3,069.1 tok/s** | +0.2% | **+3.7%** | **Bit-exact** |
| `tail_pf` (628 tok unaligned tail prefill) | 349.7 / 3,380.2 tok/s | **351.2 / 3,432.9 tok/s** | +0.4% | +1.6% | **Bit-exact** |
| `long_8k` (11,120 tok prompt, cold prefill*) | 337.1 / 4,207.1 tok/s | **336.9 / 4,300.6 tok/s** | -0.1% | **+2.2%** | **Bit-exact** |
| **9-task mixed suite mean (`265 W`)** | 400.6 tok/s | **404.1 tok/s** | **+0.9%** | — | **11 / 11 exact** |
| **7 pure-generation mean (`gen7`)** | 334.0 tok/s | **337.9 tok/s** | **+1.2%** | — | **Bit-exact** |
| **2 suffix-edit mean (`edit2`)** | 633.7 tok/s | **635.9 tok/s** | **+0.3%** | — | **Bit-exact** |

*\*`long_8k` cold prefill measured in isolated cold-session A/B (`2,643.2 ms → 2,585.7 ms`); decode measured across 3-run median (`337.1` vs. `336.9 tok/s`).*

#### 2. Fused `IQ3_XXS`/`IQ3_S` Prefill GEMM, Align-2 `WAHEAD` & Zero-Alloc PLE (Warm 2-Run A/B vs. `1bea08e`, 265 W)

Fusing `gate + up + SwiGLU` into single-pass WMMA kernels (`gemm_expgu_iq3_xxs`, `gemm_expgu_iq3_s`), replacing 40 byte loads with 3 align-2 vector loads + `WAHEAD=1` (`PF_EXP_WAHEAD=1`, `PF_EXP_AHEAD=2`, `192 VGPRs`, `0 spills`, `32,768 B LDS`), and eliminating per-head PLE heap allocations delivers consistent prefill gains across every prompt length:

| Configuration | Short/Med Prefill (`59–628` tok) | `med_2k` (`2,081` tok) | `long_8k` (`11,120` tok) | `long_20k` (`22,561` tok) | 8-Task Decode Mean | Parity vs. `1bea08e` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Previous `1bea08e` baseline | +0.0% | 3,958.5 tok/s (`525.7 ms`) | 4,270.3 tok/s (`2,604 ms`) | 4,221.9 tok/s (`5,344 ms`) | 384.2 tok/s | Reference |
| Align-2 + `WAHEAD=1` + zero-alloc PLE (`PF_EXP_GU=0`) | **+3.2%** | 4,014.5 tok/s (`+1.4%`) | 4,322.3 tok/s (`+1.2%`) | 4,273.8 tok/s (`+1.2%`) | 380.9 tok/s | **8 / 8 SHA-256 bit-exact** |
| **Current default (`gemm_expgu_iq3_*` + `AHEAD=2` + `WAHEAD=1`)** | **+4.3%** | **4,074.2 tok/s (`+2.9%`, -15 ms)** | **4,402.9 tok/s (`+3.1%`, -79 ms)** | **4,349.9 tok/s (`+3.0%`, -157 ms)** | **388.8 tok/s (`+1.2%`)** | F13 1-ULP f16 *(matches upstream `IQ4_XS`)* |

**Live 128K multi-turn serving validation** (`qwen4-huihui-swift-iq3-xxs`, `--ctx 131072`, RAM-streamed `--mmproj`, `265 W` cap): `39` consecutive requests scaling all the way to **`128,188` context tokens** (`97.8%` of 128K) processed **`3,585,268` prefill tokens at `4,095 tok/s` sustained** (`4,075 tok/s` live during a `122,953`-token re-prefill at `264 W` and `87 °C` junction), **`340.8 tok/s`** sustained global decode mean across `15,098` generated tokens, **`62.7%`** adaptive MTP acceptance, `18.38 / 19.98 GiB` VRAM usage, and **`0` failures**.

---

## Key Technical Optimizations for Radeon RX 7900 XT (84 CUs)

### 1. 84-CU Exact Wave-Fit Scheduling (`RPG`)
Upstream kernel grid parameters were tuned for the 96-CU RX 7900 XTX (`192 WGs = 2 × 96`). On an 84-CU RX 7900 XT, those shapes leave partial tail waves (`192 = 2 × 84 + 24`, idling 60 CUs during the third wave). All dense rows-walking grids are aligned to multiples of 84 CUs for multi-column verification windows while capping `NCOL == 1` (draft/step) to preserve latency hiding:

| Shape | Kernel | Default Grid (96-CU) | RX 7900 XT Grid (84-CU) | Measured Delta |
| --- | --- | --- | --- | --- |
| `Q5_K`, `K=2048`, `12,288` rows | `mvd_q5_k` | `RPG=64` (192 WGs, 2.29 waves) | `RPG=76` (162 WGs ≤ 2×84) | `892 → 734 µs` (`-158 µs`) |
| `IQ4_XS` / `Q4_K`, `K=2048`, `8,192` rows | `mvd_iq4_xs`, `mvd_q4_k` | `RPG=16` (512 WGs, 6.10 waves) | `RPG=52` (158 WGs ≤ 2×84) | `-151 µs` combined |
| `Q5_K`/`Q4_K`/`IQ4_XS`/`Q6_K`, `K=4096`, `2,048` rows | `mvd_*` | `RPG=16` (128 WGs, 1.52 waves) | `RPG=14` (147 WGs ≤ 2×84) | Eliminates 44-WG tail |
| `Q6_K` LM Head, `K=2048`, `248,320` rows | `mvd_q6_k` | `RPG=16` | `RPG=64` (`cols > 1`), `16` (`cols == 1`) | `-21 µs` |
| Shared `sh_down` (`Q8_0`, `K=512`, `2,048` rows) | `mvd_q8_0_512` | `RPG=24` (86 WGs) | `RPG=26` (79 WGs + 4 route = 83 ≤ 84) | 1-wave Step-2 overlap |

### 2. Routed MoE IQ2/IQ3 Kernels (`mvr_iq*_2048_gu`, `mvr_iq*_512_fast`)
- **Packed `f16×4` LDS lattice LUT + `uvec2` sign-mask XOR (`v_fma_mix_f32`)**: Integer lattice grid values (`0..255`) are exact in IEEE-754 binary16. Pre-unpacking `iq_lds` to `uvec2` (`f16×4`) and XORing against a 128-byte packed sign-mask table (`iq_sign16_lds[16]`) prior to `unpackHalf2x16` enables RADV/ACO to emit fused hardware **`v_fma_mix_f32`**, eliminating all 256 `v_cvt_f32_ubyte` instructions and reducing shader instruction count by **`-645` instructions** (`3,511 → 2,866`, `120 VGPRs`, 12 waves/SIMD, 0 spills) for **`-308 µs`** across routed experts.
- **Multi-column expert deduplication**: Wave-ballot slot deduplication (`AMD_ENGINE_MVR_IQ_DEDUP=1`) decodes shared experts once across columns in a verify window.
- **Wide align-2 loads + same-row `gate+up` overlap**: `U32V2A2` / `U32A2` loads reduce IQ load instructions by 44–60%; `OVERLAP_GU=2` issues `gate` and `up` loads back-to-back on the same row without increasing VGPR allocation.

### 3. Rows-Walking Dense Mat-Vec Kernels (`mvd_*`)
- Added dedicated rows-walking kernels keeping activations in registers across `RPG` rows with `precise` accumulation (bit-identical across `NCOL = 1..4`):
  - `kernels/mvd_q6_k.comp` (`K=2048` LM Head + draft shortlist, `K=4096` `ssm_out`)
  - `kernels/mvd_q4_k.comp` (`K=2048`, `K=4096`, plus MTP `eh_proj`)
  - `kernels/mvd_iq4_xs.comp` (`K=2048`, `K=4096`, `KV[16]` codebook in LDS)
  - `kernels/mvd_q5_k.comp` extended to `K=4096`
  - `kernels/mvd_bf16.comp` (`K=2048`: `ssm_beta_alpha`, `attn_k/v`, `indexer q/k_proj` — reads BF16 weights once instead of 4× per window)

### 4. Hyper-Connection Mixer Kernels (`hc_down_q8_0_fast`, `hc_up_q8_0_fast`)
- **`kernels/hc_down_q8_0_fast.comp`**: Align-2 `U32V4A2` block loads eliminate odd-block shift/OR stitching; computing activations before streaming rows with early row-0 overlap drops register pressure from **`256 → 192` VGPRs** (**`5 → 8` waves/SIMD, `+60%` occupancy, 0 spills**), cutting untimed window GPU time by `-117 µs`.
- **`kernels/hc_up_q8_0_fast.comp`**: 4-byte-aligned `W32V4` weight loads and 2-pass scheduling (`HC_UP_PASSES=2`, `64 WGs` = 1 full wave on 84 CUs, half as many `lo` LDS loads).

### 5. MoE Shared Expert, Routing & Combine (`mvd_q8_0_gu`, `mvd_q8_0_512`, `moe_route_fast`, `moe_combine_fast`)
- **`kernels/mvd_q8_0_gu.comp`** (`MVD_Q8_GU_RPG=8`, 64 WGs): Fuses shared `sh_gate + sh_up + swiglu` with align-2 loads and gate/up overlap (`-80` dispatches).
- **`kernels/mvd_q8_0_512.comp`**: Overlaps shared `sh_down` (`79` WGs) concurrently with 4-WG `moe_route_fast` in Step 2.
- **`kernels/moe_route_fast.comp`**: Wave32 per-wave top-8 extraction + online-rescaled softmax in **1 workgroup barrier** (down from 37), with fused `sh_gate_inp` (`1×2048` F32) eliminating **40 `mv_f32` dispatches**.
- **`kernels/moe_combine_fast.comp`**: 128-bit `vec4` loads/stores in 64 workgroups (1 wave on 84 CUs).

### 6. GDN Delta Rule, Sparse Attention, `W12` Zero-Spill Dense Kernels & Batched MTP
- **`MAX_COLS = 12` zero-spill `uvec2` / `v_pk_fma_f16` dense & mixer kernels (`mvd_*`, `hc_up_*`, `hc_down_*`, `mvr_*`)**: Packing per-column activations into `uvec2` (`packHalf2x16` / `unpackFloat2x16`) and using native RDNA 3 `v_pk_fma_f16` eliminates ACO VGPR spills across `NCOL = 1..12` (0 spills up to 12 columns), enabling 11-token lossless suffix verification windows (`+31 MiB` scratch) without penalizing 1..4-column MTP rounds.
- **`kernels/gdn_delta_win_fast.comp`**: `[8, 32, 1]` = 256 WGs (3.05 waves on 84 CUs) + zero-LDS L1/L2 streaming across 1..12 columns (avoids the 18.4 KB LDS occupancy drop at `W8`/`W12`, `-218 µs` at `W8`, `-177 µs` at `W12`).
- **`kernels/attn_sparse.comp`**: 128-bit `W32V4` Phase-1 key/scale loads + 64-bit `W32V2` Phase-3 value loads + `ATTN_SPARSE_AHEAD=4` (`-40 µs` at 1K, `-44 µs` at 16K), plus `s256x4` Q8 sparse decode (`ATTN_SPARSE_WG=256`, 8 waves = 4 wave-pairs × 2 Q-heads, auto-enabled by `--rx7900xt` and gated in `crates/engine/src/attn/sparse.rs` to narrow decode grids `cols <= 4` while keeping `WG=64` for wide `cols >= 5` suffix verify, F16, and prefill to avoid 4× redundant K/V reads once 84 CUs are saturated).
- **Batched MTP Catch-Up & Draft**: When `n_catch >= 2` accepted columns catch up into `blk.40` (MTP), `mtp_in`, `eh_proj`, `hc_attn`, and `attn_append` execute in a single batched multi-column pass (`Batch::cols`) rather than sequential 1-column dispatches, paired with fused `kernels/mvr_q4_k_2048_gu.comp`.

### 7. Adaptive Speculation, Prefill Acceleration, Zero-Alloc PLE & Token-ID Delimiters
- **Fused `IQ3_XXS`/`IQ3_S` prefill expert GEMMs (`gemm_expgu_iq3_xxs.comp`, `gemm_expgu_iq3_s.comp`) + align-2 `WAHEAD` (`w16_iq3_xxs.glsl`, `w16_iq3_s.glsl`)**: Fuses routed `gate + up + SwiGLU` into a single WMMA pass (eliminating 40 GEMMs, 40 `swiglu_pack16` dispatches, and ~2.56 GiB of intermediate VRAM traffic per 2,048-token chunk), replaces 40 byte loads per 64-weight tile with 3 align-2 vector loads (`W16`/`W64A2`/`W128A2`), and enables `PF_EXP_AHEAD=2` + `PF_EXP_WAHEAD=1` in `--rx7900xt` (`192 VGPRs`, `0 spills`, `32,768 B LDS`). Set `PF_EXP_GU=0` for strict non-fused bit-identity (`8 / 8` SHA-256 verified).
- **Zero-allocation PLE lookups + opt-in row cache (`crates/model/src/ple.rs`, `crates/engine/src/spec/generate.rs`)**: `View::dequant_rows_into` and `ple::embedding_into` eliminate 16 per-head `Vec<f32>` heap allocations per token across parallel prefill (`par_chunks_exact_mut`) and decode rounds. An optional lock-free thread-local direct-mapped cache (`AMD_ENGINE_PLE_CACHE=1`, off by default) is available for 16 GB RAM hosts where the PLE table faults from SSD.
- **Online EMA adaptive draft depth (`--spec-adaptive` / `AMD_ENGINE_SPEC_ADAPTIVE=1`)**: Tracks per-position acceptance via an exponential moving average (`crates/engine/src/spec/adaptive.rs`), cutting low-acceptance draft positions and periodically probing to recover when text predictability rises (100% lossless; reduces rounds on harder reasoning/non-English prompts by 2–4% while preserving exact outputs).
- **Prefill padded-expert trim (`routed_tokens`)**: Trims MoE routing, SwiGLU, and routed expert work on padding tokens in partial prefill tail chunks (`crates/engine/src/decode/prefill/{layout,moe,run}.rs`), accelerating short/unaligned prompt prefill by `+3.7%` to `+17.9%`.
- **Configurable checkpoint interval (`AMD_ENGINE_CKPT_EVERY` / `CKPT_EVERY`)**: Allows tuning the prompt checkpoint interval (default `2048`; setting `4096` cuts 11K-token prefill latency by `-58 ms` / `+2.2%`).
- **Token-ID structural chat delimiters**: `crates/server/src/text.rs` and `text/markers.rs` only treat authentic protocol token IDs as `</think>` and `<tool_call>` boundaries during streaming, leaving quoted or literal tags inside generated code/text intact.

### 8. Runtime Stability
- Ported upstream Issue #13 matvec router parity fix.
- Added `N_VOCAB` bounds guards in `generate.rs` and `api.rs` and per-request session/decoder recovery in `engine_worker.rs` so malformed or out-of-range states recover cleanly instead of terminating the worker thread.

---

## Numerical Verification

Every optimization was validated against the CPU f64 reference implementation and full multi-token step-vs-window parity:

| Test Suite | Scope | Result |
| --- | --- | --- |
| `verify_sc117_kernels` | All `mv_*`, `mvr_*`, `mvd_*`, `dq_*+gemm` kernels vs. CPU dequantize | **`failures=0`** |
| `hc::hc_vs_reference` | 711 mixer+combine cases (9 tokens × 79 mixers) | **PASS** (worst rel-L2 `1.2e-7` – `4.9e-7`) |
| `moe::moe_vs_reference` | 614 MoE cases (40 trunk + MTP layers) | **PASS** (100% expert IDs equal, rel-L2 `4.9e-7`) |
| `gdn::gdn_vs_reference` | 30 GDN layers × 19 tokens | **PASS** (worst rel-L2 `1.8e-6`) |
| `mtp::mtp_vs_reference` | 43 catch-up positions + chained drafts | **PASS** (43/43 greedy equal, rel-L2 `4.0e-5`) |
| `window::window_vs_steps` | 2,400 tokens, 1,423 windows, 3,633 columns vs. plain step decoding | **PASS (`0 / 2,400` differing positions — 100% bit-exact)** |
| Workspace CPU & HTTP tests | 37 engine (`spec::adaptive::*`, `tail_sort_fits_dense_scratch`), 16 server lib, 22 scripted HTTP (`literal_tags_in_generated_tokens`, `tool_call_inside_a_round`, `images`), 11 crate tests | **PASS (`86 / 86`, 0 GPU required)** |
| End-to-end A/B parity | 11 workloads vs. `a444932` (`1bea08e`) + 8 prefill/decode workloads vs. `1bea08e` (`PF_EXP_GU=0`) | **PASS (`11 / 11` & `8 / 8` SHA-256 bit-exact)** |

---

## Requirements

| Component | Requirement |
| --- | --- |
| **GPU** | AMD Radeon RX 7900 XT (20 GB VRAM, Navi 31, 84 CUs) — also supports RX 7900 XTX (24 GB) |
| **OS / Driver** | Linux with Mesa RADV providing `VK_KHR_cooperative_matrix` and `VK_EXT_memory_budget` |
| **Build Tools** | Rust toolchain (`rust-toolchain.toml`), Vulkan loader, `glslangValidator` ≥ 16.6 |
| **RAM** | ≥ 32 GB recommended (the 11.5 GB PLE lookup table stays in host RAM; use `LimitMEMLOCK=infinity` / `ulimit -l unlimited` to lock it) |
| **Model** | Qwen4-35B-A3B `qwen4exp` GGUF (`IQ3_XXS` SC117 / ISTA GSQ-RCO ~15.5 GB fits comfortably in 20 GB VRAM up to 131K–262K Q8 KV context) + `engram-Q8_0` PLE shard |

---

## Quick Start

### 1. Build

```sh
git clone https://github.com/zubenelakrab/AMD-RX7900XT-Qwen4-Engine.git
cd AMD-RX7900XT-Qwen4-Engine
cargo build --release -p server -p cli
```

### 2. Inspect Model Compatibility (No GPU Required)

```sh
AMD_ENGINE_MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
AMD_ENGINE_PLE=/path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
target/release/amd-engine info
```

### 3. Run the Server

When an **AMD Radeon RX 7900 XT** is detected on RADV, the 84-CU kernel preset activates automatically (`amd-engine: RX 7900 XT (84-CU Navi 31) kernel preset active`). Use `--rx7900xt` to force it or `--no-rx7900xt` / `AMD_ENGINE_RX7900XT=0` to disable it. Any explicit environment variable overrides the preset default.

```sh
AMD_ENGINE_MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
AMD_ENGINE_PLE=/path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
AMD_ENGINE_CKPT_EVERY=4096 \
target/release/amd-engine-server \
  --host 127.0.0.1 --port 8090 \
  --ctx 131072 --kv q8 \
  --spec 3 --margins 0.5,1,2 --spec-adaptive \
  --suffix auto --draft-vocab q4x-pl --prefill f16
```

Key environment variables (all overrideable):
- `ATTN_SPARSE_WG=256` — auto-enabled by `--rx7900xt` for narrow decode grids (`cols <= 4`); set `64` to force 2-wave decode everywhere.
- `PF_EXP_AHEAD=2` / `PF_EXP_WAHEAD=1` — auto-enabled by `--rx7900xt` for prefill expert GEMM pipelining (`PF_EXP_GU=0` disables fused `gate+up+SwiGLU`).
- `AMD_ENGINE_SPEC_ADAPTIVE=1` — equivalent to `--spec-adaptive`.
- `AMD_ENGINE_CKPT_EVERY=4096` (alias `CKPT_EVERY`) — prompt checkpoint interval in tokens (default `2048`).
- `AMD_ENGINE_PLE_CACHE=1` — opt-in thread-local direct-mapped PLE row cache for low-RAM hosts (default off).
- `AMD_ENGINE_PREFIX_CACHE_MB=8192` — host-RAM L2 prefix cache budget in MiB (`0` = off).

To enable vision (`image_url`) on 20 GB VRAM without consuming extra VRAM at 131K context, add `--mmproj /path/to/Qwen4-35B-A3B-mmproj-BF16.gguf --vision-reserve 9999` (keeps the 849 MiB vision weights in host RAM and streams them only when encoding an image).

### 4. Query the OpenAI-Compatible API

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Write a thread-safe LRU cache in Python."}],
    "max_tokens": 512,
    "temperature": 0
  }'
```

Endpoints: `/v1/chat/completions` (streaming, reasoning, tool calls), `/v1/models`, `/tokenize`, `/apply-template`, `/metrics`, `/health`. Bind to `127.0.0.1` (no built-in authentication).

---

## Verification & Profiling Commands

Run on a free GPU (no games or other VRAM-heavy processes active):

```sh
# Unit & scripted HTTP tests (no GPU)
cargo test --workspace --lib
AMD_ENGINE_MODEL=/path/to/model.gguf AMD_ENGINE_PLE=/path/to/engram.gguf_file \
  cargo test -p server --test http

# SC117 kernel numerical verification
cargo run --release -p engine --example verify_sc117_kernels

# CPU f64 reference and bit-exact window-vs-step tests
cargo test --release -p engine --test hc hc_vs_reference -- --ignored --nocapture
cargo test --release -p engine --test moe moe_vs_reference -- --ignored --nocapture
cargo test --release -p engine --test gdn gdn_vs_reference -- --ignored --nocapture
cargo test --release -p engine --test mtp mtp_vs_reference -- --ignored --nocapture
cargo test --release -p engine --test window window_vs_steps -- --ignored --nocapture

# Per-round kernel profiler (1K and 16K context)
cargo run --release -p engine --example round_profile -- --depths 1000,16000 --rounds 24 --reps 16 --ctx 65536
```

---

## Repository Layout

| Path | Description |
| --- | --- |
| `crates/gpu` | Vulkan 1.3 compute layer (BDA push constants, arenas, pre-recorded command buffers, RADV device selection) |
| `kernels/` | Hand-written GLSL compute shaders compiled to SPIR-V at build time |
| `crates/engine` | Decode, prefill, sparse attention, GDN, MoE, hyper-connections, MTP speculation, KV cache |
| `crates/server` | OpenAI-compatible HTTP server, streaming SSE, tool-call parser, RX 7900 XT preset loader |
| `crates/cli` | `amd-engine` model inspection and CLI tool |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | GGUF loader, architecture configuration, tokenizer, chat template, block quantizers |
| `crates/reference` | CPU f64 reference implementation used to verify GPU kernels |
| `tools/shaderstats.sh` | Offline RADV/ACO Navi 31 register/occupancy/spill analyzer (`RADV_FORCE_FAMILY=navi31`) |

---

## License & Credits

MIT License (see `LICENSE` and `THIRD-PARTY-NOTICES.md`).

- Upstream engine architecture, baseline RDNA 3 kernels, prefill padded-expert trim, and token-ID chat delimiters: [Maggus407/AMD-Engine](https://github.com/Maggus407/AMD-Engine)
- SC117 `IQ2`/`IQ3` quantization and untiered VRAM support: [jarojarojaro-jaro/7900-xtx](https://github.com/jarojarojaro-jaro/7900-xtx)
- Online EMA adaptive speculative depth controller (`--spec-adaptive`): [sxiii/MAD-Engine](https://github.com/sxiii/MAD-Engine)
- Configurable prompt checkpoint interval (`AMD_ENGINE_CKPT_EVERY`): [arjeousski/AMD-XTX-Qwen4-Engine](https://github.com/arjeousski/AMD-XTX-Qwen4-Engine)
- Opt-in in-RAM PLE row cache concept (`AMD_ENGINE_PLE_CACHE`): [FeliksMaks/Qwen4-Vulkan-AMD](https://github.com/FeliksMaks/Qwen4-Vulkan-AMD)
- Quantization block formats and reference routines derived from `llama.cpp` (MIT).
