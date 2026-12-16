# AMD-RX7900XT-Qwen4-Engine

<img width="1154" height="504" alt="image" src="https://github.com/user-attachments/assets/0aeac092-4fee-4149-8fff-6b5c261bd55e" />


A single-model Vulkan compute inference engine for **Qwen4-35B-A3B** (architecture `qwen4exp`, GGUF `IQ3_XXS` / `IQ2`–`IQ3` SC117 & `UD-IQ4_XS` quantizations) tuned specifically for the **AMD Radeon RX 7900 XT** (Navi 31, **84 Compute Units**, 20 GB GDDR6, 320-bit memory bus) on Linux with Mesa RADV.

Fork of [Maggus407/AMD-Engine](https://github.com/Maggus407/AMD-Engine) incorporating the SC117 `IQ2`/`IQ3` kernel support from [jarojarojaro-jaro/7900-xtx](https://github.com/jarojarojaro-jaro/7900-xtx), extended with 84-CU RDNA 3 compute kernels, wave-aligned workgroup scheduling, hardware `v_fma_mix_f32` dequantization, lossless `W4+W12` hybrid verification, narrow-grid `s256x4` sparse decode, online EMA adaptive draft depth (`--spec-adaptive` with general `MarginsNA` and cost-aware `W4→W5` cliff gating), lossless `DraftBridge` MTP-to-suffix bridging (`--draft-bridge`, `arXiv:2612.23924`), fused `IQ3`/`IQ2` prefill expert GEMMs (`gemm_expgu_iq3_*`, `gemm_expgu_iq2_*`, covering 98.3% of `IQ3_XXS` routed experts), align-2 `WAHEAD` prefetching, zero-allocation PLE lookups, a native Vulkan **`DFlash2` parallel block-diffusion drafter** (`--dflash2`, 7 parallel drafts in `0.95 ms`) with wide-K zero-spill kernels, WMMA GEMM prefill/restore injection, coupled linear context-aware EV stopping, zero-overhead hybrid `DFlash2 ↔ MTP4` routing, multilingual+code 40K shortlist (`--draft-vocab bpe-code`), and automatic RX 7900 XT preset detection.

---

## Performance Summary (Radeon RX 7900 XT, 84 CUs, 20 GB VRAM)

### Milestone Comparison (RX 7900 XT, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, 128K `Q8_0` KV)

| Stage / Milestone | Key Lossless Additions | Decode (Gen / 9-Mean / Suffix Edits) | Prefill (Short / 11K / 22K) | Output Parity |
| --- | --- | --- | --- | --- |
| Upstream SC117 baseline | Stock 96-CU grids, W4 verify, unfused experts | ~235–288 tok/s | ~2,600–3,800 tok/s | Reference |
| **84-CU `W4` Fork** (`50bd4eb`) | 84-CU exact wave-fit `RPG`, `v_fma_mix_f32` MoE, `hc_*_fast`, `mvd_*` | 297 / 367.9 / 478 tok/s *(265 W)* | ~920 / ~4,200 tok/s | 100% bit-exact (`0/2,400`) |
| **`W4+W12` Hybrid** (`a444932`) | `MAX_COLS=12` zero-spill `v_pk_fma_f16`, zero-LDS GDN, batched MTP | 334.0 / 400.6 / 633.7 tok/s *(265 W)* | 924 / 4,207 tok/s | Bit-exact suffix, 1-ULP FMA |
| **Serving Suite** (`1bea08e`) | `s256x4` (`cols≤4`), `--spec-adaptive`, `routed_tokens`, `CKPT=4096`, token-ID markers | **337.9 / 404.1 / 635.9 tok/s** *(265 W)* | 1,090 / 4,270 / 4,222 tok/s | **11 / 11 SHA-256 bit-exact** |
| **Fused `IQ3` Prefill** (`675dacc`) | `gemm_expgu_iq3_{xxs,s}` (63% experts), align-2 `WAHEAD=1`, `AHEAD=2`, zero-alloc PLE | **340.8 tok/s live (≤128K)** / 646 tok/s edits | 1,151 / 4,409 / 4,356 tok/s | 8/8 bit-exact (`PF_EXP_GU=0`), F13 1-ULP |
| **Fused `IQ3 + IQ2` Prefill** (`c8d02f8`) | + `gemm_expgu_iq2_{s,xs,xxs}` & align-2 `WAHEAD` (**98.3% routed experts**, `0 spills`) | 315.7 / 393.7 / 509.3 tok/s *(13-task A/B/A)* | **1,173 / 4,499** *(pk 4,505)* **/ 4,435 tok/s** | **8/8 bit-exact (`PF_EXP_GU=0`)**, F13 1-ULP |
| **`DraftBridge` + Cost-Aware `Spec4`** (`4b3c38a`) | + `--draft-bridge` (`arXiv:2612.23924`, prompt-anchored gap), `MarginsNA`, `W4→W5` cliff guard | 318.9 / 401.6 / 525.4 tok/s *(+2.01% geomean, +7.6% JSON, +6.4% edits)* | 4,162–4,499 tok/s | **13/13 Intel PASS**, exact on `W≤4`, F16-pack on `W5..W12` |
| **Current: `DFlash2` Hybrid + WMMA Prefill** (`fedb07c`) | + `--dflash2` (13 `wave32` shaders, `0.95 ms` / 7 drafts), `mvd_q{4,6}_k_wide`, WMMA prefill/restore, coupled linear EV, hybrid `DFlash2 ↔ MTP4` router, `bpe-code` 40K shortlist | **322.3 / 407.8 / 536.8 tok/s** *(+2.41% vs `4b3c38a`, +4.47% vs `c8d02f8`; math +25.9%, live 94.6K–124.3K **319.7 tok/s**)* | **4,316–4,499 tok/s** *(46K `4,404`, 92K `4,316`)* | **13/13 Intel PASS**, **9/13 SHA-256 Exact**, lossless verification |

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

### Latest Lossless Serving & Full `IQ3 + IQ2` Prefill Release (265 W Power Cap)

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

#### 2. Fused `IQ3 + IQ2` Prefill Expert GEMMs (98.3% of `IQ3_XXS` Experts), Align-2 `WAHEAD` & Zero-Alloc PLE (Warm 2-Run A/B, 265 W)

Inside `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, the 120 routed-expert tensors consist of `66 IQ3_S`, `10 IQ3_XXS`, `22 IQ2_S`, `11 IQ2_XXS`, `9 IQ2_XS`, `3 Q4_K`, and `2 IQ1_M`. Fusing `gate + up + SwiGLU` across all five `IQ3`/`IQ2` formats (`gemm_expgu_iq3_{xxs,s}`, `gemm_expgu_iq2_{s,xs,xxs}` — covering **118 / 120 = 98.3%** of routed experts), replacing `28–40` byte loads per tile with `2–5` align-2 vector loads + `WAHEAD=1` / `PF_EXP_AHEAD=2` (`192 VGPRs`, `0 spills`, `32,768 B LDS` on every kernel), and eliminating per-head PLE heap allocations accelerates prefill across every prompt length:

| Workload | `1bea08e` (Unfused IQ) | `675dacc` (`IQ3` Fused, 63%) | **Current (`IQ3 + IQ2` Fused, 98.3%)** | Step Delta (`vs. 675dacc`) | Cumulative Delta (`vs. 1bea08e`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `code` (77 tok, thinking) | 1,094.4 tok/s (`70.4 ms`) | 1,150.9 tok/s (`66.9 ms`) | **1,173.2 tok/s** (`65.6 ms`) | **+1.9%** | **+7.2%** |
| `es` (59 tok, Spanish thinking) | 996.0 tok/s (`59.2 ms`) | 1,027.7 tok/s (`57.4 ms`) | **1,047.7 tok/s** (`56.3 ms`) | **+1.9%** | **+5.2%** |
| `refactor` (317 tok, thinking) | 2,531.7 tok/s (`125.2 ms`) | 2,629.0 tok/s (`120.6 ms`) | **2,648.9 tok/s** (`119.7 ms`) | +0.8% | **+4.6%** |
| `big_edit_nt` (528 tok, suffix edit) | 3,069.2 tok/s (`172.0 ms`) | 3,189.0 tok/s (`165.6 ms`) | **3,262.1 tok/s** (`161.9 ms`) | **+2.3%** | **+6.3%** |
| `tail_pf` (628 tok, unaligned tail) | 3,432.7 tok/s (`182.9 ms`) | 3,550.4 tok/s (`176.9 ms`) | **3,628.5 tok/s** (`173.1 ms`) | **+2.2%** | **+5.7%** |
| `med_2k` (2,081 tok, 1 full chunk) | 3,958.5 tok/s (`525.7 ms`) | 4,071.5 tok/s (`511.1 ms`) | **4,148.1 tok/s** (`501.7 ms`) | **+1.9%** | **+4.8%** (`-24.0 ms`) |
| `long_8k` (11,120 tok, 5.4 chunks) | 4,270.3 tok/s (`2,604 ms`) | 4,409.2 tok/s (`2,522 ms`) | **4,499.0 tok/s** *(peak 4,504.8, `2,472 ms`)* | **+2.0%** | **+5.4%** (`-132.4 ms`) |
| `long_20k` (22,561 tok, 10.8 chunks) | 4,221.9 tok/s (`5,344 ms`) | 4,356.1 tok/s (`5,179 ms`) | **4,435.4 tok/s** (`5,087 ms`) | **+1.8%** | **+5.1%** (`-257.1 ms`) |

- **Bit-exact non-fused verification (`PF_EXP_GU=0`)**: Align-2 `w16_iq3_*` and `w16_iq2_*` with `WAHEAD=1` / `PF_EXP_AHEAD=2` + zero-alloc PLE matched **8 / 8 SHA-256 bit-exact** against both `1bea08e` and `675dacc`. With fused `gemm_expgu_*` enabled (default), parity matches upstream F13 1-ULP f16 rounding (same as `gemm_expgu_iq4_xs`), max junction `87 °C` at `265 W`.
- **Live 128K multi-turn serving validation** (`qwen4-huihui-swift-iq3-xxs`, `--ctx 131072`, RAM-streamed `--mmproj`, `265 W` cap): `77` consecutive requests on `675dacc` scaling up to **`128,188` context tokens** (`97.8%` of 128K) processed **`3.59M+` prefill tokens at `4,095 tok/s` sustained** (`340.8 tok/s` global decode mean, `62.7%` adaptive MTP acceptance, `87 °C` junction at `264 W`, `0` failures), and live validation on the `IQ3 + IQ2` build reached **`4,193 tok/s`** effective prefill across `18` requests with `0` failures and `18.47 / 19.98 GiB` VRAM.

#### 3. `DraftBridge` MTP-to-Suffix Bridging & Cost-Aware Adaptive `Spec4` (`scripts/phase_gate_bench.py`, Interleaved A/B/A, 265 W)

Measured in hot-PLE-cache interleaved A/B/A (`prod#1 → candidate → prod#2`, `13/13` baseline SHA-256 repeatability, max client-vs-server HTTP wall-clock gap `0.48%`, max junction `82 °C`, `18.17 GiB` VRAM) comparing `--spec 3 --margins 0.5,1,2 --spec-adaptive --suffix auto` (`202c2d4`) against `--spec 4 --margins 0.5,1,2,3.5 --spec-adaptive --suffix auto --draft-bridge`:

| Task | Category | Tokens | Baseline (`202c2d4`) | **Current (`DraftBridge + Spec4`)** | Delta | Functional Gate | Parity | Bridge (R / Extra Acc) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `json_extract_bridge` | edit/bridge | 341 | 405.8 tok/s | **436.7 tok/s** | **+7.6%** | PASS (`JSON 6/6`) | **SHA-256 Exact** | 11 / +18 |
| `code_edit_bridge` | edit/bridge | 459 | 511.6 tok/s | **544.2 tok/s** | **+6.4%** | PASS (`AST+exec`, `216.0`) | **SHA-256 Exact** | 11 / +52 |
| `math_think` | pure gen | 418 | 400.1 tok/s | **422.9 tok/s** | **+5.7%** | PASS (`6678.8`) | `W5+` FP16-tie | 3 / +0 |
| `code_algo` | pure gen | 538 | 377.6 tok/s | **394.4 tok/s** | **+4.4%** | PASS (`AST+exec`) | `W5+` FP16-tie | 8 / +19 |
| `code_refactor_bridge` | edit/bridge | 372 | 521.2 tok/s | **538.9 tok/s** | **+3.4%** | PASS (`Rust ok`) | **SHA-256 Exact** | 6 / +23 |
| `multi_turn_edit` | edit/bridge | 374 | 541.9 tok/s | **551.7 tok/s** | **+1.8%** | PASS (`AST+timeout_ms`) | **SHA-256 Exact** | 2 / +4 |
| `repeat_trap` | pure gen | 377 | 330.8 tok/s | **332.5 tok/s** | **+0.5%** | PASS (`1..15, max6=2`) | `W5+` FP16-tie | 1 / +0 |
| `long_ctx_8k` | edit/bridge | 197 | 502.8 tok/s | **504.5 tok/s** | **+0.3%** | PASS (`8K needle+fn`) | **SHA-256 Exact** | 3 / +10 |
| `tool_call_bridge` | edit/bridge | 618 | 591.8 tok/s | 590.3 tok/s | -0.3% | PASS (`tool_call ok`) | **SHA-256 Exact** | 6 / +46 |
| `stoch_t06` (`t=0.6`) | pure gen | 340 | 281.8 tok/s | 280.9 tok/s | -0.3% | PASS (`dup=0.0`) | **SHA-256 Exact** | 0 / +0 |
| `prose_novel` | pure gen | 360 | 246.6 tok/s | 245.5 tok/s | -0.4% | PASS (`dup=0.0`) | **SHA-256 Exact** | 0 / +0 |
| `logic_think` | pure gen | 234 | 335.4 tok/s | 333.4 tok/s | -0.6% | PASS (`4/4 pairings`) | `W5+` FP16-tie | 0 / +0 |
| `es_tech` | pure gen | 360 | 268.3 tok/s | 263.4 tok/s | -1.8% | PASS (`230w, dup=0.0`) | `W5+` FP16-tie | 1 / +0 |
| **Pure Generation Geomean (7 tasks)** | — | — | 315.7 tok/s | **318.9 tok/s** | **+1.03%** | **7 / 7 PASS** | — | — |
| **Edit / Bridge / Extract Geomean (6 tasks)** | — | — | 509.3 tok/s | **525.4 tok/s** | **+3.17%** | **6 / 6 PASS** | **6 / 6 Exact** | — |
| **Overall 13-Task Geomean** | — | — | 393.7 tok/s | **401.6 tok/s** | **+2.01%** | **13 / 13 PASS** | — | **52 / +172** |

- **Live agentic validation** (`qwen4-huihui-swift-iq3-xxs`, 42-minute multi-turn tool-calling session up to `51,876` context tokens): `34` consecutive requests, `0` failures, **`13,920` predicted tokens at `292.5 tok/s` sustained** (peaking at **`325.3 tok/s` / `3.58 tok/round`** across 12 turns at 52K context, `91.3%` prefix cache hit rate, median round `8.24 ms`, `DraftBridge` averaging `+3.78` extra accepted tokens per bridged round).

#### 4. `DFlash2` Parallel Block-Diffusion Drafter, WMMA Prefill & Hybrid `DFlash2 ↔ MTP4` (`scripts/phase_gate_bench.py` & `scripts/long_ctx_gate.py`, Interleaved A/B/A, 265 W)

Measured in hot-PLE-cache interleaved A/B/A (`prod#1 → dflash2_v2_hybrid → prod#2`, max client-vs-server HTTP wall-clock gap `0.52%`, max junction `85 °C`, `18.29 GiB` VRAM at 128K ctx = `+288 MiB` for DFlash2 weights+rings+scratch) comparing Phase 1 Production (`4b3c38a`: `--spec 4 --margins 0.5,1,2,3.5 --spec-adaptive --suffix auto --draft-bridge --draft-vocab q4x-pl`) against Phase 2 (`fedb07c`: `--spec 7 --dflash2 Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf --suffix auto --draft-bridge --draft-vocab bpe-code`):

| Task | Category | Tokens | Phase 1 (`4b3c38a`) | **Phase 2 (`DFlash2 Hybrid`)** | Delta | tok/rnd | Functional Gate | Parity | DF2 (R / Acc) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `math_think` | pure gen | 418 | 416.9 tok/s | **525.0 tok/s** | **+25.9%** | 6.33 | PASS (`6678.8`) | **SHA-256 Exact** | 66 / 351 |
| `multi_turn_edit` | edit/bridge | 374 | 549.5 tok/s | **610.3 tok/s** | **+11.1%** | 9.84 | PASS (`AST+timeout_ms`) | **SHA-256 Exact** | 17 / 117 |
| `json_extract_bridge` | edit/bridge | 341 | 432.9 tok/s | **479.0 tok/s** | **+10.7%** | 6.96 | PASS (`JSON 6/6`) | **SHA-256 Exact** | 38 / 259 |
| `logic_think` | pure gen | 234 | 329.1 tok/s | **356.8 tok/s** | **+8.4%** | 3.34 | PASS (`4/4 pairings`) | **SHA-256 Exact** | 70 / 164 |
| `code_refactor_bridge` | edit/bridge | 372 | 538.4 tok/s | **567.5 tok/s** | **+5.4%** | 9.54 | PASS (`Rust ok`) | **SHA-256 Exact** | 12 / 75 |
| `code_algo` | pure gen | 458 | 392.9 tok/s | **405.8 tok/s** | **+3.3%** | 4.63 | PASS (`AST+exec`) | `W5+` FP16-tie | 95 / 345 |
| `code_edit_bridge` | edit/bridge | 459 | 542.7 tok/s | 539.5 tok/s | -0.6% | 9.18 | PASS (`AST+exec`, `216.0`) | **SHA-256 Exact** | 18 / 106 |
| `stoch_t06` (`t=0.6`) | pure gen | 340 | 277.5 tok/s | 273.9 tok/s | -1.3% | 2.14 | PASS (`dup=0.0`) | **SHA-256 Exact** | 0 / 0 *(MTP4)* |
| `es_tech` | pure gen | 360 | 260.2 tok/s | 252.2 tok/s | -3.1% | 2.03 | PASS (`dup=0.0`) | `W5+` FP16-tie | 176 / 183 |
| `long_ctx_8k` | edit/bridge | 197 | 500.6 tok/s | 479.6 tok/s | -4.2% | 6.35 | PASS (`8K needle+fn`) | **SHA-256 Exact** | 19 / 47 |
| `tool_call_bridge` | edit/bridge | 618 | 586.6 tok/s | 557.6 tok/s | -4.9% | 8.96 | PASS (`tool_call ok`) | **SHA-256 Exact** | 23 / 68 |
| `prose_novel` | pure gen | 360 | 242.9 tok/s | 226.2 tok/s | -6.9% | 1.76 | PASS (`dup=0.0`) | `W5+` FP16-tie | 205 / 155 |
| `repeat_trap` | pure gen | 370 | 328.6 tok/s | 303.8 tok/s | -7.5% | 2.72 | PASS (`1..15`) | `W5+` FP16-tie | 135 / 231 |
| **Pure Generation Geomean (7 tasks)** | — | — | 315.4 tok/s | **322.3 tok/s** | **+2.16%** | — | **7 / 7 PASS** | — | — |
| **Edit / Bridge / Extract Geomean (6 tasks)** | — | — | 522.8 tok/s | **536.8 tok/s** | **+2.69%** | — | **6 / 6 PASS** | **6 / 6 Exact** | — |
| **Overall 13-Task Geomean** | — | — | 398.3 tok/s | **407.8 tok/s** | **+2.41%** | **4.13** | **13 / 13 PASS** | **9 / 13 Exact** | **874 / 2,101** |

- **Cross-model validation (`Qwen4-35B-A3B-ISTA-GSQ-RCO-IQ3_XXS`, 13-task A/B/A)**: Overall geomean `391.2 → 400.4 tok/s` (**`+2.37%`**; Pure Gen `+1.87%`, Edit/Bridge `+2.96%`; `math_think` **`+19.7%`**, `logic_think` **`+13.6%`**, `json_extract_bridge` **`+11.0%`**, `multi_turn_edit` **`+7.8%`**, `code_refactor_bridge` **`+5.9%`**, `code_algo` **`+4.4%`**, `es_tech` **`-0.1%`**, max client-server gap `0.41%`, max junction `83 °C`).
- **Long-context 46K/92K A/B/A prefill & decode (`scripts/long_ctx_gate.py`, `--ctx 131072`, `Huihui-Swift-IQ3_XXS`, `temp=0.7`)**: WMMA GEMM tail-only DFlash2 prefill preserves full cold prefill throughput (`4,403.8` vs. `4,428.7 tok/s` at 46K, `4,315.6` vs. `4,327.8 tok/s` at 92K, within `0.3–0.6%`), while the hybrid `DFlash2 ↔ MTP4` router eliminates the `-10%` to `-17.6%` stochastic/fine-tune regression of ungated DFlash2 (`46K` cached incremental **`+4.0%`** decode / **`+24.7%`** prefill, `92K` cold **`+0.6%`** decode, `0.07–0.11 s` cached TTFT).
- **Live 128K multi-turn serving validation** (`Huihui-Swift-IQ3_XXS`, `--ctx 131072`, 68 consecutive requests scaling from `88.9K` up to **`124,269` context tokens**, `94.6K` mean depth): `0` failures, **`23,085` predicted tokens at `319.7 tok/s` sustained** (`3.64 tok/round`, `56.5%` acceptance, `98.1%` prefix cache hit rate across `6.31M` cached tokens, `0.12–0.13 s` cached TTFT at `89K–114K`, `18.4 / 20.0 GiB` VRAM, `55 °C` idle / `85 °C` peak). Also fits **`IQ3_S · 64K`** with DFlash2 active (`18.4 / 20.0 GiB` VRAM, `1.6 GiB` free).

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
- **Fused `IQ3`/`IQ2` prefill expert GEMMs (`gemm_expgu_iq3_{xxs,s}.comp`, `gemm_expgu_iq2_{s,xs,xxs}.comp`) + align-2 `WAHEAD` (`w16_iq3_*.glsl`, `w16_iq2_*.glsl`)**: Fuses routed `gate + up + SwiGLU` into a single WMMA pass across **118 / 120 (98.3%)** of the routed expert tensors in `IQ3_XXS` (eliminating separate `gate`/`up` GEMMs, `swiglu_pack16` dispatches, and ~2.56 GiB of intermediate VRAM traffic per 2,048-token chunk), replaces `28–40` byte loads per 64-weight tile with `2–5` align-2 vector loads (`W16`/`W64A2`/`W128A2`), and enables `PF_EXP_AHEAD=2` + `PF_EXP_WAHEAD=1` in `--rx7900xt` (`192 VGPRs`, `0 spills`, `32,768 B LDS` on every kernel). Set `PF_EXP_GU=0` for strict non-fused bit-identity (`8 / 8` SHA-256 verified).
- **Zero-allocation PLE lookups + opt-in row cache (`crates/model/src/ple.rs`, `crates/engine/src/spec/generate.rs`)**: `View::dequant_rows_into` and `ple::embedding_into` eliminate 16 per-head `Vec<f32>` heap allocations per token across parallel prefill (`par_chunks_exact_mut`) and decode rounds. An optional lock-free thread-local direct-mapped cache (`AMD_ENGINE_PLE_CACHE=1`, off by default) is available for 16 GB RAM hosts where the PLE table faults from SSD.
- **Online EMA adaptive draft depth (`--spec-adaptive` / `AMD_ENGINE_SPEC_ADAPTIVE=1`) + `Depth::MarginsNA` + cost-aware `W4→W5` cliff guard**: Tracks per-position acceptance via an exponential moving average (`crates/engine/src/spec/adaptive.rs`, `depth.rs`), extending `--spec-adaptive` to arbitrary `--spec N --margins ...` (`N = 2..11`). For draft positions past the RX 7900 XT `W4` (`s256x4` + `attn_score_win`) hardware cliff (`k >= 3`), the controller starts capped at `W4` and unlocks `spec=4` only when unconditional average confirmed drafts per MTP round reach `>= 1.90` (`CLIFF_LO = 0.45`), preserving exact FP32 `W4` speed on hard prose while accelerating code, JSON, math, and edits.
- **`DraftBridge` MTP-to-suffix bridging (`--draft-bridge` / `AMD_ENGINE_DRAFT_BRIDGE=1`, `arXiv:2612.23924`)**: Read-only `SuffixIndex::propose_bridged` (`crates/engine/src/spec/suffix.rs`, `generate.rs`) queries the suffix index over `[committed_seq + mtp_drafts]` without mutating the index with unverified tokens, extending confident MTP drafts into the remaining `W12` verification columns (`min_k = [None, 8, 6]`, `min_ext = 3`, 2-round reject cooldown, and prompt-anchored 1–2 token post-edit gap bridging `e < prompt_len`, `pre_k >= 4`). Reports `suffix_rounds`, `suffix_accepted`, `bridge_rounds`, and `bridge_accepted` in `/v1/chat/completions` `timings`.
- **Prefill padded-expert trim (`routed_tokens`)**: Trims MoE routing, SwiGLU, and routed expert work on padding tokens in partial prefill tail chunks (`crates/engine/src/decode/prefill/{layout,moe,run}.rs`), accelerating short/unaligned prompt prefill by `+3.7%` to `+17.9%`.
- **Configurable checkpoint interval (`AMD_ENGINE_CKPT_EVERY` / `CKPT_EVERY`)**: Allows tuning the prompt checkpoint interval (default `2048`; setting `4096` cuts 11K-token prefill latency by `-58 ms` / `+2.2%`).
- **Token-ID structural chat delimiters**: `crates/server/src/text.rs` and `text/markers.rs` only treat authentic protocol token IDs as `</think>` and `<tool_call>` boundaries during streaming, leaving quoted or literal tags inside generated code/text intact.

### 8. `DFlash2` Parallel Block-Diffusion Drafter, Wide-K Kernels & Hybrid `DFlash2 ↔ MTP4` Routing
- **Native Vulkan `DFlash2` drafter (`crates/engine/src/dflash2.rs`, 13 `wave32` compute shaders `kernels/df_*.comp`)**: Loads `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` directly (`288 MiB` total VRAM: `218.8 MiB` weights, `18.6 MiB` F16 context/KV rings, `50.7 MiB` scratch), hooks target `hc_mixed` at trunk layers `[20, 24, 28, 32, 36]`, and executes the 5-layer dynamic-convolution + split-K (`NSPLITS=8`) sliding-window (`2048`) GQA drafter + shared target LM head (shortlist-aware duplicate-free Top-16 via `ctrl[18] = active_vocab`) + low-rank (`rank=256`) sequential path selector over Q4_K codebooks in a single cached fused `inject + propose` command buffer (**`0.95 ms`** total GPU time for 7 parallel drafts). Gracefully falls back to `Depth::SERVING_MTP4` on `OutOfBudget`.
- **Wide-K zero-spill dense mat-vec kernels (`kernels/mvd_q4_k_wide.comp`, `kernels/mvd_q6_k_wide.comp`) + 84-CU small-row saturation**: Eliminates `mv_q4_k_mc` register spills at `NCOL = 8` for `K = 6144` (`WG=192`) and `K = 10240` (`WG=320`) with `rpg = 16`, cutting DFlash2 `ffn_down + fc` latency by **`6.5×`** (`577.5 → 89.0 µs`), paired with 84-CU small-row RPG saturation (`rows < 4096`), exact 2-wave `rows == 6144` (`rpg = 76`), and parallel 5-layer `kv_store` (`2` barriers instead of `10`, `25.1 → 10.5 µs`).
- **Zero-extra-VRAM WMMA GEMM prefill & checkpoint restore (`record_inject_prefill_gemm`, `rebuild_from_ctx_gemm`)**: Reuses idle `Prefill` scratch (`wbig` + `fam`) via RDNA 3 WMMA `Gemm` inside the prefill command buffer (~`30×` faster than slice mat-vecs) and skips feature capture/injection completely on intermediate prefill chunks outside the pinned prefix and final `2048`-token window, keeping 46K–92K prefill at full `4,316–4,404 tok/s`.
- **Context-aware coupled linear EV stopping (`DflashEvState` in `crates/engine/src/spec/session.rs`)**: Models verify latency as `verify_ms(k) = base_ms + slope_ms * k` initialized from context depth `pos0` (`0K..128K`), updated online via coupled normalized LMS across all depths simultaneously (`vms < 65 ms` guard), and combined with temperature-scaled per-position unbiased optional-stopping confidence calibration persisted across session turns.
- **Zero-overhead 4-regime hybrid `DFlash2 ↔ MTP4` router (`DflashRouter`, `Depth::SERVING_MTP4`)**: Keeps native MTP synchronized during prefill/prompt checkpoints (`checkpoint_at_mtp`, `end_mtp` tracking) while running pure zero-catchup DFlash2 on deterministic short/medium contexts and routing deep (`>= 16K`) or stochastic (`temp >= 0.35`) turns to Phase 1 adaptive `MTP4` (dropping pending DFlash2 captures for zero overhead), with online per-regime EWMA throughput probing across multi-turn sessions.
- **Built-in multilingual + code 40,960-token draft shortlist (`data/draft_vocab_bpe_code.u32`, `--draft-vocab bpe-code`)**: Combines all 276 Qwen4 control tokens (`>= 248044`), the top 32K multilingual BPE vocabulary (`0..32768`), and high-frequency code/technical tokens up to exact 40,960 IDs (0 extra VRAM, 0 extra latency vs. `q4x-pl`).

### 9. Runtime Stability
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
| Workspace CPU & HTTP tests | 44 engine (`dflash2::*`, `spec::session::dflash_*`, `spec::draft_vocab_tests::bpe_code_*`, `spec::adaptive::*`, `spec::suffix::bridged_*`, `spec::depth::*`, `tail_sort_fits_dense_scratch`), 16 server lib, 1 CLI args, 22 scripted HTTP, 11 crate tests | **PASS (`94 / 94`, 0 GPU required)** |
| Release gate A/B/A suite (`scripts/phase_gate_bench.py`) | 13 diverse tasks (code/edits/refactor/JSON/math/logic/Spanish/prose/anti-repeat/multi-turn/8K needle/tool-call/t=0.6), interleaved `prod#1 → cand → prod#2` | **PASS (`13 / 13` functional checks, `9 / 13` SHA-256 exact, `+2.41%` SC117 / `+2.37%` ISTA geomean, max `0.52%` client-server TPS gap)** |
| Long-context 46K/92K A/B/A gate (`scripts/long_ctx_gate.py`) | Cold 46K/92K prefill + cached incremental turns + stochastic (`t=0.7`) decode at `--ctx 131072` (`Huihui-Swift-IQ3_XXS`) | **PASS (`4,404 / 4,316 tok/s` prefill, `+4.0%` 46K incr / `+0.6%` 92K decode, `0.07–0.11 s` cached TTFT)** |
| End-to-end A/B parity | 11 workloads vs. `a444932` (`1bea08e`) + 8 prefill/decode workloads for `IQ3` & `IQ2` align-2/`WAHEAD` (`PF_EXP_GU=0`) | **PASS (`11 / 11` & `8 / 8` SHA-256 bit-exact)** |
| Offline RADV/ACO `shaderstats` | All 10 fused & non-fused `IQ3`/`IQ2` prefill GEMM kernels (`RADV_FORCE_FAMILY=navi31`, `AHEAD=2`, `WAHEAD=1`) | **PASS (`192 VGPRs`, `0 spills`, `32,768 B LDS`)** |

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
  --spec 7 --dflash2 /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --suffix auto --draft-bridge --draft-vocab bpe-code --shortlist 40960 --prefill f16
```

Without `--dflash2` (or if DFlash2 is skipped due to VRAM budget), use the Phase 1 native MTP4 flags (`--spec 4 --margins 0.5,1,2,3.5 --spec-adaptive`).

Key environment variables (all overrideable):
- `ATTN_SPARSE_WG=256` — auto-enabled by `--rx7900xt` for narrow decode grids (`cols <= 4`); set `64` to force 2-wave decode everywhere.
- `PF_EXP_AHEAD=2` / `PF_EXP_WAHEAD=1` — auto-enabled by `--rx7900xt` for prefill expert GEMM pipelining (`PF_EXP_GU=0` disables fused `gate+up+SwiGLU`).
- `AMD_ENGINE_DFLASH2=/path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` — equivalent to `--dflash2`.
- `AMD_ENGINE_DFLASH2_HYBRID=1` — enable zero-overhead 4-regime hybrid `DFlash2 ↔ MTP4` routing (default on; set `0` for pure DFlash2; tune regime thresholds with `AMD_ENGINE_DFLASH2_DEEP_CTX=16384` and `AMD_ENGINE_DFLASH2_MAX_TEMP=0.35`).
- `AMD_ENGINE_DFLASH2_CONF_MODE=ev` — coupled linear EV verify-depth stopping (default when `--dflash2` is active; set `none` to disable gating or `cum` with `--dflash2-min-conf`).
- `AMD_ENGINE_DRAFT_VOCAB=bpe-code` — built-in 40,960-token multilingual+code shortlist (`q4x-pl`, `bpe-code`, or path to a custom `.u32` / newline token-ID file).
- `AMD_ENGINE_SPEC_ADAPTIVE=1` — equivalent to `--spec-adaptive`.
- `AMD_ENGINE_DRAFT_BRIDGE=1` — equivalent to `--draft-bridge` (`AMD_ENGINE_BRIDGE_MIN_K`, `AMD_ENGINE_BRIDGE_MIN_EXT`, `AMD_ENGINE_BRIDGE_GAP` allow ablation tuning).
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

# Reusable interleaved A/B/A release gates (13-task intelligence + 46K/92K long-context prefill/decode)
python3 scripts/phase_gate_bench.py --model /path/to/model.gguf --configs prod,dflash2_v2_hybrid
python3 scripts/long_ctx_gate.py --model /path/to/model.gguf --temp 0.7 --configs prod,cand_hybrid
```

---

## Repository Layout

| Path | Description |
| --- | --- |
| `crates/gpu` | Vulkan 1.3 compute layer (BDA push constants, arenas, pre-recorded command buffers, RADV device selection) |
| `kernels/` | Hand-written GLSL compute shaders compiled to SPIR-V at build time (including 13 `df_*.comp` and `mvd_q{4,6}_k_wide.comp`) |
| `crates/engine` | Decode, prefill, sparse attention, GDN, MoE, hyper-connections, MTP & `DFlash2` hybrid speculation, KV cache |
| `crates/server` | OpenAI-compatible HTTP server, streaming SSE, tool-call parser, RX 7900 XT preset loader |
| `crates/cli` | `amd-engine` model inspection and CLI tool |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | GGUF loader, architecture configuration, tokenizer, chat template, block quantizers |
| `crates/reference` | CPU f64 reference implementation used to verify GPU kernels |
| `data/` | Built-in 40,960-token draft shortlists (`draft_vocab_q4x_pl.u32`, `draft_vocab_bpe_code.u32`) |
| `scripts/` | Interleaved A/B/A verification gates (`phase_gate_bench.py`, `long_ctx_gate.py`) |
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
