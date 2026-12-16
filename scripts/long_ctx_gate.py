#!/usr/bin/env python3
"""
Long-Context (32K & 64K inside 128K ctx) Prefill + Cached Incremental + Multi-Turn Decode Gate.

Compares Production (Phase 1 MTP) vs Phase 2 v2 (DFlash2 WMMA prefill + coupled linear EV +
zero-overhead hybrid DFlash2<->MTP router) under exact 128K serving flags:
  - Cold 32K prefill TPS, TTFT, and decode TPS
  - Cached incremental turn (+~250 tokens @ 32K ctx, cache_prompt=true): TTFT, incr prefill TPS, decode TPS
  - Cold 64K prefill TPS, TTFT, and decode TPS
  - Cached incremental turn (+~250 tokens @ 64K ctx, cache_prompt=true): TTFT, incr prefill TPS, decode TPS
  - Multi-turn agentic cache_prompt=true decode at 32K/64K with both deterministic (t=0) and stochastic (t=0.7) sampling
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def read_gpu_telemetry() -> Dict[str, Any]:
    out: Dict[str, Any] = {"junction_c": None, "vram_mib": None}
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
        dev = card / "device"
        vu = dev / "mem_info_vram_used"
        if not vu.exists():
            continue
        try:
            out["vram_mib"] = round(int(vu.read_text().strip()) / (1024 * 1024), 1)
        except Exception:
            pass
        for hw in (dev / "hwmon").glob("hwmon*"):
            for i in range(1, 5):
                lbl, inp = hw / f"temp{i}_label", hw / f"temp{i}_input"
                if lbl.exists() and inp.exists() and "junction" in lbl.read_text().strip().lower():
                    out["junction_c"] = round(int(inp.read_text().strip()) / 1000.0, 1)
        break
    return out


class Server:
    def __init__(self, binary: str, model: str, ple: str, port: int, extra: List[str], env_ovr: Dict[str, str]):
        self.binary = binary
        self.model = model
        self.ple = ple
        self.port = port
        self.extra = extra
        self.env_ovr = env_ovr
        self.proc: Any = None

    def start(self) -> None:
        env = os.environ.copy()
        env["AMD_ENGINE_MODEL"] = self.model
        env["AMD_ENGINE_PLE"] = self.ple
        env["AMD_ENGINE_SSE_FIRST_FLUSH"] = "1"
        env["AMD_ENGINE_PREFIX_CACHE_MB"] = "8192"
        env["ATTN_SPARSE_WG"] = "256"
        env["AMD_ENGINE_CKPT_EVERY"] = "4096"
        env.update(self.env_ovr)
        cmd = [
            self.binary,
            "--rx7900xt",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx", "131072",
            "--kv", "q8",
            "--prefill", "f16",
            *self.extra,
        ]
        self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early with {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.3)
        raise RuntimeError("server startup timeout")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None


def make_audit_doc(approx_tokens: int, seed_offset: int = 0) -> str:
    """Generates realistic Spanish/English web-security & code audit logs of ~approx_tokens."""
    blocks = []
    # ~48 tokens per block
    n_blocks = max(10, approx_tokens // 48)
    for i in range(n_blocks):
        idx = i + seed_offset
        if idx == n_blocks // 2:
            blocks.append(
                f"[AUDIT-{idx:05d}] CRITICAL FINDING: endpoint /api/v2/export?token=RX7900XT_KEY_4291 "
                f"returns X-Debug-Build: phase2-wmma-ok without CSRF check; HTTP 200 latency=14.2ms."
            )
        else:
            blocks.append(
                f"[LOG-{idx:05d}] host=app-prod-{(idx % 7)+1}.internal status={200 if idx % 5 else 403} "
                f"path=/service/v{(idx % 3)+1}/item/{idx*17 % 997} worker={idx % 16} "
                f"lat_ms={(idx * 13 % 85) + 4}.{idx % 10} bytes={(idx * 521 % 9000) + 120} "
                f"nota='revisión de cabeceras CSP/HSTS y validación de sesión en nodo {idx % 12}'."
            )
    return "\n".join(blocks)


def stream_chat(
    port: int,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    cache_prompt: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "cache_prompt": cache_prompt,
    }
    if temperature > 0:
        payload["top_p"] = 0.9
        payload["presence_penalty"] = 0.3
        payload["frequency_penalty"] = 0.1
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    content_parts: List[str] = []
    reason_parts: List[str] = []
    timings: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if "timings" in ev and isinstance(ev["timings"], dict):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                if (c or rc) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                if rc:
                    reason_parts.append(rc)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_wall = max(t_end - (t_first or t0), 1e-6)
    pred_n = int(timings.get("predicted_n") or 0)
    wall_tps = pred_n / gen_wall if pred_n > 0 else 0.0
    srv_tps = float(timings.get("predicted_per_second") or 0.0)
    gap_pct = abs(wall_tps - srv_tps) / max(srv_tps, 1e-6) * 100.0 if srv_tps > 0 else 0.0
    return {
        "prompt_n": int(timings.get("prompt_n") or 0),
        "cache_n": int(timings.get("cache_n") or 0),
        "prompt_tps": round(float(timings.get("prompt_per_second") or 0.0), 1),
        "pred_n": pred_n,
        "wall_tps": round(wall_tps, 1),
        "srv_tps": round(srv_tps, 1),
        "gap_pct": round(gap_pct, 2),
        "ttft_s": round(ttft, 3),
        "df_r": int(timings.get("dflash2_rounds") or 0),
        "df_a": int(timings.get("dflash2_accepted") or 0),
        "draft_n": int(timings.get("draft_n") or 0),
        "draft_acc": int(timings.get("draft_n_accepted") or 0),
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
        "gpu": read_gpu_telemetry(),
    }


def run_suite(port: int, temp: float, doc32: str, doc64: str) -> Dict[str, Any]:
    # Warmup tiny turn
    stream_chat(port, [{"role": "user", "content": "Di ok."}], 16, 0.0, False)

    out: Dict[str, Any] = {}
    # 1. Cold 32K prefill + decode
    m32 = [
        {"role": "system", "content": "Eres un auditor técnico conciso en español. Responde con precisión."},
        {"role": "user", "content": f"Analiza estos logs y resume el hallazgo crítico exacto (endpoint y token):\n\n{doc32}"},
    ]
    r32_cold = stream_chat(port, m32, 320, temp, True, seed=42)
    out["32k_cold"] = r32_cold

    # 2. Cached Turn 2 (+~250 tokens incremental tool output @ 32K)
    m32_t2 = m32 + [
        {"role": "assistant", "content": r32_cold["content"] or "Hallazgo revisado."},
        {
            "role": "user",
            "content": (
                "Resultado de curl -i contra /api/v2/export?token=RX7900XT_KEY_4291:\n"
                "HTTP/1.1 200 OK\nX-Debug-Build: phase2-wmma-ok\nSet-Cookie: sid=demo; Path=/\n"
                "Access-Control-Allow-Origin: *\n"
                "Propón 3 mitigaciones concretas en Nginx/backend y un parche corto en Python."
            ),
        },
    ]
    r32_inc1 = stream_chat(port, m32_t2, 360, temp, True, seed=43)
    out["32k_inc1"] = r32_inc1

    # 3. Cached Turn 3 (+~200 tokens incremental @ ~33K) — tests steady-state router decision
    m32_t3 = m32_t2 + [
        {"role": "assistant", "content": r32_inc1["content"] or "Mitigaciones aplicadas."},
        {
            "role": "user",
            "content": "Añade ahora las pruebas unitarias pytest para verificar que sin token CSRF válido responde 403 y con origen no autorizado bloquea CORS.",
        },
    ]
    r32_inc2 = stream_chat(port, m32_t3, 360, temp, True, seed=44)
    out["32k_inc2"] = r32_inc2

    # 4. Cold 64K prefill + decode
    m64 = [
        {"role": "system", "content": "Eres un auditor técnico conciso en español. Responde con precisión."},
        {"role": "user", "content": f"Revisa este registro largo de producción y extrae el hallazgo CRITICAL exacto con recomendaciones:\n\n{doc64}"},
    ]
    r64_cold = stream_chat(port, m64, 320, temp, True, seed=45)
    out["64k_cold"] = r64_cold

    # 5. Cached Turn 2 (+~250 tokens incremental @ 64K)
    m64_t2 = m64 + [
        {"role": "assistant", "content": r64_cold["content"] or "Hallazgo crítico extraído."},
        {
            "role": "user",
            "content": (
                "Confirmado el endpoint /api/v2/export en producción. Genera un informe ejecutivo "
                "en español (impacto, severidad CVSS estimada y plan de remediación en 4 pasos)."
            ),
        },
    ]
    r64_inc = stream_chat(port, m64_t2, 360, temp, True, seed=46)
    out["64k_inc"] = r64_inc
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--prod-bin", default="/home/zubenelakrab/.local/bin/amd-engine-server-rx7900xt")
    ap.add_argument("--cand-bin", default="/home/zubenelakrab/Repositories/Lab/amd-xt-qwen4-lab/target-lab/release/amd-engine-server")
    ap.add_argument("--ple", default="/home/zubenelakrab/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    ap.add_argument("--dflash2", default="/home/zubenelakrab/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")
    ap.add_argument("--tag", default="long_ctx_gate")
    ap.add_argument("--configs", default="prod,cand_hybrid")
    ap.add_argument("--out-dir", default="/home/zubenelakrab/Repositories/Lab/amd-xt-qwen4-lab/bench/results")
    args = ap.parse_args()

    doc32 = make_audit_doc(31000, seed_offset=0)
    doc64 = make_audit_doc(62000, seed_offset=50000)

    configs = {
        "prod": (
            args.prod_bin,
            ["--spec", "4", "--margins", "0.5,1,2,3.5", "--spec-adaptive", "--suffix", "auto", "--draft-bridge", "--shortlist", "40960"],
            {"AMD_ENGINE_DRAFT_VOCAB": "q4x-pl"},
        ),
        "cand_hybrid": (
            args.cand_bin,
            ["--spec", "7", "--dflash2", args.dflash2, "--suffix", "auto", "--draft-bridge", "--shortlist", "40960"],
            {"AMD_ENGINE_DRAFT_VOCAB": "bpe-code"},
        ),
        "cand_pure_df2": (
            args.cand_bin,
            ["--spec", "7", "--dflash2", args.dflash2, "--suffix", "auto", "--draft-bridge", "--shortlist", "40960"],
            {"AMD_ENGINE_DRAFT_VOCAB": "bpe-code", "AMD_ENGINE_DFLASH2_HYBRID": "0"},
        ),
    }
    selected = [k.strip() for k in args.configs.split(",") if k.strip()]
    schedule = list(selected) + (["prod"] if "prod" in selected and len(selected) > 1 else [])
    runs: Dict[str, List[Dict[str, Any]]] = {k: [] for k in selected}

    print(f"=== Long-Context 32K/64K Gate ({Path(args.model).name}, temp={args.temp}) ===", flush=True)
    for i, k in enumerate(schedule):
        b, ex, ev = configs[k]
        port = 18910 + i
        print(f"\n--- Stage {i+1}/{len(schedule)}: {k} (port {port}) ---", flush=True)
        srv = Server(b, args.model, args.ple, port, ex, ev)
        try:
            srv.start()
            res = run_suite(port, args.temp, doc32, doc64)
            runs[k].append(res)
            for tk, v in res.items():
                needle_ok = ("4291" in v["content"] or "4291" in v["reasoning"]) if "cold" in tk else True
                print(
                    f"  {tk:<10} pt={v['prompt_n']:>5} cache={v['cache_n']:>5} pf={v['prompt_tps']:>6.1f} t/s "
                    f"ttft={v['ttft_s']:>5.2f}s dec={v['wall_tps']:>5.1f} t/s (srv={v['srv_tps']:>5.1f}, gap={v['gap_pct']:.1f}%) "
                    f"df={v['df_r']}/{v['df_a']} acc={v['draft_acc']}/{v['draft_n']} needle={needle_ok} gpu={v['gpu']}",
                    flush=True,
                )
        finally:
            srv.stop()

    def avg_key(k: str, task: str, field: str) -> float:
        vals = [r[task][field] for r in runs[k]]
        return sum(vals) / len(vals)

    lines = [
        f"# Long-Context 32K/64K Gate (`{args.tag}`)",
        f"- Timestamp: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- Model: `{Path(args.model).name}` (ctx=131072, temp={args.temp})",
        f"- Schedule: `{' -> '.join(schedule)}`",
        "",
    ]
    tasks = ["32k_cold", "32k_inc1", "32k_inc2", "64k_cold", "64k_inc"]
    for cand_k in [k for k in selected if k != "prod"]:
        lines.append(f"## `{cand_k}` vs `prod` (A/B/A)")
        lines.append("")
        lines.append("| Step | Prompt | Cache | Prod PF t/s | Cand PF t/s | PF Delta | Prod TTFT | Cand TTFT | Prod Dec t/s | Cand Dec t/s | Dec Delta | DF2 R/Acc |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tk in tasks:
            pp = avg_key("prod", tk, "prompt_tps")
            cp = avg_key(cand_k, tk, "prompt_tps")
            pt = avg_key("prod", tk, "ttft_s")
            ct = avg_key(cand_k, tk, "ttft_s")
            pd = avg_key("prod", tk, "wall_tps")
            cd = avg_key(cand_k, tk, "wall_tps")
            pfd = (cp / pp - 1.0) * 100.0 if pp > 0 else 0.0
            dd = (cd / pd - 1.0) * 100.0 if pd > 0 else 0.0
            c0 = runs[cand_k][0][tk]
            lines.append(
                f"| `{tk}` | {c0['prompt_n']} | {c0['cache_n']} | {pp:.1f} | {cp:.1f} | {pfd:+.1f}% | "
                f"{pt:.2f}s | {ct:.2f}s | {pd:.1f} | {cd:.1f} | {dd:+.1f}% | {c0['df_r']}/{c0['df_a']} |"
            )
        lines.append("")

    md = "\n".join(lines)
    print("\n" + md, flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    p_md = out_dir / f"{args.tag}_{ts}.md"
    p_md.write_text(md, encoding="utf-8")
    (out_dir / f"{args.tag}_{ts}.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    print(f"Saved report to {p_md}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
