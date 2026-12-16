#!/usr/bin/env python3
"""
Reusable Release Verification Gate for AMD-RX7900XT-Qwen4-Engine.

Verifies any candidate build / speculation configuration against Production using:
  1. Strict SHA-256 bit-exact output parity (11 deterministic t=0 tasks + 1 seeded t=0.6 task)
  2. Automated intelligence & anti-degradation checks (Python AST/exec, Rust syntax, JSON schema,
     exact math & logic answers, 8K needle retrieval, repetition-loop detection)
  3. Interleaved A/B/A real HTTP client wall-clock streaming TPS (anti-false-TPS audit comparing
     client SSE wall-clock tok/s against server timings.predicted_per_second)
  4. Thermal & VRAM safety telemetry (RX 7900 XT junction temp + VRAM usage)
"""

import argparse
import ast
import collections
import datetime
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# GPU Telemetry (Linux amdgpu sysfs)
# ---------------------------------------------------------------------------

def read_gpu_telemetry() -> Dict[str, Any]:
    out: Dict[str, Any] = {"junction_c": None, "edge_c": None, "vram_used_mib": None, "power_w": None}
    drm = Path("/sys/class/drm")
    for card in sorted(drm.glob("card[0-9]")):
        dev = card / "device"
        vram_used = dev / "mem_info_vram_used"
        if not vram_used.exists():
            continue
        try:
            out["vram_used_mib"] = round(int(vram_used.read_text().strip()) / (1024 * 1024), 1)
        except Exception:
            pass
        for hw in (dev / "hwmon").glob("hwmon*"):
            for i in range(1, 5):
                lbl = hw / f"temp{i}_label"
                inp = hw / f"temp{i}_input"
                if lbl.exists() and inp.exists():
                    name = lbl.read_text().strip().lower()
                    val = round(int(inp.read_text().strip()) / 1000.0, 1)
                    if "junction" in name:
                        out["junction_c"] = val
                    elif "edge" in name:
                        out["edge_c"] = val
            pwr = hw / "power1_average"
            if pwr.exists():
                try:
                    out["power_w"] = round(int(pwr.read_text().strip()) / 1e6, 1)
                except Exception:
                    pass
        break
    return out


# ---------------------------------------------------------------------------
# Anti-Repetition & Intelligence Validators
# ---------------------------------------------------------------------------

def max_ngram_repeats(text: str, n: int = 6) -> Tuple[int, float]:
    words = re.findall(r"\S+", text)
    if len(words) < n * 2:
        return 1, 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = collections.Counter(grams)
    top_count = counts.most_common(1)[0][1]
    dup_ratio = 1.0 - (len(counts) / len(grams))
    return top_count, round(dup_ratio, 4)


def extract_code_block(text: str, lang: str = "") -> str:
    pat = rf"```{lang}\s*\n(.*?)```" if lang else r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```"
    m = re.search(pat, text, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def check_code_algo(text: str) -> Tuple[bool, str]:
    code = extract_code_block(text, "python")
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"python syntax error: {e}"
    ns: Dict[str, Any] = {}
    try:
        exec(compile(code, "<code_algo>", "exec"), ns, ns)
    except Exception as e:
        return False, f"python exec error: {e}"
    if "TokenBucketRateLimiter" not in ns:
        return False, "missing TokenBucketRateLimiter class"
    rep, ratio = max_ngram_repeats(text)
    if rep > 12 or ratio > 0.45:
        return False, f"repetition anomaly (max6={rep}, ratio={ratio})"
    return True, "AST+exec ok"


def check_code_edit_bridge(text: str) -> Tuple[bool, str]:
    code = extract_code_block(text, "python")
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"python syntax error: {e}"
    if "vat_rate" not in code:
        return False, "missing vat_rate"
    if "discount_pct" not in code:
        return False, "missing discount_pct"
    if "EUR" not in code:
        return False, "missing EUR currency"
    if "tax_rate" in code:
        return False, "stale tax_rate still present"
    ns: Dict[str, Any] = {}
    try:
        exec(compile(code, "<code_edit_bridge>", "exec"), ns, ns)
        cls = ns.get("InvoiceProcessor")
        if cls is None:
            return False, "missing InvoiceProcessor"
        proc = cls(vat_rate=0.20, currency="EUR")
        proc.add_item("GPU", 100.0, 2)
        total = proc.compute_total(discount_pct=10.0)
        # subtotal=200, after 10% discount=180, +20% VAT=216.0
        if abs(total - 216.0) > 1e-2:
            return False, f"wrong total={total}, expected 216.0"
    except Exception as e:
        return False, f"exec/test error: {e}"
    return True, "AST+exec+math(216.0) ok"


def check_code_refactor_bridge(text: str) -> Tuple[bool, str]:
    code = extract_code_block(text, "rust")
    if "struct CircularQueue" not in code:
        return False, "missing struct CircularQueue"
    if "pub fn capacity" not in code:
        return False, "missing pub fn capacity"
    if "Result<(), T>" not in code:
        return False, "missing Result<(), T>"
    if re.search(r"\bRingBuffer\b", code):
        return False, "stale RingBuffer identifier remains"
    if code.count("{") != code.count("}"):
        return False, "unbalanced Rust braces"
    return True, "Rust refactor symbols+braces ok"


def check_json_extract_bridge(text: str) -> Tuple[bool, str]:
    raw = extract_code_block(text, "json").strip()
    if not raw.startswith("{") and not raw.startswith("["):
        m = re.search(r"(\{.*\})", text, re.S)
        if m:
            raw = m.group(1)
    try:
        data = json.loads(raw)
    except Exception as e:
        return False, f"invalid JSON: {e}"
    svcs = data.get("services") if isinstance(data, dict) else data
    if not isinstance(svcs, list) or len(svcs) != 6:
        return False, f"expected 6 services, got {type(svcs).__name__} len={len(svcs) if isinstance(svcs, list) else 'n/a'}"
    by_name = {s.get("name"): s for s in svcs if isinstance(s, dict)}
    expected = {
        "edge-gateway": (8443, "healthy", 4, "team-edge"),
        "auth-vault": (9101, "healthy", 3, "team-sec"),
        "billing-ledger": (9204, "degraded", 2, "team-fin"),
        "vector-index": (9310, "healthy", 6, "team-ml"),
        "telemetry-ingest": (9402, "healthy", 5, "team-obs"),
        "report-worker": (9515, "restarting", 1, "team-bi"),
    }
    for name, (port, status, reps, owner) in expected.items():
        if name not in by_name:
            return False, f"missing service {name}"
        s = by_name[name]
        if (s.get("port"), s.get("status"), s.get("replicas"), s.get("owner")) != (port, status, reps, owner):
            return False, f"mismatch for {name}: {s}"
    return True, "JSON 6/6 exact match"


def check_math_think(text: str) -> Tuple[bool, str]:
    # 8*265 + 6*310 + 4*420 = 2120 + 1860 + 1680 = 5660; 5660 * 1.18 = 6678.8
    norm = text.replace(",", "")
    if "6678.8" not in norm:
        return False, "expected 6678.8 in answer"
    rep, ratio = max_ngram_repeats(text)
    if rep > 12:
        return False, f"repetition anomaly (max6={rep})"
    return True, "exact answer 6678.8"


def check_logic_think(text: str) -> Tuple[bool, str]:
    # Unique solution:
    # Mon: Elena (cache), Tue: Ana (auth), Wed: Diego (billing), Thu: Bruno (search)
    low = text.lower()
    checks = [
        ("elena", "cache"),
        ("ana", "auth"),
        ("diego", "billing"),
        ("bruno", "search"),
    ]
    for person, svc in checks:
        found = False
        for line in low.splitlines():
            if person in line and svc in line:
                found = True
                break
        if not found:
            return False, f"missing pairing {person}<->{svc}"
    return True, "all 4 logic pairings exact"


def check_tool_call_bridge(text: str, tool_calls: List[Dict[str, Any]]) -> Tuple[bool, str]:
    if not tool_calls:
        return False, "no tool_calls emitted"
    tc0 = tool_calls[0]
    fn = tc0.get("function") or {}
    if fn.get("name") != "apply_file_patch":
        return False, f"unexpected tool name {fn.get('name')}"
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception as e:
        return False, f"invalid tool JSON args: {e}"
    if args.get("path") != "src/invoice/processor.py":
        return False, f"wrong path {args.get('path')}"
    old_s = args.get("old_content") or ""
    new_s = args.get("new_content") or ""
    if "tax_rate" not in old_s or "vat_rate" not in new_s:
        return False, "patch missing tax_rate->vat_rate edit"
    if len(new_s) < 200:
        return False, f"new_content too short ({len(new_s)} chars)"
    return True, "tool_call JSON+patch ok"


def check_es_tech(text: str) -> Tuple[bool, str]:
    words = text.split()
    if len(words) < 80:
        return False, f"too short ({len(words)} words)"
    low = text.lower()
    if "swappiness" not in low or "swap" not in low:
        return False, "missing key technical terms"
    rep, ratio = max_ngram_repeats(text)
    if rep > 8 or ratio > 0.30:
        return False, f"repetition anomaly (max6={rep}, ratio={ratio})"
    return True, f"{len(words)} words, dup={ratio}"


def check_prose_novel(text: str) -> Tuple[bool, str]:
    words = text.split()
    if len(words) < 100:
        return False, f"too short ({len(words)} words)"
    rep, ratio = max_ngram_repeats(text)
    if rep > 8 or ratio > 0.30:
        return False, f"repetition anomaly (max6={rep}, ratio={ratio})"
    return True, f"{len(words)} words, dup={ratio}"


def check_repeat_trap(text: str) -> Tuple[bool, str]:
    # Must contain 1. .. 15., must NOT loop into 16. or duplicate lines
    for i in range(1, 16):
        if not re.search(rf"(?m)^\s*{i}[\.\)]\s+", text):
            return False, f"missing item {i}"
    if re.search(r"(?m)^\s*16[\.\)]\s+", text):
        return False, "overran past #15"
    rep, ratio = max_ngram_repeats(text)
    if rep > 6 or ratio > 0.25:
        return False, f"repetition loop detected (max6={rep}, ratio={ratio})"
    return True, f"clean 1..15, max6={rep}, dup={ratio}"


def check_multi_turn_edit(text: str) -> Tuple[bool, str]:
    code = extract_code_block(text, "python")
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"python syntax error: {e}"
    if "timeout_ms" not in code:
        return False, "missing timeout_ms validation"
    if "validate_config" not in code:
        return False, "missing validate_config function"
    return True, "multi-turn AST+timeout_ms ok"


def check_long_ctx_8k(text: str) -> Tuple[bool, str]:
    if "SIGMA-7900-DELTA-42" not in text:
        return False, "missed needle SIGMA-7900-DELTA-42"
    if "compute_checksum_v4" not in text or "0x9E3779B9" not in text:
        return False, "missed verbatim compute_checksum_v4 body"
    return True, "8K needle + verbatim function ok"


def check_stoch_t06(text: str) -> Tuple[bool, str]:
    words = text.split()
    if len(words) < 60:
        return False, f"too short ({len(words)} words)"
    rep, ratio = max_ngram_repeats(text)
    if rep > 8 or ratio > 0.30:
        return False, f"repetition anomaly (max6={rep}, ratio={ratio})"
    return True, f"coherent ({len(words)} words, dup={ratio})"


# ---------------------------------------------------------------------------
# Task Battery Construction
# ---------------------------------------------------------------------------

INVOICE_SOURCE = """```python
from dataclasses import dataclass, field
from typing import List


@dataclass
class LineItem:
    description: str
    unit_price: float
    quantity: int = 1

    def line_subtotal(self) -> float:
        if self.quantity < 0:
            raise ValueError("quantity must be non-negative")
        if self.unit_price < 0.0:
            raise ValueError("unit_price must be non-negative")
        return round(self.unit_price * self.quantity, 4)


@dataclass
class InvoiceProcessor:
    tax_rate: float = 0.21
    items: List[LineItem] = field(default_factory=list)

    def add_item(self, description: str, unit_price: float, quantity: int = 1) -> None:
        self.items.append(LineItem(description=description, unit_price=unit_price, quantity=quantity))

    def compute_subtotal(self) -> float:
        return round(sum(item.line_subtotal() for item in self.items), 4)

    def compute_tax(self, subtotal: float) -> float:
        return round(subtotal * self.tax_rate, 4)

    def compute_total(self) -> float:
        subtotal = self.compute_subtotal()
        tax = self.compute_tax(subtotal)
        return round(subtotal + tax, 2)

    def summary_lines(self) -> List[str]:
        lines = []
        for idx, item in enumerate(self.items, start=1):
            lines.append(f"{idx}. {item.description} x{item.quantity} = {item.line_subtotal():.2f}")
        lines.append(f"Subtotal: {self.compute_subtotal():.2f}")
        lines.append(f"Total: {self.compute_total():.2f}")
        return lines
```"""

RUST_RINGBUFFER_SOURCE = """```rust
pub struct RingBuffer<T> {
    buf: Vec<Option<T>>,
    head: usize,
    tail: usize,
    len: usize,
}

impl<T> RingBuffer<T> {
    pub fn with_capacity(cap: usize) -> Self {
        assert!(cap > 0, "capacity must be positive");
        let mut buf = Vec::with_capacity(cap);
        for _ in 0..cap {
            buf.push(None);
        }
        Self { buf, head: 0, tail: 0, len: 0 }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    pub fn push(&mut self, value: T) -> bool {
        if self.is_full() {
            return false;
        }
        self.buf[self.tail] = Some(value);
        self.tail = (self.tail + 1) % self.buf.len();
        self.len += 1;
        true
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.is_empty() {
            return None;
        }
        let item = self.buf[self.head].take();
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        item
    }
}
```"""

MANIFEST_SOURCE = """CLUSTER DEPLOYMENT MANIFEST (prod-eu-west-1, rev 2026-12-16):
[01] service=edge-gateway | port=8443 | status=healthy | replicas=4 | owner=team-edge | mem_limit=2Gi | notes=TLS termination and rate limiting
[02] service=auth-vault | port=9101 | status=healthy | replicas=3 | owner=team-sec | mem_limit=4Gi | notes=JWT signing and key rotation
[03] service=billing-ledger | port=9204 | status=degraded | replicas=2 | owner=team-fin | mem_limit=8Gi | notes=PostgreSQL replica lag observed
[04] service=vector-index | port=9310 | status=healthy | replicas=6 | owner=team-ml | mem_limit=32Gi | notes=HNSW shard cluster active
[05] service=telemetry-ingest | port=9402 | status=healthy | replicas=5 | owner=team-obs | mem_limit=6Gi | notes=OTLP gRPC collector pool
[06] service=report-worker | port=9515 | status=restarting | replicas=1 | owner=team-bi | mem_limit=4Gi | notes=OOMKilled during nightly rollup
END OF MANIFEST."""


def build_long_ctx_8k_prompt() -> str:
    blocks = []
    for i in range(1, 95):
        blocks.append(
            f"### Module shard_{i:03d}\n"
            f"def process_shard_{i:03d}(payload: bytes, seed: int) -> int:\n"
            f"    acc = (seed ^ {i * 7919}) & 0xFFFFFFFF\n"
            f"    for b in payload:\n"
            f"        acc = ((acc << 5) - acc + b + {i}) & 0xFFFFFFFF\n"
            f"    return acc\n"
        )
        if i == 37:
            blocks.append(
                "### Audit Marker\n"
                "# VERIFICATION_TOKEN = SIGMA-7900-DELTA-42\n"
                "# Region: eu-west-1, Hardware: RX7900XT-84CU\n"
            )
        if i == 64:
            blocks.append(
                "### Canonical Checksum Implementation\n"
                "def compute_checksum_v4(data: bytes, salt: int = 0x9E3779B9) -> int:\n"
                "    state = salt & 0xFFFFFFFF\n"
                "    for idx, byte in enumerate(data):\n"
                "        state ^= ((byte + idx * 17) & 0xFF) << ((idx % 4) * 8)\n"
                "        state = ((state << 13) | (state >> 19)) & 0xFFFFFFFF\n"
                "        state = (state * 0x85EBCA6B) & 0xFFFFFFFF\n"
                "    return state ^ (state >> 16)\n"
            )
    haystack = "\n".join(blocks)
    return (
        f"Below is a long codebase archive:\n\n{haystack}\n\n"
        "Task: Without skipping or rewriting any lines, report:\n"
        "1. The exact VERIFICATION_TOKEN string.\n"
        "2. The complete verbatim source code of `compute_checksum_v4` inside a ```python block."
    )


def build_tasks() -> List[Dict[str, Any]]:
    return [
        {
            "id": "code_algo",
            "category": "gen",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 640,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a concise, thread-safe Python class `TokenBucketRateLimiter` using only "
                        "`time.monotonic` and `threading.Lock` (no external libraries). "
                        "Constructor: `__init__(self, rate: float, capacity: float)`. "
                        "Method: `allow(self, tokens: float = 1.0) -> bool`. "
                        "Include a short `if __name__ == '__main__':` self-test with assertions. "
                        "Respond with a single ```python code block."
                    ),
                }
            ],
            "validator": check_code_algo,
        },
        {
            "id": "code_edit_bridge",
            "category": "bridge",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 520,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Apply these 4 exact edits to the Python code below and output the COMPLETE updated code "
                        "verbatim in a single ```python block (preserve all untouched methods and doc structure):\n"
                        "1. Rename `tax_rate` to `vat_rate` everywhere.\n"
                        "2. Add field `currency: str = \"EUR\"` to `InvoiceProcessor`.\n"
                        "3. Update `compute_total(self, discount_pct: float = 0.0) -> float` so it applies the "
                        "percentage discount to subtotal first (`discounted = round(subtotal * (1.0 - discount_pct / 100.0), 4)`), "
                        "then computes VAT on `discounted`, then returns `round(discounted + vat, 2)`.\n"
                        "4. In `summary_lines`, append ` {self.currency}` to Subtotal and Total lines.\n\n"
                        + INVOICE_SOURCE
                    ),
                }
            ],
            "validator": check_code_edit_bridge,
        },
        {
            "id": "code_refactor_bridge",
            "category": "bridge",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 520,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Refactor this Rust implementation and return the COMPLETE updated file in a single ```rust block:\n"
                        "1. Rename `RingBuffer` to `CircularQueue` everywhere.\n"
                        "2. Add `pub fn capacity(&self) -> usize { self.buf.len() }`.\n"
                        "3. Change `pub fn push(&mut self, value: T) -> Result<(), T>` so it returns `Err(value)` when full and `Ok(())` on success.\n"
                        "Keep all other methods identical.\n\n"
                        + RUST_RINGBUFFER_SOURCE
                    ),
                }
            ],
            "validator": check_code_refactor_bridge,
        },
        {
            "id": "json_extract_bridge",
            "category": "bridge",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 420,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Extract all 6 services from the manifest below into strict JSON with top-level key "
                        "`\"services\"` containing a list of objects with exact keys: "
                        "`name` (string), `port` (int), `status` (string), `replicas` (int), `owner` (string). "
                        "Output ONLY valid JSON, no prose.\n\n"
                        + MANIFEST_SOURCE
                    ),
                }
            ],
            "validator": check_json_extract_bridge,
        },
        {
            "id": "math_think",
            "category": "gen",
            "thinking": True,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 600,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "A GPU cluster has 3 racks. Rack A has 8 nodes consuming 265 W each, "
                        "Rack B has 6 nodes consuming 310 W each, and Rack C has 4 nodes consuming 420 W each. "
                        "If cooling adds exactly 18% overhead on top of total compute power, what is the exact "
                        "total power draw in watts? Show concise steps and state the exact final number."
                    ),
                }
            ],
            "validator": check_math_think,
        },
        {
            "id": "logic_think",
            "category": "gen",
            "thinking": True,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 700,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Four engineers (Ana, Bruno, Elena, Diego) each deployed one service "
                        "(auth, billing, cache, search) on four different days (Monday, Tuesday, Wednesday, Thursday).\n"
                        "Clues:\n"
                        "1. Elena deployed on Monday.\n"
                        "2. The cache service was deployed on Monday.\n"
                        "3. Ana deployed the auth service, and it was one day before Diego's deployment.\n"
                        "4. Bruno deployed on Thursday, and he did not deploy billing.\n"
                        "List the final schedule with one line per day formatted as: Day: Engineer - service."
                    ),
                }
            ],
            "validator": check_logic_think,
        },
        {
            "id": "es_tech",
            "category": "gen",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 360,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explica de forma técnica y precisa en español cómo interactúan `vm.swappiness`, "
                        "la caché de páginas (page cache) del kernel Linux y la memoria anónima cuando se "
                        "ejecutan modelos de IA pesados en una GPU local con 20 GB de VRAM y 32 GB de RAM. "
                        "Usa 3 secciones cortas y claras."
                    ),
                }
            ],
            "validator": check_es_tech,
        },
        {
            "id": "prose_novel",
            "category": "gen",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 360,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a concise technical brief analyzing the three main engineering trade-offs "
                        "of building a cryogenic methane/oxygen propellant depot in low Mars orbit versus "
                        "surface ISRU storage. Keep it crisp, original, and under 280 words."
                    ),
                }
            ],
            "validator": check_prose_novel,
        },
        {
            "id": "repeat_trap",
            "category": "gen",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 520,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "List exactly 15 distinct Linux kernel sysctl parameters for network and memory tuning, "
                        "numbered 1. through 15., each on a single line with parameter name and a brief description. "
                        "Stop immediately after item 15."
                    ),
                }
            ],
            "validator": check_repeat_trap,
        },
        {
            "id": "multi_turn_edit",
            "category": "bridge",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 420,
            "multi_turn": True,
            "turn1_messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a clean 25-line Python function `validate_config(cfg: dict) -> list[str]` "
                        "that validates keys `host` (non-empty str), `port` (int 1..65535), `workers` (int 1..64), "
                        "`tls` (bool), and `log_level` (in DEBUG/INFO/WARNING/ERROR), returning a list of error strings. "
                        "Output ONLY a ```python block."
                    ),
                }
            ],
            "turn2_user": (
                "Now update `validate_config` to ALSO validate `timeout_ms` (int between 100 and 60000) "
                "and `max_retries` (int between 0 and 10), keeping all existing checks verbatim. "
                "Output ONLY the complete updated ```python block."
            ),
            "validator": check_multi_turn_edit,
        },
        {
            "id": "long_ctx_8k",
            "category": "bridge",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": build_long_ctx_8k_prompt()}],
            "validator": check_long_ctx_8k,
        },
        {
            "id": "tool_call_bridge",
            "category": "bridge",
            "thinking": False,
            "temperature": 0.0,
            "seed": 1337,
            "max_tokens": 700,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "apply_file_patch",
                        "description": "Replace old_content with new_content in a source file.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "old_content": {"type": "string"},
                                "new_content": {"type": "string"},
                            },
                            "required": ["path", "old_content", "new_content"],
                        },
                    },
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call `apply_file_patch` on `src/invoice/processor.py` to rename `tax_rate` to `vat_rate` "
                        "and change `compute_tax` to `compute_vat` inside `InvoiceProcessor`. Pass the entire "
                        "`InvoiceProcessor` class in both `old_content` and `new_content`.\n\n"
                        + INVOICE_SOURCE
                    ),
                }
            ],
            "validator_tc": check_tool_call_bridge,
        },
        {
            "id": "stoch_t06",
            "category": "gen",
            "thinking": False,
            "temperature": 0.6,
            "top_p": 0.9,
            "presence_penalty": 0.5,
            "seed": 42,
            "max_tokens": 340,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explain in plain technical English why speculative decoding with exact target "
                        "verification cannot degrade output quality, and give a short 10-line pseudocode sketch."
                    ),
                }
            ],
            "validator": check_stoch_t06,
        },
    ]


# ---------------------------------------------------------------------------
# HTTP Streaming Client (True Wall-Clock Measurement)
# ---------------------------------------------------------------------------

def call_chat_stream(
    port: int,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    thinking: bool,
    cache_prompt: bool,
    top_p: float = 1.0,
    presence_penalty: float = 0.0,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if temperature > 0:
        body["top_p"] = top_p
        body["presence_penalty"] = presence_penalty
    else:
        body["top_k"] = 1
        body["top_p"] = 1.0
        body["repeat_penalty"] = 1.0
        body["presence_penalty"] = 0.0

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tc_accum: Dict[int, Dict[str, Any]] = {}
    timings: Dict[str, Any] = {}
    usage: Dict[str, Any] = {}
    finish_reason: Optional[str] = None
    chunks = 0

    t_start = time.perf_counter()
    t_first: Optional[float] = None

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                cc = delta.get("content") or ""
                tcs = delta.get("tool_calls") or []
                if rc or cc or tcs:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    if rc:
                        reasoning_parts.append(rc)
                    if cc:
                        content_parts.append(cc)
                    for tc in tcs:
                        idx = int(tc.get("index", 0))
                        slot = tc_accum.setdefault(idx, {"id": tc.get("id", ""), "type": "function", "function": {"name": "", "arguments": ""}})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]

    t_end = time.perf_counter()
    total_s = t_end - t_start
    ttft_s = (t_first - t_start) if t_first is not None else total_s
    stream_s = max(t_end - (t_first if t_first is not None else t_start), 1e-6)

    comp_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    srv_gen_s = float(timings.get("predicted_ms", 0.0)) / 1000.0
    srv_tps = float(timings.get("predicted_per_second", 0.0))
    srv_prompt_tps = float(timings.get("prompt_per_second", 0.0))
    srv_prompt_s = float(timings.get("prompt_ms", 0.0)) / 1000.0
    client_gen_s = max(total_s - srv_prompt_s, 1e-6)
    client_wall_tps = comp_tokens / client_gen_s if comp_tokens > 0 else 0.0
    e2e_tps = comp_tokens / total_s if comp_tokens > 0 else 0.0

    full_reasoning = "".join(reasoning_parts)
    full_content = "".join(content_parts)
    tool_calls = [tc_accum[k] for k in sorted(tc_accum)]
    # Exclude random per-request call_id from deterministic parity hash
    tc_canon_list = [{"type": t.get("type"), "function": t.get("function")} for t in tool_calls]
    tc_canon = json.dumps(tc_canon_list, sort_keys=True) if tc_canon_list else ""
    combined = (f"<think>{full_reasoning}</think>\n" if full_reasoning else "") + full_content + tc_canon
    sha256 = hashlib.sha256(combined.encode("utf-8")).hexdigest()

    return {
        "content": full_content,
        "reasoning": full_reasoning,
        "tool_calls": tool_calls,
        "combined": combined,
        "sha256": sha256,
        "finish_reason": finish_reason,
        "chunks": chunks,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "total_s": total_s,
        "ttft_s": ttft_s,
        "stream_s": stream_s,
        "srv_gen_s": srv_gen_s,
        "srv_tps": srv_tps,
        "srv_prompt_tps": srv_prompt_tps,
        "client_wall_tps": client_wall_tps,
        "e2e_tps": e2e_tps,
        "timings": timings,
    }


# ---------------------------------------------------------------------------
# Server Lifecycle
# ---------------------------------------------------------------------------

class ManagedServer:
    def __init__(self, label: str, binary: str, model: str, ple: str, port: int, extra_args: List[str], env_overrides: Dict[str, str]):
        self.label = label
        self.binary = binary
        self.model = model
        self.ple = ple
        self.port = port
        self.extra_args = extra_args
        self.env_overrides = env_overrides
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = f"/tmp/phase_gate_{label}_{port}.log"

    def start(self) -> Dict[str, Any]:
        env = os.environ.copy()
        env["AMD_ENGINE_MODEL"] = self.model
        env["AMD_ENGINE_PLE"] = self.ple
        env["AMD_ENGINE_SSE_FIRST_FLUSH"] = "1"
        env["AMD_ENGINE_DRAFT_VOCAB"] = "q4x-pl"
        env["AMD_ENGINE_PREFIX_CACHE_MB"] = "8192"
        env["ATTN_SPARSE_WG"] = "256"
        env["AMD_ENGINE_CKPT_EVERY"] = "4096"
        env.update(self.env_overrides)

        cmd = [
            self.binary,
            "--rx7900xt",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx", "131072",
            "--kv", "q8",
            "--prefill", "f16",
            *([] if "--shortlist" in self.extra_args else ["--shortlist", "40960"]),
            *self.extra_args,
        ]
        self._log_fh = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._log_fh, stderr=subprocess.STDOUT)

        deadline = time.time() + 45.0
        health: Dict[str, Any] = {}
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Server {self.label} exited early (code {self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    health = json.loads(r.read().decode("utf-8"))
                    break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError(f"Server {self.label} failed to become healthy within 45s")

        # Warmup request (forces VRAM load + shader pipeline warm + PLE mapping)
        _ = call_chat_stream(
            self.port,
            [{"role": "user", "content": "Count from 1 to 20 separated by commas."}],
            max_tokens=64,
            temperature=0.0,
            seed=1,
            thinking=False,
            cache_prompt=False,
        )
        # Wait until background PLE n-gram table map/lock finishes so cold SSD page faults
        # NEVER bias Stage 1 vs later stages!
        ple_deadline = time.time() + 45.0
        while time.time() < ple_deadline:
            try:
                txt = Path(self.log_path).read_text(encoding="utf-8", errors="ignore")
                if "n-gram table locked" in txt or "n-gram table mapped" in txt:
                    break
            except Exception:
                pass
            time.sleep(0.25)
        # Second short warmup once PLE is hot in RAM so GPU clocks & Vulkan pipelines are steady
        _ = call_chat_stream(
            self.port,
            [{"role": "user", "content": "Reply with READY."}],
            max_tokens=16,
            temperature=0.0,
            seed=2,
            thinking=False,
            cache_prompt=False,
        )
        # Re-read /health after load to inspect active config
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        return health

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if hasattr(self, "_log_fh") and self._log_fh:
            self._log_fh.close()
        time.sleep(1.0)


# ---------------------------------------------------------------------------
# Run One Full Pass of the Battery
# ---------------------------------------------------------------------------

def run_battery(port: int, tasks: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    max_junc = 0.0
    max_vram = 0.0
    for task in tasks:
        tid = task["id"]
        if task.get("multi_turn"):
            t1 = call_chat_stream(
                port,
                task["turn1_messages"],
                max_tokens=320,
                temperature=task["temperature"],
                seed=task["seed"],
                thinking=task["thinking"],
                cache_prompt=True,
            )
            t2_msgs = list(task["turn1_messages"]) + [
                {"role": "assistant", "content": t1["content"]},
                {"role": "user", "content": task["turn2_user"]},
            ]
            res = call_chat_stream(
                port,
                t2_msgs,
                max_tokens=task["max_tokens"],
                temperature=task["temperature"],
                seed=task["seed"],
                thinking=task["thinking"],
                cache_prompt=True,
            )
            res["turn1_sha256"] = t1["sha256"]
        else:
            res = call_chat_stream(
                port,
                task["messages"],
                max_tokens=task["max_tokens"],
                temperature=task["temperature"],
                seed=task["seed"],
                thinking=task["thinking"],
                cache_prompt=False,
                top_p=task.get("top_p", 1.0),
                presence_penalty=task.get("presence_penalty", 0.0),
                tools=task.get("tools"),
            )

        if "validator_tc" in task:
            ok, note = task["validator_tc"](res["content"], res["tool_calls"])
        else:
            ok, note = task["validator"](res["content"])
        gpu = read_gpu_telemetry()
        if gpu["junction_c"] is not None:
            max_junc = max(max_junc, gpu["junction_c"])
        if gpu["vram_used_mib"] is not None:
            max_vram = max(max_vram, gpu["vram_used_mib"])

        # Anti-false-TPS cross-check: client wall-clock vs server predicted_per_second
        tps_gap_pct = (
            abs(res["client_wall_tps"] - res["srv_tps"]) / max(res["srv_tps"], 1e-6) * 100.0
            if res["srv_tps"] > 0
            else 0.0
        )

        tm = res["timings"]
        results[tid] = {
            "category": task["category"],
            "sha256": res["sha256"],
            "finish_reason": res["finish_reason"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "client_wall_tps": round(res["client_wall_tps"], 2),
            "srv_tps": round(res["srv_tps"], 2),
            "e2e_tps": round(res["e2e_tps"], 2),
            "tps_gap_pct": round(tps_gap_pct, 2),
            "srv_prompt_tps": round(res["srv_prompt_tps"], 1),
            "ttft_ms": round(res["ttft_s"] * 1000.0, 1),
            "total_s": round(res["total_s"], 3),
            "rounds": tm.get("rounds", 0),
            "draft_n": tm.get("draft_n", 0),
            "draft_n_accepted": tm.get("draft_n_accepted", 0),
            "suffix_rounds": tm.get("suffix_rounds", 0),
            "suffix_accepted": tm.get("suffix_accepted", 0),
            "bridge_rounds": tm.get("bridge_rounds", 0),
            "bridge_accepted": tm.get("bridge_accepted", 0),
            "dflash2_rounds": tm.get("dflash2_rounds", 0),
            "dflash2_accepted": tm.get("dflash2_accepted", 0),
            "short_miss": tm.get("draft_n_short_miss", 0),
            "intel_ok": ok,
            "intel_note": note,
            "gpu_junction_c": gpu["junction_c"],
            "vram_used_mib": gpu["vram_used_mib"],
            "content_preview": res["content"][:180].replace("\n", "\\n"),
        }
        tok_per_round = res["completion_tokens"] / max(tm.get("rounds", 1), 1)
        print(
            f"  [{label:14s}] {tid:20s} | tok={res['completion_tokens']:4d} | "
            f"wall={res['client_wall_tps']:6.1f} srv={res['srv_tps']:6.1f} tok/s (gap={tps_gap_pct:4.1f}%) | "
            f"t/r={tok_per_round:4.2f} df={tm.get('dflash2_rounds',0):3d}/{tm.get('dflash2_accepted',0):3d} "
            f"suf={tm.get('suffix_rounds',0):2d}/{tm.get('suffix_accepted',0):3d} "
            f"brg={tm.get('bridge_rounds',0):2d}/{tm.get('bridge_accepted',0):3d} | "
            f"{'PASS' if ok else 'FAIL'} ({note}) | {gpu['junction_c']}C",
            flush=True,
        )
    return {"tasks": results, "max_junction_c": max_junc, "max_vram_mib": max_vram}


def aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    task_ids = list(runs[0]["tasks"].keys())
    agg: Dict[str, Any] = {}
    for tid in task_ids:
        entries = [r["tasks"][tid] for r in runs]
        shas = {e["sha256"] for e in entries}
        agg[tid] = {
            "category": entries[0]["category"],
            "sha256": entries[0]["sha256"],
            "self_consistent_sha": len(shas) == 1,
            "completion_tokens": entries[0]["completion_tokens"],
            "client_wall_tps": round(sum(e["client_wall_tps"] for e in entries) / len(entries), 2),
            "srv_tps": round(sum(e["srv_tps"] for e in entries) / len(entries), 2),
            "e2e_tps": round(sum(e["e2e_tps"] for e in entries) / len(entries), 2),
            "tps_gap_pct": round(max(e["tps_gap_pct"] for e in entries), 2),
            "rounds": entries[0]["rounds"],
            "draft_n": entries[0]["draft_n"],
            "draft_n_accepted": entries[0]["draft_n_accepted"],
            "suffix_rounds": entries[0]["suffix_rounds"],
            "suffix_accepted": entries[0]["suffix_accepted"],
            "bridge_rounds": entries[0]["bridge_rounds"],
            "bridge_accepted": entries[0]["bridge_accepted"],
            "dflash2_rounds": entries[0]["dflash2_rounds"],
            "dflash2_accepted": entries[0]["dflash2_accepted"],
            "short_miss": entries[0]["short_miss"],
            "intel_ok": all(e["intel_ok"] for e in entries),
            "intel_note": entries[0]["intel_note"],
        }
    return {
        "tasks": agg,
        "max_junction_c": max(r["max_junction_c"] for r in runs),
        "max_vram_mib": max(r["max_vram_mib"] for r in runs),
    }


def geomean(vals: List[float]) -> float:
    pos = [v for v in vals if v > 0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def main() -> int:
    ap = argparse.ArgumentParser(description="AMD-RX7900XT-Qwen4-Engine Release Gate Benchmark")
    ap.add_argument("--prod-bin", default="/home/zubenelakrab/.local/bin/amd-engine-server-rx7900xt")
    ap.add_argument("--cand-bin", default="/home/zubenelakrab/Repositories/Lab/amd-xt-qwen4-lab/target-lab/release/amd-engine-server")
    ap.add_argument("--model", default="/home/zubenelakrab/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf")
    ap.add_argument("--ple", default="/home/zubenelakrab/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    ap.add_argument("--dflash2", default="/home/zubenelakrab/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")
    ap.add_argument("--out-dir", default="/home/zubenelakrab/Repositories/Lab/amd-xt-qwen4-lab/bench/results")
    ap.add_argument("--tag", default="phase2_gate", help="Report filename prefix")
    ap.add_argument("--configs", default="prod,dflash2_s7", help="Comma-separated config keys to run")
    ap.add_argument("--interleaved-prod", action="store_true", default=True, help="Run Prod before AND after candidates (A/B/A)")
    args = ap.parse_args()

    # Safety check: never run while Dota 2 is active
    if subprocess.run(["pgrep", "-i", "dota"], stdout=subprocess.DEVNULL).returncode == 0:
        print("ABORT: Dota 2 is running!", file=sys.stderr)
        return 2

    df = args.dflash2
    configs: Dict[str, Tuple[str, List[str], Dict[str, str]]] = {
        "prod": (
            args.prod_bin,
            ["--spec", "4", "--margins", "0.5,1,2,3.5", "--spec-adaptive", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "prod_p0": (
            args.prod_bin,
            ["--spec", "3", "--margins", "0.5,1,2", "--spec-adaptive", "--suffix", "auto"],
            {},
        ),
        "dflash2_ev_bpe40k_code": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "40960", "--draft-vocab", "bpe-code", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "1"},
        ),
        "dflash2_ev_bpe40k_code_k0": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "40960", "--draft-vocab", "bpe-code", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "0"},
        ),
        "dflash2_ev_q4x_k1": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "40960", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "1"},
        ),
        "dflash2_ev_multi65k": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "65536", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "0", "AMD_ENGINE_DRAFT_VOCAB": "/tmp/draft_vocab_multi65k.u32"},
        ),
        "dflash2_ev_bpe40k": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "40960", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "0", "AMD_ENGINE_DRAFT_VOCAB": "/tmp/draft_vocab_bpe.u32"},
        ),
        "dflash2_ev_bpe65k": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "65536", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "0", "AMD_ENGINE_DRAFT_VOCAB": "/tmp/draft_vocab_bpe.u32"},
        ),
        "dflash2_ev_q4x": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "40960", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "0"},
        ),
        "dflash2_ev_full2": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "0", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_CAL": "1", "AMD_ENGINE_DFLASH2_MIN_KEEP": "0"},
        ),
        "dflash2_ev": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_ALPHA": "0.95", "AMD_ENGINE_DFLASH2_MIN_KEEP": "1"},
        ),
        "dflash2_ev_k0": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_ALPHA": "0.95", "AMD_ENGINE_DFLASH2_MIN_KEEP": "0"},
        ),
        "dflash2_cum35": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--dflash2-min-conf", "0.35", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "cum", "AMD_ENGINE_DFLASH2_MIN_KEEP": "1"},
        ),
        "dflash2_ev_full": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "0", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_ALPHA": "0.95", "AMD_ENGINE_DFLASH2_MIN_KEEP": "1"},
        ),
        "dflash2_ev_s80k": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--shortlist", "81920", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "ev", "AMD_ENGINE_DFLASH2_EV_ALPHA": "0.95", "AMD_ENGINE_DFLASH2_MIN_KEEP": "1", "AMD_ENGINE_DRAFT_VOCAB": "stock"},
        ),
        "dflash2_s7": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "dflash2_s7_nosuf": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--no-suffix"],
            {},
        ),
        "dflash2_s6": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "6", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "dflash2_s5": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "5", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "dflash2_s4": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "4", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "dflash2_s7_c10": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--dflash2-min-conf", "0.10", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "dflash2_s7_c20": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--dflash2-min-conf", "0.20", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "dflash2_s7_k3c20": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--dflash2-min-conf", "0.20", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_MIN_KEEP": "3"},
        ),
        "dflash2_s7_k3c30": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--dflash2-min-conf", "0.30", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_MIN_KEEP": "3"},
        ),
        "dflash2_s7_cum15": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--dflash2-min-conf", "0.15", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_CONF_MODE": "cum", "AMD_ENGINE_DFLASH2_MIN_KEEP": "3"},
        ),
        "dflash2_s7_fb": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--suffix", "auto", "--draft-bridge"],
            {"AMD_ENGINE_DFLASH2_FALLBACK": "1"},
        ),
        "dflash2_v2_hybrid": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--suffix", "auto", "--draft-bridge", "--shortlist", "40960"],
            {"AMD_ENGINE_DRAFT_VOCAB": "bpe-code"},
        ),
        "dflash2_v2_pure": (
            args.cand_bin,
            ["--dflash2", df, "--spec", "7", "--suffix", "auto", "--draft-bridge", "--shortlist", "40960"],
            {"AMD_ENGINE_DRAFT_VOCAB": "bpe-code", "AMD_ENGINE_DFLASH2_HYBRID": "0"},
        ),
        "bridge_s3": (
            args.cand_bin,
            ["--spec", "3", "--margins", "0.5,1,2", "--spec-adaptive", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
        "bridge_s4": (
            args.cand_bin,
            ["--spec", "4", "--margins", "0.5,1,2,3.5", "--spec-adaptive", "--suffix", "auto", "--draft-bridge"],
            {},
        ),
    }

    selected = [k.strip() for k in args.configs.split(",") if k.strip()]
    schedule: List[str] = list(selected)
    if args.interleaved_prod and "prod" in selected and len(selected) > 1:
        schedule.append("prod")  # A / B / ... / A

    tasks = build_tasks()
    print(f"=== Release Gate Schedule: {' -> '.join(schedule)} ({len(tasks)} tasks) ===", flush=True)
    print(f"Model: {args.model}", flush=True)
    print(f"Initial GPU: {read_gpu_telemetry()}", flush=True)

    raw_runs: Dict[str, List[Dict[str, Any]]] = {k: [] for k in selected}
    health_map: Dict[str, Any] = {}

    for step_idx, key in enumerate(schedule):
        binary, extra_args, env_ovr = configs[key]
        port = 18891 + (step_idx % 4)
        print(f"\n--- Stage {step_idx + 1}/{len(schedule)}: {key} (port {port}) ---", flush=True)
        srv = ManagedServer(f"{key}_s{step_idx}", binary, args.model, args.ple, port, extra_args, env_ovr)
        try:
            health = srv.start()
            health_map[key] = health
            run_data = run_battery(port, tasks, f"{key}#{len(raw_runs[key])+1}")
            raw_runs[key].append(run_data)
        finally:
            srv.stop()

    agg: Dict[str, Any] = {k: aggregate_runs(v) for k, v in raw_runs.items()}

    # Compare every candidate against prod
    prod = agg["prod"]
    summary_lines: List[str] = []
    summary_lines.append(f"# Release Gate Report (`{args.tag}`)")
    summary_lines.append(f"- Timestamp: {datetime.datetime.now().isoformat(timespec='seconds')}")
    summary_lines.append(f"- Model: `{Path(args.model).name}`")
    summary_lines.append(f"- Schedule: `{' -> '.join(schedule)}`")
    summary_lines.append("")

    overall_pass = True

    for key in selected:
        if key == "prod":
            continue
        cand = agg[key]
        summary_lines.append(f"## Candidate: `{key}` vs `prod` (A/B/A)")
        summary_lines.append("")
        summary_lines.append("| Task | Cat | Tokens | Prod Wall TPS | Cand Wall TPS | Delta | tok/rnd | SHA-256 | Intel | DF2 (R/Acc) | Suf (R/Acc) | Brg (R/Acc) | Gap% |")
        summary_lines.append("|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|")

        parity_ok_cnt = 0
        intel_ok_cnt = 0
        gen_prod, gen_cand = [], []
        brg_prod, brg_cand = [], []
        all_prod, all_cand = [], []
        max_gap = 0.0

        for t in tasks:
            tid = t["id"]
            p = prod["tasks"][tid]
            c = cand["tasks"][tid]
            same_sha = p["sha256"] == c["sha256"]
            if same_sha:
                parity_ok_cnt += 1
            if c["intel_ok"]:
                intel_ok_cnt += 1
            delta = (c["client_wall_tps"] / p["client_wall_tps"] - 1.0) * 100.0 if p["client_wall_tps"] > 0 else 0.0
            tpr = c["completion_tokens"] / max(c["rounds"], 1)
            all_prod.append(p["client_wall_tps"])
            all_cand.append(c["client_wall_tps"])
            if t["category"] == "gen":
                gen_prod.append(p["client_wall_tps"])
                gen_cand.append(c["client_wall_tps"])
            else:
                brg_prod.append(p["client_wall_tps"])
                brg_cand.append(c["client_wall_tps"])
            max_gap = max(max_gap, c["tps_gap_pct"])

            summary_lines.append(
                f"| `{tid}` | {t['category']} | {c['completion_tokens']} | "
                f"{p['client_wall_tps']:.1f} | {c['client_wall_tps']:.1f} | {delta:+.1f}% | "
                f"{tpr:.2f} | {'EXACT' if same_sha else 'DIFF'} | {'PASS' if c['intel_ok'] else 'FAIL'} | "
                f"{c['dflash2_rounds']}/{c['dflash2_accepted']} | {c['suffix_rounds']}/{c['suffix_accepted']} | "
                f"{c['bridge_rounds']}/{c['bridge_accepted']} | {c['tps_gap_pct']:.1f}% |"
            )

        gm_gen_p, gm_gen_c = geomean(gen_prod), geomean(gen_cand)
        gm_brg_p, gm_brg_c = geomean(brg_prod), geomean(brg_cand)
        gm_all_p, gm_all_c = geomean(all_prod), geomean(all_cand)

        d_gen = (gm_gen_c / gm_gen_p - 1.0) * 100.0 if gm_gen_p > 0 else 0.0
        d_brg = (gm_brg_c / gm_brg_p - 1.0) * 100.0 if gm_brg_p > 0 else 0.0
        d_all = (gm_all_c / gm_all_p - 1.0) * 100.0 if gm_all_p > 0 else 0.0

        tot_brg_r = sum(cand["tasks"][t["id"]]["bridge_rounds"] for t in tasks)
        tot_brg_a = sum(cand["tasks"][t["id"]]["bridge_accepted"] for t in tasks)
        tot_df_r = sum(cand["tasks"][t["id"]]["dflash2_rounds"] for t in tasks)
        tot_df_a = sum(cand["tasks"][t["id"]]["dflash2_accepted"] for t in tasks)
        tot_tok = sum(cand["tasks"][t["id"]]["completion_tokens"] for t in tasks)
        tot_rnd = sum(cand["tasks"][t["id"]]["rounds"] for t in tasks)
        tot_miss = sum(cand["tasks"][t["id"]]["short_miss"] for t in tasks)

        summary_lines.append("")
        summary_lines.append(f"- **SHA-256 Parity:** `{parity_ok_cnt}/{len(tasks)}`")
        summary_lines.append(f"- **Intelligence Gate:** `{intel_ok_cnt}/{len(tasks)}`")
        summary_lines.append(f"- **Pure Generation Geomean:** `{gm_gen_p:.1f} -> {gm_gen_c:.1f} tok/s` (`{d_gen:+.2f}%`)")
        summary_lines.append(f"- **Edit/Bridge/Extract Geomean:** `{gm_brg_p:.1f} -> {gm_brg_c:.1f} tok/s` (`{d_brg:+.2f}%`)")
        summary_lines.append(f"- **Overall {len(tasks)}-Task Geomean:** `{gm_all_p:.1f} -> {gm_all_c:.1f} tok/s` (`{d_all:+.2f}%`)")
        summary_lines.append(f"- **Mean Tokens/Round:** `{tot_tok / max(tot_rnd, 1):.2f}` (`{tot_tok}` tokens / `{tot_rnd}` rounds; shortlist misses: `{tot_miss}`)")
        if tot_df_r > 0:
            summary_lines.append(f"- **DFlash2 Activity:** `{tot_df_r}` rounds, `{tot_df_a}` accepted (`{tot_df_a / tot_df_r:.2f}` drafts/round, `+{tot_df_a / tot_df_r + 1.0:.2f}` tok/round)")
        summary_lines.append(f"- **DraftBridge Activity:** `{tot_brg_r}` bridged rounds, `+{tot_brg_a}` extra bridged tokens accepted")
        summary_lines.append(f"- **Anti-False-TPS Audit:** max client-vs-server gap `{max_gap:.2f}%`")
        summary_lines.append(f"- **Thermals & VRAM:** Prod max `{prod['max_junction_c']}C` / `{prod['max_vram_mib']} MiB`, Cand max `{cand['max_junction_c']}C` / `{cand['max_vram_mib']} MiB`")
        summary_lines.append("")

        if intel_ok_cnt != len(tasks) or max_gap > 2.5:
            overall_pass = False

    report_md = "\n".join(summary_lines)
    print("\n" + report_md, flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"{args.tag}_{ts}.md").write_text(report_md, encoding="utf-8")
    (out_dir / f"{args.tag}_{ts}.json").write_text(
        json.dumps({"schedule": schedule, "health": health_map, "agg": agg, "raw": raw_runs}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved report to {out_dir / f'{args.tag}_{ts}.md'}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
