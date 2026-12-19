#!/usr/bin/env python3
"""Unified Quality Gate (BF16 Gold NLL/Top-1), Telemetry (Core + VRAM Junction + Hotspot + Power + Clocks + Xids),
Canonical LocalMaxxing Speed Runner, Multi-Stream Sweeper, and Long-Context KV Sweeper for Muse-Glimmer-1.5-30B.
"""
import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone

LMX_BIN = os.path.expanduser("~/.local/bin/lmx")
RIGTOP_DIR = os.environ.get("RIGTOP_SHARE_DIR", os.path.expanduser("~/.local/share/rigtop"))
DEFAULT_GOLD_REF = os.environ.get("MUSE_GOLD_REF", "./bf16_gold_ref.json")

FIXED_TEXTS = {
    "prose": (
        "The history of the bicycle is a story of many inventors working over a long period. "
        "Early designs in the nineteenth century had no pedals at all; riders pushed themselves "
        "along with their feet. Later, cranks and pedals were attached directly to the front wheel, "
        "which led to the high-wheeled machines of the 1870s. These were fast but dangerous, because "
        "a rider sat far above the ground and could be thrown forward by a small obstacle. The safety "
        "bicycle, with two wheels of similar size and a chain driving the rear wheel, appeared in the "
        "1880s and soon became popular with commuters and travelers. Pneumatic rubber tires followed "
        "a few years later, making rough roads much easier to ride and establishing the basic form "
        "that bicycles still use today."
    ),
    "code": (
        "def merge_sorted(a, b):\n"
        '    """Merge two sorted lists into one sorted list."""\n'
        "    result = []\n"
        "    i = j = 0\n"
        "    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n"
        "            result.append(a[i])\n"
        "            i += 1\n"
        "        else:\n"
        "            result.append(b[j])\n"
        "            j += 1\n"
        "    result.extend(a[i:])\n"
        "    result.extend(b[j:])\n"
        "    return result\n\n\n"
        "def binary_search(items, target):\n"
        "    lo, hi = 0, len(items) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if items[mid] == target:\n"
        "            return mid\n"
        "        if items[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    "math": (
        "Problem: A tank is filled by two pipes. The first pipe fills the tank in 6 hours and the second "
        "in 3 hours. How long does it take to fill the tank with both pipes open?\n"
        "Solution: In one hour the first pipe fills 1/6 of the tank and the second fills 1/3 of the tank. "
        "Together they fill 1/6 + 1/3 = 1/6 + 2/6 = 3/6 = 1/2 of the tank per hour. Therefore both pipes "
        "together fill the tank in 2 hours.\n\n"
        "Problem: The sum of three consecutive even integers is 78. What are the integers?\n"
        "Solution: Let the integers be n, n + 2 and n + 4. Then 3n + 6 = 78, so 3n = 72 and n = 24. "
        "The integers are 24, 26 and 28."
    ),
    "news": (
        "City officials announced on Tuesday that the downtown library will reopen next month after a two-year "
        "renovation. The project added a children's reading room, a small recording studio and solar panels on "
        "the roof. Visitors will be able to borrow laptops for up to three hours, and the building will stay "
        "open until nine in the evening on weekdays. The renovation came in slightly under budget, according to "
        "the city's finance department, which credited lower material costs in the second year of construction."
    ),
    "json": (
        '{"order_id": 48213, "status": "shipped", "items": [{"sku": "BK-1042", "name": "Trail runner", '
        '"size": 10.5, "qty": 1, "price": 129.99}, {"sku": "SK-2210", "name": "Wool socks", "size": "L", '
        '"qty": 3, "price": 14.5}], "shipping": {"carrier": "UPS", "tracking": "1Z999AA10123456784", '
        '"estimated_delivery": "2026-12-08"}, "total": 173.49, "currency": "USD"}'
    ),
    "spanish": (
        "La tienda abre a las diez de la ma\u00f1ana y cierra a las ocho de la noche. Los zapatos nuevos llegan el "
        "viernes, pero algunos modelos se venden solo en la tienda f\u00edsica. Si un cliente quiere reservar un par, "
        "puede llamar por tel\u00e9fono o escribir un mensaje, y el equipo le confirmar\u00e1 la talla disponible."
    ),
}

CANONICAL_TEXTS = {
    "reasoning_v1": (
        "You are helping a small robotics club plan a weekend build. Work through each part carefully and show your reasoning.\n\n"
        "1. The club has 7 members and a budget of 412 dollars. A motor driver costs 18.50, a microcontroller 23.75, "
        "and each member wants one of each plus a shared 3D-printer spool at 27.90. After buying everything, they split "
        "the remainder evenly on batteries priced at 6.35 each. How many batteries can they buy in total, and how much money is left over?\n\n"
        "2. Two members disagree about wheel size. Alice says a larger wheel gives more torque at the ground; Ben says it gives more speed. "
        "Explain who is right, what tradeoff is actually involved, and how gear ratio changes the answer.\n\n"
        "3. Write a short, plain-English procedure (six to nine steps) for safely testing a new motor circuit for the first time, "
        "including what to check before applying power.\n\n"
        "4. Finally, propose one creative feature for the robot that would be unusual for a club project, and give two concrete risks "
        "with how you would mitigate each.\n\n"
        "Answer all four parts in order with clear headings."
    ),
    "code_v1": (
        "Implement a small command-line tool in Python called `logtally`.\n\n"
        "Requirements:\n"
        "- It reads newline-delimited JSON log records from stdin. Each record has `ts` (ISO-8601 string), "
        "`level` (one of DEBUG, INFO, WARN, ERROR), `service` (string), and optional `latency_ms` (number).\n"
        "- It prints, per service, the count of records by level and the p50 and p95 of `latency_ms` (ignore records without latency).\n"
        "- Malformed lines must be counted and reported at the end, never crash the program.\n"
        "- Support a `--since <ISO timestamp>` flag that drops earlier records.\n"
        "- Use only the standard library.\n\n"
        "After the code, explain in two or three sentences how you computed percentiles and why you chose that method, "
        "then list three edge cases a unit test suite should cover."
    ),
}


def http_post(url: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_xid_lines() -> list:
    r = subprocess.run(
        ["journalctl", "-k", "--no-pager", "-b"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return []
    return [ln for ln in r.stdout.splitlines() if "NVRM: Xid" in ln]


def read_bar0_gddr6x(gpu_indices: list) -> dict:
    g3090 = [g for g in gpu_indices if g in [int(x) for x in os.environ.get("GDDR6X_GPUS", "").split(",") if x.strip()]]
    if not g3090:
        return {}
    r = subprocess.run(
        ["sudo", "-n", os.environ.get("GDDR6X_TEMP_BIN", "/usr/local/bin/gddr6x_temp")],
        capture_output=True,
        text=True,
    )
    res = {}
    if r.returncode == 0:
        for m in re.finditer(r"GPU\s+(\d+)\s+\([^)]+\):\s+GDDR6X_junction=([0-9.]+)", r.stdout):
            idx = int(m.group(1))
            if idx in g3090:
                res[idx] = float(m.group(2))
    return res


class TelemetryMonitor:
    """Samples Core, VRAM Junction (NvAPI), Hotspot (NvAPI), Fan, Power, Clocks, VRAM, Throttle at 1s."""

    def __init__(self, gpu_indices: list, core_limit_c: float = 80.0, vram_limit_c: float = 98.0, interval: float = 1.0):
        self.gpu_indices = sorted(set(gpu_indices))
        self.gpu_arg = ",".join(str(g) for g in self.gpu_indices)
        self.core_limit_c = core_limit_c
        self.vram_limit_c = vram_limit_c
        self.interval = interval
        self.samples = {g: [] for g in self.gpu_indices}
        self.total_power_samples = []
        self.thermal_abort = False
        self.thermal_abort_reason = ""
        self._stop = threading.Event()
        self._thread = None
        self._mc = None

    def _init_nvapi(self):
        try:
            if RIGTOP_DIR not in sys.path:
                sys.path.insert(0, RIGTOP_DIR)
            from thermals import MemoryChannels
            self._mc = MemoryChannels()
        except Exception as e:
            print(f"[WARN] NvAPI MemoryChannels init failed: {e}", file=sys.stderr)
            self._mc = None

    def _sample_once(self):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    self.gpu_arg,
                    "--query-gpu=index,pci.bus_id,temperature.gpu,fan.speed,power.draw,clocks.sm,clocks.mem,pstate,memory.used,utilization.gpu,clocks_event_reasons.active",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
        except Exception:
            return

        cards = []
        for line in out.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 11:
                continue
            try:
                cards.append({
                    "index": int(p[0]),
                    "bus": p[1],
                    "core": float(p[2]),
                    "fan": float(p[3]) if p[3] not in ("N/A", "[N/A]", "") else None,
                    "power_w": float(p[4]),
                    "sm_mhz": float(p[5]),
                    "mem_mhz": float(p[6]),
                    "pstate": p[7],
                    "vram_mib": float(p[8]),
                    "util_pct": float(p[9]),
                    "throttle_hex": p[10],
                })
            except Exception:
                continue

        if self._mc is not None and cards:
            try:
                self._mc.fill(cards)
            except Exception:
                pass

        ts = time.time()
        busy_pwr = 0.0
        any_busy = False
        for c in cards:
            idx = c["index"]
            if idx not in self.samples:
                continue
            c["ts"] = ts
            self.samples[idx].append(c)
            if c["util_pct"] >= 5 or c["pstate"] in ("P0", "P1", "P2"):
                any_busy = True
            busy_pwr += c["power_w"]
            if c["core"] > self.core_limit_c:
                self.thermal_abort = True
                self.thermal_abort_reason = f"GPU {idx} Core {c['core']:.1f}C > {self.core_limit_c}C"
            vj = c.get("junction")
            if vj is not None and vj >= self.vram_limit_c:
                self.thermal_abort = True
                self.thermal_abort_reason = f"GPU {idx} VRAM junction {vj:.1f}C >= {self.vram_limit_c}C"
        if any_busy and cards:
            self.total_power_samples.append(busy_pwr)

    def _run(self):
        self._init_nvapi()
        try:
            while not self._stop.is_set():
                self._sample_once()
                self._stop.wait(self.interval)
        finally:
            if self._mc is not None:
                try:
                    self._mc.close()
                except Exception:
                    pass

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self.summarize()

    def summarize(self) -> dict:
        per_gpu = {}
        all_cores, all_vram_j, all_hot = [], [], []
        all_peak_vram_mib = 0.0
        for g in self.gpu_indices:
            lst = self.samples.get(g, [])
            if not lst:
                per_gpu[f"gpu{g}"] = {"samples": 0}
                continue
            busy = [x for x in lst if x["util_pct"] >= 5 or x["pstate"] in ("P0", "P1", "P2")]
            src = busy if busy else lst
            cores = [x["core"] for x in lst]
            vjs = [x["junction"] for x in lst if x.get("junction") is not None]
            hots = [x["hotspot"] for x in lst if x.get("hotspot") is not None]
            fans = [x["fan"] for x in lst if x.get("fan") is not None]
            pwrs = [x["power_w"] for x in src]
            sms = [x["sm_mhz"] for x in src]
            mems = [x["mem_mhz"] for x in src]
            vrams = [x["vram_mib"] for x in lst]
            non_idle_thr = sorted(
                set(
                    x["throttle_hex"]
                    for x in src
                    if x["throttle_hex"].lower() not in ("0x0000000000000000", "0x0000000000000001", "not active")
                )
            )
            all_cores.extend(cores)
            all_vram_j.extend(vjs)
            all_hot.extend(hots)
            all_peak_vram_mib = max(all_peak_vram_mib, max(vrams))
            per_gpu[f"gpu{g}"] = {
                "samples": len(lst),
                "busy_samples": len(busy),
                "pstates": sorted(set(x["pstate"] for x in src)),
                "core_median_c": round(statistics.median(cores), 1),
                "core_max_c": round(max(cores), 1),
                "vram_junc_median_c": round(statistics.median(vjs), 1) if vjs else None,
                "vram_junc_max_c": round(max(vjs), 1) if vjs else None,
                "hotspot_median_c": round(statistics.median(hots), 1) if hots else None,
                "hotspot_max_c": round(max(hots), 1) if hots else None,
                "fan_max_pct": round(max(fans), 1) if fans else None,
                "power_avg_w": round(sum(pwrs) / len(pwrs), 1),
                "power_max_w": round(max(pwrs), 1),
                "sm_median_mhz": round(statistics.median(sms), 1),
                "sm_max_mhz": round(max(sms), 1),
                "mem_busy_mhz": sorted(set(int(round(m)) for m in mems)),
                "peak_vram_mib": round(max(vrams), 1),
                "peak_vram_gib": round(max(vrams) / 1024.0, 2),
                "throttle_non_idle": non_idle_thr,
            }
        return {
            "gpus": self.gpu_indices,
            "per_gpu": per_gpu,
            "aggregate": {
                "core_median_c": round(statistics.median(all_cores), 1) if all_cores else None,
                "core_max_c": round(max(all_cores), 1) if all_cores else None,
                "vram_junc_median_c": round(statistics.median(all_vram_j), 1) if all_vram_j else None,
                "vram_junc_max_c": round(max(all_vram_j), 1) if all_vram_j else None,
                "hotspot_median_c": round(statistics.median(all_hot), 1) if all_hot else None,
                "hotspot_max_c": round(max(all_hot), 1) if all_hot else None,
                "total_power_avg_w": round(sum(self.total_power_samples) / len(self.total_power_samples), 1) if self.total_power_samples else None,
                "total_power_max_w": round(max(self.total_power_samples), 1) if self.total_power_samples else None,
                "peak_vram_per_gpu_mib": round(all_peak_vram_mib, 1),
                "peak_vram_per_gpu_gib": round(all_peak_vram_mib / 1024.0, 2),
                "thermal_abort": self.thermal_abort,
                "thermal_abort_reason": self.thermal_abort_reason,
            },
        }


def score_text_vllm(base_url: str, model: str, text: str) -> list:
    """Returns list of [act_id, act_lp, top1_id, top1_lp, act_str, top1_str] for positions 1..N-1."""
    res = http_post(
        base_url.rstrip("/") + "/v1/completions",
        {
            "model": model,
            "prompt": text,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 1,
        },
        timeout=600,
    )
    rows = res["choices"][0]["prompt_logprobs"]
    out = []
    for pos in rows[1:]:
        if not pos:
            continue
        items = [(int(t), v) for t, v in pos.items()]
        if len(items) == 1:
            act_id, act_v = items[0]
            top_id, top_v = items[0]
        else:
            non_r1 = [kv for kv in items if kv[1].get("rank", 1) > 1]
            r1 = [kv for kv in items if kv[1].get("rank", 1) == 1]
            top_id, top_v = r1[0] if r1 else min(items, key=lambda kv: kv[1].get("rank", 999999))
            act_id, act_v = non_r1[0] if non_r1 else items[0]
        out.append([
            act_id,
            float(act_v["logprob"]),
            top_id,
            float(top_v["logprob"]),
            str(act_v.get("decoded_token", "")),
            str(top_v.get("decoded_token", "")),
        ])
    return out


def score_text_sglang(base_url: str, model: str, text: str) -> list:
    """Uses SGLang native /generate return_logprob=True, top_logprobs_num=1."""
    res = http_post(
        base_url.rstrip("/") + "/generate",
        {
            "text": text,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True,
            "logprob_start_len": 0,
            "top_logprobs_num": 1,
            "return_text_in_logprobs": True,
        },
        timeout=600,
    )
    meta = res["meta_info"]
    in_lps = meta["input_token_logprobs"]
    top_lps = meta["input_top_logprobs"]
    out = []
    for i in range(1, len(in_lps)):
        row = in_lps[i]
        act_lp = float(row[0]) if row[0] is not None else -20.0
        act_id = int(row[1])
        act_str = str(row[2]) if len(row) > 2 and row[2] is not None else ""
        trow = top_lps[i][0] if top_lps[i] else [act_lp, act_id, act_str]
        top_lp = float(trow[0])
        top_id = int(trow[1])
        top_str = str(trow[2]) if len(trow) > 2 and trow[2] is not None else ""
        out.append([act_id, act_lp, top_id, top_lp, act_str, top_str])
    return out


def score_text_llamacpp(base_url: str, model: str, text: str, ref_rows, detok_cache: dict) -> list:
    """Uses llama-server /tokenize + /v1/completions echo=True logprobs=1, resolving exact top1 via /detokenize."""
    b = base_url.rstrip("/")
    toks = None
    if ref_rows is not None:
        exp_ids = [r[0] for r in ref_rows]
        t_no = http_post(b + "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
        t_yes = http_post(b + "/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
        if t_no[1:] == exp_ids:
            toks = t_no
        elif t_yes[1:] == exp_ids:
            toks = t_yes
        elif t_no == exp_ids and len(t_yes) == len(t_no) + 1:
            toks = t_yes
        else:
            bos = t_yes[0] if (len(t_yes) == len(t_no) + 1) else None
            if bos is not None:
                toks = [bos] + exp_ids
            else:
                raise RuntimeError(
                    f"llama.cpp token mismatch: len(t_no)={len(t_no)} len(t_yes)={len(t_yes)} exp={len(exp_ids)} "
                    f"t_no[:4]={t_no[:4]} t_yes[:4]={t_yes[:4]} exp[:4]={exp_ids[:4]}"
                )
    else:
        toks = http_post(b + "/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]

    res = http_post(
        b + "/v1/completions",
        {
            "model": model,
            "prompt": toks,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "temperature": 0.0,
        },
        timeout=600,
    )
    lp_obj = res["choices"][0]["logprobs"]
    tlp = lp_obj["token_logprobs"][1:]
    tstrs = lp_obj.get("tokens", [""] * (len(tlp) + 1))[1:]
    tops = lp_obj.get("top_logprobs", [{}] * (len(tlp) + 1))[1:]
    act_ids = toks[1:]

    def detok(tid: int) -> str:
        if tid not in detok_cache:
            detok_cache[tid] = http_post(b + "/detokenize", {"tokens": [tid]}).get("content", "")
        return detok_cache[tid]

    out = []
    for i, (aid, clp, astr, tdict) in enumerate(zip(act_ids, tlp, tstrs, tops)):
        clp_f = float(clp) if clp is not None else -20.0
        if isinstance(tdict, dict) and tdict:
            top_str, top_lp = max(tdict.items(), key=lambda kv: float(kv[1]))
            top_lp_f = float(top_lp)
        else:
            top_str, top_lp_f = astr, clp_f
        top_id = -1
        if top_str == astr or abs(clp_f - top_lp_f) < 1e-5:
            top_id = aid
        elif ref_rows is not None:
            ref_top_id = ref_rows[i][2]
            if top_str == ref_rows[i][5] or top_str == detok(ref_top_id):
                top_id = ref_top_id
        out.append([aid, clp_f, top_id, top_lp_f, str(astr), str(top_str)])
    return out


def score_suite(base_url: str, model: str, engine: str, texts: dict, ref_suite=None) -> dict:
    detok_cache = {}
    rows_out = {}
    eng_l = engine.lower()
    for name, text in texts.items():
        r_ref = ref_suite[name] if ref_suite else None
        if eng_l == "sglang":
            try:
                rows_out[name] = score_text_sglang(base_url, model, text)
            except Exception:
                rows_out[name] = score_text_vllm(base_url, model, text)
        elif eng_l in ("llama.cpp", "llamacpp", "llama-server"):
            rows_out[name] = score_text_llamacpp(base_url, model, text, r_ref, detok_cache)
        else:
            try:
                rows_out[name] = score_text_vllm(base_url, model, text)
            except Exception:
                rows_out[name] = score_text_llamacpp(base_url, model, text, r_ref, detok_cache)
    return rows_out


def summarize_suite(rows: dict, ref_rows=None) -> dict:
    total = 0
    nll_sum = 0.0
    agree = 0
    absd_sum = 0.0
    per_text = {}
    for name, cur in rows.items():
        tn = sum(-x[1] for x in cur)
        L = len(cur)
        total += L
        nll_sum += tn
        entry = {"tokens": L, "mean_nll": round(tn / L, 5)}
        if ref_rows is not None:
            rr = ref_rows[name]
            if [x[0] for x in cur] != [x[0] for x in rr]:
                raise RuntimeError(f"Tokenization mismatch on {name}: cur={len(cur)} ref={len(rr)}")
            ta = 0
            td = 0.0
            for x, y in zip(cur, rr):
                is_match = (x[2] == y[2]) if x[2] >= 0 else (x[5] == y[5])
                ta += int(is_match)
                td += abs(x[1] - y[1])
            agree += ta
            absd_sum += td
            ref_nll = sum(-y[1] for y in rr) / L
            entry["ref_mean_nll"] = round(ref_nll, 5)
            entry["delta_nll"] = round(tn / L - ref_nll, 5)
            entry["top1_agree"] = round(ta / L, 4)
            entry["mean_abs_dlogprob"] = round(td / L, 5)
        per_text[name] = entry

    res = {
        "tokens": total,
        "mean_nll": round(nll_sum / total, 5),
        "per_text": per_text,
    }
    if ref_rows is not None:
        ref_total = sum(len(ref_rows[k]) for k in rows)
        ref_nll = sum(-y[1] for k in rows for y in ref_rows[k]) / ref_total
        res["ref_mean_nll"] = round(ref_nll, 5)
        res["delta_nll"] = round((nll_sum / total) - ref_nll, 5)
        res["top1_agree"] = round(agree / total, 4)
        res["mean_abs_dlogprob"] = round(absd_sum / total, 5)
    return res


def run_sanity_check(base_url: str, model: str) -> dict:
    """Run greedy chat completions on reasoning-v1 & code-v1."""
    checks = {}
    for name, prompt in CANONICAL_TEXTS.items():
        t0 = time.perf_counter()
        res = http_post(
            base_url.rstrip("/") + "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1024,
                "temperature": 0.0,
            },
            timeout=300,
        )
        dt = time.perf_counter() - t0
        msg = res["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = res.get("usage") or {}
        full_text = (reasoning + "\n" + content).strip()
        if name == "reasoning_v1":
            math_ok = ("88.35" in full_text) or ("323.65" in full_text) or ("295.75" in full_text)
            ok = len(full_text) > 200 and math_ok
        else:
            ok = ("def " in full_text or "logtally" in full_text) and len(full_text) > 200
        checks[name] = {
            "ok": ok,
            "thinking_active": bool(reasoning) or ("<think>" in content) or ("<|thought|>" in content),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "elapsed_s": round(dt, 2),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "sample_head": full_text[:300],
        }
    return checks


def run_lmx_speed_test(
    base_url: str,
    lmx_engine: str,
    served_model: str,
    hf_id: str,
    quant: str,
    hardware_json: str,
    prompt_id: str,
    max_tokens: int,
    concurrency: int,
    warmup: int,
    iters: int,
    out_json: str,
) -> dict:
    cmd = [
        LMX_BIN,
        "speed-test",
        "run",
        lmx_engine,
        "--mode",
        "remote",
        "--base-url",
        base_url.rstrip("/"),
        "--served-model",
        served_model,
        "--hf-id",
        hf_id,
        "--quantization",
        quant,
        "--backend",
        "cuda",
        "--hardware",
        hardware_json,
        "--canonical-prompt",
        prompt_id,
        "--max-tokens",
        str(max_tokens),
        "--concurrency",
        str(concurrency),
        "--warmup",
        str(warmup),
        "--iterations",
        str(iters),
        "--out",
        out_json,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": f"rc={r.returncode}", "stdout": r.stdout[-1000:], "stderr": r.stderr[-1000:]}
    raw = json.load(open(out_json))
    p = raw.get("payload", raw)
    ef = p.get("engineFlags") or {}
    iter_speeds = []
    for m in re.finditer(r"iter(?:ation)?\s*\d+[^0-9]*([0-9]+\.[0-9]+)\s*tok/s", r.stdout + "\n" + r.stderr, re.I):
        iter_speeds.append(float(m.group(1)))
    return {
        "prompt": prompt_id,
        "concurrency": concurrency,
        "iterations": iters,
        "tokSOut": p.get("tokSOut"),
        "tokSPrefill": p.get("tokSPrefill"),
        "ttftMs": p.get("ttftMs"),
        "outputTokens": p.get("outputTokens"),
        "promptTokens": p.get("promptTokens"),
        "specAcceptedTokens": ef.get("specAcceptedTokens"),
        "specDraftTokens": ef.get("specDraftTokens"),
        "specAcceptanceRate": ef.get("specAcceptanceRate"),
        "specMeanAcceptedLength": ef.get("specMeanAcceptedLength"),
        "iter_speeds": iter_speeds,
        "out_json": out_json,
    }


def run_kv_sweep(base_url: str, model: str, depths: list, out_path: str) -> list:
    block = (
        "The deterministic packet scheduler distributes incoming sensor frames across sixteen ring buffers "
        "with monotonic sequence counters and bounded latency guarantees for downstream telemetry consumers. "
        "Each ring buffer maintains aligned read and write indices, checksum validation over sixty-four-byte "
        "cache lines, and zero-copy handoff to worker threads when watermark thresholds are exceeded. "
    )
    results = []
    for idx, d in enumerate(depths):
        n_reps = max(1, int((d - 300) / 59))
        nonce = f"KVRUN_{idx}_{int(time.time()*1000)}: "
        prompt = nonce + (block * n_reps) + "\nSummarize the architecture in three concise technical sentences."
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 96,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8")
        req = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions",
            body,
            {"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        t_first = None
        out_chunks = 0
        usage = None
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                for raw in r:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    ch = ev.get("choices") or []
                    if ch:
                        delta = ch[0].get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            out_chunks += 1
            t_end = time.perf_counter()
            pt = (usage or {}).get("prompt_tokens", d)
            ct = (usage or {}).get("completion_tokens", out_chunks)
            ttft = (t_first - t0) if t_first else (t_end - t0)
            dec_s = max(1e-6, t_end - (t_first or t_end))
            row = {
                "target_depth": d,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "ttft_s": round(ttft, 3),
                "prefill_tps": round(pt / max(1e-6, ttft), 1),
                "decode_tps": round(max(1, ct - 1) / dec_s, 1) if ct > 1 else 0.0,
            }
            print("KV_SWEEP:", json.dumps(row), flush=True)
            results.append(row)
        except Exception as e:
            row = {"target_depth": d, "error": str(e)[:200]}
            print("KV_SWEEP ERR:", json.dumps(row), flush=True)
            results.append(row)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["capture-gold", "verify", "telemetry-selftest"], required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--engine", default="vllm", help="vllm|sglang|llama.cpp|custom")
    ap.add_argument("--served-model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--hf-id", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--quant", default="BF16")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--hardware", default="")
    ap.add_argument("--gold-ref", default=DEFAULT_GOLD_REF)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--prompts", default="reasoning-v1,code-v1")
    ap.add_argument("--multi-conc", default="", help="Optional comma list e.g. 4,8 (local report only)")
    ap.add_argument("--kv-depths", default="", help="Optional comma list e.g. 16384,65536,131072,262144,524288,1000000")
    ap.add_argument("--skip-nll", action="store_true")
    ap.add_argument("--skip-lmx", action="store_true")
    ap.add_argument("--sanity-check", action="store_true")
    ap.add_argument("--max-delta-nll", type=float, default=0.020)
    ap.add_argument("--min-top1", type=float, default=0.92)
    args = ap.parse_args()

    gpu_indices = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if args.mode == "telemetry-selftest":
        mon = TelemetryMonitor(gpu_indices, interval=0.5)
        mon.start()
        time.sleep(1.5)
        telem = mon.stop()
        bar0 = read_bar0_gddr6x(gpu_indices)
        xids = len(get_xid_lines())
        print(json.dumps({"telemetry": telem, "bar0_gddr6x": bar0, "boot_xids": xids}, indent=2))
        return

    if not args.skip_lmx and args.mode == "verify" and args.iters % 2 == 0:
        raise SystemExit(f"[ERROR] --iters must be odd (e.g. 3 or 7), got {args.iters}")

    out_dir = pathlib.Path(args.out_dir or f"./results/{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_xids = get_xid_lines()
    pre_bar0 = read_bar0_gddr6x(gpu_indices)
    mon = TelemetryMonitor(gpu_indices)
    mon.start()

    summary = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "tag": args.tag,
        "mode": args.mode,
        "engine": args.engine,
        "served_model": args.served_model,
        "hf_id": args.hf_id,
        "quant": args.quant,
        "gpus": gpu_indices,
        "pre_bar0_gddr6x": pre_bar0,
        "pre_xid_count": len(pre_xids),
    }

    try:
        if args.mode == "capture-gold":
            print("[GOLD] Scoring 6 fixed texts + canonical prompts on BF16 reference...", flush=True)
            rows_6 = score_suite(args.base_url, args.served_model, args.engine, FIXED_TEXTS)
            rows_canon = score_suite(args.base_url, args.served_model, args.engine, CANONICAL_TEXTS)
            sum_6 = summarize_suite(rows_6)
            sum_canon = summarize_suite(rows_canon)
            combined_rows = {**rows_6, **rows_canon}
            sum_comb = summarize_suite(combined_rows)
            sanity = run_sanity_check(args.base_url, args.served_model)

            gold_obj = {
                "ts_utc": summary["ts_utc"],
                "model": args.hf_id,
                "served_model": args.served_model,
                "engine": args.engine,
                "quant": args.quant,
                "suite_6texts_summary": sum_6,
                "suite_canonical_summary": sum_canon,
                "combined_summary": sum_comb,
                "suite_6texts_rows": rows_6,
                "suite_canonical_rows": rows_canon,
                "greedy_sanity": sanity,
            }
            gold_path = pathlib.Path(args.gold_ref)
            gold_path.parent.mkdir(parents=True, exist_ok=True)
            gold_path.write_text(json.dumps(gold_obj, indent=2))
            summary["gold_ref_path"] = str(gold_path)
            summary["suite_6texts"] = sum_6
            summary["suite_canonical"] = sum_canon
            summary["combined"] = sum_comb
            summary["greedy_sanity"] = sanity
            print(
                f"[GOLD CAPTURED] 6-texts ({sum_6['tokens']}t): NLL={sum_6['mean_nll']} | "
                f"canonical ({sum_canon['tokens']}t): NLL={sum_canon['mean_nll']} | "
                f"combined ({sum_comb['tokens']}t): NLL={sum_comb['mean_nll']}",
                flush=True,
            )
        else:
            if not args.skip_nll:
                gold = json.load(open(args.gold_ref))
                print("[NLL] Comparing against BF16 Gold ref...", flush=True)
                rows_6 = score_suite(args.base_url, args.served_model, args.engine, FIXED_TEXTS, gold["suite_6texts_rows"])
                rows_canon = score_suite(args.base_url, args.served_model, args.engine, CANONICAL_TEXTS, gold["suite_canonical_rows"])
                sum_6 = summarize_suite(rows_6, gold["suite_6texts_rows"])
                sum_canon = summarize_suite(rows_canon, gold["suite_canonical_rows"])
                sum_comb = summarize_suite(
                    {**rows_6, **rows_canon},
                    {**gold["suite_6texts_rows"], **gold["suite_canonical_rows"]},
                )
                nll_rep = {"suite_6texts": sum_6, "suite_canonical": sum_canon, "combined": sum_comb}
                (out_dir / "nll_report.json").write_text(json.dumps(nll_rep, indent=2))
                summary["nll"] = nll_rep
                print(
                    f"[NLL RESULT] 6-texts: {sum_6['mean_nll']:.5f} (d={sum_6['delta_nll']:+.5f}, top1={sum_6['top1_agree']*100:.2f}%) | "
                    f"canon: {sum_canon['mean_nll']:.5f} (d={sum_canon['delta_nll']:+.5f}, top1={sum_canon['top1_agree']*100:.2f}%) | "
                    f"combined: {sum_comb['mean_nll']:.5f} (d={sum_comb['delta_nll']:+.5f}, top1={sum_comb['top1_agree']*100:.2f}%)",
                    flush=True,
                )

            if args.sanity_check:
                print("[SANITY] Running greedy reasoning-v1 + code-v1 check...", flush=True)
                summary["sanity"] = run_sanity_check(args.base_url, args.served_model)

            if not args.skip_lmx:
                if not args.hardware:
                    raise SystemExit("[ERROR] --hardware is required when running LMX speed tests")
                lmx_eng = args.engine if args.engine in ("vllm", "sglang", "llama.cpp", "custom") else "custom"
                summary["lmx_b1"] = {}
                for pid in [p.strip() for p in args.prompts.split(",") if p.strip()]:
                    ptag = "r1" if pid == "reasoning-v1" else ("c1" if pid == "code-v1" else pid)
                    print(f"[LMX b=1] Running {pid} (iters={args.iters}, out={args.max_tokens})...", flush=True)
                    res = run_lmx_speed_test(
                        args.base_url, lmx_eng, args.served_model, args.hf_id, args.quant,
                        args.hardware, pid, args.max_tokens, 1, args.warmup, args.iters,
                        str(out_dir / f"lmx_{ptag}.json"),
                    )
                    summary["lmx_b1"][ptag] = res
                    print(
                        f"  -> {ptag}: tokSOut={res.get('tokSOut')} prefill={res.get('tokSPrefill')} "
                        f"ttftMs={res.get('ttftMs')} outTok={res.get('outputTokens')} "
                        f"spec={res.get('specAcceptedTokens')}/{res.get('specDraftTokens')}",
                        flush=True,
                    )

            if args.multi_conc:
                lmx_eng = args.engine if args.engine in ("vllm", "sglang", "llama.cpp", "custom") else "custom"
                summary["local_multi_stream"] = {}
                for c_str in [x.strip() for x in args.multi_conc.split(",") if x.strip()]:
                    c = int(c_str)
                    print(f"[MULTI c={c}] Running local code-v1 c={c} (NOT for b=1 submission)...", flush=True)
                    res = run_lmx_speed_test(
                        args.base_url, lmx_eng, args.served_model, args.hf_id, args.quant,
                        args.hardware, "code-v1", args.max_tokens, c, 1, 3,
                        str(out_dir / f"local_multi_c{c}.json"),
                    )
                    summary["local_multi_stream"][f"c{c}"] = res

            if args.kv_depths:
                depths = [int(x.strip()) for x in args.kv_depths.split(",") if x.strip()]
                print(f"[KV SWEEP] Running depths={depths}...", flush=True)
                summary["kv_sweep"] = run_kv_sweep(args.base_url, args.served_model, depths, str(out_dir / "kv_sweep.json"))
    finally:
        telem = mon.stop()
        post_bar0 = read_bar0_gddr6x(gpu_indices)
        post_xids = get_xid_lines()
        new_xids = post_xids[len(pre_xids):] if len(post_xids) >= len(pre_xids) else post_xids
        summary["telemetry"] = telem
        summary["post_bar0_gddr6x"] = post_bar0
        summary["post_xid_count"] = len(post_xids)
        summary["new_xids"] = new_xids

        agg = telem["aggregate"]
        gates = {
            "xids_pass": len(new_xids) == 0,
            "thermal_pass": not agg.get("thermal_abort", False),
        }
        if "nll" in summary:
            c_nll = summary["nll"]["combined"]
            gates["nll_pass"] = (
                c_nll["delta_nll"] <= args.max_delta_nll and c_nll["top1_agree"] >= args.min_top1
            )
        gates["all_pass"] = all(gates.values())
        summary["gates"] = gates
        (out_dir / "verification_summary.json").write_text(json.dumps(summary, indent=2))
        print(
            f"[SUMMARY {args.tag}] Core med/max={agg.get('core_median_c')}/{agg.get('core_max_c')}C | "
            f"VRAM med/max={agg.get('vram_junc_median_c')}/{agg.get('vram_junc_max_c')}C | "
            f"Hotspot max={agg.get('hotspot_max_c')}C | TotalPwr avg/max={agg.get('total_power_avg_w')}/{agg.get('total_power_max_w')}W | "
            f"PkVRAM={agg.get('peak_vram_per_gpu_gib')}GiB | NewXids={len(new_xids)} | GATES={gates}",
            flush=True,
        )
        if not gates["xids_pass"] or not gates["thermal_pass"]:
            sys.exit(10)


if __name__ == "__main__":
    main()
