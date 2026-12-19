#!/usr/bin/env python3
"""Evaluate exact 1,243-token BF16-gold NLL & Top-1 agreement for any GGUF via llama-gold-nll."""
import argparse
import json
import os
import pathlib
import subprocess
import tempfile

GOLD_REF = os.environ.get("MUSE_GOLD_REF", "./bf16_gold_ref.json")
BIN = os.environ.get("LLAMA_GOLD_NLL_BIN", "./llama-gold-nll")
BOS_ID = 200000


def summarize(rows: dict, ref_rows: dict) -> dict:
    total = agree = 0
    nll_sum = absd_sum = 0.0
    per_text = {}
    for name, cur in rows.items():
        rr = ref_rows[name]
        assert [x[0] for x in cur] == [y[0] for y in rr], f"Token mismatch on {name}"
        L = len(cur)
        tn = sum(-x[1] for x in cur)
        ta = sum(int(x[2] == y[2]) for x, y in zip(cur, rr))
        td = sum(abs(x[1] - y[1]) for x, y in zip(cur, rr))
        ref_nll = sum(-y[1] for y in rr) / L
        total += L
        agree += ta
        nll_sum += tn
        absd_sum += td
        per_text[name] = {
            "tokens": L,
            "mean_nll": round(tn / L, 5),
            "ref_mean_nll": round(ref_nll, 5),
            "delta_nll": round(tn / L - ref_nll, 5),
            "top1_agree": round(ta / L, 4),
            "mean_abs_dlogprob": round(td / L, 5),
        }
    ref_total = sum(len(ref_rows[k]) for k in rows)
    ref_nll = sum(-y[1] for k in rows for y in ref_rows[k]) / ref_total
    return {
        "tokens": total,
        "mean_nll": round(nll_sum / total, 5),
        "ref_mean_nll": round(ref_nll, 5),
        "delta_nll": round(nll_sum / total - ref_nll, 5),
        "top1_agree": round(agree / total, 4),
        "mean_abs_dlogprob": round(absd_sum / total, 5),
        "per_text": per_text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ctk", default="q4_1")
    ap.add_argument("--ctv", default="q4_1")
    ap.add_argument("--ctk-swa", default="f16")
    ap.add_argument("--ctv-swa", default="f16")
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--gold-ref", default=GOLD_REF)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    gold = json.load(open(args.gold_ref))
    all_ref = {**gold["suite_6texts_rows"], **gold["suite_canonical_rows"]}

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tok_path = tf.name
        for name, rr in all_ref.items():
            ids = [BOS_ID] + [r[0] for r in rr]
            tf.write(name + " " + " ".join(str(x) for x in ids) + "\n")

    try:
        cmd = [
            BIN, "-m", args.model, "--tokens", tok_path,
            "-ctk", args.ctk, "-ctv", args.ctv,
            "--ctk-swa", args.ctk_swa, "--ctv-swa", args.ctv_swa,
            "-ngl", str(args.ngl),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    finally:
        os.unlink(tok_path)

    parsed = {}
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith('{"name":'):
            obj = json.loads(line)
            parsed[obj["name"]] = obj["rows"]

    rows_6 = {k: parsed[k] for k in gold["suite_6texts_rows"]}
    rows_c = {k: parsed[k] for k in gold["suite_canonical_rows"]}
    sum_6 = summarize(rows_6, gold["suite_6texts_rows"])
    sum_c = summarize(rows_c, gold["suite_canonical_rows"])
    sum_comb = summarize({**rows_6, **rows_c}, all_ref)
    rep = {
        "tag": args.tag,
        "model": os.path.basename(args.model),
        "kv": f"{args.ctk}/{args.ctv} (swa {args.ctk_swa}/{args.ctv_swa})",
        "suite_6texts": sum_6,
        "suite_canonical": sum_c,
        "combined": sum_comb,
        "nll_pass": sum_comb["delta_nll"] <= 0.020 and sum_comb["top1_agree"] >= 0.92,
    }
    out_p = pathlib.Path(args.out_json or f"./results/gguf_nll_{args.tag}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(
        f"[GGUF NLL {args.tag}] 6-texts: {sum_6['mean_nll']:.5f} (d={sum_6['delta_nll']:+.5f}, top1={sum_6['top1_agree']*100:.2f}%) | "
        f"canon: {sum_c['mean_nll']:.5f} (d={sum_c['delta_nll']:+.5f}, top1={sum_c['top1_agree']*100:.2f}%) | "
        f"combined: {sum_comb['mean_nll']:.5f} (d={sum_comb['delta_nll']:+.5f}, top1={sum_comb['top1_agree']*100:.2f}%) | PASS={rep['nll_pass']}"
    )


if __name__ == "__main__":
    main()
