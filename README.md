# Muse-Glimmer-1.5-30B Optimization & Verification Guide (RTX 3090 SM86 & RTX 5060 Ti 16 GB SM120)

Verified serving recipes, BF16-Gold NLL/Top-1 quality gating, `16K-983K` (~1M) KV cache sweeps, and multi-stream benchmarks for **`meta-models/Muse-Glimmer-1.5-30B`** across **6 hardware tiers**: **`4x / 2x / 1x / 6x RTX 3090 24 GB`** (SM86 Ampere) and **`2x / 1x RTX 5060 Ti 16 GB`** (SM120 Blackwell).

Every submitted configuration passed a `1,243`-token exact token-matched BF16-Gold quality gate, `0` new kernel Xids, thermal guards (`Core <= 80 C`, `VRAM junction <= 98 C`), and odd 7-iteration quiet-CPU `b=1` LocalMaxxing verification (`30/30 APPROVED`, `verifiedRun=True`). All RTX 5060 Ti 16 GB LocalMaxxing runs are mapped under the canonical `NVIDIA GeForce RTX 5060 Ti 16GB` entry (`vramGb: 16`). On LocalMaxxing, 24/30 verified runs (4 BF16 + 20 consolidated NVFP4/FP8/GGUF runs) appear directly on `meta-models/Muse-Glimmer-1.5-30B`; the 6 Meta `Q4_K` GGUF runs remain on `meta-models/Muse-Glimmer-1.5-30B-GGUF` to avoid the `modelFile` mismatch check.

- **Interactive Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/muse-glimmer-1.5-30b-sm86-sm120-tuning`](https://huggingface.co/datasets/ronburgundyswanson/muse-glimmer-1.5-30b-sm86-sm120-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)

---

## Model Overview

`Muse-Glimmer-1.5-30B` is a **29.6B dense multimodal transformer** with 52 layers repeating `[SWA-2048, SWA-2048, SWA-2048, Global]`, `32 Q / 2 KV` heads (RoPE on local SWA layers, NoPE on global layers), ~1.8B ViT-G/14 perception encoder, native `1M+` context, and default Thinking ON (`reasoning_effort=xhigh`). Unlike sparse MoEs (`Qwen4-35B-A3B`, 3B active), every forward pass evaluates all ~27.8B language parameters, making **5-layer DFlash-2 speculative decoding (`k=15-16`, `4.6x-5.2x` speedup on reasoning)** and **KV-head alignment (`num_kv_heads = 2` -> zero KV duplication at `TP=2`)** the primary levers.

---

## Headline Verified `iters=7` Scoreboard (`b=1`, `out=1024`, Thinking ON, `0` Xids)

| Hardware Tier | Role / Precision | Engine & Stack | Context (KV Pool) + Vision | Verified `R1` (tok/s) | Verified `C1` (tok/s) | Prefill `R1 / C1` (tok/s) | Avg W | Core / VRAM Junc (Med/Max C) | Quality Gate vs BF16 Gold |
|---|---|---|---|---:|---:|---:|---:|---|---|
| **`4x RTX 3090`** | 4-bit Top Speed | `vLLM #75696` `HummingNvFp4` (W4A16) + `TP4_HIERAR <=64KB` + DFlash-2 | **`1M`** (`2.42M` BF16 KV) + Vis | **358.0** | **282.5** | 3,931 / 4,004 | 1,036.5 | `39/49` \| `48/56` | **PASS** (`+0.00722` 6t / `94.77%` comb) |
| **`4x RTX 3090`** | 8-bit Precision | `vLLM #75696` `HummingFp8` (`FP8_BLOCK`) + `PyNCCL` + BF16 DFlash-2 | **`1M`** (`1.64M` BF16 KV) + Vis | **301.8** | **204.0** | 3,540 / 3,438 | 1,160.5 | `51/62` \| `60/70` | **PASS** (`-0.00085` 6t / `98.55%` comb) |
| **`4x RTX 3090`** | Full BF16 `1M` | `vLLM #75696` **Full BF16** + NVFP4 DFlash-2 + `PyNCCL` | **`1M`** (`1.10M` BF16 KV) LM | **220.6** | **148.5** | 3,081 / 3,032 | 1,222.4 | `59/69` \| `72/82` | **PASS** (`+0.00125` 6t / `99.36%` comb) |
| **`4x RTX 3090`** | Full BF16 + Vis | `vLLM #75696` **Full BF16** + BF16 DFlash-2 + `TP4_HIERAR <=64KB` | **`512K`** (`699K` BF16 KV) + Vis | **221.4** | **136.3** | 3,769 / 3,394 | 1,216.6 | `61/70` \| `75/84` | **GOLD** (`0.94466` 6t / `1.16946` comb) |
| **`2x RTX 3090`** | 4-bit Sweet Spot | `vLLM #75696` `HummingNvFp4` (W4A16) + `CUSTOM` NVLink4 + DFlash-2 | **`1M`** (`1.71M` BF16 KV) + Vis | **345.4** | **261.9** | 2,416 / 2,556 | 607.2 | `46/62` \| `60/80` | **PASS** (`+0.00722` 6t / `94.77%` comb) |
| **`2x RTX 3090`** | 8-bit NVLink4 | `vLLM #75696` `HummingFp8` (`FP8_BLOCK`) + `CUSTOM` NVLink4 + DFlash-2 | **`512K`** (`789K` BF16 KV) LM | **259.7** | **186.1** | 2,353 / 2,531 | 609.8 | `46.5/64` \| `64/84` | **PASS** (`-0.00085` 6t / `98.55%` comb) |
| **`1x RTX 3090`** | 4-bit Speed | `vLLM #75696` `HummingNvFp4` (W4A16) + DFlash-2 | **`256K`** (`296K` BF16 KV) LM | **227.8** | **172.0** | 1,471 / 1,712 | 305.6 | `44/46` \| `62/66` | **PASS** (`+0.00722` 6t / `94.77%` comb) |
| **`1x RTX 3090`** | 4-bit + Vision | `llama.cpp` (`master`+PR `#35154`) Meta `Q4_K` + hybrid `q4_1/f16` KV + DFlash-2 | **`256K`** + Vis | **162.8** | **125.7** | 1,232 / 1,195 | 303.4 | `46/48` \| `64/68` | **PASS 6t** (`+0.00458` / `94.82%`) |
| **`1x RTX 3090`** | Native `1M` Local* | `muse-inference 0.1.0rc5` `cuda-int4-text` (ExecuTorch+Helion+DFlash-2) | **`1M`** (`1,048,560`) LM | 162.2 | 126.5 | **2,173 / 2,060** | 305.4 | `47/48` \| `66/68` | Sanity PASS (not submitted*) |
| **`2x RTX 5060 Ti`** | Peak Speed (`512K`) | `vLLM #75696` `MarlinNvFp4` (W4A16) + BF16 KV + `CUSTOM` AR + DFlash-2 | **`512K`** (`576K` BF16 KV) + Vis | **195.7** | **141.9** | 1,163 / 1,099 | 244.3 | `49/55` \| `48/52` | **PASS** (`+0.00862` 6t / `94.53%` comb) |
| **`2x RTX 5060 Ti`** | Full `1M` + Vision | `vLLM #75696` `MarlinNvFp4` (W4A16) + `int8_per_token_head` KV + DFlash-2 | **`1M`** (`1.07M` INT8 KV) + Vis | **181.4** | **141.9** | 1,185 / 1,122 | 240.8 | `47/53` \| `46/52` | **PASS** (`+0.00737` 6t / `94.77%` comb) |
| **`2x RTX 5060 Ti`** | SGLang Local* | `SGLang #59492` `marlin` + BF16 KV + `trtllm_mha` draft ring + DFlash-2 | **`256K`** (`301K` BF16 KV) LM | 163.0 | 127.0 | **1,497 / 1,495** | 220.4 | `47/51` \| `46/50` | **PASS** (not submitted*) |
| **`2x RTX 5060 Ti`** | GGUF `1M` + Vision | `llama.cpp` Meta `Q4_K` (`-sm layer -ts 0.43,0.57`) + DFlash-2 | **`1M`** + Vis | **119.1** | **84.1** | 870 / 846 | 174.4 | `39.5/48` \| `42/46` | **PASS 6t** (`+0.00458` / `94.82%`) |
| **`2x RTX 5060 Ti`** | 6-bit Precision | `llama.cpp` AtomicChat `Q6_K` (`-sm layer -ts 0.56,0.44`) + DFlash-2 | **`512K`** LM | **93.6** | **62.1** | 746 / 719 | 173.7 | `43/55` \| `44/52` | **PASS** (`+0.00388` 6t / `97.51%` comb) |
| **`2x RTX 5060 Ti`** | 8-bit Pure | `llama.cpp` ggml-org `Q8_0` (`-sm tensor`, `token_embd=CPU`, no spec) | **`256K`** LM | **26.2** | **26.2** | 816 / 812 | 232.0 | `46/54` \| `50/54` | **PASS** (`+0.00311` 6t / `97.67%` comb) |
| **`1x RTX 5060 Ti`** | Speed + DFlash-2 | `llama.cpp` Meta `Q4_K` (`-ngl 50/52`, `token_embd`/`selector` CPU) + DFlash-2 | **`64K`** LM | **54.9** | **44.3** | 617 / 635 | **88.5** | `38/49` \| `42/44` | **PASS 6t** (`+0.00458` / `94.82%`) |
| **`1x RTX 5060 Ti`** | All-52-GPU `131K` | `llama.cpp` unsloth `NVFP4.gguf` (`-ngl 999`, `token_embd=CPU`, no spec) | **`131K`** LM | **32.3** | **32.3** | **1,427 / 1,286** | 168.1 | `58/61` \| `60/62` | **PASS** (`+0.00796` 6t / `94.21%` comb) |
| **`6x RTX 3090`** | Multi-Replica* | `vLLM #75696` `DP=3 x TP=2` `HummingNvFp4` + `CUSTOM` NVLink4 (`4.82M` KV) | **`1M`** + Vis | `310.8` (`b=1`) / **`1,467.8`** (`c=6`) | `270.8` (`b=1`) / **`1,092.8`** (`c=6`) / **`1,133.8`** (`c=12`) | - | pk 1,799 | `33/53` \| `44/66` | **PASS** (local multi-stream*) |
| **`6x RTX 3090`** | BF16 `PP3xTP2`* | `vLLM #75696` **Full BF16** (`3.54M` BF16 KV, no spec) | **`1M`** + Vis | 30.7 | 30.8 | - | <= 1,800 | clean | **GOLD** (vLLM blocks DFlash on `PP>1`) |

*\*`muse-inference` and `SGLang` do not emit per-request speculative `specDraftTokens`/`specAcceptedTokens` counters to `lmx`, so neither was submitted to LocalMaxxing. `6x DP=3xTP=2` and `6x PP=3xTP=2` are local multi-replica / engineering reference runs. Also tested locally on `1x 3090`: `vLLM MarlinNvFp4` `256K` LM scored `205.2 R1 / 172.5 C1` (trailed `HummingNvFp4` `227.8 / 172.0` and `94.77%` vs `94.21%` top-1).*

---

## Five Major Engineering Findings

1. **SM86 vs. SM120 `HummingNvFp4` W4A16/W4A4 Divergence (Caught by BF16-Gold NLL Gating):** On **SM120 (RTX 5060 Ti)**, both `linear_backend=auto` (`FlashInferCutlass` W4A4 MLP: `+0.02723` NLL, `92.76%` top-1) and `linear_backend=humming` (`+0.02569`, `93.00%` top-1) **failed** our BF16-Gold NLL gate (`<= +0.020`) because they dispatch FP4 activation quantization (W4A4). Forcing `linear_backend=marlin` (W4A16, BF16 activations) passed (`+0.01457 / 94.53%`). On **SM86 (RTX 3090)**, which lacks FP4 Tensor Cores, `HummingNvFp4` executes weight-only W4A16 and **passed** with higher Top-1 (`+0.01416`, `94.77%` combined) than SM86 Marlin (`+0.01345`, `94.21%`) while beating Marlin on speed (`358.0` vs `347.2` on 4x; `227.8` vs `205.2` on 1x).
2. **`int8_per_token_head` KV Unlocks Full `1M` Context + Vision on `2x RTX 5060 Ti 16 GB` With Better NLL Than BF16 KV:** Dynamic per-token per-head INT8 KV expands the `2x 5060 Ti` pool from `576K` (BF16 KV) to **`1.07M` tokens** (`14.28 GiB/GPU`) with Vision ON while scoring slightly better against BF16 Gold (`+0.01411 / 94.77%`) than pure BF16 KV (`+0.01457 / 94.53%`). By contrast, `--kv-cache-dtype nvfp4` failed NLL (`+0.02169 / 92.28%`), and `nvfp4_swa_fp8` broke hybrid pool unification (`349K` max).
3. **`2x RTX 3090` NVLink4 Is the Efficiency Sweet Spot:** With `num_kv_heads = 2`, `TP=2` shards KV heads `1:1` with zero KV duplication, fitting a **`1.71M`-token pure BF16 KV pool + Vision** in `48 GB` at **`345.4 R1 / 261.9 C1`** (`607.2 W` = **`56.9 R1 tok/s per 100 W`**) and holding **`27.2 tok/s` decode at `983K` (~1M)** (matching `4x 3090` `27.1 tok/s` at `1M`). Scaling from `2x` to `4x 3090` lifts prefill `+63%` (`3,931` vs `2,416 tok/s`, cutting `1M` TTFT from `856.5s` to `497.0s`) and unlocks Full Unquantized BF16 at `1M` context.
4. **Full Unquantized BF16 + DFlash-2 Delivers `4.6x-5.2x` Speedup on `4x RTX 3090`:** Vanilla BF16 without speculative decoding ran at `47.9 R1 / 47.8 C1`. Adding DFlash-2 `k=15` raised verified `iters=7` speed to **`221.4 R1 / 136.3 C1`** (`512K` + Vision, BF16 drafter) and **`220.6 R1 / 148.5 C1`** (`1M` pure BF16 KV LM-only, NVFP4 drafter, `99.36%` top-1 vs Gold), with `983K` prefill in `497.5s` (`1,976 tok/s`) and `22.1 tok/s` decode.
5. **Single 16 GB RTX 5060 Ti Runs Dense 30B `Muse-Glimmer-1.5` Cleanly:** Offloading cold `token_embd.weight` and DFlash-2 `selector_.*` tensors to host RAM keeps `50/52` layers + DFlash-2 on GPU for **`54.9 R1 / 44.3 C1` at `88.5 W`** (`62.0 R1 tok/s per 100 W`), or all `52/52` layers on GPU with `unsloth NVFP4.gguf` (`131K` ctx) for **`32.3 R1 / 32.3 C1`** and **`1,427 tok/s` prefill**.

---

## BF16-Gold Quality Gate Matrix (`1,243` Tokens: `830`-Tok 6-Text + `413`-Tok Canonical)

Scored against an unquantized `4x RTX 3090` BF16 reference (`meta-models/Muse-Glimmer-1.5-30B`, pure BF16 KV, Vision ON, no spec decode): `6-text mean_nll = 0.94466`, `canonical mean_nll = 1.62126`, `combined mean_nll = 1.16946`. Gate thresholds: combined `delta_nll <= +0.020` and `top1_agree >= 92.0%` (GGUFs scored with exact token-ID alignment via [`tools/llama_gold_nll.cpp`](tools/llama_gold_nll.cpp) and [`tools/eval_gguf_nll.py`](tools/eval_gguf_nll.py)).

| Engine / Backend / Arch | Model & Quant | KV Dtype | 6-Text NLL (`830t`) | 6-Text Delta / Top-1 | Combined NLL (`1,243t`) | Combined Delta / Top-1 | Verdict |
|---|---|---|---:|---|---:|---|---|
| `vLLM #75696` (SM86 `4x`) | Meta **BF16** (Gold Ref) | `bf16` | `0.94466` | `0.00000` / `100.00%` | `1.16946` | `0.00000` / `100.00%` | **GOLD REF** |
| `vLLM #75696` (SM86 `4x`) | Meta **BF16** + NVFP4 DFlash-2 | `bf16` | `0.94591` | `+0.00125` / **`99.28%`** | `1.17087` | `+0.00140` / **`99.36%`** | **PASS** |
| `llama.cpp` (SM86) | `ggml-org` **`Q8_0`** | `f16` | `0.94435` | `-0.00030` / **`99.04%`** | `1.16687` | `-0.00260` / **`98.55%`** | **PASS** |
| `vLLM #75696` `HummingFp8` (SM86 `4x`) | `abdulaziz-almalki` **`FP8_BLOCK`** | `bf16` | `0.94380` | `-0.00085` / **`98.80%`** | `1.17398` | `+0.00451` / **`98.55%`** | **PASS** |
| `llama.cpp` (SM86) | `ggml-org` **`Q8_0`** | `q4_1 / f16 SWA` | `0.94777` | `+0.00311` / **`97.95%`** | `1.17276` | `+0.00330` / **`97.67%`** | **PASS** |
| `llama.cpp` (SM86) | `AtomicChat` **`Q6_K`** | `q4_1 / f16 SWA` | `0.94853` | `+0.00388` / **`97.95%`** | `1.17557` | `+0.00610` / **`97.51%`** | **PASS** |
| `vLLM #75696` `Marlin` (SM120 `2x`) | Meta **`NVFP4`** (W4A16) | `int8_per_token_head` | `0.95203` | `+0.00737` / **`95.30%`** | `1.18357` | `+0.01411` / **`94.77%`** | **PASS** |
| `vLLM #75696` `Humming` (SM86 `4x`) | Meta **`NVFP4`** (W4A16 on SM86) | `bf16` | `0.95188` | `+0.00722` / **`95.30%`** | `1.18362` | `+0.01416` / **`94.77%`** | **PASS** |
| `vLLM #75696` `Marlin` (SM86 `1x`) | Meta **`NVFP4`** (W4A16) | `bf16` | `0.95172` | `+0.00706` / **`94.46%`** | `1.18292` | `+0.01345` / **`94.21%`** | **PASS** |
| `vLLM #75696` `Marlin` (SM120 `2x`) | Meta **`NVFP4`** (W4A16) | `bf16` | `0.95328` | `+0.00862` / **`94.82%`** | `1.18403` | `+0.01457` / **`94.53%`** | **PASS** |
| `vLLM #75696` `Marlin` (SM120 `2x`) | Meta **`NVFP4`** (W4A16) | `fp8_per_token_head` | - | - | `1.18575` | `+0.01629` / `94.61%` | **PASS** |
| `SGLang #59492` `marlin` (SM120 `2x`) | Meta **`NVFP4`** (W4A16) | `bf16` | `0.95364` | `+0.00898` / **`94.82%`** | `1.18514` | `+0.01568` / **`94.53%`** | **PASS** |
| `llama.cpp` (SM86) | `unsloth` **`NVFP4.gguf`** | `q4_1 / f16 SWA` | `0.95261` | `+0.00796` / **`95.06%`** | `1.18801` | `+0.01855` / **`94.21%`** | **PASS** |
| `llama.cpp` (SM86) | Meta QAD **`INT4-Q4_K`** | `q4_1 / f16 SWA` | `0.94923` | `+0.00458` / `94.82%` | `1.23268`* | `+0.06321`* / `92.76%` | **PASS 6t*** |
| `llama.cpp` (SM86) | Meta QAD **`INT4-Q4_K`** | `f16` | `0.95155` | `+0.00690` / `95.18%` | `1.22675`* | `+0.05728`* / `92.76%` | **PASS 6t*** |
| `vLLM #75696` `Marlin` (SM120 `2x`) | Meta **`NVFP4`** | `nvfp4` KV *(REJ)* | - | - | `1.19115` | `+0.02169` / `92.28%` | **FAIL** |
| `vLLM #75696` `Humming` (SM120 `2x`) | Meta **`NVFP4`** (W4A4) *(REJ)* | `bf16` | - | - | `1.19515` | `+0.02569` / `93.00%` | **FAIL** |
| `vLLM #75696` `auto`/`Cutlass` (SM120 `2x`) | Meta **`NVFP4`** (W4A4) *(REJ)* | `bf16` | - | - | `1.19669` | `+0.02723` / `92.76%` | **FAIL** |
| `SGLang #59492` (SM120 `2x`) | Meta **`NVFP4`** | `nvfp4` KV *(REJ)* | n/a | gibberish | n/a | gibberish | **FAIL** |

*\*Meta QAD `INT4-Q4_K` note:* On the 6-text `vllm-honest-bench` suite (`830` tokens), Meta's official QAD `INT4-Q4_K` beats every 4-bit NVFP4 checkpoint (`+0.00458`, `100.0%` code top-1, `98.4-99.0%` math, `-0.050` NLL on JSON). Its higher combined delta (`+0.057-+0.063`) concentrates on 5 high-surprisal imperative user-prompt words in raw unformatted canonical prompts (`median |dlogprob| = 0.1004`), reflecting assistant-distribution QAD distillation rather than weight corruption; DFlash-2 acceptance matches BF16/NVFP4 (`29.6-31.0%` on `R1`).

---

## Long-Context `16K` to `983K` (~1M) KV Cache Scaling & Multi-Stream Throughput

Uncached unique-nonce prompts (`out=96`, greedy `T=0`, streaming TTFT/prefill/decode, `0` new Xids):

| Depth (Actual Tokens) | `4x 3090` NVFP4 (`2.42M` BF16 KV + Vis) TTFT / Prefill / **Decode** | `4x 3090` Full BF16 (`1.10M` BF16 KV LM) TTFT / Prefill / **Decode** | `2x 3090` NVFP4 (`1.71M` BF16 KV + Vis) TTFT / Prefill / **Decode** | `2x 5060 Ti` NVFP4 (`1.07M` INT8 KV + Vis) TTFT / Prefill / **Decode** |
|---|---:|---:|---:|---:|
| **`16K`** (`15,951`) | `3.17s` / `5,030` / **`487.2`** | `3.31s` / `4,826` / **`318.3`** | `4.46s` / `3,580` / **`474.6`** | `12.75s` / `1,251` / **`253.0`** |
| **`64K`** (`64,265`) | `13.75s` / `4,676` / **`235.7`** | `14.00s` / `4,590` / **`165.8`** | `19.70s` / `3,263` / **`236.3`** | `59.67s` / `1,077` / **`137.6`** |
| **`128K`** (`128,703`) | `30.12s` / `4,273` / **`153.0`** | `30.46s` / `4,225` / **`117.4`** | `44.46s` / `2,895` / **`153.9`** | `141.61s` / `909` / **`113.1`** |
| **`256K`** (`257,579`) | `70.77s` / `3,640` / **`90.1`** | `71.34s` / `3,611` / **`80.6`** | `109.01s` / `2,363` / **`90.6`** | `372.74s` / `691` / **`62.9`** |
| **`512K`** (`515,273`) | `183.24s` / `2,812` / **`45.1`** | `184.00s` / `2,800` / **`42.4`** | `298.98s` / `1,724` / **`49.6`** | `1,103.70s` / `467` / **`38.9`** |
| **`1M`** (`982,927`) | **`497.00s`** / `1,978` / **`27.1`** | **`497.52s`** / `1,976` / **`22.1`** | **`856.52s`** / `1,148` / **`27.2`** | `>1,800s` timeout* (pool `1.07M` OK) |
| **Sweep Thermals & Power** | Core `65/73 C` \| VRAM `74/82 C` \| `1,214/1,237 W` | Core `65/73 C` \| VRAM `76/82 C` \| `1,217/1,235 W` | Core `52.5/71 C` \| VRAM `62/82 C` \| `614/623 W` | Core `61/67 C` \| VRAM `50/56 C` \| `319/355 W` |

*\*At `983K`, `2x 5060 Ti`'s 36-SM prefill on the 13 global layers exceeded our 1,800s HTTP client timeout without OOMing (`14.81 GiB/GPU` peak).*

**Local Multi-Stream Scaling (`code-v1`, `out=1024`, NOT submitted to `b=1` leaderboard):**

| Tier & Config | Concurrency | Aggregate `tok/s` | Per-Stream `tok/s` | TTFT (ms) | Scaling vs `b=1` |
|---|---:|---:|---:|---:|---:|
| `4x 3090` NVFP4 `1M` + Vis | `c=4` | **538.8** | 134.7 | 257.3 | `1.91x` vs `282.5` |
| `4x 3090` Full BF16 `1M` LM | `c=4` | **393.6** | 98.4 | 279.1 | `2.65x` vs `148.5` |
| `2x 3090` NVFP4 `1M` + Vis | `c=4` | **535.3** | 133.8 | 457.3 | `2.04x` vs `261.9` |
| `2x 5060 Ti` NVFP4 `1M` INT8 KV + Vis | `c=2` | **237.8** | 118.9 | 594.8 | `1.68x` vs `141.9` |
| `6x 3090` `DP=3 x TP=2` NVFP4 `1M` + Vis | `c=6` / `c=12` | **`1,467.8` R6 / `1,092.8` C6 / `1,133.8` C12** | 244.6 / 182.1 / 94.5 | - | **`4.72x` R / `4.19x` C** |

---

## Power Efficiency & Thermal Summary

| Tier & Champion | `R1` tok/s | `C1` tok/s | Avg Power (W) | **`R1` tok/s per 100 W** | **`C1` tok/s per 100 W** | Core / VRAM Junc Max |
|---|---:|---:|---:|---:|---:|---|
| **`2x 5060 Ti` `vLLM` NVFP4 `512K` BF16 KV** | 195.7 | 141.9 | **244.3 W** | **80.1** | **58.1** | `55 C` / `52 C` |
| **`2x 5060 Ti` `vLLM` NVFP4 `1M` INT8 KV** | 181.4 | 141.9 | **240.8 W** | **75.3** | **58.9** | `53 C` / `52 C` |
| **`1x 3090` `vLLM` NVFP4 `256K`** | 227.8 | 172.0 | 305.6 W | **74.5** | **56.3** | `46 C` / `66 C` |
| **`2x 5060 Ti` `llama.cpp` `Q4_K` `1M`** | 119.1 | 84.1 | **174.4 W** | **68.3** | **48.2** | `48 C` / `46 C` |
| **`1x 5060 Ti` `llama.cpp` `Q4_K` `64K` DFlash-2** | 54.9 | 44.3 | **88.5 W** | **62.0** | **50.1** | `49 C` / `44 C` |
| **`2x 3090` `vLLM` NVFP4 `1M`** | 345.4 | 261.9 | 607.2 W | **56.9** | **43.1** | `62 C` / `80 C` |
| **`2x 3090` `vLLM` `FP8_BLOCK` `512K`** | 259.7 | 186.1 | 609.8 W | 42.6 | 30.5 | `64 C` / `84 C` |
| **`4x 3090` `vLLM` NVFP4 `1M`** | 358.0 | 282.5 | 1,036.5 W | 34.5 | 27.3 | `49 C` / `56 C` |
| **`4x 3090` `vLLM` Full BF16 `1M`** | 220.6 | 148.5 | 1,222.4 W | 18.0 | 12.1 | `69 C` / `82 C` |

---

## All 30 Verified LocalMaxxing Submissions (`30/30 APPROVED`, `verifiedRun=True`)

Strict `b=1`, `out=1024`, `warmup=1`, odd `iterations=7`, Thinking ON (`reasoning_effort=xhigh`), canonical prompts `reasoning-v1` (`R1`) and `code-v1` (`C1`).

| # | Tier | Model (`hfId`) | Engine / Quant / Ctx | Prompt | Tok/s | Prefill | TTFT (ms) | LMX Link |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `4x 3090` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `1M` BF16 KV + Vis | `R1` | 358.0 | 3,931.0 | 106.08 | [cmxu3m59s0094pl01aegkynbz](https://www.localmaxxing.com/en/runs/cmxu3m59s0094pl01aegkynbz) |
| 2 | `4x 3090` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `1M` BF16 KV + Vis | `C1` | 282.5 | 4,003.8 | 89.66 | [cmxu3m72l0097pl01lqbqmf60](https://www.localmaxxing.com/en/runs/cmxu3m72l0097pl01lqbqmf60) |
| 3 | `4x 3090` | `abdulaziz-almalki/Muse-Glimmer-1.5-30B-FP8` | `vllm` `FP8` `1M` BF16 KV + Vis | `R1` | 301.8 | 3,540.2 | 117.51 | [cmxu3ln9p008mpl01v0m3pscu](https://www.localmaxxing.com/en/runs/cmxu3ln9p008mpl01v0m3pscu) |
| 4 | `4x 3090` | `abdulaziz-almalki/Muse-Glimmer-1.5-30B-FP8` | `vllm` `FP8` `1M` BF16 KV + Vis | `C1` | 204.0 | 3,438.1 | 104.33 | [cmxu3lr1k008ppl01oiy3qrym](https://www.localmaxxing.com/en/runs/cmxu3lr1k008ppl01oiy3qrym) |
| 5 | `4x 3090` | `meta-models/Muse-Glimmer-1.5-30B` | `vllm` `BF16` `1M` BF16 KV LM | `R1` | 220.6 | 3,081.3 | 135.93 | [cmxtvgo0z000rpd01mfrybd9e](https://www.localmaxxing.com/en/runs/cmxtvgo0z000rpd01mfrybd9e) |
| 6 | `4x 3090` | `meta-models/Muse-Glimmer-1.5-30B` | `vllm` `BF16` `1M` BF16 KV LM | `C1` | 148.5 | 3,032.2 | 117.74 | [cmxtvgokt000upd0114xfdxfj](https://www.localmaxxing.com/en/runs/cmxtvgokt000upd0114xfdxfj) |
| 7 | `4x 3090` | `meta-models/Muse-Glimmer-1.5-30B` | `vllm` `BF16` `512K` BF16 KV + Vis | `R1` | 221.4 | 3,769.2 | 111.16 | [cmxtvgpax000xpd018mukc532](https://www.localmaxxing.com/en/runs/cmxtvgpax000xpd018mukc532) |
| 8 | `4x 3090` | `meta-models/Muse-Glimmer-1.5-30B` | `vllm` `BF16` `512K` BF16 KV + Vis | `C1` | 136.3 | 3,393.7 | 105.19 | [cmxtvgr6g0010pd01v70rkmog](https://www.localmaxxing.com/en/runs/cmxtvgr6g0010pd01v70rkmog) |
| 9 | `2x 3090` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `1M` BF16 KV + Vis | `R1` | 345.4 | 2,416.2 | 173.41 | [cmxu38bao003gpl01qxgfirrn](https://www.localmaxxing.com/en/runs/cmxu38bao003gpl01qxgfirrn) |
| 10 | `2x 3090` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `1M` BF16 KV + Vis | `C1` | 261.9 | 2,556.1 | 139.83 | [cmxu3m9f4009apl01wt98e5af](https://www.localmaxxing.com/en/runs/cmxu3m9f4009apl01wt98e5af) |
| 11 | `2x 3090` | `abdulaziz-almalki/Muse-Glimmer-1.5-30B-FP8` | `vllm` `FP8` `512K` BF16 KV LM | `R1` | 259.7 | 2,353.4 | 177.24 | [cmxu3lwtn008spl01ctxlwws0](https://www.localmaxxing.com/en/runs/cmxu3lwtn008spl01ctxlwws0) |
| 12 | `2x 3090` | `abdulaziz-almalki/Muse-Glimmer-1.5-30B-FP8` | `vllm` `FP8` `512K` BF16 KV LM | `C1` | 186.1 | 2,530.6 | 140.28 | [cmxu3lzwf008vpl01898oaqpx](https://www.localmaxxing.com/en/runs/cmxu3lzwf008vpl01898oaqpx) |
| 13 | `1x 3090` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `256K` BF16 KV LM | `R1` | 227.8 | 1,471.1 | 284.82 | [cmxu3mf41009dpl01x36hw7zw](https://www.localmaxxing.com/en/runs/cmxu3mf41009dpl01x36hw7zw) |
| 14 | `1x 3090` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `256K` BF16 KV LM | `C1` | 172.0 | 1,712.2 | 207.63 | [cmxu3mjyv009gpl0105jwx6jh](https://www.localmaxxing.com/en/runs/cmxu3mjyv009gpl0105jwx6jh) |
| 15 | `1x 3090` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q4_K` `256K` + Vis | `R1` | 162.8 | 1,232.4 | 338.56 | [cmxtvhez2001ppd01r3wdwvbj](https://www.localmaxxing.com/en/runs/cmxtvhez2001ppd01r3wdwvbj) |
| 16 | `1x 3090` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q4_K` `256K` + Vis | `C1` | 125.7 | 1,195.1 | 297.89 | [cmxtvhgge001spd01xdcaqk26](https://www.localmaxxing.com/en/runs/cmxtvhgge001spd01xdcaqk26) |
| 17 | `2x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `1M` `int8_pth` + Vis | `R1` | 181.4 | 1,185.2 | 351.00 | [cmxu3n06p009jpl013yoey149](https://www.localmaxxing.com/en/runs/cmxu3n06p009jpl013yoey149) |
| 18 | `2x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `1M` `int8_pth` + Vis | `C1` | 141.9 | 1,121.9 | 318.20 | [cmxu3n97j009mpl01y8t1yd47](https://www.localmaxxing.com/en/runs/cmxu3n97j009mpl01y8t1yd47) |
| 19 | `2x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `512K` BF16 KV + Vis | `R1` | 195.7 | 1,163.1 | 360.83 | [cmxu3nj3t009ppl01263chhgy](https://www.localmaxxing.com/en/runs/cmxu3nj3t009ppl01263chhgy) |
| 20 | `2x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `vllm` `NVFP4` `512K` BF16 KV + Vis | `C1` | 141.9 | 1,098.7 | 325.58 | [cmxu3rbgc0004o901m19vg8tj](https://www.localmaxxing.com/en/runs/cmxu3rbgc0004o901m19vg8tj) |
| 21 | `2x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q4_K` `1M` + Vis | `R1` | 119.1 | 869.6 | 483.23 | [cmxtvji0w0027pd01ztl2e01r](https://www.localmaxxing.com/en/runs/cmxtvji0w0027pd01ztl2e01r) |
| 22 | `2x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q4_K` `1M` + Vis | `C1` | 84.1 | 845.5 | 423.40 | [cmxtvjpkz002apd01pkdwdqqh](https://www.localmaxxing.com/en/runs/cmxtvjpkz002apd01pkdwdqqh) |
| 23 | `2x 5060 Ti 16GB` | `AtomicChat/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q6_K` `512K` LM | `R1` | 93.6 | 745.5 | 558.42 | [cmxu3l9hy008gpl01a4nd1hey](https://www.localmaxxing.com/en/runs/cmxu3l9hy008gpl01a4nd1hey) |
| 24 | `2x 5060 Ti 16GB` | `AtomicChat/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q6_K` `512K` LM | `C1` | 62.1 | 718.8 | 499.46 | [cmxu3lfk8008jpl017qaoqs7n](https://www.localmaxxing.com/en/runs/cmxu3lfk8008jpl017qaoqs7n) |
| 25 | `2x 5060 Ti 16GB` | `ggml-org/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q8_0` `256K` `-sm tensor` | `R1` | 26.2 | 815.9 | 513.55 | [cmxu3m1my008ypl010l3uvukc](https://www.localmaxxing.com/en/runs/cmxu3m1my008ypl010l3uvukc) |
| 26 | `2x 5060 Ti 16GB` | `ggml-org/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q8_0` `256K` `-sm tensor` | `C1` | 26.2 | 812.0 | 440.87 | [cmxu3m3ij0091pl01gjchk8c2](https://www.localmaxxing.com/en/runs/cmxu3m3ij0091pl01gjchk8c2) |
| 27 | `1x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q4_K` `64K` `-ngl 50` + DF2 | `R1` | 54.9 | 616.7 | 673.24 | [cmxtvky21002vpd010255otmt](https://www.localmaxxing.com/en/runs/cmxtvky21002vpd010255otmt) |
| 28 | `1x 5060 Ti 16GB` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `Q4_K` `64K` `-ngl 50` + DF2 | `C1` | 44.3 | 635.0 | 562.22 | [cmxtvmkqi0001nz0139gm7w4s](https://www.localmaxxing.com/en/runs/cmxtvmkqi0001nz0139gm7w4s) |
| 29 | `1x 5060 Ti 16GB` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `NVFP4` `131K` all-52-GPU | `R1` | 32.3 | 1,427.3 | 292.16 | [cmxu3rfb80007o901dhycz309](https://www.localmaxxing.com/en/runs/cmxu3rfb80007o901dhycz309) |
| 30 | `1x 5060 Ti 16GB` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `llama.cpp` `NVFP4` `131K` all-52-GPU | `C1` | 32.3 | 1,285.9 | 278.91 | [cmxu3rk74000ao901aan5ci93](https://www.localmaxxing.com/en/runs/cmxu3rk74000ao901aan5ci93) |

---

## Hardware Profiles, Launch Scripts & Disclosures

- **Host Platform:** AMD Ryzen Threadripper PRO 3955WX (16c/32t, NPS1), 256 GB 8-channel DDR4-2667 Registered ECC (`~170.7 GB/s` theoretical), Ubuntu 26.04.1 LTS, Linux `7.0.0-48-generic`, patched NVIDIA open kernel module `595.112.07-p2p` (`72/72` BAR1-P2P + NVLink4 coexistence), CUDA 13.2.
- **RTX 3090 (SM86):** Certified `balanced --mem 1700 --worker-cap 1830` (`310 W`, `GPC=+120`, cap `1,950 MHz`, `P0 10,601 MHz` via `CudaNoStablePerfLimit`; worker pair `280 W`, `GPC=+150`, cap `1,830 MHz`), `32 GiB` OEM ReBAR VBIOS, [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (`142 TFLOPS` FP16/BF16-acc32).
- **RTX 5060 Ti 16 GB (SM120):** PCIe Gen4 x8 shared root complex (`PHB`, host Gen4 limit) with BAR1-P2P (`14.05 GB/s` uni/bi, NCCL `8.97 GB/s`), `16 GiB` ReBAR, `180 W/card`. **Clock disclosure:** Card A (MSI) ran daily OC `+375 GPC / +5750 MEM` (`16,876 MHz` live P0 GDDR7), while Card B (Gigabyte) ran stock `0 / 0` (`14,001 MHz` live P0 GDDR7 via `CudaNoStablePerfLimit`). All `1x` runs used Card A; all `2x` runs used Cards A + B.
- **Host RAM Offload Disclosure:** `llama.cpp` runs offloading `token_embd.weight` / `selector_.*` (`1x 5060 Ti`, `2x 5060 Ti Q8_0`) benefit from 8-channel DDR4-2667 ECC (`~170.7 GB/s`); dual-channel desktop RAM will measure proportionally slower on CPU-offloaded tensors.
- **Telemetry Method:** 1-second sampling of Core, VRAM junction, and Hotspot via [`rigtop`](https://github.com/TheInfamousJrod/rigtop) user-mode NvAPI (`libnvidia-api.so.1`), cross-checked on RTX 3090s with read-only GA102 BAR0 MMIO (`0x0000E2A8`).
- **Multi-GPU Launch Notes:** On `4x 3090` (`hidden_size = 6656`), `TP4_HIERAR` requires `VLLM_TP4_HIER_MAX_BYTES=65536` and `VLLM_TP4_HIER_CE=0 VLLM_TP4_AG_CE=0`. On `2x 3090` and `2x 5060 Ti`, `unset PYTORCH_CUDA_ALLOC_CONF` avoids `custom_all_reduce.cuh:166` and unlocks native `CustomAllReduce`. In `llama.cpp`, `-sm tensor` crashes with `--spec-type draft-dflash`, so multi-GPU speculative runs use `-sm layer` with tuned `-ts` splits.

### Repository Contents
- `examples/`: 16 ready-to-run shell launch scripts covering every verified `vLLM #75696` and `llama.cpp` (`master` + PR `#35154`) configuration above plus `6x 3090 DP=3xTP=2`.
- `tools/llama_gold_nll.cpp` & `tools/eval_gguf_nll.py`: exact token-ID-aligned BF16-Gold NLL and Top-1 evaluator for GGUFs (supports hybrid `--ctk-swa` / `--ctv-swa`).
- `tools/verify_champion.py`: combined BF16-Gold NLL/Top-1 gate, Core/VRAM/Hotspot/Power/Xid telemetry monitor, LocalMaxxing runner, and `16K-1M` KV cache sweeper.
- `scripts/privacy_check.py`: automated privacy, secret, and style gate.

---

## Credits & Companion Repositories

- **Model & Checkpoints:** Meta (`meta-models/Muse-Glimmer-1.5-30B`, `-NVFP4`, `-GGUF`, `-assistant`), `abdulaziz-almalki/Muse-Glimmer-1.5-30B-FP8`, `AtomicChat/Muse-Glimmer-1.5-30B-GGUF`, `ggml-org/Muse-Glimmer-1.5-30B-GGUF`, `unsloth/Muse-Glimmer-1.5-30B-GGUF`.
- **Engines & PRs:** `vLLM` PR `#75696` (`0.36.0rc1.dev395+ga3b7c249e`), `llama.cpp` `master` + PR `#35154` (hybrid SWA KV cache types), `SGLang` PR `#59492`, `muse-inference 0.1.0rc5`.
- **Hardware Tuning & Telemetry:** Simon ([`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock)), [`llm-gpu-oc-undervolt-toolkit`](https://github.com/TheInfamousJrod/llm-gpu-oc-undervolt-toolkit), [`vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm), [`rigtop`](https://github.com/TheInfamousJrod/rigtop), [`vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests).

## License

Apache 2.0.
