# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2026-12-30](docs/img/recipe-card-c578be10.png)

<!-- sonde-llm:card:end -->

Serving configuration, vLLM image overlay, launch scripts, and benchmarks for DeepSeek-V4.1-Flash-1214 on four NVIDIA CMP 170HX cards.

**Goal.** Run up to sixteen concurrent coding agents on four CMP 170HX cards and 64 GB of host RAM, balancing quality, speed, and concurrency.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`232.7 GiB` VRAM + `203 GB` official MXFP8 Engram tables on NVMe)
    - [FITQ 2.0 3.25 bpw Healed](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) routed experts across all 40 layers (`L00–L39`, adaptive 3.0–3.5 bpw)
    - Official attention, shared experts, head, DSpark drafter, and Engram tables
  - Paired with the checkpoint’s own DSpark drafter
- **Engine** ([Dockerfile](Dockerfile) · [Patch series](docs/PATCHES.md))
  - [vllm/vllm-openai:v0.34.0](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.34.0) (`TP=4`) extended with our pinned GHCR overlay:
    - Custom SM80 kernels: zero-spill FITQ 2.0 decode/prefill, CuTe sparse MLA and in-place mHC, `M=4096` interlayer overlap, asymmetric L2 `wo_a`, inline FP8 indexer ALU, and Coupled Stateless Gumbel-Max top-p (`T_d_scale=0.70`)
    - PCIe Gen3 collectives and IO: INT8 true-ring all-reduce V6, BAR1 P2P all-gather V3, parallel NVMe Engram prefetch, 3-tier KV control plane, and varlen `c1–c16` FULL graphs to `786,432` tokens
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **786,432** tokens per request (`768K`, input plus output)
  - **16** concurrent slots (`c1–c16` wide FULL decode graphs across the full window)
  - **5,230,846** GPU FP8 MLA KV tokens (`6.65×` window, `4.99×` 1M) plus **4.71M** host-RAM L2 and **~43.5M** NVMe L3 KV tiers
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, calibrated verification width, exact-distribution Coupled Stateless Gumbel-Max sampling at `T_d_scale=0.70`)
  - Prefix caching with host-RAM and NVMe KV tiers, fair prefill
  - On-demand CPU-offloaded vision, reasoning and tool calls with `<think>` budget/loop guardrails, plus optional `-ablit` rank-1 LoRA

## Numbers

Measured on 2026-12-30 UTC at `225 W`/card (`T=1.0, top_p=0.95`, thinking off on fresh prompts and thinking on for deep 128K) on FITQ 2.0 `3.25 bpw` G1 (`M=4096`, `sha256:0c54aad7`, optional rank-1 `-ablit` LoRA mounted alongside unmodified base). [Qualify receipt][qualify-json] · [Gate report][gate-txt] · [768K check][ctx768k] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (`65K` cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg?v=e3bef69d" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=9b9d89af" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 752K tokens" width="49%" />
</p>

<!-- sonde-llm:numbers:start variant=base receipt=bench/results/2026-12-30-dsv41-1214-fitq2-g1/qualify.json -->

Measured 2026-12-30 with sonde-llm 0.1.12 in qualify mode on `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:0c54aad7a6bc6eea47212b81931e782004bb6b7336b1aacfee4d96340fe859f3`, variant `base`, receipt sha256 `0ab32b03`.

| KL report | Reference | Mean KL (nats) | Top-1 agreement | Status |
| --- | --- | ---: | ---: | --- |
| kl | deepseek-ai/DeepSeek-V4.1-Flash-1214 (1214-official-mxfp4-ref-sampled-v2) | 0.0093 | 97.15 % | PASS |

<details>
<summary>Fresh prompts and cached code full table (2026-12-30 UTC)</summary>

| Cell | Requests | Decode p50 (tok/s) | Decode p10 (tok/s) | Decode aggregate (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor · 1 stream | 12 | 234.7 | 182.3 | 236.8 | 219.1 | 0.35 / 0.36 | 11.9 |
| Floor · 4 streams | 40 | 118.2 | 94.0 | 475.5 | 429.6 | 0.63 / 1.47 | 18.5 |
| Floor · 8 streams | 40 | 79.8 | 60.9 | 647.8 | 568.9 | 0.63 / 2.25 | 25.0 |
| Floor · 16 streams | 40 | 50.3 | 41.6 | 808.7 | 709.6 | 1.01 / 4.20 | 33.7 |
| Floor (deep · 128K) · 1 stream | 8 | 194.1 | 185.1 | 198.5 | 176.9 | 0.63 / 0.68 | 12.4 |
| Floor (deep · 128K) · 8 streams | 16 | 89.4 | 82.4 | 709.0 | 596.0 | 0.91 / 3.36 | 23.2 |
| Floor + long context · 16 streams | 42 | 51.0 | 41.7 | 803.5 | 702.5 | 1.09 / 3.86 | 34.9 |
| Ceiling · 1 stream | 1 | 381.2 | 381.2 | 381.2 | 355.3 | 0.39 / 0.39 | 12.5 |
| Ceiling · 16 streams | 16 | 92.7 | 90.8 | 1,493.1 | 1,368.4 | 1.70 / 3.00 | 28.6 |

Decode p50 and p10 are per-stream rates (tokens after the first over first-to-last frame time). Decode aggregate sums concurrent stream rates while all streams decode together. Burst is total generated tokens over cell wall time, including prefill and queueing. TTFT is time to the first output frame; request time is TTFT p50 plus median generated tokens over decode p50. Early stops are answers that ended before max tokens.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-30 UTC)</summary>

| Depth | Prompt tokens | TTFT p50 (s) | Prefill (tok/s) | Decode p50 (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 4K | 4,150 | 0.73 | 5,681.5 | 189.2 |
| 8K | 8,238 | 0.77 | 5,414.5 | 214.4 |
| 16K | 16,416 | 1.15 | 7,141.0 | 182.6 |
| 32K | 32,894 | 1.83 | 9,006.9 | 175.5 |
| 64K | 65,676 | 3.14 | 10,467.5 | 190.5 |
| 128K | 131,291 | 6.27 | 10,460.7 | 183.6 |
| 256K | 262,754 | 12.3 | 10,660.1 | 173.0 |
| 512K | 525,244 | 25.7 | 10,228.8 | 166.3 |
| 752K | 771,148 | 25.9 | 9,479.2 | 169.0 |

</details>

**Credits:**

- [Morrowmake](https://github.com/Morrowmake/fitq) [adapted]: FITQ 2.0 quantizer format and SM80 FITQ kernel lineage
- [Morrowmake](https://github.com/Morrowmake/vllm-cmp170hx) [adapted]: CMP 170HX fair prefill, calibrated depth policy, and Engram methodology
- [HalfVulpes](https://github.com/HalfVulpes/Deepinfer-SM80) [adapted]: SM80 sparse MLA and det\_align\_v2 / moe\_prefill\_split kernel lineage
- [GNmac-lab](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx) [adapted] @ `bbaf3672914e`: True-ring PCIe all-reduce and batched SSD Engram row\_store lineage
- [mattbelli](https://github.com/mattbelli/ds41-flash-3x80gb) [adapted] @ `61da9572ea42`: A4NX SM80 MoE tensor-core kernel integration
- [vcruz305](https://github.com/vcruz305/vllm-exl3) [adapted] @ `3c60e6b45b5e`: vllm-exl3 loader and cooperative MoE integration (AGPL-3.0-only)
- [canoziia](https://github.com/canoziia/vllm-sm80) [adapted] @ `14049d333576`: SM80 MXFP4 decode extension lineage
- [NEAR-AI](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1) [adapted] @ `9947707210a1`: Optional rank-1 wo\_b -ablit LoRA adapter
- [ZackO2o](https://github.com/ZackO2o/MoNaiZi-170HX) [inspired]: Coupled stateless Gumbel-Max speculative sampling concept (clean-room Philox4x32-10 implementation)
- [sunjeewa](https://github.com/sunjeewa/amperegen) [inspired] @ `6d917cf9221f`: Asymmetric PTX 7.4 L2 streaming-weight cache policy and non-volatile mma.sync scheduling (clean-room SM80 wo\_a kernel)
- [Morrowmake](https://github.com/Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold) [inspired]: Thinking-reserve max\_tokens guardrail and soft-loop &lt;/think&gt; pivot concept (clean-room Apache-2.0 implementation)

<!-- sonde-llm:numbers:end -->

### Quality against official

End-to-end live-server `sonde-llm kl` against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` on chat-templated `sampled/v2` (`3,752` completion tokens across 7 domains including 6K–7.4K sparse attention and tool calls, top-20, FP8 KV; [sampled/v2 report][kl-v2-json] · [Wave 10 raw frozen report][kl-json]), paired with weight-only `fitq eval` ([HF quant card](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw)):

![Teacher-forced KL divergence of served FITQ 2.0 3.25 bpw G1 against official DeepSeek-V4.1-Flash-1214 on chat-templated sampled/v2: 0.0093 nats mean KL, 97.15% top-1 agreement, 2/2,546 high-confidence flips, 0.0239 mean TV](docs/img/kl.png?v=82a1f96d)

| Measurement (served `FITQ 2.0 3.25 bpw` 40L + G1) | Forward KL | Top-1 | Code KL / Top-1 | HC flips (`p ≥ 0.90`) |
| --- | ---: | ---: | ---: | ---: |
| **Live TP=4 vLLM (`sampled/v2`, 3,752 chat tokens, FP8 KV)** | **0.0093** | **97.15%** | **0.0013 / 99.41%** | **2 / 2,546** |
| Weight-only (`fitq eval`, 90.1K fixed A8 tokens, BF16 KV) | `0.0090` | `97.30%` | `0.0026 / 98.92%` | `5 / 58,768` |

<details>
<summary>Cross-checkpoint comparison on legacy raw frozen corpus (1,648 BOS-less tokens, FP8 KV)</summary>

| Checkpoint (live TP=4 vLLM, identical raw corpus) | Forward KL | Top-1 | Code KL / Top-1 | GPU KV pool |
| --- | ---: | ---: | ---: | ---: |
| **FITQ 2.0 `3.25 bpw` 40L (Wave 10, identical target weights/logits)** | **0.0251** | **94.96%** | **0.0121 / 97.10%** | **4.98M** |
| Wave 16 (`10-split`, prior public) | 0.0244 | 94.72% | 0.0140 / 96.91% | 4.82M |
| Optional `-ablit` (`NEAR-AI r=1 wo_b`) | 0.0287 | 94.36% | 0.0131 / 97.28% | 4.84M |

Raw-corpus totals include a `0.37–0.61` nat `pos 1..5` startup spike shared by all runs because the model sets `add_bos_token: false` (`pos 51+` steady-state KL is `0.0089`, matching `sampled/v2`).

</details>

- **Live serving fidelity (`FITQ 2.0 3.25 bpw` + G1):** `sampled/v2` live TP=4 vLLM (`0.0093` nats, `mean_tv 0.0239`, `97.15%` top-1, `0.0010` tools, `0.0013` code, `2 / 2,546` HC flips) matches weight-only `fitq eval` (`0.0090`) and stays bit-identical to F3 on greedy determinism.
- **Terminal-Bench:** 4.1 (`1214` `10-split`) scored **54.0%** (`34 / 63` CPU, `1.226B` tokens, `0` errors; [Summary][tb41]) vs `61.1%` official; 4.0 scored **44.4%** CPU vs `42.3%` official ([Summary][tb4]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-txt] · [768K check][ctx768k]): **803.5 tok/s** across 16 streams with one at 394K (`51.0` p50, `34.9 ms` step); `512K`/`752K` prefill hits `10.23k`/`9.48k tok/s` with `166.3`/`169.0 tok/s` decode (`0 / 31,186` rank-vote mismatches); `0.25 s` warm TTFT on 16 screenshots (`6.90 s` cold on 65).
- **Host-RAM KV tier** ([KV notes][kv-notes] · [Evidence][evidence]): **1.51 s** to restore a 300K prefix from host RAM (`60–78 s` cold); 12× 250K sessions at `c8` hit **100%** cache on turns 2–3 (`12.6 s` vs `97.6 s`).
- **Verification gate** ([Gate report][gate-txt]): **88 / 88** strict checks passed (`0` fail, `0` warn, `0` Xids, `0` ECC; `c8` decode numerics `WITHIN_FLOOR` at `0.00384` KL, `98.05%` top-1 vs F3).

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with BAR1 P2P access, 64 GB host RAM, and 700 GB free NVMe.

```sh
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:0c54aad7a6bc6eea47212b81931e782004bb6b7336b1aacfee4d96340fe859f3
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw
# Launch with scripts/serve.sh using the flags in config/served.json (see docs/REPRODUCING.md)
```

For rebuilding from source or mounting the optional MIT-licensed rank-1 `-ablit` LoRA ([NEAR-AI adapter](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1), `0.83 MB`, `wo_b`), see [docs/REPRODUCING.md](docs/REPRODUCING.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server keeps `drop_thinking=false` by default to retain prior reasoning turns.

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](Dockerfile) · [patches](docs/PATCHES.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **FITQ 2.0 3.25 bpw G1 (`sha256:0c54aad7`, 2026-12-30)** ([Qualify][qualify-json] · [KL][kl-v2-json] · [Image](bench/results/2026-12-30-dsv41-1214-fitq2-g1/publish.json)): clean-room server-side `<think>` guardrails (`THINKING_RESERVE_MIN=2048` for `max_tokens >= 4096` and word-trigram soft-loop `</think>` pivot), `0 B` VRAM and `0.000 ms` normal-step overhead (`88/88` PASS, `5.23M` KV, `0.0%` KL delta, `647.8` c8 / `808.7` c16 / `1,493.1` cached c16)
- **FITQ 2.0 3.25 bpw F3 (`sha256:dfa6f6a5`, 2026-12-30)** ([Qualify](bench/results/2026-12-30-dsv41-1214-fitq2-f3/qualify.json)): `M=4096`, `PREFILL_OVERLAP_V3` interlayer overlap, asymmetric L2 `wo_a`, fused FITQ 2.0 combine, `merge_v4`, varlen wide graphs, and 3-tier KV control plane
- **FITQ 2.0 3.25 bpw AB1 & CG1 (`sha256:aecfc583` / `bc6e1c20`, 2026-12-29)** ([AB1](bench/results/2026-12-29-dsv41-1214-fitq2-ab1/qualify.json) · [CG1](bench/results/2026-12-29-dsv41-1214-fitq2-cg1/qualify.json)): Coupled Stateless Gumbel-Max (`T_d_scale=0.70`), shared workspace (`+11.6%` KV), and `3.58×` 512K–752K sparse decode
- **Earlier waves (2026-10-19 – 2026-12-28):** FITQ 2.0 Waves 6–10, Wave 16, and full archive in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![DeepSeek serving history from November 16 to December 30, with decode at 1, 4, 8 and 16 streams, time to first token, prefill, GPU KV capacity and KL](docs/img/release-history.svg?v=f9982246)

Hollow points are legacy cached-code summaries; solid points (Dec 7–30) are fresh-prompt qualifications (`T=1.0, top_p=0.95` from Dec 27 onward). [Wide PNG](docs/img/release-history-wide.png?v=abe33457) · [Wide SVG](docs/img/release-history-wide.svg?v=2c88a2ad) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-fitq2-g1**<br>`26-12-30` | 236.8 (234.7) | 475.5 (118.2) | 647.8 (79.8) | 808.7 (50.3) | 0.35<br>1.01 | 9.11k | 5.23M | `0ab32b03` | FITQ 2.0 3.25 bpw 40L G1 (M=4096): F3 + server-side <think> reserve/loop guardrails (0 ms overhead) |
| *Workload changed between the rows above and below (floor\_deep.concurrency): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-fitq2-f3**<br>`26-12-30` | 236.1 (229.2) | 476.4 (119.0) | 642.2 (77.7) | 803.7 (51.3) | 0.35<br>0.69 | 9.62k | 5.23M | `70bf8894` | FITQ 2.0 3.25 bpw 40L F3 (M=4096): V3 overlap, wo_a A3a, D2 KV (10.1k@752K +35%, 1,503 ceil@c16) |
| **1214-fitq2-ab1**<br>`26-12-29` | 239.4 (246.2) | 480.7 (128.5) | 633.4 (77.3) | 812.6 (51.0) | 0.47<br>0.79 | 7.76k | 5.53M | `3e2197f6` | FITQ 2.0 3.25 bpw 40L AB1: CG1 + shared workspace (5.53M KV +11.6%), 3.58x 512K/752K decode rescue, KV store pacer |
| **1214-fitq2-cg1**<br>`26-12-29` | 231.9 (245.6) | 462.0 (114.2) | 629.4 (78.4) | 801.3 (50.9) | 0.52<br>0.83 | 7.15k | 4.95M | `031a01f7` | FITQ 2.0 3.25 bpw 40L CG1: Wave 10 + clean-room Coupled Stateless Gumbel-Max (T_d=0.70, Philox4x32-10, 0.000% KL bias, 0.000 ms overhead) |
| **1214-fitq2-w10**<br>`26-12-28` | 233.8 (224.5) | 463.2 (116.4) | 623.3 (75.5) | 807.2 (50.7) | 0.49<br>0.85 | 7.77k | 4.98M | `00a76aa6` | FITQ 2.0 3.25 bpw 40L Wave 10: 0-VRAM in-place mHC decode & prefill CuTe, D=512 split sparse prefill V3, surgical all-7 FITQ2 prefill, 0-VRAM chunked true-ring INT8 V6 (M<=1024) & P2P AG V3 (<=512 KiB), 512 MiB/store Engram row cache |

<details>
<summary>Earlier releases (15)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-fitq2-w8**<br>`26-12-28` | 226.0 (226.1) | 454.8 (116.0) | 630.7 (78.3) | 787.7 (50.0) | 0.58<br>0.71 | 7.30k | 4.99M | `eafb134f` | FITQ 2.0 3.25 bpw 40L Wave 8: CUDA Split-V top-p, bit-exact indexer FP8 ALU, Dense .cg flag, Engram L1->L14 chain |
| **1214-fitq2-w6**<br>`26-12-27` | 228.7 (234.8) | 448.6 (111.8) | 589.0 (74.5) | 749.2 (47.0) | 0.54<br>0.79 | 7.27k | 4.99M | `c4c1a292` | 1214 FITQ 2.0 3.25bpw Healed Option A Wave 6 + ctx768k (100% FITQ 2.0 L00-L39 experts, W9b --use_fast_math 0-spill mB7 decode, native int32 topk_ids, 0-gpu_memset L20 TopK v2, in-place BF16 inv_rope, balanced capmap 4.99M GPU KV, T=1.0 p=0.95) |
| *Workload changed between the rows above and below (floor\_deep, generator, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave16**<br>`26-12-24` | 232.0 (223.1) | 518.2 (134.9) | 697.4 (91.6) | 878.5 (54.5) | 0.52<br>0.78 | 7.46k | 4.82M | `a92d6da8` | 1214 10-split Wave 16 + ctx768k (1-launch SM80 CUDA wo_a BF16 grouped GEMM, MXFP4 W13 PAIRED_GU KS=4 I=640/384, true-ring INT8 V5a M=16..256, FITQ PairedGU Split-K=2 + fused route/rot1024, CuTe sparse MLA L2::128B, dense MXFP8 bar5 M=48, 4.82M GPU KV) |
| **1214-wave10a**<br>`26-12-23` | 238.1 (238.2) | 483.4 (126.6) | 641.5 (84.2) | 834.9 (53.0) | 0.51<br>0.74 | 7.36k | 4.82M | `1ee00f00` | 1214 10-split Wave 10A + ctx768k (100% bit-exact BAR1 P2P IPC AllGather V2 <=256 KiB + CuTe DSL sparse MLA decode + overlapped CuTe DSL mHC + 4x-sharded TC Markov + Engram lookahead=2 + dense MXFP8 SwiGLU M<=32, 4.82M GPU KV) |
| **1214-wave9c**<br>`26-12-23` | 244.4 (255.1) | 470.6 (118.4) | 629.8 (78.7) | 824.7 (51.1) | 0.54<br>1.02 | 7.32k | 4.82M | `ca3cd715` | 1214 10-split Wave 9C + ctx768k (CuTe DSL sparse MLA decode + overlapped CuTe DSL mHC stream + 4x-sharded TC Markov + cross-chunk Engram lookahead=2 + dense MXFP8 SwiGLU M<=32, 4.82M GPU KV) |
| **1214-wave8d**<br>`26-12-21` | 212.1 (222.3) | 455.4 (117.0) | 608.0 (76.1) | 784.6 (46.9) | 0.54<br>0.86 | 6.71k | 4.84M | `c72f3e55` | 1214 10-split Wave 8D + ctx768k (0-spill bit-exact sparse decode v3 partial+single-pass, Engram row_store_v2 parallel pread + L14 decode deferral, mxfp4-v2-r4 PAIRED_GU KS=1/TW=1, zero-KV-loss straggler capmap, hoisted MQA K-reuse, L20 SM-weighted TP4 sharding, 4.84M GPU KV) |
| **1214-wave7b**<br>`26-12-21` | 214.5 (211.0) | 453.0 (116.3) | 619.0 (76.3) | 773.4 (50.9) | 0.52<br>0.88 | 6.53k | 4.84M | `c7ca7058` | 1214 10-split Wave 7B + ctx768k (cut-through kTrueRing INT8 Block-16 all-reduce at M=20..48, zero-sync SM80 radix prefill top-k, 4.84M GPU KV) |
| **1214-wave6b**<br>`26-12-21` | 204.9 (202.7) | 443.9 (115.8) | 595.8 (76.8) | 753.2 (47.3) | 0.60<br>0.90 | 6.53k | 4.84M | `ef98d35d` | 1214 10-split Wave 6B + ctx768k (1M compact u64 cand reader, K-reuse MQA, hoisted predecode, RETAIN_COMPRESSED_KV 38->4 gathers, packed u8[264] Engram FP8 AG, 4.84M GPU KV) |
| **1214-wave5f**<br>`26-12-20` | 209.9 (194.0) | 442.0 (108.8) | 579.1 (74.0) | 739.4 (47.4) | 0.59<br>0.79 | 5.89k | 4.84M | `8f932b73` | 1214 10-split Wave 5f + ctx768k (SM80 sparse prefill v2, exact-FP32 MXFP8 prefill dequant, zero-sync BF16-radix sampled top-p, 0-spill FITQ k128, CUDA split-list Marlin prefill, embed dedup, M48 ksplit_nobarrier, static multi-CTA topk_u64, 4.84M GPU KV) |
| *Workload changed between the rows above and below (floor\_long.context\_tokens, prefill.depths): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave3d**<br>`26-12-20` | 217.1 (224.6) | 432.4 (111.5) | 587.3 (73.6) | 733.2 (47.8) | 0.56<br>0.87 | 5.65k | 4.83M | `9efddaa8` | 1214 10-split Wave 3d + ctx768k (one-pass CUDA K-gather, Split-K Ozaki-3 hc_prenorm_gemm, 1-AG static-buf Engram WKV, zero-sync Triton greedy direct, 768K c16 wide graphs) |
| **1214-wave2**<br>`26-12-20` | 197.1 (195.5) | 431.5 (110.2) | 572.1 (72.3) | 734.0 (44.8) | 0.58<br>0.79 | 5.31k | 4.84M | `9c407328` | 1214 10-split Wave 2 (c16 wide FULL graphs, fitq-shared-prep, INT8 prefill DMA, indexer_tp_shard_min_rows=1024, balanced 126-SM capmap, KV NaN guard) |
| **1214-wave1**<br>`26-12-17` | 214.3 (227.6) | 431.0 (106.9) | 526.7 (68.1) | 701.8 (43.0) | 0.59<br>0.67 | 4.40k | — | `3de15414` | 1214 10-split + fused H8 + Deepinfer-SM80 (det_align_v2, moe_prefill_split, vision offload, expandable_after_kv) |
| **d64421d48b7a**<br>`26-12-15` | 211.4 (210.6) | 430.1 (107.8) | 567.4 (71.0) | 660.3 (42.2) | 0.57<br>0.91 | 4.57k | 4.53M | `0211480e` | — |
| **8302d53c02f9**<br>`26-12-15` | 213.4 (225.2) | 421.0 (108.2) | 539.4 (70.0) | 692.6 (43.6) | 0.74<br>0.95 | 4.47k | 4.59M | `7b372b5c` | — |
| **thin-4dd8318ce0e3**<br>`26-12-15` | 206.7 (226.2) | 401.9 (102.9) | 527.2 (67.2) | 634.0 (40.6) | 0.71<br>1.03 | 4.37k | 3.17M | `d6abfeb7` | — |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Four NVIDIA CMP 170HX (GA100), memory-unlocked (`3 × 80 GiB` + `1 × 64 GiB` = `304 GiB` HBM2e, 108/126 SMs, driver 615.71.09)</li><li>PCIe Gen3 x16 per card, <strong>PCIe P2P enabled</strong> via BAR1 P2P driver, `225 W` cap (`170tune`: `1,865–2,237 GB/s` HBM2e)</li></ul> |
| Host and memory | <ul><li>AMD EPYC 7371 (16 cores, 4 NUMA dies, one TP worker per die), `64 GB` DDR4-2667</li><li>Two Samsung 970 EVO Plus 2 TB NVMe drives in RAID0 (`6.5 GB/s`, model shards and `203 GB` Engram tables; <a href="docs/CONFIGURATION.md#host-and-os-tuning">host tuning</a>)</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from one 2026-12-30 UTC `sonde-llm` qualify run (`T=1.0, top_p=0.95`) on `sha256:0c54aad7`, feeding the card, charts, and progression row ([Notes][notes] · [Benchmark archive](bench/results))
- **Prefill ramp and fresh prompts:** from 8K onward each ramp step appends to the cached prefix of the step before; fresh-prompt cells use a new prefix per request
- **Run-to-run variation:** greedy decode does not repeat bit-for-bit across runs (`±2.1–2.6%` c4/c8 step spread); daily qualifications mount the optional `-ablit` adapter alongside the base model ([Reproducing](docs/REPRODUCING.md))
- **Repository map**
  - **Config and launch:** [Serving config](config/served.json) · [Launcher](scripts/serve.sh) · [Switches](docs/CONFIGURATION.md) · [Gotchas](docs/GOTCHAS.md)
  - **Build and benchmarks:** [Build guide](docs/REPRODUCING.md) · [Patches](docs/PATCHES.md) · [History](docs/HISTORY.md) · [Benchmark archive](bench/results) · [Third-party licences](THIRD_PARTY.md)

Original recipe work uses the [MIT licence](LICENSE). Third-party code and model assets carry their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) (including `vllm-exl3` under AGPL-3.0-only and A4NX kernels under Apache-2.0).

[notes]: bench/results/2026-12-15-dsv41-1214/NOTES.md
[qualify-json]: bench/results/2026-12-30-dsv41-1214-fitq2-g1/qualify.json
[gate-txt]: bench/results/2026-12-30-dsv41-1214-fitq2-g1/gate.json
[kl-json]: bench/results/2026-12-28-dsv41-1214-fitq2-w10/kl.json
[kl-v2-json]: bench/results/2026-12-30-dsv41-1214-fitq2-g1/kl.json
[ctx768k]: bench/results/2026-12-20-dsv41-1214-wave3d/ctx768k-results.json
[boot-audit]: bench/results/2026-12-15-dsv41-1214-10split-fused/boot-audit.json
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[tb41]: bench/results/2026-12-16-terminal-bench-4-1/summary.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
