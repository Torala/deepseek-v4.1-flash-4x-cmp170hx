# Offline FITQ2 qualification on mixed-memory A100 PCIe

This branch restores the F4 vLLM/FITQ2 runtime and omits the GGUF integration. The offline artifact is a Linux x86-64 Docker image archive, launch tools and tests. It does not contain model weights, the host GPU driver or NVIDIA Container Toolkit. This is a return to the upstream container runtime. A Conda-only export is not validated.

## Candidate status

| Checkpoint | Compatibility or capacity evidence |
| --- | --- |
| [Morrowmake FITQ2 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) | 168.56 GiB text GPU weights in its standalone format, 0.34 GiB vision, 26.50 GiB drafter, 138.76 GiB host tables. Authors mark native TP=1. Pending an expert layout conversion or requantization plus runtime validation. |
| [karwin7664 FITQ 3.0 bpw TP4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) | Xceed runtime with a published 4x64 GiB sizing target. Interchange with F4 FITQ2 is unverified. |
| [NamdaeLAB FITQ 3.0 bpw hybrid](https://huggingface.co/NamdaeLAB/DeepSeek-V4.1-Flash-1214-FITQ-hybrid-3.0bpw) | FITQ 1.0 SyAv plus official MXFP4, designed for TP3. |
| [AdrienBrault FITQ2 3.25 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) | Source of the F4 hybrid weight layout. Upstream usage is on 304 GiB of aggregate HBM. The archived runtime does not establish a fit on 240 GiB. |

The pinned hook supports int16 trellis widths 24, 28, 32, 40, 48, 56 and 64 and matching gate/up codes. The 2.60 bpw package reports codes beyond that set. A standalone model size cannot be substituted for the hybrid model runtime footprint. Verify each expert header and reference outputs before loading. The lowest-risk next conversion is to generate directly from the official checkpoint with compatible expert codes, matching gate/up and TP-compatible rotation, retaining official non-expert, Engram and vision weights. A compatible re-encode can change its realized bitrate and accuracy.

## Memory and acceptance

Sixteen unique sequences at 1,048,576 tokens each require 16,777,216 logical tokens. The upstream F4 export gives 233472 bytes per 128-token block for its single-copy host tier. Using this as a reference yields 28.5 GiB of block payload. It does not measure device allocations, per-rank padding or a pinning and transfer budget. F4 reports about 5.23 million GPU KV tokens on its qualified configuration. The native vLLM host connector can store and reload reusable blocks. Its host pool size must not be added to GPU cache capacity for simultaneously active decoding. A 32 GiB host cache alone does not establish this concurrency.

The launcher targets 0.97 of each device using the vLLM allocation limit. Check measured memory per rank. The two 40 GiB cards each have a nominal 38.8 GiB budget before weight, KV and workspace accounting. As a reference, 3.25 bpw times 40 x 384 x 3 x 5120 x 2304 expert weights gives about 205.66 GiB of trellis payload and 34.28 GiB on each small rank with the 768/768/384/384 split. At 2.60 bpw the analogous figures are 164.53 and 27.42 GiB. These illustrations omit scale tensors, replicated weights, communication buffers, vision and KV. They are not measurements of either packed checkpoint.

First verify all four rank allocations, GPU cache token capacity, no OOM, vision, and peak HBM. Then stream through independent long prompts, keeping generation space inside the limit. The token input file has one JSON array of trusted tokenizer IDs per line, each with context minus output entries. Prompts must differ in the first block. The overlap test rejects a pass when requests complete serially without a common streaming interval. Inspect server scheduling metrics and preemption alongside it. No target A100 inference was performed for this release.

## Offline install and launch

Copy the runtime archive and checksum, the tools from this branch, the compatible assembled hybrid checkpoint and the official snapshot containing Engram to the Linux host. Import the checked archive once. No registry or Hugging Face access is needed on that host. Inspect checkpoints before transfer and preserve their original index and shard structure. External symlinks are rejected. The raw 2.60 bpw checkpoint is not a supported assembled checkpoint.

~~~bash
sha256sum -c runtime.sha256
docker load -i fitq2-runtime.tar.gz
python3 scripts/start_mixed_a100.py /models/fitq2-view /models/official-1214 --context 1048576 --parallel 16 --host-kv-gib 32 --preflight-only
python3 scripts/start_mixed_a100.py /models/fitq2-view /models/official-1214 --context 8192 --parallel 1 --host-kv-gib 8
~~~

The first boot is isolated with Docker network none. For testing, add --publish-local to bind the API to host loopback. Keep the host offline or restrict bridge egress when using that flag. The next step is a 16-slot 8K run before long context. Request 1M only after checking the GPU cache ledger. Use fitq2_overlap.py with the independent prompts after the server becomes ready. Engram remains on local NVMe and DSpark stays disabled in the initial profile. The offline pack uses the upstream F4 pinned OCI image and the patch in docker/mixed-a100.
