# DeepSeek V4.1 Flash 1214 on mixed-memory A100 PCIe

For Maya-M or Maya-S use [the Linux Conda GGUF path](MAYA-GGUF-A100.md). The older container build below failed to apply two patch hunks.

Status: experimental mixed-memory build. A four-A100 load, numerical
comparison and performance run are required before production use.

## Build

From the repository root on Linux x86-64, run:

    docker build --platform linux/amd64 -f docker/mixed-a100/Dockerfile -t dsv41-f4-mixed:a100 .

The build retrieves the original FITQ2 source from the digest-pinned F4
publish layer and checks both its size and SHA-256. It builds only the new
SM80 I=768 extension, keeps the upstream register-spill, stack and export
checks, and extends the published hook without replacing its other modes.
It patches the image's existing capacity map with zero permitted fuzz and runs CPU tests against that installed module.
The source and intermediate objects stay out of the final image.

The legacy scripts/prepare-model.sh still selects 1017. Do not run it for
1214. Use the assembled 40-layer view described in REPRODUCING.md. The
standalone FITQ2 checkpoint has a different layout.

## Map

Set VLLM_EXL3_MOE_TP_SMALL_CARDS to the two 40 GiB GPU UUIDs, separated by
one comma. Clear the published single-card knob VLLM_EXL3_MOE_TP_SMALL_CARD
and VLLM_EXL3_MOE_TP_SMALL_384_LAYER_IDS. Set VLLM_EXL3_MOE_TP_SMALL_384_LAYERS=0. Keep TP=4 and set the image's
VLLM_EXL3_MOE_TP_ALIGN=128 and VLLM_EXL3_MOE_TP_ROTATE=1. The initial
experiment requires the 40-layer backbone, with DSpark and expert parallel
mode disabled.

The map assigns widths 768/768/384/384 to the two 80 and two 40 GiB cards
respectively. Offsets follow TP rank order. Each rank validates the gathered
GPU identities and memory sizes. The slices cover all 2304 routed expert
columns with no overlap. Dense weights, attention scratch, vision, Engram
and KV memory must also fit on each rank.

## First boot

After the inventory and kernel checks below, run this on an idle Linux host:

    python3 scripts/start_mixed_a100.py ASSEMBLED_1214_VIEW OFFICIAL_1214_DIR

The assembled view must be self-contained or reference the second mount
at /official. Both directories are mounted read-only. This experimental
launcher identifies the two small cards, rejects active compute processes,
and binds the API to 127.0.0.1:18000. It requests 8192 tokens, one sequence,
eager execution and standard NCCL. Check the logs for all four slice offsets
before sending requests. There is no automatic fallback to the 1017 model.

## Qualification order

1. Run bash scripts/check_mixed_a100.sh MODEL_STORAGE_DIRECTORY dsv41-f4-mixed:a100
   on the Linux host to inspect GPU inventory, topology, disk and the derived
   image. The image inspection does not allocate GPU memory. See
   [REPRODUCING.md](REPRODUCING.md) for weight sources and disk requirements.
2. Confirm the I=768 extension loads, check fixed-input MoE numerics in both
   prefill and decode and test graph replay on SM80. If the native kernel
   fails qualification, compare against a two-I=384 reference. Pack contiguous
   trellis tiles and scales for gate, up and down at load time, sum both local
   MoE outputs before TP reduction and add any shared output only once.
3. Compare NCCL collectives on the actual PCIe topology. Begin with standard
   NCCL and leave the image's optional True Ring, custom PCIe IPC, CE DMA
   and associated overlap paths disabled. Lack of NVLink alone does not
   establish PCIe peer access. Test both peer-enabled and host-staged
   paths if the host supports them. Avoid crossing to the second server.
4. Start at a short context, one request and no LoRA or draft. Confirm a
   text completion and a small image prompt with an objectively verifiable
   answer. Capture peak memory per rank during load, prefill and decode.
5. Raise active concurrency to 4, 8, 16 and 32, then test per-request prompt
   lengths of 128K, 512K and eventually up to the configured 1M budget
   including output. Adjust the upstream API limit separately from vLLM's
   max-model-len. Report cold and warm first-token latency, sustained
   per-stream and aggregate decode throughput, failures, queues and
   preemptions. Measure 32 active streams and a single 1M request separately
   before testing combinations supported by the measured KV budget.

The existing server should remain untouched until a four-GPU maintenance
window has been agreed. Compare against its measured performance on the
same request set if it is used as a baseline.
