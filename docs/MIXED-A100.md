# DeepSeek V4.1 Flash 1214 on mixed-memory A100 PCIe

Status: experimental source patch. It is not a production deployment recipe.
The 2026-12-31 F4 image in the serving lock has no confirmed FITQ2 I=768
runtime. Its published FITQ2 hook advertises only I=640/512/384. The 1017
A4NX builder's I=768 artifact does not establish FITQ2 compatibility.

## Map

The optional VLLM_EXL3_MOE_TP_SMALL_CARDS setting names the two 40 GiB cards
with comma-separated GPU UUIDs. Unset VLLM_EXL3_MOE_TP_SMALL_CARD and set
VLLM_EXL3_MOE_TP_SMALL_384_LAYERS=0. Keep TP=4,
VLLM_EXL3_MOE_TP_ALIGN=128 and VLLM_EXL3_MOE_TP_ROTATE=1. Use only the
40-layer backbone for the initial experiment. Leave DSpark disabled.

The map assigns widths 768/768/384/384 to the two 80 and two 40 GiB cards
respectively. Actual offsets depend on TP rank order. Each rank validates the
same gathered GPU identities and memory sizes. The slices cover all 2304
routed expert columns with no overlap. This only partitions routed expert
weights. Dense weights, attention scratch, vision, Engram and KV memory must
also fit on each rank. No change is made to the original single-card policy.

## Qualification order

1. Use bash scripts/check_mixed_a100.sh MODEL_STORAGE_DIRECTORY on the Linux
   host to check free memory, GPU topology, disk and the locally cached F4
   hook and libraries. It launches an isolated CPU-only container for static
   inspection, never starts the server and never pulls images. This is not an
   ABI check. See [REPRODUCING.md](REPRODUCING.md) for disk and weights.
2. Obtain the matching FITQ2 SM80 extension source and compile a 768-column
   specialization for the F4 runtime, or implement two 384-column launches
   on each big rank as a correctness reference. For the split reference,
   pack contiguous trellis tiles and scales for gate, up and down at load
   time. Run both complete MoE paths on the same routing decisions and sum
   their final local outputs before the existing TP reduction. Check
   numerics against the reference before graph capture. Building an older
   A4NX library under the new name cannot validate this step.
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
