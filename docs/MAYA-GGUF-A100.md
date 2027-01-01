# DS4 Maya-M GGUF on four PCIe A100s

Experimental Linux Conda path. This uses the native GGUF backend of
[Project Maya](https://github.com/mw00/project-maya/tree/9e78f44c56314bc8044d53132a04d41ba8355944)
with a source patch. It does not add a GGUF loader to the FITQ2 engine.
The existing service and its converted v1 files are independent.

## Build in an isolated environment

Use a CUDA 13 compatible driver, Linux x86-64, a CUDA-compatible C++20 host
compiler, patch, curl, tar and Conda. The build targets SM80. Run from the
repository root. Use a fresh environment when changing the patch revision.

```bash
conda env create -f scripts/ds4-conda.yml
conda activate dsv41-a100
bash scripts/build_ds4.sh
python scripts/test_ds4_gguf.py
python scripts/check_engram_fp8.py
python scripts/check_ds4_batches.py
work="$CONDA_PREFIX/ds4-a100"
cu=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13/lib")')
core="$work/maya/maya-core"
b="$work/build"
c++ -std=c++20 -I"$core" -I"$b/q4_gen" -I"$core/src/loader" -I"$core/include/maya" scripts/check_ds4_kv.cpp "$b/libq4_gpu.a" "$b/libq4_gpu_p4.a" "$b/libq4_core.a" -L"$cu" -lcudadevrt -lcudart_static -lrt -lpthread -ldl -o "$b/check_ds4_kv"
"$b/check_ds4_kv"
```

## Data and startup

Use all six original Maya-M IQ3_XXS shards from the
[model repository](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/main/Maya-M).
Keep matching projector weights beside them. Substitute local paths below.

```bash
first=/models/Maya-M/DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00001-of-00006.gguf
python scripts/inspect_ds4.py "$first"
nvidia-smi topo -m
python scripts/start_ds4.py "$first" --ram --parallel 1 --context 8192
```

The launcher refuses busy GPUs, orders UUIDs as 80/80/40/40 and binds to
127.0.0.1:18000. Run only in an approved maintenance window. Stop with Ctrl-C.
Add --mmproj /path/to/matching-projector.gguf for vision. Verify an image
request with a known answer separately from text. Drafting is disabled.

## 16-session target and optional host KV

The launcher defaults to 16 and accepts 1 through 16. The underlying patched
planner still supports up to 32 for separate stress tests. After the one-slot
smoke test, run each variant separately. Use the same requests and stop each
server before the next run. Include sequences longer than 8192 tokens.

~~~bash
python scripts/start_ds4.py "$first" --parallel 16 --context 32768 --kv-resident 0
python scripts/start_ds4.py "$first" --parallel 16 --context 32768 --kv-resident 8192
~~~

The positive value is a per-sequence token threshold. DS4 converts it to
compressed rows per store. Crossing that limit can move a whole compressed KV
or index buffer to host-mapped RAM. It stays mapped on reuse. This differs
from a GiB-sized vLLM offload pool. Zero disables threshold-based spill.
Host KV is independent of --ram (Engram). Keep Engram on local NVMe during
the first comparison if RAM is tight. Budget for duplicate TP stores, growth
and pinned RAM. The Engram check does not guarantee sufficient KV space.
Track RSS, locked memory, PCIe traffic and tail latency before scaling up.
The CUDA test requires an idle GPU and checks actual F16 and FP8 store
migration with synthetic rows. It does not run attention or model inference.

Maya-M uses about 172 GB of model weights plus 5.3 GB of optional companions
and 161.3 GB of host or storage-backed tables according to the model card.
Inspect the original shards before sizing. Maya-S remains a valid baseline.

## Interpretation

* The inspector reads tensor metadata. host_table counts only Engram embedding
  data. engram_projections and routed are separate. non_table_bytes excludes
  the table, padding and external companions. It is not peak VRAM. The launch
  path expects 40 blocks with separate expert gate, up and down tensors.
* --ram uses MAYA_ENGRAM_RAM=1 to map and prefault the table and fetch rows
  on demand. It does not pin those pages or create a second copy on disk.
  The guard requires MemAvailable >= table bytes + 16 GiB. Allow additional
  memory for the OS, staging, KV and any cgroup limits. Omit --ram for the
  storage-backed baseline. Check major page faults and PCIe traffic in both.
* DS4_A100_GGUF is an opt-in process flag. Unset it for upstream behavior.
  The TP4 expert widths are 768/1024/256/256 of 2304 at 256 alignment. Rank 0
  leaves room for the head. This ratio applies only to sliced expert tensors.
  Check rank logs, actual per-rank allocations and group agreement. Native
  per-layer expert parallelism can still override slicing under memory pressure.
  Pipeline fallback is rejected. No second host or NVLink is assumed.
* The normal-value E4M3 bit expansion follows fp8_e4m3_to_f32 in
  [AmpereGen](https://github.com/sunjeewa/amperegen/blob/ae6c56e66484d82e016022944669c4428e43f764/cpp/kernels/qwen4_hc_ple.cu).
  DS4 retains its invalid and subnormal rules. Only the MXFP8 Engram decode
  branch can benefit. Confirm the actual table dtype and profile before
  attributing any speedup. No Qwen hash or routing constants are reused.
* Test 1, 2, 4, 8 and 16 independent requests at 8192 first. Decode
  dispatches at most eight pending tokens per group. This does not accelerate
  prompt processing. Compare identical prompts, output lengths, sampling and
  cache state. Record successes, p50/p95 first-token and inter-token latency,
  aggregate and per-user output tokens/s, peak GPU memory, RSS and faults.
  Test 32K, 128K, 512K and 1M separately at parallel 1 with actual retrieval
  prompts and output headroom. A length setting alone does not test retrieval.
* Local checks cover synthetic GGUF, host scalar equivalence, shard geometry
  and mocked decode failure isolation. Neither model loading on the target nor
  1M, vision, throughput or numerical parity on four A100s has been verified.
