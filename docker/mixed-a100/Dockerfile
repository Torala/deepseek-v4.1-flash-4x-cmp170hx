FROM ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:f3e31e437fe49fa85fdaa47688f66e48a1baa748e2414ca1cf6197a129e0fb95 AS fitq2
COPY docker/mixed-a100/prepare.py /tmp/prepare-mixed.py
RUN command -v nvcc && command -v g++ && command -v nm && command -v cuobjdump \
 && python3 /tmp/prepare-mixed.py fetch /tmp/mixed-f4-csrc \
 && (bash /opt/dsv41/tools/with_cuda_link_stub.sh bash /tmp/mixed-f4-csrc/build_fitq2_f3.sh \
      /tmp/mixed-f4-out /tmp/mixed-f4-csrc/staged_fitq2_f3_csrc 768 \
      || { tail -n 100 /tmp/mixed-f4-out/ptxas_fitq2_f3_i768.log 2>/dev/null || true; exit 1; }) \
 && cp /opt/a4nx-tp4/a4nx_tp4_hook.py /tmp/mixed-f4-out/a4nx_tp4_hook.py \
 && python3 /tmp/prepare-mixed.py hook /tmp/mixed-f4-out/a4nx_tp4_hook.py

FROM ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:f3e31e437fe49fa85fdaa47688f66e48a1baa748e2414ca1cf6197a129e0fb95
COPY --from=fitq2 /tmp/mixed-f4-out/_a4nx_tp4_i768_C.so /opt/a4nx-tp4/lib/
COPY --from=fitq2 /tmp/mixed-f4-out/a4nx_tp4_hook.py /opt/a4nx-tp4/
COPY --from=fitq2 /tmp/mixed-f4-out/ptxas_fitq2_f3_i768.log /opt/a4nx-tp4/build-logs/
COPY --from=fitq2 /tmp/mixed-f4-out/cuobjdump_i768.log /opt/a4nx-tp4/build-logs/
COPY docker/mixed-a100/capmap.patch /tmp/mixed-capmap.patch
COPY scripts/test_mixed_a100.py /tmp/test_mixed_a100.py
RUN command -v patch \
 && file="$(python3 -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("vllm_exl3").origin).with_name("moe_capmap.py"))')" \
 && patch --batch --forward --fuzz=0 "$file" /tmp/mixed-capmap.patch \
 && python3 -m py_compile "$file" /opt/a4nx-tp4/a4nx_tp4_hook.py \
 && MIXED_TEST_INSTALLED=1 python3 -B -m unittest discover -s /tmp -p test_mixed_a100.py -v \
 && rm /tmp/mixed-capmap.patch /tmp/test_mixed_a100.py
