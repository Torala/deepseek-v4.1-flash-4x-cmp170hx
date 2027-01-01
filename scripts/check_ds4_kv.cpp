// SPDX-License-Identifier: AGPL-3.0-only
#include "src/exec/gpu_kv_store.h"
#include "src/backend/client.h"
#include "src/backend/backend_abi.h"
#include <vector>
#include <cassert>
#ifdef NDEBUG
#error Build with assertions enabled
#endif
#include <cstdio>

int main() {
    using maya::kv::plan_kv_store_grow;
    constexpr auto gpu = q4_mem::device, ram = q4_mem::host_mapped;
    for (unsigned ratio : {4u, 128u}) {
        unsigned limit = 8192 / ratio;
        auto base = plan_kv_store_grow(false, 0, 64, 512, gpu, 0, limit + 1, false);
        assert(base.dst_kind == gpu);
        auto hot = plan_kv_store_grow(false, 0, 64, 512, gpu, limit, limit, false);
        assert(hot.dst_kind == gpu && hot.next_cap == limit);
        auto spill = plan_kv_store_grow(true, limit, 64, 512, gpu, limit, limit + 1, false);
        assert(spill.will_realloc && spill.dst_kind == ram && spill.alloc_bytes >= (limit + 1) * 512);
        auto reuse = plan_kv_store_grow(true, spill.next_cap, 64, 512, ram, limit, limit, false);
        assert(!reuse.will_realloc && reuse.dst_kind == ram);
    }
    puts("Native KV planner passed GPU, threshold, host spill and reuse checks");
    q4::gpu_backend_options options{};
    options.devices = {0};
    auto ops = q4::open_backend(maya_gpu_ops_v1(), options);
    q4_launch launch{};
    launch.dev = 0;
    launch.queue = q4_queue_compute;
    for (auto format : {MAYA_KV_F16, MAYA_KV_FP8}) {
        maya::kv::GpuStore store;
        store.configure(format, 512, 64);
        store.set_resident_limit(64);
        store.ensure_capacity(*ops, 0, launch, 64, 0, {}, {});
        assert(store.vram_bytes() && !store.is_spilled());
        std::vector<unsigned char> rows(64 * store.row_bytes()), copy(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (i * 37 + i / 512) % 251;
        store.upload_row_range(*ops, launch, 0, 64, rows.data());
        ops->sync(launch);
        store.ensure_capacity(*ops, 0, launch, 65, 64, {}, {});
        assert(store.is_spilled() && !store.vram_bytes() && store.kernel_ptr(*ops));
        store.download_row_range(*ops, launch, 0, 64, copy.data());
        ops->sync(launch);
        assert(copy == rows);
        store.release(*ops, 0);
    }
    puts("CUDA F16/FP8 GPU to host-mapped migration preserved all 64 rows");
}
