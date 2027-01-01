# SPDX-License-Identifier: AGPL-3.0-only
"""Compile the patched multi_round decode section against a fault-injecting backend."""
import os
from pathlib import Path
import subprocess
import tempfile

serve = Path(os.environ['CONDA_PREFIX']) / 'ds4-a100/maya/maya-core/q4_serve.cpp'
code = serve.read_text()
begin = code.index('const bool split = std::getenv("DS4_A100_GGUF")')
end = code.index('// Only per-sequence windows', begin)
gpu = (serve.parent / 'src/exec/gpu_model.cpp').read_text()
geometry = gpu[gpu.index('struct ds4_ff_shard_info'):gpu.index('uint32_t ds4_ff_shard_align()')]
geometry += gpu[gpu.index('static ds4_ff_shard_info ds4_compute_ff_shard'):gpu.index('bool ds4_tp_can_shard')]
source = '''
#include <algorithm>
#include <cstdint>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace maya::multigpu {
struct Shard {unsigned begin; unsigned count() const;};
struct Plan {Shard shards[4];};
Plan plan_uneven_tp(unsigned,unsigned) {std::abort();}
unsigned Shard::count() const {std::abort();}
}
GEOMETRY
using error = std::runtime_error;
namespace maya::exec {struct BatchGroupUnsupportedException {};}
struct step_input {int seq, token; int *logits_out; bool cvec, ablate;};
enum class logits_mode {last};
struct append_options {bool cvec, ablate; logits_mode logits; int *logits_out;};
struct seq_input {int n; const int *token; void *a,*b;};
struct mslot {
    enum class ph {decode} ph = ph::decode;
    int rid=0, pending=5, logits=0, writes=0, errors=0;
    bool fresh=false, cvec_on=false, ablate_on=false;
    mslot *cv=this;
    int seq() {return rid;}
    void written(int i) {assert(i==5); ++writes;}
};
void slot_error(mslot &s, const char *) {++s.errors;}
struct Backend {
    int calls=0, serial=0;
    void step_batch(std::vector<step_input>& v) {
        assert(!v.empty() && v.size()<=8);
        for (size_t i=0;i<v.size();++i) assert(v[i].seq==int(8*calls+i));
        ++calls;
        if(calls==2) throw error("failure");
        if(calls==3) throw maya::exec::BatchGroupUnsupportedException{};
    }
    struct result {int n_done;};
    result append(int,seq_input,append_options) {++serial; return {1};}
};
int main() {
    setenv("DS4_A100_GGUF","1",1);
    for(unsigned align:{128u,256u}) {
        unsigned pos=0, widths[]={768,1024,256,256};
        for(unsigned r=0;r<4;++r) {
            auto s=ds4_compute_ff_shard(2304,4,r,align);
            assert(s.tp_sliced && s.off==pos && s.len==widths[r] && s.len%align==0);
            pos+=s.len;
        }
        assert(pos==2304);
    }
    for(int n=0;n<=32;++n) {
        Backend be;
        std::atomic<int> wd_req;
        mslot data[32];
        std::vector<mslot*> slots,owners;
        std::vector<step_input> items;
        for(int i=0;i<n;++i) {data[i].rid=i; slots.push_back(data+i);}
        SECTION
        assert(be.calls==(n+7)/8 && be.serial==std::min(8,std::max(0,n-16)));
        for(auto s:slots) {
            bool failed=s->rid>=8 && s->rid<16;
            assert(s->errors==failed && s->writes==!failed && s->fresh==!failed);
        }
    }
}
'''.replace('GEOMETRY', geometry).replace('SECTION', code[begin:end])
with tempfile.TemporaryDirectory() as temp:
    binary = Path(temp) / 'round'
    subprocess.run(['c++', '-std=c++20', '-x', 'c++', '-', '-o', binary],
                   input=source, text=True, check=True)
    subprocess.run([binary], check=True)
print('0..32 slots passed, including failed and serial fallback groups')
