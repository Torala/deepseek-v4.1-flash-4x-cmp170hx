# SPDX-License-Identifier: AGPL-3.0-only
# Build the scalar expressions from the actual patch with the host compiler.
from pathlib import Path
import subprocess
import tempfile

patch = Path(__file__).with_name('maya-a100.patch').read_text()
old, new = [line[1:] for line in patch.splitlines() if line[0:1] in ('+', '-') and 'v = ' in line]
source = '''
#include <bit>
#include <cstdint>
#include <cstdio>
float q4x_f32(uint32_t x) { return std::bit_cast<float>(x); }
float decode(int b, int sb, bool optimized) {
    float sc = sb == 255 ? 0.f : q4x_f32(sb ? uint32_t(sb) << 23 : 0x00400000u);
    int exp = (b >> 3) & 15, mant = b & 7;
    float sign = (b & 128) ? -1.f : 1.f;
    float v;
    if (!exp) v = mant * 0.001953125f;
    else if (exp == 15 && mant == 7) v = 0.f;
    else if (optimized) { NEW }
    else { OLD }
    return sign * v * sc;
}
int main() {
    for (int b=0; b<256; ++b) for (int s=0; s<256; ++s)
        if (std::bit_cast<uint32_t>(decode(b,s,true)) != std::bit_cast<uint32_t>(decode(b,s,false))) return 1;
    puts("65536 E4M3/scale pairs matched");
}
'''.replace('OLD', old).replace('NEW', new)
with tempfile.TemporaryDirectory() as temp:
    binary = Path(temp) / 'decode'
    subprocess.run(['c++', '-std=c++20', '-O2', '-x', 'c++', '-', '-o', binary],
                   input=source, text=True, check=True)
    subprocess.run([binary], check=True)
