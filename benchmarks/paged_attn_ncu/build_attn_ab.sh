#!/bin/bash
# Build the KV-fetch A/B: attn.cu -> fp4_attn, attn_qsmem.cu (smem ring) -> fp4_attn_ring, attn_qsmem_reg.cu (register
# double buffer) -> fp4_attn_reg (same flags as opt_loadreg/build.sh).  PY=<python> ARCH=89 ./build_attn_ab.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"
ARCH="${ARCH:-89}"
INC=$($PY -c 'from torch.utils.cpp_extension import include_paths; print(" -I".join([""]+include_paths("cuda")))')
PYINC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
LIBD=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(" -L".join([""]+library_paths("cuda")))')
RPATH=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(",-rpath,".join([""]+library_paths("cuda")))')
ABI=$($PY -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
for pair in attn:fp4_attn attn_qsmem:fp4_attn_ring attn_qsmem_reg:fp4_attn_reg; do
  SRC=${pair%%:*} MOD=${pair##*:}
  nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v \
       -gencode=arch=compute_${ARCH},code=sm_${ARCH} \
       -DTORCH_EXTENSION_NAME=${MOD} -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=${ABI} \
       ${INC} -I"${PYINC}" "${HERE}/${SRC}.cu" \
       ${LIBD} -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python -Xlinker ${RPATH} \
       -o "${HERE}/${MOD}.so" 2>&1 | grep -A2 "attn_prefill_kernel\|attn_kernelILi2" | grep -E "registers|spill" | sed "s/^/  ${MOD}: /" || true
  echo "built ${MOD}.so"
done
