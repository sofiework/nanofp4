#!/bin/bash
# Build gemm.cu -> fp4_gemm_ref.so and gemm_dot.cu -> fp4_gemm_dot.so (same flags as opt_loadreg/build.sh), output here.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OPT=/root/nano-vllm/nanovllm/layers/opt_loadreg
PY="${PY:-python3}"; ARCH="${ARCH:-89}"
INC=$($PY -c 'from torch.utils.cpp_extension import include_paths; print(" -I".join([""]+include_paths("cuda")))')
PYINC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
LIBD=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(" -L".join([""]+library_paths("cuda")))')
RPATH=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(",-rpath,".join([""]+library_paths("cuda")))')
ABI=$($PY -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
for pair in gemm:fp4_gemm_ref gemm_dot:fp4_gemm_dot; do
  SRC=${pair%%:*} MOD=${pair##*:}
  nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v \
       -gencode=arch=compute_${ARCH},code=sm_${ARCH} \
       -DTORCH_EXTENSION_NAME=${MOD} -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=${ABI} \
       ${INC} -I"${PYINC}" -I"${OPT}" "${OPT}/${SRC}.cu" \
       ${LIBD} -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python -Xlinker ${RPATH} \
       -o "${HERE}/${MOD}.so" 2>&1 | grep -E "gemv_kernel|registers|error|warning" || true
  echo "built ${HERE}/${MOD}.so"
done
