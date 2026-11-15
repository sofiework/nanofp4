#!/bin/bash
# Build gemm.cu -> fp4_gemm.so and attn.cu -> fp4_attn.so (importable pybind11 modules) with plain nvcc.
# PY=<python> ARCH=89 ./build.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"
ARCH="${ARCH:-89}"
INC=$($PY -c 'from torch.utils.cpp_extension import include_paths; print(" -I".join([""]+include_paths("cuda")))')
PYINC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
LIBD=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(" -L".join([""]+library_paths("cuda")))')
RPATH=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(",-rpath,".join([""]+library_paths("cuda")))')
ABI=$($PY -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
for pair in gemm:fp4_gemm attn:fp4_attn; do
  SRC=${pair%%:*} MOD=${pair##*:}
  nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v \
       -gencode=arch=compute_${ARCH},code=sm_${ARCH} \
       -DTORCH_EXTENSION_NAME=${MOD} -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=${ABI} \
       ${INC} -I"${PYINC}" "${HERE}/${SRC}.cu" \
       ${LIBD} -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python -Xlinker ${RPATH} \
       -o "${HERE}/${MOD}.$$.tmp.so"
  mv -f "${HERE}/${MOD}.$$.tmp.so" "${HERE}/${MOD}.so"
  echo "built ${HERE}/${MOD}.so"
done
