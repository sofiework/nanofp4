#!/bin/bash
# Build nanovllm/layers/paged_attn_minimal.cu into an importable pybind11 module with plain nvcc (no ninja).
# PY=<python> ARCH=89 ./build.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${HERE}/../../nanovllm/layers/paged_attn_minimal.cu"
PY="${PY:-python3}"
ARCH="${ARCH:-89}"

INC=$($PY -c 'from torch.utils.cpp_extension import include_paths; print(" -I".join([""]+include_paths("cuda")))')
PYINC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
LIBD=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(" -L".join([""]+library_paths("cuda")))')
RPATH=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(",-rpath,".join([""]+library_paths("cuda")))')
ABI=$($PY -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')

set -x
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v \
     -gencode=arch=compute_${ARCH},code=sm_${ARCH} \
     -DTORCH_EXTENSION_NAME=paged_attn_cu -DTORCH_API_INCLUDE_EXTENSION_H \
     -D_GLIBCXX_USE_CXX11_ABI=${ABI} \
     ${INC} -I"${PYINC}" "${SRC}" \
     ${LIBD} -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python \
     -Xlinker ${RPATH} \
     -o "${HERE}/paged_attn_cu.$$.tmp.so"
set +x
mv -f "${HERE}/paged_attn_cu.$$.tmp.so" "${HERE}/paged_attn_cu.so"
echo "built ${HERE}/paged_attn_cu.so"
