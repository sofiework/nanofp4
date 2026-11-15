#!/bin/bash
# Build gemm_gemvdb.cu -> fp4_gemm_db1.so, fp4_gemm_db2.so (GEMV_DB_CHUNKS 1, 2) (pybind11 module, same flags as opt_loadreg/build.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OPT="${HERE}/../../nanovllm/layers/opt_loadreg"
PY="${PY:-python3}"
ARCH="${ARCH:-89}"
INC=$($PY -c 'from torch.utils.cpp_extension import include_paths; print(" -I".join([""]+include_paths("cuda")))')
PYINC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
LIBD=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(" -L".join([""]+library_paths("cuda")))')
RPATH=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(",-rpath,".join([""]+library_paths("cuda")))')
ABI=$($PY -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
for U in 1 2; do
  nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v \
       -gencode=arch=compute_${ARCH},code=sm_${ARCH} \
       -DTORCH_EXTENSION_NAME=fp4_gemm_db${U} -DGEMV_DB_CHUNKS=${U} -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=${ABI} \
       ${INC} -I"${PYINC}" -I"${OPT}" "${HERE}/gemm_gemvdb.cu" \
       ${LIBD} -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python -Xlinker ${RPATH} \
       -o "${HERE}/fp4_gemm_db${U}.so"
  echo "built ${HERE}/fp4_gemm_db${U}.so"
done
