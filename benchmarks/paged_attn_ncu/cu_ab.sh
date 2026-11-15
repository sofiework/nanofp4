#!/bin/bash
# build arith (original) and lut (edited) paged_attn_minimal.cu as two importable modules: ./cu_ab.sh <outdir> <arch>
set -euo pipefail
OUT=$1; ARCH=$2; PY=${PY:-python}
REPO=$HOME/nano-vllm
INC=$($PY -c 'from torch.utils.cpp_extension import include_paths; print(" -I".join([""]+include_paths("cuda")))')
PYINC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
LIBD=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(" -L".join([""]+library_paths("cuda")))')
RPATH=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(",-rpath,".join([""]+library_paths("cuda")))')
ABI=$($PY -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
for arm in arith lut; do
  src=$OUT/paged_attn_minimal_$arm.cu
  nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v -gencode=arch=compute_${ARCH},code=sm_${ARCH} \
       -DTORCH_EXTENSION_NAME=pa_cu_$arm -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=${ABI} \
       ${INC} -I"${PYINC}" "$src" ${LIBD} -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python \
       -Xlinker ${RPATH} -o $OUT/pa_cu_$arm.so 2> $OUT/build_$arm.txt
  echo "$arm: $(grep -A1 "paged_attn_kernelILi128ELi8ELi4ELb1Ef\b\|paged_attn_kernelILi128ELi8ELi4ELb1EfE" $OUT/build_$arm.txt | grep -o "Used [0-9]* registers.*" | head -1)"
done
