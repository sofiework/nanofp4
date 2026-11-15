#!/bin/bash
# Build attn_qsmem_opt.cu register-trim variants -> fp4_attn_q_<tag>.so (same flags as opt_loadreg/build.sh).
# PY=<python> ARCH=90 ./build_attn_opt.sh [tag ...]      tags: see VARIANTS
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"
ARCH="${ARCH:-90}"
declare -A VARIANTS=(
  [base]="-DOPT_M_SMEM=0 -DOPT_L_SMEM=0 -DOPT_SCALARS=0 -DATTN_BN=64"
  [all]="-DOPT_M_SMEM=1 -DOPT_L_SMEM=1 -DOPT_SCALARS=1 -DATTN_BN=32"
  [no_m]="-DOPT_M_SMEM=0 -DOPT_L_SMEM=1 -DOPT_SCALARS=1 -DATTN_BN=32"
  [no_l]="-DOPT_M_SMEM=1 -DOPT_L_SMEM=0 -DOPT_SCALARS=1 -DATTN_BN=32"
  [no_scal]="-DOPT_M_SMEM=1 -DOPT_L_SMEM=1 -DOPT_SCALARS=0 -DATTN_BN=32"
  [no_bn32]="-DOPT_M_SMEM=1 -DOPT_L_SMEM=1 -DOPT_SCALARS=1 -DATTN_BN=64"
  [m]="-DOPT_M_SMEM=1 -DOPT_L_SMEM=0 -DOPT_SCALARS=0 -DATTN_BN=64"
  [l]="-DOPT_M_SMEM=0 -DOPT_L_SMEM=1 -DOPT_SCALARS=0 -DATTN_BN=64"
  [scal]="-DOPT_M_SMEM=0 -DOPT_L_SMEM=0 -DOPT_SCALARS=1 -DATTN_BN=64"
  [bn32]="-DOPT_M_SMEM=0 -DOPT_L_SMEM=0 -DOPT_SCALARS=0 -DATTN_BN=32"
)
TAGS=("$@"); [ ${#TAGS[@]} -eq 0 ] && TAGS=(base all no_m no_l no_scal no_bn32 m l scal bn32)
INC=$($PY -c 'from torch.utils.cpp_extension import include_paths; print(" -I".join([""]+include_paths("cuda")))')
PYINC=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
LIBD=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(" -L".join([""]+library_paths("cuda")))')
RPATH=$($PY -c 'from torch.utils.cpp_extension import library_paths; print(",-rpath,".join([""]+library_paths("cuda")))')
ABI=$($PY -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
for tag in "${TAGS[@]}"; do
  MOD=fp4_attn_q_${tag}
  echo "=== $tag: ${VARIANTS[$tag]}"
  nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo -Xptxas -v ${VARIANTS[$tag]} \
       -gencode=arch=compute_${ARCH},code=sm_${ARCH} \
       -DTORCH_EXTENSION_NAME=${MOD} -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=${ABI} \
       ${INC} -I"${PYINC}" "${HERE}/attn_qsmem_opt.cu" \
       ${LIBD} -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python -Xlinker ${RPATH} \
       -o "${HERE}/${MOD}.so" 2>&1 | grep -A2 "attn_prefill_kernel" | grep -E "registers|spill" | sed "s/^/  $tag: /"
done
