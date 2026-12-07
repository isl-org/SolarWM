#!/usr/bin/env bash
# Build the PyTorch XPU launcher for sage_attention.cl as a Python module (default name sage_causal,
# so the Qwen3-Omni / Qwen3-VL harnesses pick it up through SAGE_BUILD_DIR).
#
#   ./build_torch.sh [out_dir] [module_name] [cl_source]
#
# The .cl source is embedded in the .so at build time. Env: PY (python with torch XPU).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/home/gta/omni_bench/kernel/build_ocl}"
NAME="${2:-sage_causal}"
CL="${3:-$HERE/../sage_attention.cl}"
PY="${PY:-$HOME/omni_env/bin/python}"

set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
mkdir -p "$OUT"
grep -q 'SAGECL_DELIM' "$CL" && { echo "source contains the raw-string delimiter" >&2; exit 1; }
SHA=$(sha256sum "$CL" | cut -c1-16)
{ printf 'static const char *kSageClSha = "%s";\n' "$SHA"
  printf 'static const char *kSageClSource = R"SAGECL_DELIM('; cat "$CL"; printf ')SAGECL_DELIM";\n'; } > "$OUT/sage_causal_cl_src.h"
cp "$CL" "$OUT/sage_attention.cl"   # the exact source that was embedded

read -r TORCH_DIR PY_INC < <("$PY" -c "import torch, os, sysconfig; print(os.path.dirname(torch.__file__), sysconfig.get_paths()['include'])")
icpx -fsycl -std=c++20 -O2 -fPIC -shared "$HERE/sage_causal_ocl.cpp" -o "$OUT/$NAME.so" -I"$OUT" \
  -DTORCH_EXTENSION_NAME=$NAME -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=1 \
  -isystem "$TORCH_DIR/include" -isystem "$TORCH_DIR/include/torch/csrc/api/include" -isystem "$PY_INC" \
  -Wno-deprecated-declarations \
  -L"$TORCH_DIR/lib" -Wl,-rpath,"$TORCH_DIR/lib" -lc10 -lc10_xpu -ltorch -ltorch_cpu -ltorch_xpu -ltorch_python
echo "built $OUT/$NAME.so (sage_attention.cl sha256 $SHA)"
