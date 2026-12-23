#!/usr/bin/env bash
# Task-local, fail-closed Paddle-MUSA union build for the MP31 smoke test.

set -euo pipefail

for name in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS MAX_JOBS; do
  if [[ "${!name:-}" != "2" ]]; then
    echo "ERROR: ${name} must equal 2 (got '${!name:-unset}')" >&2
    exit 2
  fi
done
if [[ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]] && \
  [[ "${CMAKE_BUILD_PARALLEL_LEVEL}" != "2" ]]; then
  echo "ERROR: CMAKE_BUILD_PARALLEL_LEVEL must equal 2" >&2
  exit 2
fi
export CMAKE_BUILD_PARALLEL_LEVEL=2

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
task_id=39aefd6e-cec7-4ef0-8b39-648f64fda432
local_root="${repo_root}/build/mp31-${task_id}"
musa_root="${local_root}/paddle_musa"
paddle_root="${musa_root}/Paddle"
mutlass_root="${musa_root}/backends/musa/third_party/mutlass"
eigen_root="${paddle_root}/third_party/eigen3"
eigen_commit=f612df273689a19d25b45ca4f8269463207c4fee
python_dev_root="${local_root}/python-dev"
python_dev_version='3.10.12-1~22.04.17'
venv_root="${local_root}/venv"
linker_alias_root="${local_root}/linker-aliases"
hack_marker="${local_root}/.paddle-musa-hack-pass-v1"
expected_hack_marker='607ef3c045a88d0cda868771c91e862c052be0da 529fbc7139f44da6c0046c5aa99959d1aa43c9d4 mudnncxx-v1'
phase=${MP31_PHASE:-full}
if [[ "${phase}" != "prepare" ]] && [[ "${phase}" != "full" ]]; then
  echo "ERROR: MP31_PHASE must be prepare or full (got '${phase}')" >&2
  exit 2
fi

mkdir -p "${local_root}"
extraction_marker="${local_root}/.authenticated-extraction-v1"
expected_extraction_marker=$(printf '%s\n' \
  'paddle-musa 607ef3c045a88d0cda868771c91e862c052be0da 8bc8acf86a1703655fc3e247dc83a9b77919d324ec740b11592d129d73b8b961' \
  'paddle 529fbc7139f44da6c0046c5aa99959d1aa43c9d4 d3a74947fa9d9d4f50d3019bef99777c08b1661a66e9e1bb659d3f439aa6fdc2' \
  'mutlass cf3c404a401ef279f36260f3473650312073c3f1 463742dc5e6a0c0bcec4ef91598b774005874998faffbb0e7567cba24ec2329c')
if [[ ! -f "${extraction_marker}" ]]; then
  python3 "${repo_root}/tools/source_closure_receipt.py"
  if [[ -e "${musa_root}" ]] || \
    [[ -e "${local_root}/Paddle-529fbc7" ]] || \
    [[ -e "${local_root}/mutlass-cf3c404" ]]; then
    echo "ERROR: incomplete unmarked extraction; a fresh task root is required" >&2
    exit 3
  fi
  tar -xf /artifacts/paddle-musa-607ef3c0.tar -C "${local_root}"
  tar -xzf /artifacts/paddle-529fbc7139f44da6c0046c5aa99959d1aa43c9d4.tar.gz -C "${local_root}"
  tar -xf /artifacts/mutlass-cf3c404a401ef279f36260f3473650312073c3f1.tar -C "${local_root}"
  cp -a "${local_root}/Paddle-529fbc7/." "${paddle_root}/"
  cp -a "${local_root}/mutlass-cf3c404/." "${mutlass_root}/"
  printf '%s\n' "${expected_extraction_marker}" >"${extraction_marker}"
fi
if [[ "$(<"${extraction_marker}")" != "${expected_extraction_marker}" ]]; then
  echo "ERROR: authenticated extraction marker mismatch" >&2
  exit 3
fi
test -f "${paddle_root}/CMakeLists.txt"
test -f "${mutlass_root}/CMakeLists.txt"

# Eight upstream mapping entries accidentally ignore --source-root. Repair only
# that known prefix in the extracted, task-local copy.
python3 - "${musa_root}/backends/musa/hack/hack_file_rules.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
prefix = "/home/paddle_musa/Paddle/"
changed = 0
for item in data["files"]:
    if item["path"].startswith(prefix):
        item["path"] = item["path"][len(prefix):]
        changed += 1
if changed not in (0, 8):
    raise RuntimeError(f"expected 0 or 8 absolute mapping repairs, got {changed}")
path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(f"task-local absolute mapping repairs: {changed}")
PY

# manual_api.cc includes amp_utils.h, which in eager Python builds consumes
# cast_ad_func declarations from dygraph_functions.h. The source tree creates
# that header empty during configure, but op_dialect had no build-order edge to
# the target that fills it. Repair only that missing generation dependency.
python3 - "${paddle_root}/paddle/fluid/pir/dialect/CMakeLists.txt" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
old = '''cc_library(
  op_dialect
  SRCS ${op_dialect_srcs}
  DEPS ${op_dialect_deps})

#Note(risemeup1):compile some *.cc files which depend on primitive_vjp_experimental into op_dialect_vjp.a/lib'''
new = '''cc_library(
  op_dialect
  SRCS ${op_dialect_srcs}
  DEPS ${op_dialect_deps})

if(NOT ((NOT WITH_PYTHON) AND ON_INFER))
  add_dependencies(op_dialect eager_codegen)
endif()

#Note(risemeup1):compile some *.cc files which depend on primitive_vjp_experimental into op_dialect_vjp.a/lib'''
if old in text:
    text = text.replace(old, new, 1)
elif new not in text:
    raise RuntimeError("op_dialect eager generation seam changed unexpectedly")
path.write_text(text, encoding="utf-8")
PY

if [[ "${phase}" == "prepare" ]]; then
  echo "prepare: OK root=${local_root} eager_codegen_repair=present"
  exit 0
fi

# Paddle's registered archive has no nested third-party content. Fetch only the
# exact Eigen revision already pinned by Paddle's cmake/external/eigen.cmake.
if [[ ! -f "${eigen_root}/Eigen/Core" ]]; then
  git -C "${eigen_root}" init
  eigen_urls=(
    https://gitlab.com/libeigen/eigen.git
    https://github.com/libeigen/eigen.git
  )
  eigen_fetched=0
  for eigen_url in "${eigen_urls[@]}"; do
    eigen_host=${eigen_url#https://}
    eigen_host=${eigen_host%%/*}
    for attempt in 1 2; do
      echo "Eigen direct fetch: ${eigen_url} attempt ${attempt}/2"
      if env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
        -u http_proxy -u https_proxy -u all_proxy \
        NO_PROXY="${eigen_host}" no_proxy="${eigen_host}" \
        timeout 90s git -C "${eigen_root}" fetch --depth=1 \
          "${eigen_url}" "${eigen_commit}"; then
        eigen_fetched=1
        break 2
      fi
    done
  done
  if [[ "${eigen_fetched}" != "1" ]]; then
    echo "ERROR: exact Eigen commit unavailable after four bounded direct attempts" >&2
    exit 3
  fi
  git -C "${eigen_root}" checkout --detach FETCH_HEAD
fi
test "$(git -C "${eigen_root}" rev-parse HEAD)" = "${eigen_commit}"

# The mounted Paddle archive intentionally contains empty gitlink directories.
# Populate only the ordinary sources enabled by this union configuration, at
# the exact gitlink commits recorded by Paddle 529fbc71.
acquire_paddle_gitlink() {
  local name=$1 repo=$2 commit=$3 target marker
  target="${paddle_root}/third_party/${name}"
  marker="${target}/.mp31-gitlink"
  if [[ -f "${marker}" ]] && [[ "$(<"${marker}")" == "${commit}" ]]; then
    return
  fi
  mkdir -p "${target}"
  echo "Paddle gitlink direct fetch: ${name} ${commit}"
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    NO_PROXY=codeload.github.com no_proxy=codeload.github.com \
    curl --fail --location --retry 2 --retry-all-errors \
      --connect-timeout 15 --max-time 180 \
      "https://codeload.github.com/${repo}/tar.gz/${commit}" |
    tar -xzf - --strip-components=1 -C "${target}"
  printf '%s\n' "${commit}" >"${marker}"
}

acquire_paddle_gitlink zlib madler/zlib 51b7f2abdade71cd9bb0e7a373ef2610ec6f9daf
acquire_paddle_gitlink gflags gflags/gflags e171aa2d15ed9eb17054558e0b3a6a413bb01067
acquire_paddle_gitlink glog google/glog 96a2f23dca4cc7180821ca5f32e526314395d26a
acquire_paddle_gitlink threadpool progschj/ThreadPool 9a42ec1329f259a5f4881a291db1dcb8f2ad9040
acquire_paddle_gitlink dlpack dmlc/dlpack 84d107bf416c6bab9ae68ad285876600d230490d
acquire_paddle_gitlink xxhash Cyan4973/xxHash 7cc9639699f64b750c0b82333dced9ea77e8436e
acquire_paddle_gitlink warpctc baidu-research/warp-ctc bdc2b4550453e0ef2d3b5190f9c6103a84eff184
acquire_paddle_gitlink warprnnt PaddlePaddle/warp-transducer 7ea6bfe748779c245a0fcaa5dd9383826273eff2
acquire_paddle_gitlink utf8proc JuliaStrings/utf8proc 3203baa7374d67132384e2830b2183c92351bffc
acquire_paddle_gitlink protobuf protocolbuffers/protobuf f0dc78d7e6e331b8c6bb2d5283e06aa26883ca7c
acquire_paddle_gitlink nlohmann_json nlohmann/json 199dea11b17c533721b26249e2dcaee6ca1d51d3
acquire_paddle_gitlink yaml-cpp jbeder/yaml-cpp 1d8ca1f35eb3a9c9142462b28282a848e5d29a91
acquire_paddle_gitlink pybind pybind/pybind11 d03662f0984f652b60e7ddce53d3868002275197
acquire_paddle_gitlink gtest google/googletest 2fe3bd994b3189899d93f1d5a881e725e046fdc2
acquire_paddle_gitlink libuv libuv/libuv 2e7c07f4d10c1b391a7138471c49f4aae3c47d8d
acquire_paddle_gitlink gloo PFCCLab/gloo 54953de0643a0977a63a79756510739145a681e6
acquire_paddle_gitlink xbyak herumi/xbyak 4ca0434b4e78c05e3f3e68bda70e8713668e87d3
acquire_paddle_gitlink cryptopp weidai11/cryptopp 69bf6b53052b59ccb57ce068ce741988ae087317
acquire_paddle_gitlink cryptopp-cmake noloader/cryptopp-cmake f56dba1082bf40a422b57a39d9bf372bd8c58cdd
acquire_paddle_gitlink pocketfft mreineck/pocketfft ea778e37710c07723435b1be58235996d1d43a5a

# These enabled dependencies are ordinary codeload trees, not nested Git
# worktrees. `git apply` would walk up to the enclosing task repository and
# silently skip their ignored files. Apply Paddle's exact pinned patches with
# patch(1), accepting only the clean or already-applied state.
apply_pinned_patch() {
  local target=$1 patch_file=$2
  if patch --batch --silent --forward --dry-run -p1 \
    --directory="${target}" <"${patch_file}"; then
    patch --batch --silent --forward -p1 \
      --directory="${target}" <"${patch_file}"
    dependency_patch_changed=1
    echo "task-local dependency patch applied: $(basename "${patch_file}")"
  elif patch --batch --silent --reverse --dry-run -p1 \
    --directory="${target}" <"${patch_file}"; then
    echo "task-local dependency patch already present: $(basename "${patch_file}")"
  else
    echo "ERROR: dependency patch state is neither clean nor already applied: ${patch_file}" >&2
    exit 3
  fi
}

dependency_patch_changed=0
apply_pinned_patch "${paddle_root}/third_party/threadpool" \
  "${paddle_root}/patches/threadpool/ThreadPool.h.patch"
apply_pinned_patch "${paddle_root}/third_party/yaml-cpp" \
  "${paddle_root}/patches/yaml-cpp/emitterutils.cpp.patch"
apply_pinned_patch "${paddle_root}/third_party/glog" \
  "${paddle_root}/patches/glog/indent.patch"

# On a resumed tree whose ExternalProject stamps predate this repair, refresh
# only the already-configured compiled dependencies. A fresh tree has no such
# build directories and the top-level Ninja graph builds the patched sources.
if [[ "${dependency_patch_changed}" == "1" ]]; then
  glog_build="${paddle_root}/build/third_party/glog/src/extern_glog-build"
  yaml_build="${paddle_root}/build/third_party/yaml-cpp/src/extern_yaml-build"
  if [[ -f "${glog_build}/build.ninja" ]]; then
    cmake --build "${glog_build}" --target install --parallel 2
  fi
  if [[ -f "${yaml_build}/build.ninja" ]]; then
    cmake --build "${yaml_build}" --target install --parallel 2
  fi
fi

# Codeload has already supplied each exact gitlink commit above. Upstream
# ExternalProject patch steps nevertheless reset those trees through Git,
# forcing a second metadata acquisition from github.com. Keep the pinned source
# content and patches, but remove only those redundant resets/checkouts. This
# also prevents build-time worktree cleanup from discarding task-local state.
python3 - "${paddle_root}" "${musa_root}" <<'PY'
import sys
from pathlib import Path

paddle_root = Path(sys.argv[1])
musa_root = Path(sys.argv[2])


def replace_exact(relative, old, new, expected=1, root=paddle_root):
    path = root / relative
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count == expected:
        path.write_text(text.replace(old, new), encoding="utf-8")
    elif count != 0:
        raise RuntimeError(
            f"unexpected replacement count for {relative}: {count} != {expected}"
        )


replace_exact(
    "cmake/external/protobuf.cmake",
    "    PATCH_COMMAND\n    COMMAND cd ${SOURCE_DIR} && git checkout ${PROTOBUF_TAG}\n",
    '    PATCH_COMMAND ""\n',
)
replace_exact(
    "cmake/external/threadpool.cmake",
    "  PATCH_COMMAND git checkout -- .\n  COMMAND git checkout ${THREADPOOL_TAG}\n",
    "  PATCH_COMMAND git apply --check ${threadpool_cxx20_patch}\n",
)
replace_exact(
    "cmake/external/threadpool.cmake",
    "  COMMAND git apply --check ${threadpool_cxx20_patch}\n",
    "",
)
replace_exact(
    "cmake/external/threadpool.cmake",
    "  PATCH_COMMAND git apply --check ${threadpool_cxx20_patch}\n"
    "  COMMAND git apply ${threadpool_cxx20_patch}\n",
    '  PATCH_COMMAND ""\n',
)
replace_exact(
    "cmake/external/yaml.cmake", "git checkout -- . && git apply", "git apply"
)
replace_exact(
    "cmake/external/yaml.cmake",
    "set(YAML_PATCH_COMMAND git apply\n"
    "                       ${YAML_CPP_EMITTERUTILS_PATCH})",
    'set(YAML_PATCH_COMMAND "")',
)
replace_exact(
    "cmake/external/glog.cmake",
    "git checkout -- . && git apply --check",
    "git apply --check",
)
replace_exact(
    "cmake/external/glog.cmake",
    "set(GLOG_PATCH_COMMAND git apply --check ${log_indent} &&\n"
    "                       git apply ${log_indent})",
    'set(GLOG_PATCH_COMMAND "")',
)
replace_exact(
    "cmake/external/warpctc.cmake",
    "git checkout -- . && git checkout ${WARPCTC_TAG} && ",
    "",
    expected=2,
)
replace_exact(
    "cmake/external/warpctc.cmake",
    "git checkout -- . && git checkout ${WARPCTC_TAG}\n"
    "                              && ",
    "",
)
replace_exact(
    "cmake/external/warprnnt.cmake",
    "git checkout -- . && git checkout ${WARPRNNT_TAG} && ",
    "",
    expected=3,
)
replace_exact(
    "cmake/external/gtest.cmake",
    "git checkout -- . && git checkout ${GTEST_TAG} && ",
    "",
)
replace_exact(
    "cmake/external/pybind11.cmake",
    "  set(PYBIND_PREPARE_COMMAND git checkout -- . && git clean -fd && git checkout\n"
    "                             ${PYBIND_TAG})",
    '  set(PYBIND_PREPARE_COMMAND "")',
)
replace_exact(
    "cmake/external/pybind11.cmake",
    "  COMMAND ${CMAKE_COMMAND} -E remove_directory ${PYBIND_SOURCE_DIR}\n",
    "",
)
replace_exact(
    "cmake/external/eigen.cmake",
    "set(EIGEN_PATCH_COMMAND\n"
    "    git checkout -- Eigen/src/Core/arch/SSE/Complex.h\n"
    "    unsupported/Eigen/CXX11/src/Tensor/TensorRandom.h && git checkout\n"
    "    ${EIGEN_TAG} && git apply ${tensor_random_header})",
    'set(EIGEN_PATCH_COMMAND "")',
)
replace_exact(
    "cmake/external/eigen.cmake",
    "if(CMAKE_CXX_COMPILER_ID MATCHES \"GNU|Clang\")\n"
    "  file(TO_NATIVE_PATH ${PADDLE_SOURCE_DIR}/patches/eigen/Complex.h.patch\n"
    "       complex_header)\n"
    "  set(EIGEN_PATCH_COMMAND ${EIGEN_PATCH_COMMAND} && git apply ${complex_header})\n"
    "endif()\n",
    "",
)
replace_exact(
    "backends/musa/cmake/external/eigen.cmake",
    "  set(EIGEN_PATCH_COMMAND\n"
    "      git checkout -- . && git checkout ${EIGEN_TAG} && ${Python_EXECUTABLE}\n"
    "      ${CMAKE_SOURCE_DIR}/tools/apply_hack_rules.py --source-root\n"
    "      ${PADDLE_SOURCE_DIR} --path-prefix third_party/eigen3/)",
    '  set(EIGEN_PATCH_COMMAND "")',
    root=musa_root,
)
PY

if [[ -f "${hack_marker}" ]] && \
  [[ "$(<"${hack_marker}")" != "${expected_hack_marker}" ]]; then
  echo "ERROR: Paddle-MUSA hack-pass marker mismatch" >&2
  exit 3
fi
if [[ ! -f "${hack_marker}" ]]; then
  python3 "${musa_root}/backends/musa/tools/apply_hack_rules.py" \
    --repo-root "${musa_root}/backends/musa" \
    --source-root "${paddle_root}"
fi

# muDNN 3.4 installs its C and C++ APIs as mudnn.h in separate include
# directories. The generic toolkit include resolves to the C API, while these
# Paddle-MUSA wrappers consume musa::dnn from the C++ API. Make that intended
# header explicit in the three wrappers and fail on any upstream source drift.
python3 - "${musa_root}" "${paddle_root}" <<'PY'
import sys
from pathlib import Path

musa_root = Path(sys.argv[1])
paddle_root = Path(sys.argv[2])
paths = (
    (musa_root, "backends/musa/hack/paddle_backend_dyload_hack/mudnn_dynload.h"),
    (musa_root, "backends/musa/hack/paddle_platform_dyload_hack/mudnn_platform_dynload.h"),
    (musa_root, "backends/musa/hack/cuda_hack/cudnn.h"),
    (paddle_root, "paddle/phi/core/enforce.h"),
)
old = "#include <mudnn.h>"
new = "#include <mudnncxx/mudnn.h>"
for root, relative in paths:
    path = root / relative
    text = path.read_text(encoding="utf-8")
    if text.count(old) == 1 and new not in text:
        path.write_text(text.replace(old, new), encoding="utf-8")
    elif text.count(new) != 1 or old in text:
        raise RuntimeError(f"muDNN C++ include shape changed: {relative}")

path = musa_root / "backends/musa/hack/paddle_backend_dyload_hack/mublasLt_dynload.h"
text = path.read_text(encoding="utf-8")
replacements = (
    (
        "  __macro(mublasLtGetCudartVersion);",
        "  __macro(mublasLtGetMusartVersion);",
    ),
    (
        "#define cublasLtGetCudartVersion mublasLtGetCudartVersion",
        "#define cublasLtGetCudartVersion mublasLtGetMusartVersion",
    ),
)
for before, after in replacements:
    if text.count(before) == 1 and after not in text:
        text = text.replace(before, after)
    elif text.count(after) != 1 or before in text:
        raise RuntimeError("muBLASLt runtime-version API shape changed")
path.write_text(text, encoding="utf-8")
PY
if [[ ! -f "${hack_marker}" ]]; then
  printf '%s\n' "${expected_hack_marker}" >"${hack_marker}"
fi

# MUSA CUB's block merge-sort promotes arithmetic keys narrower than int to
# int-backed shared storage. Paddle's float16 wrappers intentionally specialize
# std::is_floating_point, which also makes std::is_arithmetic true, but those
# wrappers cannot round-trip through CUB's promoted int storage. Override that
# trait only in argsort's translation unit, before cub.cuh is included, so CUB
# retains the actual wrapper type. Fail closed if the include seam drifts.
python3 - "${musa_root}/backends/musa/kernels/paddle_kernels/argsort_kernel_register.mu" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
old = '''#include "paddle/phi/kernels/argsort_kernel.h"
#ifdef __NVCC__'''
new = '''#include "paddle/phi/kernels/argsort_kernel.h"
#ifdef PADDLE_WITH_MUSA
namespace std {
template <>
struct is_arithmetic<phi::dtype::float16> : false_type {};
template <>
struct is_arithmetic<phi::dtype::bfloat16> : false_type {};
}  // namespace std
#endif
#ifdef __NVCC__'''
if text.count(old) == 1 and new not in text:
    text = text.replace(old, new, 1)
elif text.count(new) != 1 or old in text:
    raise RuntimeError("MUSA argsort CUB trait seam changed unexpectedly")
path.write_text(text, encoding="utf-8")
PY

# Limit the monolithic custom-device target to the runtime, dynamic loaders,
# and the dense float32 kernels exercised by the deterministic two-layer MLP.
# Runtime missing-kernel diagnostics can expand this explicit list without
# compiling the unrelated full Paddle-MUSA registration surface first.
python3 - "${musa_root}/backends/musa/CMakeLists.txt" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
old = "set(CUSTOM_DEVICE_SRCS ${PLUGIN_SRCS} ${PADDLE_KERNEL_SRCS})"
new = '''list(FILTER PLUGIN_SRCS EXCLUDE REGEX "^kernels/paddle_kernels/")
list(FILTER PLUGIN_SRCS EXCLUDE REGEX "^kernels/flash_attn/")
list(FILTER PLUGIN_SRCS EXCLUDE REGEX "/murand[^/]*\\\\.cc$")
list(FILTER PLUGIN_SRCS EXCLUDE REGEX "/mupti[^/]*\\\\.cc$")
list(FILTER PLUGIN_SRCS EXCLUDE REGEX
     "^runtime/(profiler_handler|process_mupti_data)\\\\.cc$")
set(MP31_MLP_KERNEL_SRCS
    kernels/paddle_kernels/activation_grad_kernel_register.mu
    kernels/paddle_kernels/activation_kernel_register.mu
    kernels/paddle_kernels/add_n_gpu_kernel_register.cc
    kernels/paddle_kernels/assign_kernel_register.mu
    kernels/paddle_kernels/cast_kernel_register.mu
    kernels/paddle_kernels/elementwise_grad_kernel_register.mu
    kernels/paddle_kernels/elementwise_legacy_kernel_register.mu
    kernels/paddle_kernels/elementwise_kernel_register.mu
    kernels/paddle_kernels/empty_kernel_register.cc
    kernels/paddle_kernels/fill_kernel_register.cc
    kernels/paddle_kernels/full_kernel_register.cc
    kernels/paddle_kernels/linear_v2_grad_kernel_register.mu
    kernels/paddle_kernels/linear_v2_kernel_register.mu
    kernels/paddle_kernels/matmul_grad_kernel_register.mu
    kernels/paddle_kernels/matmul_kernel_register.mu
    kernels/paddle_kernels/reduce_grad_kernels_register.mu
    kernels/paddle_kernels/reduce_kernel_kps_register.mu
    kernels/paddle_kernels/reduce_mean_kernel_register.cc
    kernels/paddle_kernels/reduce_sum_kernel_register.cc
    kernels/paddle_kernels/scale_kernel_register.mu
    kernels/paddle_kernels/transpose_grad_kernel_register.mu
    kernels/paddle_kernels/transpose_kernel_register.cc
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/add_n_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/cast_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/elementwise_grad_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/fill_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/full_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/reduce_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/scale_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/gpu/transpose_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/kps/elementwise_kernel.cu
    ${PADDLE_SOURCE_DIR}/paddle/phi/kernels/kps/reduce_kernel.cu)
set(CUSTOM_DEVICE_SRCS ${PLUGIN_SRCS} ${MP31_MLP_KERNEL_SRCS})'''
if text.count(old) == 1 and new not in text:
    text = text.replace(old, new, 1)
elif text.count(new) != 1 or old in text:
    raise RuntimeError("Paddle-MUSA custom-device source seam changed unexpectedly")
path.write_text(text, encoding="utf-8")
PY

# Profiling is disabled for this bring-up. MUSA 5.2 removed the legacy
# MUpti_ActivityKernel4 type consumed by the pinned optional profiler; leave
# its six runtime callbacks explicitly absent instead of compiling dead code.
python3 - "${musa_root}/backends/musa/runtime/runtime.mu" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
include = '#include "runtime/profiler_handler.h"\n'
if include in text:
    text = text.replace(include, "", 1)
elif "profiler_handler.h" in text:
    raise RuntimeError("runtime profiler include shape changed unexpectedly")
assignments = (
    ("profiler_collect_trace_data", "musa::profiler::ProfilerCollectData"),
    ("profiler_initialize", "musa::profiler::ProfilerInitialize"),
    ("profiler_finalize", "musa::profiler::ProfilerFinalize"),
    ("profiler_start_tracing", "musa::profiler::ProfilerStart"),
    ("profiler_stop_tracing", "musa::profiler::ProfilerStop"),
    ("profiler_prepare_tracing", "musa::profiler::ProfilerPrepare"),
)
for field, function in assignments:
    before = f"  params->interface->{field} = {function};"
    after = f"  params->interface->{field} = nullptr;"
    if text.count(before) == 1 and after not in text:
        text = text.replace(before, after, 1)
    elif text.count(after) != 1 or before in text:
        raise RuntimeError(f"runtime profiler callback shape changed: {field}")
path.write_text(text, encoding="utf-8")
PY

# The upstream union helper hard-codes host-wide nproc. Keep this task-local
# build within the assigned two-thread pool instead.
python3 - "${musa_root}/backends/musa/tools/build_union.sh" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
old = "ninja -j$(nproc)"
new = 'ninja -j"${MAX_JOBS:-2}"'
if old in text:
    text = text.replace(old, new)
elif new not in text:
    raise RuntimeError("union build job expression changed unexpectedly")
path.write_text(text, encoding="utf-8")
PY

# Disable the unused host OneDNN path and pass the task-local Python development
# bundle explicitly to CMake's legacy FindPythonLibs module.
python3 - "${musa_root}/backends/musa/tools/build_union.sh" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
old = '''  "-DWITH_MKL=${WITH_MKL}"
  "-DWITH_DISTRIBUTE=ON"'''
previous = '''  "-DWITH_MKL=${WITH_MKL}"
  "-DWITH_ONEDNN=OFF"
  "-DWITH_DISTRIBUTE=ON"
  "-DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}"
  "-DPYTHON_INCLUDE_DIR=${PYTHON_INCLUDE_DIR}"
  "-DPYTHON_LIBRARY=${PYTHON_LIBRARY}"'''
new = '''  "-DWITH_MKL=${WITH_MKL}"
  "-DWITH_ONEDNN=OFF"
  "-DON_INFER=${ON_INFER}"
  "-DWITH_DISTRIBUTE=ON"
  "-DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}"
  "-DPYTHON_INCLUDE_DIR=${PYTHON_INCLUDE_DIR}"
  "-DPYTHON_LIBRARY=${PYTHON_LIBRARY}"'''
if old in text:
    text = text.replace(old, new, 1)
elif previous in text:
    text = text.replace(previous, new, 1)
elif new not in text:
    raise RuntimeError("union Python/OneDNN CMake arguments changed unexpectedly")
path.write_text(text, encoding="utf-8")
PY

# Supply task-local Python development headers without modifying the host.
python_dev_marker="${python_dev_root}/.mp31-python-dev"
if [[ ! -f "${python_dev_marker}" ]] || \
  [[ "$(<"${python_dev_marker}")" != "${python_dev_version}" ]]; then
  mkdir -p "${python_dev_root}"
  for package in libpython3.10 libpython3.10-dev; do
    deb="${local_root}/${package}_${python_dev_version}_amd64.deb"
    env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
      -u http_proxy -u https_proxy -u all_proxy \
      NO_PROXY=mirrors.tuna.tsinghua.edu.cn \
      no_proxy=mirrors.tuna.tsinghua.edu.cn \
      curl --fail --location --retry 2 --retry-all-errors \
        --connect-timeout 15 --max-time 180 \
        --output "${deb}" \
        "https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/main/p/python3.10/$(basename "${deb}")"
    dpkg-deb -x "${deb}" "${python_dev_root}"
  done
  printf '%s\n' "${python_dev_version}" >"${python_dev_marker}"
fi
test -f "${python_dev_root}/usr/include/python3.10/Python.h"
test -f "${python_dev_root}/usr/include/x86_64-linux-gnu/python3.10/pyconfig.h"
test -f "${python_dev_root}/usr/lib/x86_64-linux-gnu/libpython3.10.so"
if [[ ! -x "${venv_root}/bin/python" ]]; then
  uv venv --python python3 "${venv_root}"
fi
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  -u http_proxy -u https_proxy -u all_proxy \
  NO_PROXY=pypi.tuna.tsinghua.edu.cn \
  no_proxy=pypi.tuna.tsinghua.edu.cn \
  UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=2 \
  UV_CONCURRENT_INSTALLS=2 \
  UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple uv pip install \
  --python "${venv_root}/bin/python" \
  -r "${paddle_root}/python/requirements.txt" \
  -r "${musa_root}/python/requirements.txt" \
  -r "${repo_root}/requirements.txt" \
  jinja2 patchelf pybind11-stubgen pip setuptools wheel

# Paddle's configure-time LAPACK fetch inherits the unusable executor proxy.
# Prefetch its declared archive directly and verify Paddle's pinned MD5.
lapack_archive="${paddle_root}/third_party/lapack/Linux/lapack_lnx_v3.10.0.20210628.tar.gz"
lapack_md5=71f8cc8237a8571692f3e07f9a4f25f6
if ! printf '%s  %s\n' "${lapack_md5}" "${lapack_archive}" | md5sum --check --status; then
  mkdir -p "$(dirname "${lapack_archive}")"
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    NO_PROXY=paddlepaddledeps.bj.bcebos.com \
    no_proxy=paddlepaddledeps.bj.bcebos.com \
    curl --fail --location --retry 2 --retry-all-errors \
      --connect-timeout 15 --max-time 180 \
      --output "${lapack_archive}" \
      https://paddlepaddledeps.bj.bcebos.com/lapack_lnx_v3.10.0.20210628.tar.gz
fi
printf '%s  %s\n' "${lapack_md5}" "${lapack_archive}" | md5sum --check

export PATH="${venv_root}/bin:${PATH}"
export PYTHON_EXECUTABLE="${venv_root}/bin/python"
export PYTHON_INCLUDE_DIR="${python_dev_root}/usr/include/python3.10"
export PYTHON_LIBRARY="${python_dev_root}/usr/lib/x86_64-linux-gnu/libpython3.10.so"
export PYTHON_VERSION=3.10
# Ubuntu's Python.h includes the architecture-specific configuration as
# <x86_64-linux-gnu/python3.10/pyconfig.h>. Keep that lookup inside the same
# version-pinned, task-local development bundle rather than using host headers.
export CPATH="${python_dev_root}/usr/include"
# The runner has the OpenSSL 3 runtime but intentionally lacks the host-wide
# development package's unversioned linker names. Paddle's cryptography-enabled
# executable links use -lssl/-lcrypto without consuming OpenSSL headers. Give
# the compiler task-local aliases to the exact installed runtime libraries.
mkdir -p "${linker_alias_root}"
for library in ssl crypto; do
  versioned_library="/usr/lib/x86_64-linux-gnu/lib${library}.so.3"
  linker_alias="${linker_alias_root}/lib${library}.so"
  if [[ ! -f "${versioned_library}" ]]; then
    echo "ERROR: required OpenSSL runtime library missing: ${versioned_library}" >&2
    exit 3
  fi
  if [[ ! -e "${linker_alias}" ]] && [[ ! -L "${linker_alias}" ]]; then
    ln -s "${versioned_library}" "${linker_alias}"
  fi
  if [[ "$(readlink "${linker_alias}")" != "${versioned_library}" ]]; then
    echo "ERROR: task-local linker alias mismatch: ${linker_alias}" >&2
    exit 3
  fi
done
export LIBRARY_PATH="${linker_alias_root}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export WITH_TESTING=OFF
export WITH_CINN=OFF
export WITH_MKL=ON
export WITH_MCCL=ON
# The Python wheel needs eager autograd declarations; ON_INFER prunes the
# generated dygraph_functions.h while WITH_PYTHON remains enabled.
export ON_INFER=OFF
export PADDLE_PYTHON_PACKAGE_NAME=paddlepaddle-musa
(
  cd "${musa_root}/backends/musa"
  bash tools/build.sh -u
)

# PaddleScience is the task repository itself. Run it directly from that
# authenticated checkout so the bring-up does not require an editable-build
# backend or any package-index access after the wheel has been produced.
export PYTHONPATH="${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"
"${venv_root}/bin/python" "${repo_root}/tools/mp31_musa_bringup.py"
