// PyTorch XPU launcher for sage_attention.cl.
//
// Exposes the same Python API as sage_causal.sycl -- forward(q, k, v, is_causal=False) on
// contiguous [B,S,H,D] fp16/bf16 XPU tensors -- so the Qwen3-Omni / Qwen3-VL harnesses can load
// it through SAGE_BUILD_DIR unchanged. The OpenCL C source (embedded at build time, see
// build_torch.sh) is compiled once per (head_dim, dtype) with the SYCL kernel_compiler
// extension and the four kernels are submitted to torch's current XPU queue, so ordering,
// XPU-event timing and the caching allocator behave as for the SYCL extension.
//
// Build options: "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread -DSAGE_HEAD_DIM=..
// -DSAGE_INPUT_BF16=.." plus $SAGE_OCL_OPTIONS (e.g. "-DSAGE_FMA_SCORE=0 -DSAGE_MAX_SKIP=0" for
// the build that is bit-identical to sage_causal.sycl). $SAGE_OCL_SOURCE overrides the embedded
// source with a file.
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>

#include "sage_causal_cl_src.h"  // const char *kSageClSource, kSageClSha

namespace syclex = sycl::ext::oneapi::experimental;

namespace {

struct Program {
  sycl::kernel centre, quant_q, quant_k, attention;
  std::string options, log;
};
struct Built {
  std::string options, log;
};

std::string cl_source() {
  if (const char *path = std::getenv("SAGE_OCL_SOURCE")) {
    std::ifstream f(path);
    TORCH_CHECK(f, "SAGE_OCL_SOURCE: cannot read ", path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  }
  return kSageClSource;
}

std::string build_options(int head_dim, bool bf16) {
  std::ostringstream o;
  o << "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread -DSAGE_HEAD_DIM=" << head_dim
    << " -DSAGE_INPUT_BF16=" << (bf16 ? 1 : 0);
  if (const char *extra = std::getenv("SAGE_OCL_OPTIONS")) o << ' ' << extra;
  return o.str();
}

Program &program(sycl::queue &q, int head_dim, bool bf16) {
  static std::mutex mu;
  static std::map<std::tuple<size_t, int, bool>, Program> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto ctx = q.get_context();
  auto key = std::make_tuple(std::hash<sycl::context>{}(ctx), head_dim, bf16);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  Built b;
  b.options = build_options(head_dim, bf16);
  auto src = syclex::create_kernel_bundle_from_source(ctx, syclex::source_language::opencl, cl_source());
  std::vector<std::string> flags;
  {
    std::istringstream ss(b.options);
    for (std::string f; ss >> f;) flags.push_back(f);
  }
  auto exe = syclex::build(src, std::vector<sycl::device>{q.get_device()},
                           syclex::properties{syclex::build_options{flags}, syclex::save_log{&b.log}});
  Program p{exe.ext_oneapi_get_kernel("sage_k_centre"), exe.ext_oneapi_get_kernel("sage_quantize_q"),
            exe.ext_oneapi_get_kernel("sage_quantize_k"), exe.ext_oneapi_get_kernel("sage_attention"),
            b.options, b.log};
  if (std::getenv("SAGE_OCL_VERBOSE") || p.log.find("spill") != std::string::npos)
    fprintf(stderr, "[sage_causal_ocl] built D=%d %s with '%s'\n%s\n", head_dim, bf16 ? "bf16" : "fp16",
            p.options.c_str(), p.log.c_str());
  return cache.emplace(key, std::move(p)).first->second;
}

// OpenCL dimension 0 is the fastest-varying one, which is the *last* SYCL range dimension.
template <typename... Args>
void launch1(sycl::queue &q, const sycl::kernel &k, size_t global, size_t local, Args... args) {
  q.submit([&](sycl::handler &h) {
    h.set_args(args...);
    h.parallel_for(sycl::nd_range<1>{global, local}, k);
  });
}
template <typename... Args>
void launch2(sycl::queue &q, const sycl::kernel &k, size_t g0, size_t g1, size_t l0, size_t l1, Args... args) {
  q.submit([&](sycl::handler &h) {
    h.set_args(args...);
    h.parallel_for(sycl::nd_range<2>{{g1, g0}, {l1, l0}}, k);
  });
}

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool is_causal) {
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu(), "inputs must be XPU tensors");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "inputs must be contiguous [B,S,H,D]");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4, "expected rank-4 [B,S,H,D] tensors");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && v.scalar_type() == q.scalar_type(), "input dtypes must match");
  TORCH_CHECK(q.scalar_type() == torch::kHalf || q.scalar_type() == torch::kBFloat16, "supports FP16 and BF16");
  TORCH_CHECK(v.sizes() == k.sizes(), "V must match K");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(3) == k.size(3) && k.size(2) > 0 && q.size(2) % k.size(2) == 0,
              "incompatible Q/K shapes (Q heads must be a multiple of KV heads)");
  TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128, "head dimension must be 64 or 128");
  TORCH_CHECK(q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0 && k.size(1) > 0,
              "batch, sequence, and head dimensions must be positive");
  TORCH_CHECK(!is_causal || k.size(1) >= q.size(1),
              "causal attention needs kv_len >= q_len (bottom-right aligned mask)");

  const int B = q.size(0), Sq = q.size(1), Hq = q.size(2), D = q.size(3);
  const int Skv = k.size(1), Hkv = k.size(2);
  const bool bf16 = q.scalar_type() == torch::kBFloat16;
  const int qtile = D == 128 ? 256 : 128;
  const int q_pad = (Sq + qtile - 1) / qtile * qtile;
  const int kv_pad = (Skv + 63) / 64 * 64;

  c10::DeviceGuard guard(q.device());
  sycl::queue &queue = c10::xpu::getCurrentXPUStream().queue();
  Program &p = program(queue, D, bf16);

  auto f32 = q.options().dtype(torch::kFloat32);
  auto k_mean = torch::empty({B, Hkv, D}, f32);
  auto q8 = torch::empty({B, Hq, q_pad, D}, q.options().dtype(torch::kInt8));
  auto q_scale = torch::empty({B, Hq, q_pad}, f32);
  auto q_bound = torch::empty({B, Hq, q_pad}, f32);
  auto k8 = torch::empty({B, Hkv, kv_pad / 16, D / 32, 8, 16}, q.options().dtype(torch::kInt32));
  auto k_scale = torch::empty({B, Hkv, kv_pad}, f32);
  auto k_bound = torch::empty({B, Hkv, kv_pad / 16}, f32);
  auto out = torch::empty({B, Sq, Hq, D}, q.options());

  void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
  float *km = k_mean.data_ptr<float>(), *qs = q_scale.data_ptr<float>(), *qb = q_bound.data_ptr<float>();
  float *ks = k_scale.data_ptr<float>(), *kb = k_bound.data_ptr<float>();
  void *q8p = q8.data_ptr(), *k8p = k8.data_ptr(), *op = out.data_ptr();

  launch1(queue, p.centre, size_t(B) * Hkv * 256, 256, kp, km, B, Skv, Hkv);
  launch2(queue, p.quant_q, size_t(B) * Hq * qtile, size_t(q_pad / qtile), qtile, 1,
          qp, q8p, qs, B, Sq, Hq, q_pad, qb);
  const size_t kblocks = (kv_pad / 16 + 7) / 8;
  launch1(queue, p.quant_k, size_t(B) * Hkv * kblocks * 128, 128, kp, km, k8p, ks, B, Skv, Hkv, kv_pad, kb);
  launch2(queue, p.attention, size_t((Sq + qtile - 1) / qtile) * qtile, size_t(B) * Hq, qtile, 1,
          q8p, qs, k8p, ks, vp, op, B, Sq, Skv, Hq, Hkv, q_pad, kv_pad, is_causal ? 1 : 0, qb, kb);
  return out;
}

std::string info() {
  return std::string("sage_attention.cl sha256=") + kSageClSha + " options='" + build_options(0, false) +
         "' (D/dtype set per call)" + (std::getenv("SAGE_OCL_SOURCE") ? " source=$SAGE_OCL_SOURCE" : "");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("forward", &forward,
             "SageAttention (OpenCL C kernels): smoothed INT8 Q*K^T, bf16/fp16 P*V. Inputs [B,S,H,D]; "
             "is_causal applies a bottom-right aligned causal mask (query i sees keys <= i + Skv - Sq).",
             pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("is_causal") = false);
  module.def("info", &info);
  module.attr("BACKEND") = "opencl";
}
