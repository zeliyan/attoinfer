#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "gptq_marlin/gptq_marlin.cuh"
#include "gptq_marlin/gptq_marlin_repack.cuh"

namespace marlin {
int determine_reduce_max_m(int prob_m, int max_par);
static constexpr int max_par = 16;
}

torch::Tensor gemm(torch::Tensor const& a, torch::Tensor const& qweight,
                   torch::Tensor const& scales, torch::Tensor const& zeros,
                   torch::Tensor const& workspace, int64_t size_n,
                   int64_t group_size, bool has_zp) {
  int64_t size_m = a.size(0);
  int64_t size_k = a.size(1);
  TORCH_CHECK(a.is_contiguous() && a.is_cuda());
  TORCH_CHECK(size_k % group_size == 0);

  auto c = torch::empty({size_m, size_n}, a.options());
  int reduce_max_m = marlin::determine_reduce_max_m(size_m, marlin::max_par);
  auto c_tmp = torch::empty({reduce_max_m * size_n},
                            a.options().dtype(torch::kFloat32));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int num_groups = size_k / group_size;
  auto b_q_type = has_zp ? vllm::kU4 : vllm::kU4B8;
  int32_t* zeros_ptr = has_zp ? zeros.data_ptr<int32_t>() : nullptr;

  if (a.scalar_type() == torch::kBFloat16) {
    gptq_marlin_gemm<__nv_bfloat16>(
        (__nv_bfloat16*)a.data_ptr(), qweight.data_ptr<int32_t>(),
        (__nv_bfloat16*)scales.data_ptr(), zeros_ptr, nullptr, nullptr,
        workspace.data_ptr<int32_t>(), b_q_type, size_m, size_n, size_k, true,
        has_zp, true, (__nv_bfloat16*)c.data_ptr(), num_groups, group_size,
        qweight.size(1), false, stream, nullptr, c_tmp.data_ptr<float>());
  } else if (a.scalar_type() == torch::kHalf) {
    gptq_marlin_gemm<half>(
        (half*)a.data_ptr(), qweight.data_ptr<int32_t>(),
        (half*)scales.data_ptr(), zeros_ptr, nullptr, nullptr,
        workspace.data_ptr<int32_t>(), b_q_type, size_m, size_n, size_k, true,
        has_zp, true, (half*)c.data_ptr(), num_groups, group_size,
        qweight.size(1), false, stream, nullptr, c_tmp.data_ptr<float>());
  } else {
    TORCH_CHECK(false, "gemm supports bfloat16 and float16 only");
  }
  return c;
}

torch::Tensor repack(torch::Tensor const& qweight, int64_t size_k,
                     int64_t size_n, int64_t num_bits) {
  TORCH_CHECK(qweight.is_contiguous() && qweight.is_cuda());
  TORCH_CHECK(num_bits == 4 || num_bits == 8);
  int pack_factor = 32 / num_bits;
  auto out = torch::empty({size_k / 16, size_n * 16 / pack_factor},
                          qweight.options());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  gptq_marlin_repack((uint32_t const*)qweight.data_ptr(), nullptr, size_k,
                     size_n, num_bits, false, (uint32_t*)out.data_ptr(),
                     stream);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &gemm, "W4A16 marlin GEMM");
  m.def("repack", &repack, "repack a packed int4 checkpoint into marlin layout");
}
