#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <climits>
#include <cstdint>
#include <string>
#include <vector>

extern "C" {
int seplab_l2norm_scale_d256_fp16(
    const __half* X, const float* gamma_f32_x16, __half* Y, int M, hipStream_t stream);
int seplab_l2norm_scale_fp16(
    const __half* X, const float* gamma_f32_scaled, __half* Y, int M, int D, hipStream_t stream);
int seplab_qkv_rope_split_d64_fp16(
    const __half* QKV, const float* cos_f, const float* sin_f,
    __half* Q_out, __half* K_out, __half* V_out,
    int B, int N, int H, int rot_dim, hipStream_t stream);
int seplab_qkv_pope_split_d64_to_d128_fp16(
    const __half* QKV,
    const float* q_cos, const float* q_sin,
    const float* k_cos, const float* k_sin,
    __half* Q_pope, __half* K_pope, __half* V_out,
    int B, int N, int H, hipStream_t stream);
int seplab_attn_gate_transpose_d64_fp16(
    const __half* O_bhnd, const __half* Gates_bnh, __half* Out_bnhd,
    int B, int N, int H, hipStream_t stream);
int seplab_flash_d64_fwd(
    const __half* Q, const __half* K, const __half* V, __half* O,
    int BH, int NQ, int NK, float sm_scale, int mode, hipStream_t stream);
int seplab_flash_pope_d128qk_d64v_fwd(
    const __half* Q_pope, const __half* K_pope, const __half* V, __half* O,
    int BH, int NQ, int NK, float sm_scale, hipStream_t stream);
}

namespace {

inline hipStream_t cur_stream(const torch::Tensor& t) {
    return reinterpret_cast<hipStream_t>(c10::hip::getCurrentHIPStream(t.device().index()).stream());
}

inline const __half* half_ptr(const torch::Tensor& t) {
    return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}

inline __half* half_mut_ptr(torch::Tensor& t) {
    return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

inline void check_tensor_contract(
    const torch::Tensor& t,
    c10::Device dev,
    torch::ScalarType dtype,
    size_t align_bytes,
    const char* name
) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA/HIP tensor");
    TORCH_CHECK(t.device() == dev, name, " must be on the same device (", dev, "), got ", t.device());
    TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype, ", got ", t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    if (t.numel() > 0 && align_bytes > 1) {
        uintptr_t addr = reinterpret_cast<uintptr_t>(t.data_ptr());
        TORCH_CHECK((addr & (align_bytes - 1)) == 0,
                    name, " base pointer must be ", align_bytes, "-byte aligned, got 0x", std::hex, addr, std::dec);
    }
}

pybind11::dict query_rdna2_tier(int device_idx) {
    hipDeviceProp_t prop{};
    hipError_t err = hipGetDeviceProperties(&prop, device_idx);
    TORCH_CHECK(err == hipSuccess, "hipGetDeviceProperties failed: ", static_cast<int>(err));
    std::string arch(prop.gcnArchName);
    bool is_supported_rdna2 = (arch.find("gfx1030") == 0) || (arch.find("gfx1031") == 0) || (arch.find("gfx1032") == 0);
    int raw_cu = prop.multiProcessorCount;
    // Note: on RDNA2 ROCm, hipDeviceProp_t.multiProcessorCount reports WGPs (40 WGPs = 80 physical CUs on RX 6900 XT)
    int physical_cus = (arch.find("gfx103") == 0 && raw_cu <= 48) ? (raw_cu * 2) : raw_cu;
    bool is_flagship = (arch.find("gfx1030") == 0) && (physical_cus >= 80);
    pybind11::dict d;
    d["name"] = std::string(prop.name);
    d["gcn_arch"] = arch;
    d["supported_rdna2"] = is_supported_rdna2;
    d["raw_mp_count"] = raw_cu;
    d["physical_cus"] = physical_cus;
    d["vram_mib"] = static_cast<int64_t>(prop.totalGlobalMem / (1024ULL * 1024ULL));
    d["tier"] = !is_supported_rdna2 ? "unsupported" : (is_flagship ? "flagship_80cu" : "universal_gfx103x");
    return d;
}

torch::Tensor l2norm_scale_fp16(const torch::Tensor& x, const torch::Tensor& gamma_f32_scaled) {
    TORCH_CHECK(x.dim() >= 1, "x must have rank >= 1");
    int64_t D = x.size(-1);
    TORCH_CHECK(D == 192 || D == 256 || D == 384 || D == 512,
                "l2norm_scale_fp16 supports D in {192, 256, 384, 512}, got ", D);
    size_t req_align = (D == 256) ? 16 : 8;
    check_tensor_contract(x, x.device(), torch::kFloat16, req_align, "x");
    check_tensor_contract(gamma_f32_scaled, x.device(), torch::kFloat32, req_align, "gamma_f32_scaled");
    TORCH_CHECK(gamma_f32_scaled.numel() == D, "gamma_f32_scaled must have ", D, " elements");

    int64_t M = x.numel() / D;
    TORCH_CHECK(M >= 0 && M <= INT_MAX, "M out of int32 range: ", M);
    c10::DeviceGuard guard(x.device());
    auto y = torch::empty_like(x);
    if (M == 0) return y;
    int rc = seplab_l2norm_scale_fp16(
        half_ptr(x), gamma_f32_scaled.data_ptr<float>(), half_mut_ptr(y),
        static_cast<int>(M), static_cast<int>(D), cur_stream(x));
    TORCH_CHECK(rc == 0, "seplab_l2norm_scale_fp16 failed: ", rc);
    return y;
}

torch::Tensor l2norm_scale_d256(const torch::Tensor& x, const torch::Tensor& gamma_f32_x16) {
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) == 256, "x must have last dimension 256");
    check_tensor_contract(x, x.device(), torch::kFloat16, 16, "x");
    check_tensor_contract(gamma_f32_x16, x.device(), torch::kFloat32, 16, "gamma_f32_x16");
    TORCH_CHECK(gamma_f32_x16.numel() == 256, "gamma_f32_x16 must have 256 elements");

    int64_t M = x.numel() / 256;
    TORCH_CHECK(M >= 0 && M <= INT_MAX, "M out of int32 range: ", M);
    c10::DeviceGuard guard(x.device());
    auto y = torch::empty_like(x);
    if (M == 0) return y;
    int rc = seplab_l2norm_scale_d256_fp16(
        half_ptr(x), gamma_f32_x16.data_ptr<float>(), half_mut_ptr(y), static_cast<int>(M), cur_stream(x));
    TORCH_CHECK(rc == 0, "seplab_l2norm_scale_d256_fp16 failed: ", rc);
    return y;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qkv_rope_split_d64(
    const torch::Tensor& qkv,
    const torch::Tensor& cos_f,
    const torch::Tensor& sin_f,
    int64_t heads,
    int64_t rot_dim
) {
    TORCH_CHECK(qkv.dim() == 3, "qkv must be 3D [B, N, 3*H*64]");
    TORCH_CHECK(heads > 0 && heads <= 4096, "heads must be positive");
    TORCH_CHECK(rot_dim >= 0 && rot_dim <= 64 && (rot_dim % 2 == 0), "rot_dim must be an even integer in [0, 64]");
    c10::Device dev = qkv.device();
    check_tensor_contract(qkv, dev, torch::kFloat16, 16, "qkv");
    check_tensor_contract(cos_f, dev, torch::kFloat32, 16, "cos_f");
    check_tensor_contract(sin_f, dev, torch::kFloat32, 16, "sin_f");

    int64_t B = qkv.size(0), N = qkv.size(1);
    TORCH_CHECK(B > 0 && N > 0, "B and N must be > 0");
    TORCH_CHECK(qkv.size(2) == 3 * heads * 64, "qkv last dim must equal 3*heads*64");
    TORCH_CHECK(B * N * heads <= INT_MAX, "B*N*heads exceeds int32 limit");
    TORCH_CHECK(cos_f.dim() == 2 && cos_f.size(0) == N && cos_f.size(1) == 64,
                "cos_f must have exact shape [N, 64], got ", cos_f.sizes());
    TORCH_CHECK(sin_f.dim() == 2 && sin_f.size(0) == N && sin_f.size(1) == 64,
                "sin_f must have exact shape [N, 64], got ", sin_f.sizes());

    c10::DeviceGuard guard(dev);
    auto opts = qkv.options();
    auto q_out = torch::empty({B * heads, N, 64}, opts);
    auto k_out = torch::empty({B * heads, N, 64}, opts);
    auto v_out = torch::empty({B * heads, N, 64}, opts);

    int rc = seplab_qkv_rope_split_d64_fp16(
        half_ptr(qkv), cos_f.data_ptr<float>(), sin_f.data_ptr<float>(),
        half_mut_ptr(q_out), half_mut_ptr(k_out), half_mut_ptr(v_out),
        static_cast<int>(B), static_cast<int>(N), static_cast<int>(heads), static_cast<int>(rot_dim),
        cur_stream(qkv));
    TORCH_CHECK(rc == 0, "seplab_qkv_rope_split_d64_fp16 failed: ", rc);
    return {q_out, k_out, v_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qkv_pope_split_d64_to_d128(
    const torch::Tensor& qkv,
    const torch::Tensor& q_cos,
    const torch::Tensor& q_sin,
    const torch::Tensor& k_cos,
    const torch::Tensor& k_sin,
    int64_t heads
) {
    TORCH_CHECK(qkv.dim() == 3, "qkv must be 3D [B, N, 3*H*64]");
    TORCH_CHECK(heads > 0 && heads <= 4096, "heads must be positive");
    c10::Device dev = qkv.device();
    check_tensor_contract(qkv, dev, torch::kFloat16, 8, "qkv");
    check_tensor_contract(q_cos, dev, torch::kFloat32, 16, "q_cos");
    check_tensor_contract(q_sin, dev, torch::kFloat32, 16, "q_sin");
    check_tensor_contract(k_cos, dev, torch::kFloat32, 16, "k_cos");
    check_tensor_contract(k_sin, dev, torch::kFloat32, 16, "k_sin");

    int64_t B = qkv.size(0), N = qkv.size(1);
    TORCH_CHECK(B > 0 && N > 0, "B and N must be > 0");
    TORCH_CHECK(qkv.size(2) == 3 * heads * 64, "qkv last dim must equal 3*heads*64");
    TORCH_CHECK(B * N * heads <= INT_MAX, "B*N*heads exceeds int32 limit");
    TORCH_CHECK(q_cos.dim() == 2 && q_cos.size(0) == N && q_cos.size(1) == 64,
                "q_cos must have shape [N, 64], got ", q_cos.sizes());
    TORCH_CHECK(q_sin.dim() == 2 && q_sin.size(0) == N && q_sin.size(1) == 64,
                "q_sin must have shape [N, 64], got ", q_sin.sizes());
    TORCH_CHECK(k_cos.dim() == 3 && k_cos.size(0) == heads && k_cos.size(1) == N && k_cos.size(2) == 64,
                "k_cos must have shape [heads, N, 64], got ", k_cos.sizes());
    TORCH_CHECK(k_sin.dim() == 3 && k_sin.size(0) == heads && k_sin.size(1) == N && k_sin.size(2) == 64,
                "k_sin must have shape [heads, N, 64], got ", k_sin.sizes());

    c10::DeviceGuard guard(dev);
    auto opts = qkv.options();
    auto q_pope = torch::empty({B * heads, N, 128}, opts);
    auto k_pope = torch::empty({B * heads, N, 128}, opts);
    auto v_out  = torch::empty({B * heads, N, 64}, opts);

    int rc = seplab_qkv_pope_split_d64_to_d128_fp16(
        half_ptr(qkv),
        q_cos.data_ptr<float>(), q_sin.data_ptr<float>(),
        k_cos.data_ptr<float>(), k_sin.data_ptr<float>(),
        half_mut_ptr(q_pope), half_mut_ptr(k_pope), half_mut_ptr(v_out),
        static_cast<int>(B), static_cast<int>(N), static_cast<int>(heads),
        cur_stream(qkv));
    TORCH_CHECK(rc == 0, "seplab_qkv_pope_split_d64_to_d128_fp16 failed: ", rc);
    return {q_pope, k_pope, v_out};
}

torch::Tensor flash_d64(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double sm_scale,
    int64_t mode
) {
    TORCH_CHECK(q.dim() >= 2 && k.dim() == q.dim() && v.dim() == q.dim(),
                "Q/K/V must have matching rank >= 2");
    c10::Device dev = q.device();
    check_tensor_contract(q, dev, torch::kFloat16, 16, "q");
    check_tensor_contract(k, dev, torch::kFloat16, 16, "k");
    check_tensor_contract(v, dev, torch::kFloat16, 16, "v");
    TORCH_CHECK(q.size(-1) == 64 && k.size(-1) == 64 && v.size(-1) == 64, "D must be 64 for Q/K/V");

    for (int64_t d = 0; d < q.dim() - 2; ++d) {
        TORCH_CHECK(q.size(d) == k.size(d) && q.size(d) == v.size(d),
                    "Leading batch/head dims of Q/K/V must match at dim ", d);
    }
    int64_t NQ = q.size(-2), NK = k.size(-2);
    TORCH_CHECK(NQ > 0 && NK > 0 && NQ <= INT_MAX && NK <= INT_MAX, "NQ and NK must be positive int32");
    TORCH_CHECK(v.size(-2) == NK, "V sequence length (", v.size(-2), ") must match K sequence length (", NK, ")");

    int64_t BH = q.numel() / (NQ * 64);
    TORCH_CHECK(BH > 0 && BH <= INT_MAX, "BH must be positive int32, got ", BH);

    c10::DeviceGuard guard(dev);
    std::vector<int64_t> out_shape(q.sizes().begin(), q.sizes().end());
    out_shape.back() = 64;
    auto out = torch::empty(out_shape, q.options());
    int rc = seplab_flash_d64_fwd(
        half_ptr(q), half_ptr(k), half_ptr(v), half_mut_ptr(out),
        static_cast<int>(BH), static_cast<int>(NQ), static_cast<int>(NK),
        static_cast<float>(sm_scale), static_cast<int>(mode), cur_stream(q));
    TORCH_CHECK(rc == 0, "seplab_flash_d64_fwd failed: ", rc);
    return out;
}

torch::Tensor flash_pope_d128qk_d64v(
    const torch::Tensor& q_pope,
    const torch::Tensor& k_pope,
    const torch::Tensor& v,
    double sm_scale
) {
    TORCH_CHECK(q_pope.dim() >= 2 && k_pope.dim() == q_pope.dim() && v.dim() == q_pope.dim(),
                "Q_pope/K_pope/V must have matching rank >= 2");
    c10::Device dev = q_pope.device();
    check_tensor_contract(q_pope, dev, torch::kFloat16, 16, "q_pope");
    check_tensor_contract(k_pope, dev, torch::kFloat16, 16, "k_pope");
    check_tensor_contract(v, dev, torch::kFloat16, 16, "v");
    TORCH_CHECK(q_pope.size(-1) == 128 && k_pope.size(-1) == 128 && v.size(-1) == 64,
                "Asymmetric dims must be D_qk=128, D_v=64");

    for (int64_t d = 0; d < q_pope.dim() - 2; ++d) {
        TORCH_CHECK(q_pope.size(d) == k_pope.size(d) && q_pope.size(d) == v.size(d),
                    "Leading batch/head dims of Q_pope/K_pope/V must match at dim ", d);
    }
    int64_t NQ = q_pope.size(-2), NK = k_pope.size(-2);
    TORCH_CHECK(NQ > 0 && NK > 0 && NQ <= INT_MAX && NK <= INT_MAX, "NQ and NK must be positive int32");
    TORCH_CHECK(v.size(-2) == NK, "V sequence length (", v.size(-2), ") must match K_pope sequence length (", NK, ")");

    int64_t BH = q_pope.numel() / (NQ * 128);
    TORCH_CHECK(BH > 0 && BH <= INT_MAX, "BH must be positive int32, got ", BH);

    c10::DeviceGuard guard(dev);
    std::vector<int64_t> out_shape(q_pope.sizes().begin(), q_pope.sizes().end());
    out_shape.back() = 64;
    auto out = torch::empty(out_shape, v.options());
    int rc = seplab_flash_pope_d128qk_d64v_fwd(
        half_ptr(q_pope), half_ptr(k_pope), half_ptr(v), half_mut_ptr(out),
        static_cast<int>(BH), static_cast<int>(NQ), static_cast<int>(NK),
        static_cast<float>(sm_scale), cur_stream(v));
    TORCH_CHECK(rc == 0, "seplab_flash_pope_d128qk_d64v_fwd failed: ", rc);
    return out;
}

torch::Tensor attn_gate_transpose_d64(
    const torch::Tensor& o_bhnd,
    const torch::Tensor& gates_bnh
) {
    TORCH_CHECK(gates_bnh.dim() == 3 && o_bhnd.dim() == 3 && o_bhnd.size(-1) == 64,
                "Expected o_bhnd [B*H, N, 64] and gates_bnh [B, N, H]");
    c10::Device dev = o_bhnd.device();
    check_tensor_contract(o_bhnd, dev, torch::kFloat16, 16, "o_bhnd");
    check_tensor_contract(gates_bnh, dev, torch::kFloat16, 2, "gates_bnh");

    int64_t B = gates_bnh.size(0), N = gates_bnh.size(1), H = gates_bnh.size(2);
    TORCH_CHECK(B > 0 && N > 0 && H > 0 && B * N * H <= INT_MAX, "Invalid B/N/H dimensions");
    TORCH_CHECK(o_bhnd.size(0) == B * H && o_bhnd.size(1) == N, "o_bhnd shape mismatch against gates_bnh");

    c10::DeviceGuard guard(dev);
    auto out = torch::empty({B, N, H * 64}, o_bhnd.options());
    int rc = seplab_attn_gate_transpose_d64_fp16(
        half_ptr(o_bhnd), half_ptr(gates_bnh), half_mut_ptr(out),
        static_cast<int>(B), static_cast<int>(N), static_cast<int>(H), cur_stream(o_bhnd));
    TORCH_CHECK(rc == 0, "seplab_attn_gate_transpose_d64_fp16 failed: ", rc);
    return out;
}

#include "seplab_v2_bindings.inc"

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    register_seplab_v2(m);
    m.def("query_rdna2_tier", &query_rdna2_tier, "Query RDNA2 CU/arch tier");
    m.def("l2norm_scale_fp16", &l2norm_scale_fp16, "Single-pass Wave32 RMSNorm for D in {192, 256, 384, 512}");
    m.def("l2norm_scale_d256", &l2norm_scale_d256, "Single-pass Wave32 RMSNorm(256)");
    m.def("qkv_rope_split_d64", &qkv_rope_split_d64, "Fused QKV unpack + adjacent-pair RoPE");
    m.def("qkv_pope_split_d64_to_d128", &qkv_pope_split_d64_to_d128, "Fused QKV unpack + O(N) PoPE softplus & polar pack");
    m.def("flash_d64", &flash_d64, "Exact FP16 Wave32 D=64 FlashAttention (single-tile N<=64 + swizzled multi-tile)");
    m.def("flash_pope_d128qk_d64v", &flash_pope_d128qk_d64v, "Asymmetric D_qk=128, D_v=64 Wave32 PoPE FlashAttention");
    m.def("attn_gate_transpose_d64", &attn_gate_transpose_d64, "Fused sigmoid(gates)*out + BHND->B(HD) transpose");
}
