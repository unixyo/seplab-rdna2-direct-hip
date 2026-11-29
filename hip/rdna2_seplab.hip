#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// RDNA2 Universal (gfx1030;gfx1031;gfx1032) + Flagship Wave32 Kernel Suite
// for BS-Roformer & PolarFormer (PoPE) Source Separation (sep-lab v2)
//
// Guarantees across gfx1030 / gfx1031 / gfx1032:
//   - 0 VGPR spills, 0 SGPR spills, 0 scratch bytes, 0 warnings
//   - All LDS allocations <= 32,768 bytes (enabling >= 2 workgroups/CU on 64 KiB RDNA2 LDS)
//   - Exact FP16 inputs -> FP32 v_dot2c_f32_f16 accumulation & FP32 online softmax
// ============================================================================

typedef __fp16 half2_t __attribute__((ext_vector_type(2)));
typedef __fp16 half8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float fdot2_f16(half2_t a, half2_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c;
#endif
}

__device__ __forceinline__ half2_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const half2_t*>(&h);
}

__device__ __forceinline__ half2_t zero_h2() {
    __half2 h = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    return *reinterpret_cast<const half2_t*>(&h);
}

__device__ __forceinline__ float softplus_exact_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// Zero-padding XOR swizzle for 64-col half2_t (mitigates Q_s/KV_s read bank conflicts within 32 KiB LDS)
__device__ __forceinline__ int swz64(int row_kk, int col64) {
    return col64 ^ ((row_kk & 7) << 2);
}

// Zero-padding XOR swizzle for 32-col half2_t (mitigates P_s read bank conflicts)
__device__ __forceinline__ int swz32(int row64, int col32) {
    return col32 ^ (row64 & 31);
}

// ============================================================================
// 1. Single-Pass Wave32 L2NormScale (RoFormer RMSNorm D in {192, 256, 384, 512})
//    Covers both sep-lab (D=256) and music-craft-vault v2 (BS-Roformer-SW / Mel-Band / ViperX D=192,384,512)
//    Coalesced 128-byte Wave32 half2_t loads/stores, 0 bytes LDS, 16 waves/SIMD!
// ============================================================================
template <int D>
__launch_bounds__(256)
__global__ void rdna2_l2norm_scale_fp16_kernel(
    const __half* __restrict__ X,
    const float* __restrict__ gamma_f32, // [D] pre-scaled by sqrt(D)!
    __half* __restrict__ Y,
    int M
) {
    static_assert(D % 64 == 0, "D must be a multiple of 64");
    constexpr int PAIRS_PER_LANE = D / 64; // 3 (192), 4 (256), 6 (384), 8 (512)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7 (8 rows per workgroup)
    const int lane = tid & 31;   // 0..31
    const int row = blockIdx.x * 8 + wave;
    if (row >= M) return;

    const __half2* x_row = reinterpret_cast<const __half2*>(X + static_cast<size_t>(row) * D);
    const float2* g_row = reinterpret_cast<const float2*>(gamma_f32);
    __half2* y_row = reinterpret_cast<__half2*>(Y + static_cast<size_t>(row) * D);

    float2 fx[PAIRS_PER_LANE];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < PAIRS_PER_LANE; ++k) {
        const int idx = k * 32 + lane; // 32-lane contiguous 128-byte coalesced load!
        float2 f2 = __half22float2(x_row[idx]);
        fx[k] = f2;
        ss += f2.x * f2.x + f2.y * f2.y;
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        ss += __shfl_xor(ss, sh, 32);
    }

    const float r = 1.0f / fmaxf(sqrtf(ss), 1e-12f);

    #pragma unroll
    for (int k = 0; k < PAIRS_PER_LANE; ++k) {
        const int idx = k * 32 + lane;
        float2 g2 = g_row[idx];
        y_row[idx] = __floats2half2_rn(fx[k].x * r * g2.x, fx[k].y * r * g2.y);
    }
}

__launch_bounds__(256)
__global__ void rdna2_l2norm_scale_d256_fp16_kernel(
    const __half* __restrict__ X,
    const float* __restrict__ gamma_f32, // [256] pre-scaled by sqrt(256)=16.0f!
    __half* __restrict__ Y,
    int M
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int row = blockIdx.x * 8 + wave;
    if (row >= M) return;

    const size_t base = static_cast<size_t>(row) * 256 + lane * 8;
    uint4 xv = *reinterpret_cast<const uint4*>(X + base);
    const __half2* xh2 = reinterpret_cast<const __half2*>(&xv);

    float fx[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __half22float2(xh2[i]);
        fx[2 * i + 0] = f2.x;
        fx[2 * i + 1] = f2.y;
        ss += f2.x * f2.x + f2.y * f2.y;
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        ss += __shfl_xor(ss, sh, 32);
    }

    const float r = 1.0f / fmaxf(sqrtf(ss), 1e-12f);

    const float4 g0 = *reinterpret_cast<const float4*>(gamma_f32 + lane * 8 + 0);
    const float4 g1 = *reinterpret_cast<const float4*>(gamma_f32 + lane * 8 + 4);

    uint4 yv;
    __half2* yh2 = reinterpret_cast<__half2*>(&yv);
    yh2[0] = __floats2half2_rn(fx[0] * r * g0.x, fx[1] * r * g0.y);
    yh2[1] = __floats2half2_rn(fx[2] * r * g0.z, fx[3] * r * g0.w);
    yh2[2] = __floats2half2_rn(fx[4] * r * g1.x, fx[5] * r * g1.y);
    yh2[3] = __floats2half2_rn(fx[6] * r * g1.z, fx[7] * r * g1.w);

    *reinterpret_cast<uint4*>(Y + base) = yv;
}

// ============================================================================
// 2. Fused QKV Split + Adjacent-Pair RoPE (BS-Roformer D_head=64)
//    Input QKV: [B, N, 3 * H * 64] FP16 (layout: q_all[H*64], k_all[H*64], v_all[H*64])
//    cos_f, sin_f: [N, 64] FP32 (adjacent pair rotation: (-x1, x0))
//    Outputs Q_out, K_out, V_out: [B * H, N, 64] FP16 contiguous
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_qkv_rope_split_d64_fp16_kernel(
    const __half* __restrict__ QKV,
    const float* __restrict__ cos_f,
    const float* __restrict__ sin_f,
    __half* __restrict__ Q_out,
    __half* __restrict__ K_out,
    __half* __restrict__ V_out,
    int B, int N, int H, int rot_dim
) {
    const int tid = threadIdx.x;
    const int d8 = tid & 7;          // 0..7 -> 8 halves (d = d8*8 .. d8*8+7)
    const int item = blockIdx.x * 32 + (tid >> 3); // 0 .. B*N*H - 1
    const int total = B * N * H;
    if (item >= total) return;

    const int h = item % H;
    const int bn = item / H;
    const int n = bn % N;
    const int b = bn / N;

    const int HD = H * 64;
    const int d_col = d8 * 8;
    const size_t in_row = static_cast<size_t>(bn) * (3 * HD);
    const size_t out_off = (static_cast<size_t>(b * H + h) * N + n) * 64 + d_col;

    uint4 qv = *reinterpret_cast<const uint4*>(QKV + in_row + h * 64 + d_col);
    uint4 kv = *reinterpret_cast<const uint4*>(QKV + in_row + HD + h * 64 + d_col);
    uint4 vv = *reinterpret_cast<const uint4*>(QKV + in_row + 2 * HD + h * 64 + d_col);

    *reinterpret_cast<uint4*>(V_out + out_off) = vv;

    if (rot_dim > 0 && d_col < rot_dim) {
        const __half2* qh = reinterpret_cast<const __half2*>(&qv);
        const __half2* kh = reinterpret_cast<const __half2*>(&kv);
        uint4 qo, ko;
        __half2* qoh = reinterpret_cast<__half2*>(&qo);
        __half2* koh = reinterpret_cast<__half2*>(&ko);

        const float* cp = cos_f + static_cast<size_t>(n) * 64 + d_col;
        const float* sp = sin_f + static_cast<size_t>(n) * 64 + d_col;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d_cur = d_col + 2 * p;
            float2 qf = __half22float2(qh[p]);
            float2 kf = __half22float2(kh[p]);
            if (d_cur < rot_dim) {
                float c0 = cp[2 * p + 0], c1 = cp[2 * p + 1];
                float s0 = sp[2 * p + 0], s1 = sp[2 * p + 1];
                float qy0 = qf.x * c0 - qf.y * s0;
                float qy1 = qf.y * c1 + qf.x * s1;
                float ky0 = kf.x * c0 - kf.y * s0;
                float ky1 = kf.y * c1 + kf.x * s1;
                qoh[p] = __floats2half2_rn(qy0, qy1);
                koh[p] = __floats2half2_rn(ky0, ky1);
            } else {
                qoh[p] = qh[p];
                koh[p] = kh[p];
            }
        }
        *reinterpret_cast<uint4*>(Q_out + out_off) = qo;
        *reinterpret_cast<uint4*>(K_out + out_off) = ko;
    } else {
        *reinterpret_cast<uint4*>(Q_out + out_off) = qv;
        *reinterpret_cast<uint4*>(K_out + out_off) = kv;
    }
}

// ============================================================================
// 3. Fused QKV Split + O(N) PolarFormer (PoPE) Softplus & (d, 2) Polar Packing
//    Input QKV: [B, N, 3 * H * 64] FP16
//    q_cos, q_sin: [N, 64] FP32
//    k_cos, k_sin: [H, N, 64] FP32 (with clamped per-head phase bias baked in!)
//    Outputs: Q_pope [B*H, N, 128] FP16, K_pope [B*H, N, 128] FP16, V_out [B*H, N, 64] FP16
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_qkv_pope_split_d64_to_d128_fp16_kernel(
    const __half* __restrict__ QKV,
    const float* __restrict__ q_cos,
    const float* __restrict__ q_sin,
    const float* __restrict__ k_cos,
    const float* __restrict__ k_sin,
    __half* __restrict__ Q_pope,
    __half* __restrict__ K_pope,
    __half* __restrict__ V_out,
    int B, int N, int H
) {
    const int tid = threadIdx.x;
    const int d16 = tid & 15;         // 0..15 -> 4 input halves -> 8 output halves (uint4!)
    const int item = blockIdx.x * 16 + (tid >> 4); // 0 .. B*N*H - 1
    const int total = B * N * H;
    if (item >= total) return;

    const int h = item % H;
    const int bn = item / H;
    const int n = bn % N;
    const int b = bn / N;

    const int HD = H * 64;
    const int d_col = d16 * 4; // 4 dims -> 8 polar dims
    const size_t in_row = static_cast<size_t>(bn) * (3 * HD);
    const size_t bh_n = static_cast<size_t>(b * H + h) * N + n;

    uint2 qv2 = *reinterpret_cast<const uint2*>(QKV + in_row + h * 64 + d_col);
    uint2 kv2 = *reinterpret_cast<const uint2*>(QKV + in_row + HD + h * 64 + d_col);
    uint2 vv2 = *reinterpret_cast<const uint2*>(QKV + in_row + 2 * HD + h * 64 + d_col);

    *reinterpret_cast<uint2*>(V_out + bh_n * 64 + d_col) = vv2;

    const __half2* qh = reinterpret_cast<const __half2*>(&qv2);
    const __half2* kh = reinterpret_cast<const __half2*>(&kv2);

    const float4 qc4 = *reinterpret_cast<const float4*>(q_cos + static_cast<size_t>(n) * 64 + d_col);
    const float4 qs4 = *reinterpret_cast<const float4*>(q_sin + static_cast<size_t>(n) * 64 + d_col);
    const size_t k_trig_off = (static_cast<size_t>(h) * N + n) * 64 + d_col;
    const float4 kc4 = *reinterpret_cast<const float4*>(k_cos + k_trig_off);
    const float4 ks4 = *reinterpret_cast<const float4*>(k_sin + k_trig_off);

    float qf01_x, qf01_y, qf23_x, qf23_y;
    float kf01_x, kf01_y, kf23_x, kf23_y;
    {
        float2 q01 = __half22float2(qh[0]);
        float2 q23 = __half22float2(qh[1]);
        qf01_x = softplus_exact_f32(q01.x);
        qf01_y = softplus_exact_f32(q01.y);
        qf23_x = softplus_exact_f32(q23.x);
        qf23_y = softplus_exact_f32(q23.y);

        float2 k01 = __half22float2(kh[0]);
        float2 k23 = __half22float2(kh[1]);
        kf01_x = softplus_exact_f32(k01.x);
        kf01_y = softplus_exact_f32(k01.y);
        kf23_x = softplus_exact_f32(k23.x);
        kf23_y = softplus_exact_f32(k23.y);
    }

    uint4 q_out4, k_out4;
    __half2* qp2 = reinterpret_cast<__half2*>(&q_out4);
    __half2* kp2 = reinterpret_cast<__half2*>(&k_out4);

    // Exact (d, 2) interleaved polar layout matching PoPE_pytorch: [mag*cos, mag*sin]
    qp2[0] = __floats2half2_rn(qf01_x * qc4.x, qf01_x * qs4.x);
    qp2[1] = __floats2half2_rn(qf01_y * qc4.y, qf01_y * qs4.y);
    qp2[2] = __floats2half2_rn(qf23_x * qc4.z, qf23_x * qs4.z);
    qp2[3] = __floats2half2_rn(qf23_y * qc4.w, qf23_y * qs4.w);

    kp2[0] = __floats2half2_rn(kf01_x * kc4.x, kf01_x * ks4.x);
    kp2[1] = __floats2half2_rn(kf01_y * kc4.y, kf01_y * ks4.y);
    kp2[2] = __floats2half2_rn(kf23_x * kc4.z, kf23_x * ks4.z);
    kp2[3] = __floats2half2_rn(kf23_y * kc4.w, kf23_y * ks4.w);

    *reinterpret_cast<uint4*>(Q_pope + bh_n * 128 + d_col * 2) = q_out4;
    *reinterpret_cast<uint4*>(K_pope + bh_n * 128 + d_col * 2) = k_out4;
}

// ============================================================================
// 4. Fused Attention Gate Sigmoid + BHND -> B(HD) Transpose (D_head=64)
//    Input O: [B * H, N, 64] FP16, Gates: [B, N, H] FP16
//    Output Out_BNHD: [B, N, H * 64] FP16
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_attn_gate_transpose_d64_fp16_kernel(
    const __half* __restrict__ O_bhnd,
    const __half* __restrict__ Gates_bnh,
    __half* __restrict__ Out_bnhd,
    int B, int N, int H
) {
    const int tid = threadIdx.x;
    const int d8 = tid & 7;
    const int item = blockIdx.x * 32 + (tid >> 3);
    const int total = B * N * H;
    if (item >= total) return;

    const int h = item % H;
    const int bn = item / H;
    const int n = bn % N;
    const int b = bn / N;

    const int d_col = d8 * 8;
    const size_t in_off = (static_cast<size_t>(b * H + h) * N + n) * 64 + d_col;
    const size_t out_off = static_cast<size_t>(bn) * (H * 64) + h * 64 + d_col;

    uint4 ov = *reinterpret_cast<const uint4*>(O_bhnd + in_off);
    float gf = __half2float(Gates_bnh[static_cast<size_t>(bn) * H + h]);
    float sig = 1.0f / (1.0f + expf(-gf));

    const __half2* oh = reinterpret_cast<const __half2*>(&ov);
    uint4 res;
    __half2* rh = reinterpret_cast<__half2*>(&res);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __half22float2(oh[i]);
        rh[i] = __floats2half2_rn(f2.x * sig, f2.y * sig);
    }
    *reinterpret_cast<uint4*>(Out_bnhd + out_off) = res;
}

// ============================================================================
// 5. Asymmetric & Symmetric Wave32 Exact FP16 FlashAttention (BM=64, BN=64)
//    v2: explicit aligned half8_t LDS reads force four adjacent half2 pairs into
//    ds_read_b128. Keep nounroll: measured unroll4 does not help and unroll8 spills.
//    Parameterized by <int D_QK, int D_V, bool SINGLE_TILE>:
//      - <64,  64, true>  : BS-Roformer Freq Attention (N=62, single tile, 24,576 B LDS, 2 WG/CU)
//      - <64,  64, false> : BS-Roformer General Attention (24,576 B LDS, 2 WG/CU)
//      - <128, 64, true>  : PolarFormer PoPE Freq Attention (N=62, single tile, 32,768 B LDS, 2 WG/CU)
//      - <128, 64, false> : PolarFormer PoPE Time Attention (N=1151, 32,768 B LDS, 2 WG/CU,
//                           50% fewer PV MACs & 50% fewer acc VGPRs vs padded D=128!)
// ============================================================================
template <int D_QK, int D_V, bool SINGLE_TILE>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_flash_asym_64x64_fwd_kernel(
    const __half* __restrict__ Q, // [BH, NQ, D_QK]
    const __half* __restrict__ K, // [BH, NK, D_QK]
    const __half* __restrict__ V, // [BH, NK, D_V]
    __half* __restrict__ O,       // [BH, NQ, D_V]
    int NQ, int NK, float sm_scale_log2e
) {
    static_assert(D_QK == 64 || D_QK == 128, "D_QK must be 64 or 128");
    static_assert(D_V == 64, "D_V must be 64");

    constexpr int BM = 64, BN = 64;
    const int qblk = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15 (4 Q rows per thread)
    const int tx = tid & 15; // 0..15 (4 K cols / 4 V cols per thread)

    const int q_start = qblk * BM;
    const size_t q_base = static_cast<size_t>(bh) * NQ * D_QK;
    const size_t k_base = static_cast<size_t>(bh) * NK * D_QK;
    const size_t v_base = static_cast<size_t>(bh) * NK * D_V;
    const size_t o_base = static_cast<size_t>(bh) * NQ * D_V;

    // Zero-padding XOR-swizzled LDS:
    //   D_QK=128, SINGLE_TILE=false: Q_s(16 KiB) + KV_s(8 KiB) + P_s(8 KiB) = EXACTLY 32,768 B (32.0 KiB -> 2 WG/CU!)
    //   D_QK=64,  SINGLE_TILE=false: Q_s(8 KiB)  + KV_s(8 KiB) + P_s(8 KiB) = 24,576 B (24.0 KiB -> 2 WG/CU!)
    __shared__ __align__(16) half2_t Q_s[D_QK / 2][64];
    __shared__ __align__(16) half2_t KV_s[32][64];
    __shared__ __align__(16) half2_t P_s[64][32];

    // Load Q [64, D_QK] into Q_s[D_QK/2][64] with XOR swizzle
    {
        const int lr = tid >> 2;  // 0..63 row
        const int seg = tid & 3;  // 0..3
        const int gr = q_start + lr;
        half2_t z = zero_h2();
        constexpr int H2_PER_THR = (D_QK / 2) / 4; // 8 for D_QK=64, 16 for D_QK=128
        const int lc = seg * H2_PER_THR;
        if (gr < NQ) {
            const half2_t* qp = reinterpret_cast<const half2_t*>(Q + q_base + static_cast<size_t>(gr) * D_QK) + lc;
            #pragma unroll
            for (int i = 0; i < H2_PER_THR; ++i) {
                int kk = lc + i;
                Q_s[kk][swz64(kk, lr)] = qp[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < H2_PER_THR; ++i) {
                int kk = lc + i;
                Q_s[kk][swz64(kk, lr)] = z;
            }
        }
    }

    const int q_off = ty * 4;
    const int k_off = tx * 4;
    const int klr = tid >> 2, klc = (tid & 3) * 8;
    const int vrp = tid >> 3, vc = (tid & 7) * 8;

    __syncthreads();

    if constexpr (SINGLE_TILE) {
        // Fast single-tile path for NK <= 64 (e.g. N_freq = 62 across 9,208..36,832 BH blocks!)
        float s_f[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        #pragma unroll
        for (int dh = 0; dh < D_QK / 64; ++dh) {
            if (klr < NK) {
                const half2_t* kp = reinterpret_cast<const half2_t*>(K + k_base + static_cast<size_t>(klr) * D_QK + dh * 64) + klc;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = klc + i;
                    KV_s[kk][swz64(kk, klr)] = kp[i];
                }
            } else {
                half2_t z = zero_h2();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = klc + i;
                    KV_s[kk][swz64(kk, klr)] = z;
                }
            }
            __syncthreads();

            const int qh_off = dh * 32;
            #pragma nounroll
            for (int kk = 0; kk < 32; ++kk) {
                const int qk = qh_off + kk;
                half8_t qv = *reinterpret_cast<const half8_t*>(&Q_s[qk][swz64(qk, q_off)]);
                half2_t q0 = qv.s01, q1 = qv.s23, q2 = qv.s45, q3 = qv.s67;
                half8_t kv = *reinterpret_cast<const half8_t*>(&KV_s[kk][swz64(kk, k_off)]);
                half2_t k0 = kv.s01, k1 = kv.s23, k2 = kv.s45, k3 = kv.s67;
                __builtin_amdgcn_sched_barrier(0);
                s_f[0][0]=fdot2_f16(q0,k0,s_f[0][0]); s_f[0][1]=fdot2_f16(q0,k1,s_f[0][1]); s_f[0][2]=fdot2_f16(q0,k2,s_f[0][2]); s_f[0][3]=fdot2_f16(q0,k3,s_f[0][3]);
                s_f[1][0]=fdot2_f16(q1,k0,s_f[1][0]); s_f[1][1]=fdot2_f16(q1,k1,s_f[1][1]); s_f[1][2]=fdot2_f16(q1,k2,s_f[1][2]); s_f[1][3]=fdot2_f16(q1,k3,s_f[1][3]);
                s_f[2][0]=fdot2_f16(q2,k0,s_f[2][0]); s_f[2][1]=fdot2_f16(q2,k1,s_f[2][1]); s_f[2][2]=fdot2_f16(q2,k2,s_f[2][2]); s_f[2][3]=fdot2_f16(q2,k3,s_f[2][3]);
                s_f[3][0]=fdot2_f16(q3,k0,s_f[3][0]); s_f[3][1]=fdot2_f16(q3,k1,s_f[3][1]); s_f[3][2]=fdot2_f16(q3,k2,s_f[3][2]); s_f[3][3]=fdot2_f16(q3,k3,s_f[3][3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (D_QK > 64) {
                if (dh == 0) __syncthreads();
            }
        }

        // Prefetch V [NK, 64] into registers while KV_s finishes QK
        int r0 = 2 * vrp, r1 = r0 + 1;
        int4 v0 = (r0 < NK) ? *reinterpret_cast<const int4*>(V + v_base + static_cast<size_t>(r0) * 64 + vc) : make_int4(0,0,0,0);
        int4 v1 = (r1 < NK) ? *reinterpret_cast<const int4*>(V + v_base + static_cast<size_t>(r1) * 64 + vc) : make_int4(0,0,0,0);

        float inv_l[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s0 = (k_off + 0 < NK) ? (s_f[i][0] * sm_scale_log2e) : -1e30f;
            float s1 = (k_off + 1 < NK) ? (s_f[i][1] * sm_scale_log2e) : -1e30f;
            float s2 = (k_off + 2 < NK) ? (s_f[i][2] * sm_scale_log2e) : -1e30f;
            float s3 = (k_off + 3 < NK) ? (s_f[i][3] * sm_scale_log2e) : -1e30f;

            float rm = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));

            float p0 = (s0 <= -1e29f) ? 0.0f : exp2f(s0 - rm);
            float p1 = (s1 <= -1e29f) ? 0.0f : exp2f(s1 - rm);
            float p2 = (s2 <= -1e29f) ? 0.0f : exp2f(s2 - rm);
            float p3 = (s3 <= -1e29f) ? 0.0f : exp2f(s3 - rm);

            float rs = (p0 + p1) + (p2 + p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
            inv_l[i] = 1.0f / rs;

            const int pr = q_off + i;
            P_s[pr][swz32(pr, tx * 2 + 0)] = pack_h2(p0, p1);
            P_s[pr][swz32(pr, tx * 2 + 1)] = pack_h2(p2, p3);
        }
        __syncthreads();

        {
            const __half* h0 = reinterpret_cast<const __half*>(&v0);
            const __half* h1 = reinterpret_cast<const __half*>(&v1);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                __half2 p2 = __halves2half2(h0[d], h1[d]);
                int col = vc + d;
                KV_s[vrp][swz64(vrp, col)] = *reinterpret_cast<const half2_t*>(&p2);
            }
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma nounroll
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0 = P_s[q_off+0][swz32(q_off+0, k2)], p1 = P_s[q_off+1][swz32(q_off+1, k2)];
            half2_t p2 = P_s[q_off+2][swz32(q_off+2, k2)], p3 = P_s[q_off+3][swz32(q_off+3, k2)];
            half8_t wv = *reinterpret_cast<const half8_t*>(&KV_s[k2][swz64(k2, k_off)]);
                half2_t w0 = wv.s01, w1 = wv.s23, w2 = wv.s45, w3 = wv.s67;
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0]=fdot2_f16(p0,w0,acc[0][0]); acc[0][1]=fdot2_f16(p0,w1,acc[0][1]); acc[0][2]=fdot2_f16(p0,w2,acc[0][2]); acc[0][3]=fdot2_f16(p0,w3,acc[0][3]);
            acc[1][0]=fdot2_f16(p1,w0,acc[1][0]); acc[1][1]=fdot2_f16(p1,w1,acc[1][1]); acc[1][2]=fdot2_f16(p1,w2,acc[1][2]); acc[1][3]=fdot2_f16(p1,w3,acc[1][3]);
            acc[2][0]=fdot2_f16(p2,w0,acc[2][0]); acc[2][1]=fdot2_f16(p2,w1,acc[2][1]); acc[2][2]=fdot2_f16(p2,w2,acc[2][2]); acc[2][3]=fdot2_f16(p2,w3,acc[2][3]);
            acc[3][0]=fdot2_f16(p3,w0,acc[3][0]); acc[3][1]=fdot2_f16(p3,w1,acc[3][1]); acc[3][2]=fdot2_f16(p3,w2,acc[3][2]); acc[3][3]=fdot2_f16(p3,w3,acc[3][3]);
            __builtin_amdgcn_sched_barrier(0);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = q_start + q_off + i;
            if (gr < NQ) {
                float inv = inv_l[i];
                __half* o = O + o_base + static_cast<size_t>(gr) * 64 + k_off;
                *reinterpret_cast<__half2*>(o + 0) = __floats2half2_rn(acc[i][0] * inv, acc[i][1] * inv);
                *reinterpret_cast<__half2*>(o + 2) = __floats2half2_rn(acc[i][2] * inv, acc[i][3] * inv);
            }
        }
        return;
    }

    // General multi-tile online-softmax path (N = 1151, 1723, ...)
    float m_i[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    const int n_kblk = (NK + BN - 1) / BN;
    for (int kb = 0; kb < n_kblk; ++kb) {
        const int k_start = kb * BN;
        float s_f[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        #pragma unroll
        for (int dh = 0; dh < D_QK / 64; ++dh) {
            int gr = k_start + klr;
            if (gr < NK) {
                const half2_t* kp = reinterpret_cast<const half2_t*>(K + k_base + static_cast<size_t>(gr) * D_QK + dh * 64) + klc;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = klc + i;
                    KV_s[kk][swz64(kk, klr)] = kp[i];
                }
            } else {
                half2_t z = zero_h2();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = klc + i;
                    KV_s[kk][swz64(kk, klr)] = z;
                }
            }
            __syncthreads();

            const int qh_off = dh * 32;
            #pragma nounroll
            for (int kk = 0; kk < 32; ++kk) {
                const int qk = qh_off + kk;
                half8_t qv = *reinterpret_cast<const half8_t*>(&Q_s[qk][swz64(qk, q_off)]);
                half2_t q0 = qv.s01, q1 = qv.s23, q2 = qv.s45, q3 = qv.s67;
                half8_t kv = *reinterpret_cast<const half8_t*>(&KV_s[kk][swz64(kk, k_off)]);
                half2_t k0 = kv.s01, k1 = kv.s23, k2 = kv.s45, k3 = kv.s67;
                __builtin_amdgcn_sched_barrier(0);
                s_f[0][0]=fdot2_f16(q0,k0,s_f[0][0]); s_f[0][1]=fdot2_f16(q0,k1,s_f[0][1]); s_f[0][2]=fdot2_f16(q0,k2,s_f[0][2]); s_f[0][3]=fdot2_f16(q0,k3,s_f[0][3]);
                s_f[1][0]=fdot2_f16(q1,k0,s_f[1][0]); s_f[1][1]=fdot2_f16(q1,k1,s_f[1][1]); s_f[1][2]=fdot2_f16(q1,k2,s_f[1][2]); s_f[1][3]=fdot2_f16(q1,k3,s_f[1][3]);
                s_f[2][0]=fdot2_f16(q2,k0,s_f[2][0]); s_f[2][1]=fdot2_f16(q2,k1,s_f[2][1]); s_f[2][2]=fdot2_f16(q2,k2,s_f[2][2]); s_f[2][3]=fdot2_f16(q2,k3,s_f[2][3]);
                s_f[3][0]=fdot2_f16(q3,k0,s_f[3][0]); s_f[3][1]=fdot2_f16(q3,k1,s_f[3][1]); s_f[3][2]=fdot2_f16(q3,k2,s_f[3][2]); s_f[3][3]=fdot2_f16(q3,k3,s_f[3][3]);
                __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (D_QK > 64) {
                if (dh == 0) __syncthreads();
            }
        }

        // Prefetch V [BN, 64] (ONLY 64 dims — half the memory & compute of padded D=128!)
        int r0 = k_start + 2 * vrp, r1 = r0 + 1;
        int4 v0 = (r0 < NK) ? *reinterpret_cast<const int4*>(V + v_base + static_cast<size_t>(r0) * 64 + vc) : make_int4(0,0,0,0);
        int4 v1 = (r1 < NK) ? *reinterpret_cast<const int4*>(V + v_base + static_cast<size_t>(r1) * 64 + vc) : make_int4(0,0,0,0);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s0 = (k_start + k_off + 0 < NK) ? (s_f[i][0] * sm_scale_log2e) : -1e30f;
            float s1 = (k_start + k_off + 1 < NK) ? (s_f[i][1] * sm_scale_log2e) : -1e30f;
            float s2 = (k_start + k_off + 2 < NK) ? (s_f[i][2] * sm_scale_log2e) : -1e30f;
            float s3 = (k_start + k_off + 3 < NK) ? (s_f[i][3] * sm_scale_log2e) : -1e30f;

            float rm = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));

            float mn = fmaxf(m_i[i], rm);
            float al = (m_i[i] <= -1e29f && mn <= -1e29f) ? 1.0f : exp2f(m_i[i] - mn);
            float p0 = (s0 <= -1e29f) ? 0.0f : exp2f(s0 - mn);
            float p1 = (s1 <= -1e29f) ? 0.0f : exp2f(s1 - mn);
            float p2 = (s2 <= -1e29f) ? 0.0f : exp2f(s2 - mn);
            float p3 = (s3 <= -1e29f) ? 0.0f : exp2f(s3 - mn);

            float rs = (p0 + p1) + (p2 + p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);

            l_i[i] = l_i[i] * al + rs;
            m_i[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] *= al;

            const int pr = q_off + i;
            P_s[pr][swz32(pr, tx * 2 + 0)] = pack_h2(p0, p1);
            P_s[pr][swz32(pr, tx * 2 + 1)] = pack_h2(p2, p3);
        }
        __syncthreads();

        {
            const __half* h0 = reinterpret_cast<const __half*>(&v0);
            const __half* h1 = reinterpret_cast<const __half*>(&v1);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                __half2 p2 = __halves2half2(h0[d], h1[d]);
                int col = vc + d;
                KV_s[vrp][swz64(vrp, col)] = *reinterpret_cast<const half2_t*>(&p2);
            }
        }
        __syncthreads();

        #pragma nounroll
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0 = P_s[q_off+0][swz32(q_off+0, k2)], p1 = P_s[q_off+1][swz32(q_off+1, k2)];
            half2_t p2 = P_s[q_off+2][swz32(q_off+2, k2)], p3 = P_s[q_off+3][swz32(q_off+3, k2)];
            half8_t wv = *reinterpret_cast<const half8_t*>(&KV_s[k2][swz64(k2, k_off)]);
                half2_t w0 = wv.s01, w1 = wv.s23, w2 = wv.s45, w3 = wv.s67;
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0]=fdot2_f16(p0,w0,acc[0][0]); acc[0][1]=fdot2_f16(p0,w1,acc[0][1]); acc[0][2]=fdot2_f16(p0,w2,acc[0][2]); acc[0][3]=fdot2_f16(p0,w3,acc[0][3]);
            acc[1][0]=fdot2_f16(p1,w0,acc[1][0]); acc[1][1]=fdot2_f16(p1,w1,acc[1][1]); acc[1][2]=fdot2_f16(p1,w2,acc[1][2]); acc[1][3]=fdot2_f16(p1,w3,acc[1][3]);
            acc[2][0]=fdot2_f16(p2,w0,acc[2][0]); acc[2][1]=fdot2_f16(p2,w1,acc[2][1]); acc[2][2]=fdot2_f16(p2,w2,acc[2][2]); acc[2][3]=fdot2_f16(p2,w3,acc[2][3]);
            acc[3][0]=fdot2_f16(p3,w0,acc[3][0]); acc[3][1]=fdot2_f16(p3,w1,acc[3][1]); acc[3][2]=fdot2_f16(p3,w2,acc[3][2]); acc[3][3]=fdot2_f16(p3,w3,acc[3][3]);
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = q_start + q_off + i;
        if (gr < NQ) {
            float inv = 1.0f / l_i[i];
            __half* o = O + o_base + static_cast<size_t>(gr) * 64 + k_off;
            *reinterpret_cast<__half2*>(o + 0) = __floats2half2_rn(acc[i][0] * inv, acc[i][1] * inv);
            *reinterpret_cast<__half2*>(o + 2) = __floats2half2_rn(acc[i][2] * inv, acc[i][3] * inv);
        }
    }
}

// ============================================================================
// 6. High-Throughput BM=128, BN=64 D=64 FlashAttention (for Long N=1723 Time Axis)
//    XOR-swizzled 0-padding LDS = 16 KiB (Q_s) + 8 KiB (KV_s) + 8 KiB (P_s) = 32,768 B!
// ============================================================================
__launch_bounds__(256)
__global__ void rdna2_flash_d64_128x64_swz_fwd_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int NQ, int NK, float sm_scale_log2e
) {
    constexpr int BM = 128, BN = 64, D = 64;
    const int qblk128 = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int q_start = qblk128 * BM;
    const size_t q_base = static_cast<size_t>(bh) * NQ * D;
    const size_t k_base = static_cast<size_t>(bh) * NK * D;

    __shared__ __align__(16) half2_t Q_s[32][128];
    __shared__ __align__(16) half2_t KV_s[32][64];
    __shared__ __align__(16) half2_t P_s[64][32];

    {
        const int lr = tid >> 2, lc = (tid & 3) * 8;
        half2_t z = zero_h2();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int rl = h * 64 + lr;
            int gr = q_start + rl;
            if (gr < NQ) {
                const half2_t* qp = reinterpret_cast<const half2_t*>(Q + q_base + static_cast<size_t>(gr) * D) + lc;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = lc + i;
                    Q_s[kk][h * 64 + swz64(kk, lr)] = qp[i];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = lc + i;
                    Q_s[kk][h * 64 + swz64(kk, lr)] = z;
                }
            }
        }
    }

    float m0[4] = {-1e30f,-1e30f,-1e30f,-1e30f}, l0[4] = {0,0,0,0};
    float m1[4] = {-1e30f,-1e30f,-1e30f,-1e30f}, l1[4] = {0,0,0,0};
    float acc0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    float acc1[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    const int q_off0 = ty * 4, k_off = tx * 4;
    const int klr = tid >> 2, klc = (tid & 3) * 8;
    const int vrp = tid >> 3, vc = (tid & 7) * 8;
    const int n_kblk = (NK + BN - 1) / BN;

    __syncthreads();

    for (int kb = 0; kb < n_kblk; ++kb) {
        const int k_start = kb * BN;
        {
            int gr = k_start + klr;
            if (gr < NK) {
                const half2_t* kp = reinterpret_cast<const half2_t*>(K + k_base + static_cast<size_t>(gr) * D) + klc;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = klc + i;
                    KV_s[kk][swz64(kk, klr)] = kp[i];
                }
            } else {
                half2_t z = zero_h2();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kk = klc + i;
                    KV_s[kk][swz64(kk, klr)] = z;
                }
            }
        }
        __syncthreads();

        float s0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        float s1[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma nounroll
        for (int kk = 0; kk < 32; ++kk) {
            half8_t kv = *reinterpret_cast<const half8_t*>(&KV_s[kk][swz64(kk,k_off)]);
            half2_t k0=kv.s01, k1=kv.s23, k2=kv.s45, k3=kv.s67;
            half8_t q0v = *reinterpret_cast<const half8_t*>(&Q_s[kk][swz64(kk,q_off0)]);
            half2_t q00=q0v.s01, q01=q0v.s23, q02=q0v.s45, q03=q0v.s67;
            half8_t q1v = *reinterpret_cast<const half8_t*>(&Q_s[kk][64+swz64(kk,q_off0)]);
            half2_t q10=q1v.s01, q11=q1v.s23, q12=q1v.s45, q13=q1v.s67;
            __builtin_amdgcn_sched_barrier(0);
            s0[0][0]=fdot2_f16(q00,k0,s0[0][0]); s0[0][1]=fdot2_f16(q00,k1,s0[0][1]); s0[0][2]=fdot2_f16(q00,k2,s0[0][2]); s0[0][3]=fdot2_f16(q00,k3,s0[0][3]);
            s0[1][0]=fdot2_f16(q01,k0,s0[1][0]); s0[1][1]=fdot2_f16(q01,k1,s0[1][1]); s0[1][2]=fdot2_f16(q01,k2,s0[1][2]); s0[1][3]=fdot2_f16(q01,k3,s0[1][3]);
            s0[2][0]=fdot2_f16(q02,k0,s0[2][0]); s0[2][1]=fdot2_f16(q02,k1,s0[2][1]); s0[2][2]=fdot2_f16(q02,k2,s0[2][2]); s0[2][3]=fdot2_f16(q02,k3,s0[2][3]);
            s0[3][0]=fdot2_f16(q03,k0,s0[3][0]); s0[3][1]=fdot2_f16(q03,k1,s0[3][1]); s0[3][2]=fdot2_f16(q03,k2,s0[3][2]); s0[3][3]=fdot2_f16(q03,k3,s0[3][3]);
            s1[0][0]=fdot2_f16(q10,k0,s1[0][0]); s1[0][1]=fdot2_f16(q10,k1,s1[0][1]); s1[0][2]=fdot2_f16(q10,k2,s1[0][2]); s1[0][3]=fdot2_f16(q10,k3,s1[0][3]);
            s1[1][0]=fdot2_f16(q11,k0,s1[1][0]); s1[1][1]=fdot2_f16(q11,k1,s1[1][1]); s1[1][2]=fdot2_f16(q11,k2,s1[1][2]); s1[1][3]=fdot2_f16(q11,k3,s1[1][3]);
            s1[2][0]=fdot2_f16(q12,k0,s1[2][0]); s1[2][1]=fdot2_f16(q12,k1,s1[2][1]); s1[2][2]=fdot2_f16(q12,k2,s1[2][2]); s1[2][3]=fdot2_f16(q12,k3,s1[2][3]);
            s1[3][0]=fdot2_f16(q13,k0,s1[3][0]); s1[3][1]=fdot2_f16(q13,k1,s1[3][1]); s1[3][2]=fdot2_f16(q13,k2,s1[3][2]); s1[3][3]=fdot2_f16(q13,k3,s1[3][3]);
            __builtin_amdgcn_sched_barrier(0);
        }

        int r0 = k_start + 2 * vrp, r1 = r0 + 1;
        int4 v0 = (r0 < NK) ? *reinterpret_cast<const int4*>(V + k_base + static_cast<size_t>(r0) * D + vc) : make_int4(0,0,0,0);
        int4 v1 = (r1 < NK) ? *reinterpret_cast<const int4*>(V + k_base + static_cast<size_t>(r1) * D + vc) : make_int4(0,0,0,0);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a0 = (k_start+k_off+0 < NK) ? (s0[i][0]*sm_scale_log2e) : -1e30f;
            float a1 = (k_start+k_off+1 < NK) ? (s0[i][1]*sm_scale_log2e) : -1e30f;
            float a2 = (k_start+k_off+2 < NK) ? (s0[i][2]*sm_scale_log2e) : -1e30f;
            float a3 = (k_start+k_off+3 < NK) ? (s0[i][3]*sm_scale_log2e) : -1e30f;
            float rm = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));
            float mn = fmaxf(m0[i], rm);
            float al = (m0[i] <= -1e29f && mn <= -1e29f) ? 1.0f : exp2f(m0[i] - mn);
            float p0 = (a0 <= -1e29f) ? 0.0f : exp2f(a0 - mn);
            float p1 = (a1 <= -1e29f) ? 0.0f : exp2f(a1 - mn);
            float p2 = (a2 <= -1e29f) ? 0.0f : exp2f(a2 - mn);
            float p3 = (a3 <= -1e29f) ? 0.0f : exp2f(a3 - mn);
            float rs = (p0+p1)+(p2+p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
            l0[i] = l0[i]*al + rs; m0[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc0[i][j] *= al;
            int pr = q_off0 + i;
            P_s[pr][swz32(pr, tx * 2 + 0)] = pack_h2(p0, p1);
            P_s[pr][swz32(pr, tx * 2 + 1)] = pack_h2(p2, p3);
        }
        __syncthreads();

        {
            const __half* h0 = reinterpret_cast<const __half*>(&v0);
            const __half* h1 = reinterpret_cast<const __half*>(&v1);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                __half2 p2 = __halves2half2(h0[d], h1[d]);
                int col = vc + d;
                KV_s[vrp][swz64(vrp, col)] = *reinterpret_cast<const half2_t*>(&p2);
            }
        }
        __syncthreads();

        #pragma nounroll
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0=P_s[q_off0+0][swz32(q_off0+0,k2)], p1=P_s[q_off0+1][swz32(q_off0+1,k2)];
            half2_t p2=P_s[q_off0+2][swz32(q_off0+2,k2)], p3=P_s[q_off0+3][swz32(q_off0+3,k2)];
            half8_t wv = *reinterpret_cast<const half8_t*>(&KV_s[k2][swz64(k2,k_off)]);
            half2_t w0=wv.s01, w1=wv.s23, w2=wv.s45, w3=wv.s67;
            acc0[0][0]=fdot2_f16(p0,w0,acc0[0][0]); acc0[0][1]=fdot2_f16(p0,w1,acc0[0][1]); acc0[0][2]=fdot2_f16(p0,w2,acc0[0][2]); acc0[0][3]=fdot2_f16(p0,w3,acc0[0][3]);
            acc0[1][0]=fdot2_f16(p1,w0,acc0[1][0]); acc0[1][1]=fdot2_f16(p1,w1,acc0[1][1]); acc0[1][2]=fdot2_f16(p1,w2,acc0[1][2]); acc0[1][3]=fdot2_f16(p1,w3,acc0[1][3]);
            acc0[2][0]=fdot2_f16(p2,w0,acc0[2][0]); acc0[2][1]=fdot2_f16(p2,w1,acc0[2][1]); acc0[2][2]=fdot2_f16(p2,w2,acc0[2][2]); acc0[2][3]=fdot2_f16(p2,w3,acc0[2][3]);
            acc0[3][0]=fdot2_f16(p3,w0,acc0[3][0]); acc0[3][1]=fdot2_f16(p3,w1,acc0[3][1]); acc0[3][2]=fdot2_f16(p3,w2,acc0[3][2]); acc0[3][3]=fdot2_f16(p3,w3,acc0[3][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a0 = (k_start+k_off+0 < NK) ? (s1[i][0]*sm_scale_log2e) : -1e30f;
            float a1 = (k_start+k_off+1 < NK) ? (s1[i][1]*sm_scale_log2e) : -1e30f;
            float a2 = (k_start+k_off+2 < NK) ? (s1[i][2]*sm_scale_log2e) : -1e30f;
            float a3 = (k_start+k_off+3 < NK) ? (s1[i][3]*sm_scale_log2e) : -1e30f;
            float rm = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 16)); rm = fmaxf(rm, __shfl_xor(rm, 4, 16));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 16)); rm = fmaxf(rm, __shfl_xor(rm, 1, 16));
            float mn = fmaxf(m1[i], rm);
            float al = (m1[i] <= -1e29f && mn <= -1e29f) ? 1.0f : exp2f(m1[i] - mn);
            float p0 = (a0 <= -1e29f) ? 0.0f : exp2f(a0 - mn);
            float p1 = (a1 <= -1e29f) ? 0.0f : exp2f(a1 - mn);
            float p2 = (a2 <= -1e29f) ? 0.0f : exp2f(a2 - mn);
            float p3 = (a3 <= -1e29f) ? 0.0f : exp2f(a3 - mn);
            float rs = (p0+p1)+(p2+p3);
            rs += __shfl_xor(rs, 8, 16); rs += __shfl_xor(rs, 4, 16);
            rs += __shfl_xor(rs, 2, 16); rs += __shfl_xor(rs, 1, 16);
            l1[i] = l1[i]*al + rs; m1[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc1[i][j] *= al;
            int pr = q_off0 + i;
            P_s[pr][swz32(pr, tx * 2 + 0)] = pack_h2(p0, p1);
            P_s[pr][swz32(pr, tx * 2 + 1)] = pack_h2(p2, p3);
        }
        __syncthreads();

        #pragma nounroll
        for (int k2 = 0; k2 < 32; ++k2) {
            half2_t p0=P_s[q_off0+0][swz32(q_off0+0,k2)], p1=P_s[q_off0+1][swz32(q_off0+1,k2)];
            half2_t p2=P_s[q_off0+2][swz32(q_off0+2,k2)], p3=P_s[q_off0+3][swz32(q_off0+3,k2)];
            half8_t wv = *reinterpret_cast<const half8_t*>(&KV_s[k2][swz64(k2,k_off)]);
            half2_t w0=wv.s01, w1=wv.s23, w2=wv.s45, w3=wv.s67;
            acc1[0][0]=fdot2_f16(p0,w0,acc1[0][0]); acc1[0][1]=fdot2_f16(p0,w1,acc1[0][1]); acc1[0][2]=fdot2_f16(p0,w2,acc1[0][2]); acc1[0][3]=fdot2_f16(p0,w3,acc1[0][3]);
            acc1[1][0]=fdot2_f16(p1,w0,acc1[1][0]); acc1[1][1]=fdot2_f16(p1,w1,acc1[1][1]); acc1[1][2]=fdot2_f16(p1,w2,acc1[1][2]); acc1[1][3]=fdot2_f16(p1,w3,acc1[1][3]);
            acc1[2][0]=fdot2_f16(p2,w0,acc1[2][0]); acc1[2][1]=fdot2_f16(p2,w1,acc1[2][1]); acc1[2][2]=fdot2_f16(p2,w2,acc1[2][2]); acc1[2][3]=fdot2_f16(p2,w3,acc1[2][3]);
            acc1[3][0]=fdot2_f16(p3,w0,acc1[3][0]); acc1[3][1]=fdot2_f16(p3,w1,acc1[3][1]); acc1[3][2]=fdot2_f16(p3,w2,acc1[3][2]); acc1[3][3]=fdot2_f16(p3,w3,acc1[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr0 = q_start + q_off0 + i;
        if (gr0 < NQ) {
            float inv = 1.0f / l0[i];
            __half* o = O + q_base + static_cast<size_t>(gr0) * D + k_off;
            *reinterpret_cast<__half2*>(o + 0) = __floats2half2_rn(acc0[i][0]*inv, acc0[i][1]*inv);
            *reinterpret_cast<__half2*>(o + 2) = __floats2half2_rn(acc0[i][2]*inv, acc0[i][3]*inv);
        }
        int gr1 = q_start + 64 + q_off0 + i;
        if (gr1 < NQ) {
            float inv = 1.0f / l1[i];
            __half* o = O + q_base + static_cast<size_t>(gr1) * D + k_off;
            *reinterpret_cast<__half2*>(o + 0) = __floats2half2_rn(acc1[i][0]*inv, acc1[i][1]*inv);
            *reinterpret_cast<__half2*>(o + 2) = __floats2half2_rn(acc1[i][2]*inv, acc1[i][3]*inv);
        }
    }
}

extern "C" {

int seplab_l2norm_scale_d256_fp16(
    const __half* X, const float* gamma_f32_x16, __half* Y, int M, hipStream_t stream
) {
    if (M <= 0) return 0;
    uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(M) + 7) / 8);
    hipLaunchKernelGGL(rdna2_l2norm_scale_d256_fp16_kernel, dim3(blocks), dim3(256), 0, stream, X, gamma_f32_x16, Y, M);
    return static_cast<int>(hipGetLastError());
}

int seplab_l2norm_scale_fp16(
    const __half* X, const float* gamma_f32_scaled, __half* Y, int M, int D, hipStream_t stream
) {
    if (M <= 0) return 0;
    uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(M) + 7) / 8);
    switch (D) {
        case 192:
            hipLaunchKernelGGL((rdna2_l2norm_scale_fp16_kernel<192>), dim3(blocks), dim3(256), 0, stream, X, gamma_f32_scaled, Y, M);
            break;
        case 256:
            hipLaunchKernelGGL(rdna2_l2norm_scale_d256_fp16_kernel, dim3(blocks), dim3(256), 0, stream, X, gamma_f32_scaled, Y, M);
            break;
        case 384:
            hipLaunchKernelGGL((rdna2_l2norm_scale_fp16_kernel<384>), dim3(blocks), dim3(256), 0, stream, X, gamma_f32_scaled, Y, M);
            break;
        case 512:
            hipLaunchKernelGGL((rdna2_l2norm_scale_fp16_kernel<512>), dim3(blocks), dim3(256), 0, stream, X, gamma_f32_scaled, Y, M);
            break;
        default:
            return -2;
    }
    return static_cast<int>(hipGetLastError());
}

int seplab_qkv_rope_split_d64_fp16(
    const __half* QKV, const float* cos_f, const float* sin_f,
    __half* Q_out, __half* K_out, __half* V_out,
    int B, int N, int H, int rot_dim, hipStream_t stream
) {
    int64_t total = static_cast<int64_t>(B) * N * H;
    if (total <= 0 || total > 2147483647LL) return (total <= 0) ? 0 : -3;
    uint32_t blocks = static_cast<uint32_t>((total + 31) / 32);
    hipLaunchKernelGGL(rdna2_qkv_rope_split_d64_fp16_kernel, dim3(blocks), dim3(256), 0, stream,
                       QKV, cos_f, sin_f, Q_out, K_out, V_out, B, N, H, rot_dim);
    return static_cast<int>(hipGetLastError());
}

int seplab_qkv_pope_split_d64_to_d128_fp16(
    const __half* QKV,
    const float* q_cos, const float* q_sin,
    const float* k_cos, const float* k_sin,
    __half* Q_pope, __half* K_pope, __half* V_out,
    int B, int N, int H, hipStream_t stream
) {
    int64_t total = static_cast<int64_t>(B) * N * H;
    if (total <= 0 || total > 2147483647LL) return (total <= 0) ? 0 : -3;
    uint32_t blocks = static_cast<uint32_t>((total + 15) / 16);
    hipLaunchKernelGGL(rdna2_qkv_pope_split_d64_to_d128_fp16_kernel, dim3(blocks), dim3(256), 0, stream,
                       QKV, q_cos, q_sin, k_cos, k_sin, Q_pope, K_pope, V_out, B, N, H);
    return static_cast<int>(hipGetLastError());
}

int seplab_attn_gate_transpose_d64_fp16(
    const __half* O_bhnd, const __half* Gates_bnh, __half* Out_bnhd,
    int B, int N, int H, hipStream_t stream
) {
    int64_t total = static_cast<int64_t>(B) * N * H;
    if (total <= 0 || total > 2147483647LL) return (total <= 0) ? 0 : -3;
    uint32_t blocks = static_cast<uint32_t>((total + 31) / 32);
    hipLaunchKernelGGL(rdna2_attn_gate_transpose_d64_fp16_kernel, dim3(blocks), dim3(256), 0, stream,
                       O_bhnd, Gates_bnh, Out_bnhd, B, N, H);
    return static_cast<int>(hipGetLastError());
}

int seplab_flash_d64_fwd(
    const __half* Q, const __half* K, const __half* V, __half* O,
    int BH, int NQ, int NK, float sm_scale, int mode, hipStream_t stream
) {
    if (BH <= 0 || NQ <= 0 || NK <= 0) return -1;
    float sc_log2e = sm_scale * 1.4426950408889634f;
    constexpr int MAX_GRID_Y = 65535;
    for (int bh0 = 0; bh0 < BH; bh0 += MAX_GRID_Y) {
        int cur_bh = (BH - bh0 < MAX_GRID_Y) ? (BH - bh0) : MAX_GRID_Y;
        const __half* q_ptr = Q + static_cast<size_t>(bh0) * NQ * 64;
        const __half* k_ptr = K + static_cast<size_t>(bh0) * NK * 64;
        const __half* v_ptr = V + static_cast<size_t>(bh0) * NK * 64;
        __half* o_ptr = O + static_cast<size_t>(bh0) * NQ * 64;
        if (NK <= 64 && mode != 2) {
            uint32_t n_qblk = static_cast<uint32_t>((static_cast<int64_t>(NQ) + 63) / 64);
            hipLaunchKernelGGL((rdna2_flash_asym_64x64_fwd_kernel<64, 64, true>),
                               dim3(n_qblk, cur_bh), dim3(256), 0, stream, q_ptr, k_ptr, v_ptr, o_ptr, NQ, NK, sc_log2e);
        } else if (mode == 1) {
            uint32_t n_qblk = static_cast<uint32_t>((static_cast<int64_t>(NQ) + 63) / 64);
            hipLaunchKernelGGL((rdna2_flash_asym_64x64_fwd_kernel<64, 64, false>),
                               dim3(n_qblk, cur_bh), dim3(256), 0, stream, q_ptr, k_ptr, v_ptr, o_ptr, NQ, NK, sc_log2e);
        } else {
            uint32_t n_qblk128 = static_cast<uint32_t>((static_cast<int64_t>(NQ) + 127) / 128);
            hipLaunchKernelGGL(rdna2_flash_d64_128x64_swz_fwd_kernel,
                               dim3(n_qblk128, cur_bh), dim3(256), 0, stream, q_ptr, k_ptr, v_ptr, o_ptr, NQ, NK, sc_log2e);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
    }
    return 0;
}

int seplab_flash_pope_d128qk_d64v_fwd(
    const __half* Q_pope, const __half* K_pope, const __half* V, __half* O,
    int BH, int NQ, int NK, float sm_scale, hipStream_t stream
) {
    if (BH <= 0 || NQ <= 0 || NK <= 0) return -1;
    float sc_log2e = sm_scale * 1.4426950408889634f;
    uint32_t n_qblk = static_cast<uint32_t>((static_cast<int64_t>(NQ) + 63) / 64);
    constexpr int MAX_GRID_Y = 65535;
    for (int bh0 = 0; bh0 < BH; bh0 += MAX_GRID_Y) {
        int cur_bh = (BH - bh0 < MAX_GRID_Y) ? (BH - bh0) : MAX_GRID_Y;
        const __half* qp_ptr = Q_pope + static_cast<size_t>(bh0) * NQ * 128;
        const __half* kp_ptr = K_pope + static_cast<size_t>(bh0) * NK * 128;
        const __half* v_ptr = V + static_cast<size_t>(bh0) * NK * 64;
        __half* o_ptr = O + static_cast<size_t>(bh0) * NQ * 64;
        if (NK <= 64) {
            hipLaunchKernelGGL((rdna2_flash_asym_64x64_fwd_kernel<128, 64, true>),
                               dim3(n_qblk, cur_bh), dim3(256), 0, stream, qp_ptr, kp_ptr, v_ptr, o_ptr, NQ, NK, sc_log2e);
        } else {
            hipLaunchKernelGGL((rdna2_flash_asym_64x64_fwd_kernel<128, 64, false>),
                               dim3(n_qblk, cur_bh), dim3(256), 0, stream, qp_ptr, kp_ptr, v_ptr, o_ptr, NQ, NK, sc_log2e);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
    }
    return 0;
}

} // extern "C"

#include "seplab_v2_projection.hip"
#include "seplab_v2_norm.hip"
#include "seplab_v2_aux.hip"
