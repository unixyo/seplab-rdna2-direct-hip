#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// One Wave32-coalesced pass over the first FFN GEMM. X and Y may alias;
// each half2 is owned by exactly one thread. No LDS, atomics, or scratch.
__launch_bounds__(256)
__global__ void rdna2_bias_gelu_fp16_kernel(
    const __half* X, const float* __restrict__ bias, __half* Y,
    int64_t pairs, int dim_pairs, int round_bias
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const float2 x = __half22float2(reinterpret_cast<const __half2*>(X)[i]);
    const float2 b = reinterpret_cast<const float2*>(bias)[i % dim_pairs];
    float a0 = x.x + b.x;
    float a1 = x.y + b.y;
    if (round_bias) {
        const float2 a = __half22float2(__floats2half2_rn(a0, a1));
        a0 = a.x;
        a1 = a.y;
    }
    constexpr float inv_sqrt_2 = 0.7071067811865475244f;
    const float y0 = 0.5f * a0 * (1.0f + erff(a0 * inv_sqrt_2));
    const float y1 = 0.5f * a1 * (1.0f + erff(a1 * inv_sqrt_2));
    reinterpret_cast<__half2*>(Y)[i] = __floats2half2_rn(y0, y1);
}

// CSR stores the source mask positions belonging to each interleaved
// frequency/channel bin. A lane owns one time sample, so every mask source,
// STFT row, and output row is read/written coalesced. Summation order is fixed.
// Output is already [B*S*C,F,T], the layout consumed by torch.istft.
__launch_bounds__(256)
__global__ void rdna2_mel_mask_csr_fp16_kernel(
    const __half2* __restrict__ masks,
    const float2* __restrict__ stft,
    const int* __restrict__ offsets,
    const int* __restrict__ indices,
    float2* __restrict__ out,
    int64_t elements, int S, int F, int T, int C, int M, int zero_dc
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int t = static_cast<int>(i % T);
    int64_t row = i / T;
    const int f = static_cast<int>(row % F);
    row /= F;
    const int c = static_cast<int>(row % C);
    row /= C;
    const int s = static_cast<int>(row % S);
    const int64_t b = row / S;
    if (zero_dc && f == 0) {
        out[i] = make_float2(0.0f, 0.0f);
        return;
    }
    const int fc = f * C + c;
    const int start = offsets[fc];
    const int stop = offsets[fc + 1];
    if (start < 0 || stop < start || stop > M) {
        out[i] = make_float2(0.0f, 0.0f);
        return;
    }
    float ar = 0.0f, ai = 0.0f;
    const int64_t mask_base = (b * S + s) * M * static_cast<int64_t>(T) + t;
    #pragma unroll 1
    for (int k = start; k < stop; ++k) {
        const int m = indices[k];
        if (m < 0 || m >= M) {
            out[i] = make_float2(0.0f, 0.0f);
            return;
        }
        const float2 v = __half22float2(masks[mask_base + static_cast<int64_t>(m) * T]);
        ar += v.x;
        ai += v.y;
    }
    const float inv = stop > start ? 1.0f / static_cast<float>(stop - start) : 0.0f;
    ar *= inv;
    ai *= inv;
    const float2 z = stft[(b * F * C + fc) * T + t];
    out[i] = make_float2(z.x * ar - z.y * ai, z.x * ai + z.y * ar);
}

extern "C" int rdna2_bias_gelu_fp16(
    const __half* X, const float* bias, __half* Y,
    int64_t elements, int dim, int round_bias, hipStream_t stream
) {
    if (elements < 0 || dim <= 0 || (dim & 1) || elements % dim != 0) return -1;
    if (elements == 0) return 0;
    const int64_t pairs = elements / 2;
    const int64_t blocks = (pairs + 255) / 256;
    if (blocks > 2147483647LL) return -1;
    hipLaunchKernelGGL(rdna2_bias_gelu_fp16_kernel,
                       dim3(static_cast<uint32_t>(blocks)), dim3(256), 0, stream,
                       X, bias, Y, pairs, dim / 2, round_bias);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_mel_mask_csr_fp16(
    const __half* masks, const float2* stft, const int* offsets, const int* indices,
    float2* out, int B, int S, int F, int T, int C, int M, int zero_dc,
    hipStream_t stream
) {
    if (B <= 0 || S <= 0 || F <= 0 || T <= 0 || C <= 0 || M <= 0) return -1;
    const int64_t elements = static_cast<int64_t>(B) * S * C * F * T;
    const int64_t blocks = (elements + 255) / 256;
    if (blocks > 2147483647LL) return -1;
    hipLaunchKernelGGL(rdna2_mel_mask_csr_fp16_kernel,
                       dim3(static_cast<uint32_t>(blocks)), dim3(256), 0, stream,
                       reinterpret_cast<const __half2*>(masks), stft, offsets, indices,
                       out, elements, S, F, T, C, M, zero_dc);
    return static_cast<int>(hipGetLastError());
}

extern "C" int seplab_abi_version() {
    return 201;
}
