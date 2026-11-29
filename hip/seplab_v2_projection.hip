// Packed projection prologues. Appended gate lanes are read while unpacking QKV.
// C is padded to a vector-aligned GEMM dimension; inactive padding is never read.
__launch_bounds__(256)
__global__ void rdna2_qkvg_rope_split_fp16_kernel(
    const __half* __restrict__ QKV,
    const float* __restrict__ cos_f,
    const float* __restrict__ sin_f,
    __half* __restrict__ Q_out,
    __half* __restrict__ K_out,
    __half* __restrict__ V_out,
    __half* __restrict__ Gates, int B, int N, int H, int C, int rot_dim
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
    const size_t in_row = static_cast<size_t>(bn) * C;
    if (d8 == 0) Gates[static_cast<size_t>(bn) * H + h] = QKV[in_row + 3 * HD + h];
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

__launch_bounds__(256)
__global__ void rdna2_qkvg_pope_split_fp16_kernel(
    const __half* __restrict__ QKV,
    const float* __restrict__ q_cos,
    const float* __restrict__ q_sin,
    const float* __restrict__ k_cos,
    const float* __restrict__ k_sin,
    __half* __restrict__ Q_pope,
    __half* __restrict__ K_pope,
    __half* __restrict__ V_out,
    __half* __restrict__ Gates, int B, int N, int H, int C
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
    const size_t in_row = static_cast<size_t>(bn) * C;
    if (d16 == 0) Gates[static_cast<size_t>(bn) * H + h] = QKV[in_row + 3 * HD + h];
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

extern "C" int seplab_qkvg_rope_fp16(
    const __half* X, const float* cos_f, const float* sin_f,
    __half* Q, __half* K, __half* V, __half* G,
    int B, int N, int H, int C, int rot_dim, hipStream_t stream) {
    if (B <= 0 || N <= 0 || H <= 0 || C < 193 * H || C % 8 ||
        rot_dim < 0 || rot_dim > 64 || rot_dim % 2 || static_cast<int64_t>(B) * N * H > INT32_MAX) return -1;
    hipLaunchKernelGGL(rdna2_qkvg_rope_split_fp16_kernel, dim3((static_cast<int64_t>(B)*N*H+31)/32), dim3(256),
        0, stream, X, cos_f, sin_f, Q, K, V, G, B, N, H, C, rot_dim);
    return static_cast<int>(hipGetLastError());
}

extern "C" int seplab_qkvg_pope_fp16(
    const __half* X, const float* qc, const float* qs, const float* kc, const float* ks,
    __half* Q, __half* K, __half* V, __half* G,
    int B, int N, int H, int C, hipStream_t stream) {
    if (B <= 0 || N <= 0 || H <= 0 || C < 193 * H || C % 8 ||
        static_cast<int64_t>(B) * N * H > INT32_MAX) return -1;
    hipLaunchKernelGGL(rdna2_qkvg_pope_split_fp16_kernel, dim3((static_cast<int64_t>(B)*N*H+15)/16), dim3(256),
        0, stream, X, qc, qs, kc, ks, Q, K, V, G, B, N, H, C);
    return static_cast<int>(hipGetLastError());
}
