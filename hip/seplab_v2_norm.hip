// Normalize axial views directly, avoiding a separate full-tensor contiguous copy.
template <int D>
__launch_bounds__(256)
__global__ void rdna2_l2norm_strided_fp16_kernel(
    const __half* __restrict__ X, const float* __restrict__ gamma,
    __half* __restrict__ Y, int rows, int N, int64_t s0, int64_t s1) {
    constexpr int K = D / 64;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int64_t offset = static_cast<int64_t>(row / N) * s0 + static_cast<int64_t>(row % N) * s1;
    const __half2* xp = reinterpret_cast<const __half2*>(X + offset);
    const float2* gp = reinterpret_cast<const float2*>(gamma);
    __half2* yp = reinterpret_cast<__half2*>(Y + static_cast<int64_t>(row) * D);
    float2 values[K];
    float sum = 0.0f;
    #pragma unroll
    for (int j=0; j<K; ++j) {
        float2 v = __half22float2(xp[j*32+lane]);
        values[j]=v;
        sum += v.x*v.x + v.y*v.y;
    }
    #pragma unroll
    for (int sh=16; sh>0; sh>>=1) sum += __shfl_xor(sum,sh,32);
    const float inv = 1.0f / fmaxf(sqrtf(sum),1e-12f);
    #pragma unroll
    for (int j=0;j<K;++j) {
        float2 g=gp[j*32+lane];
        yp[j*32+lane]=__floats2half2_rn(values[j].x*inv*g.x,values[j].y*inv*g.y);
    }
}

extern "C" int seplab_l2norm_strided_fp16(const __half* X, const float* G, __half* Y,
    int B, int N, int D, int64_t s0, int64_t s1, hipStream_t stream) {
    if (B<0 || N<=0 || static_cast<int64_t>(B)*N>INT32_MAX || s0<0 || s1<0 || s0%2 || s1%2) return -1;
    if (B==0) return 0;
    const int rows=B*N;
    dim3 grid((static_cast<int64_t>(rows)+7)/8), block(256);
    #define SEPLAB_STRIDED(DIM) hipLaunchKernelGGL((rdna2_l2norm_strided_fp16_kernel<DIM>), grid,block,0,stream,X,G,Y,rows,N,s0,s1)
    switch (D) {
        case 192: SEPLAB_STRIDED(192); break;
        case 256: SEPLAB_STRIDED(256); break;
        case 384: SEPLAB_STRIDED(384); break;
        case 512: SEPLAB_STRIDED(512); break;
        default: return -1;
    }
    #undef SEPLAB_STRIDED
    return static_cast<int>(hipGetLastError());
}
