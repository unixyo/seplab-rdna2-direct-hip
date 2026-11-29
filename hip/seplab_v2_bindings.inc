// Included inside the extension's anonymous namespace: all checks happen before launch.
extern "C" {
int seplab_abi_version();
int rdna2_bias_gelu_fp16(const __half*,const float*,__half*,int64_t,int,int,hipStream_t);
int rdna2_mel_mask_csr_fp16(const __half*,const float2*,const int*,const int*,float2*,int,int,int,int,int,int,int,hipStream_t);
int seplab_qkvg_rope_fp16(const __half*,const float*,const float*,__half*,__half*,__half*,__half*,int,int,int,int,int,hipStream_t);
int seplab_qkvg_pope_fp16(const __half*,const float*,const float*,const float*,const float*,__half*,__half*,__half*,__half*,int,int,int,int,hipStream_t);
int seplab_l2norm_strided_fp16(const __half*,const float*,__half*,int,int,int,int64_t,int64_t,hipStream_t);
}

torch::Tensor bias_gelu_fp16(const torch::Tensor& x,const torch::Tensor& bias,bool round_bias,bool inplace) {
    TORCH_CHECK(x.dim()>=1 && x.size(-1)>0 && x.size(-1)%2==0 && x.size(-1)<=INT_MAX,"invalid BiasGELU shape");
    check_tensor_contract(x,x.device(),torch::kFloat16,4,"x");
    check_tensor_contract(bias,x.device(),torch::kFloat32,8,"bias");
    TORCH_CHECK(bias.numel()==x.size(-1),"bias size mismatch");
    if (inplace && x.numel()) {
        uintptr_t xp=reinterpret_cast<uintptr_t>(x.data_ptr()),bp=reinterpret_cast<uintptr_t>(bias.data_ptr());
        TORCH_CHECK(xp+x.numel()*2<=bp || bp+bias.numel()*4<=xp,"in-place BiasGELU requires bias storage disjoint from x");
    }
    c10::DeviceGuard guard(x.device());
    auto out=inplace?x:torch::empty_like(x);
    const int rc=rdna2_bias_gelu_fp16(half_ptr(x),bias.data_ptr<float>(),half_mut_ptr(out),x.numel(),x.size(-1),round_bias,cur_stream(x));
    TORCH_CHECK(rc==0,"bias_gelu launch failed: ",rc);
    return out;
}

torch::Tensor l2norm_strided_fp16(const torch::Tensor& x,const torch::Tensor& gamma) {
    TORCH_CHECK(x.dim()==3 && x.stride(2)==1 && x.stride(0)>=0 && x.stride(1)>=0 && x.stride(0)%2==0 && x.stride(1)%2==0,
        "strided norm expects a vector-aligned rank3 axial view");
    TORCH_CHECK(x.is_cuda() && x.scalar_type()==torch::kFloat16 && reinterpret_cast<uintptr_t>(x.data_ptr())%4==0,"invalid x");
    check_tensor_contract(gamma,x.device(),torch::kFloat32,8,"gamma");
    const int64_t B=x.size(0),N=x.size(1),D=x.size(2);
    TORCH_CHECK((D==192 || D==256 || D==384 || D==512) && gamma.numel()==D && N>0 && B*N<=INT_MAX,"strided norm shape");
    c10::DeviceGuard guard(x.device());
    auto out=torch::empty(x.sizes(),x.options());
    int rc=seplab_l2norm_strided_fp16(half_ptr(x),gamma.data_ptr<float>(),half_mut_ptr(out),B,N,D,x.stride(0),x.stride(1),cur_stream(x));
    TORCH_CHECK(rc==0,"strided norm launch failed: ",rc);
    return out;
}

using FourTensors=std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor>;
void check_qkvg(const torch::Tensor& x,int64_t H) {
    check_tensor_contract(x,x.device(),torch::kFloat16,16,"qkvg");
    TORCH_CHECK(x.dim()==3 && H>0 && H<=4096 && x.size(0)>0 && x.size(1)>0 &&
        x.size(0)*x.size(1)*H<=INT_MAX && x.size(2)>=193*H && x.size(2)%8==0 && x.size(2)<=INT_MAX,"invalid packed QKVG shape");
}
FourTensors qkvg_rope(const torch::Tensor& x,const torch::Tensor& cos_f,const torch::Tensor& sin_f,int64_t H,int64_t rot_dim) {
    check_qkvg(x,H);
    int64_t B=x.size(0),N=x.size(1),C=x.size(2);
    check_tensor_contract(cos_f,x.device(),torch::kFloat32,16,"cos");
    check_tensor_contract(sin_f,x.device(),torch::kFloat32,16,"sin");
    TORCH_CHECK(cos_f.sizes()==torch::IntArrayRef({N,64}) && sin_f.sizes()==cos_f.sizes() && rot_dim>=0 && rot_dim<=64 && rot_dim%2==0,"invalid rope tables");
    c10::DeviceGuard guard(x.device());
    auto q=torch::empty({B*H,N,64},x.options()),k=torch::empty_like(q),v=torch::empty_like(q),g=torch::empty({B,N,H},x.options());
    int rc=seplab_qkvg_rope_fp16(half_ptr(x),cos_f.data_ptr<float>(),sin_f.data_ptr<float>(),half_mut_ptr(q),half_mut_ptr(k),half_mut_ptr(v),half_mut_ptr(g),B,N,H,C,rot_dim,cur_stream(x));
    TORCH_CHECK(rc==0,"qkvg_rope launch failed: ",rc);
    return {q,k,v,g};
}
FourTensors qkvg_pope(const torch::Tensor& x,const torch::Tensor& qc,const torch::Tensor& qs,const torch::Tensor& kc,const torch::Tensor& ks,int64_t H) {
    check_qkvg(x,H);
    int64_t B=x.size(0),N=x.size(1),C=x.size(2);
    for (const auto& t:{qc,qs,kc,ks}) check_tensor_contract(t,x.device(),torch::kFloat32,16,"PoPE table");
    TORCH_CHECK(qc.sizes()==torch::IntArrayRef({N,64}) && qs.sizes()==qc.sizes() && kc.sizes()==torch::IntArrayRef({H,N,64}) && ks.sizes()==kc.sizes(),"invalid PoPE tables");
    c10::DeviceGuard guard(x.device());
    auto q=torch::empty({B*H,N,128},x.options()),k=torch::empty_like(q),v=torch::empty({B*H,N,64},x.options()),g=torch::empty({B,N,H},x.options());
    int rc=seplab_qkvg_pope_fp16(half_ptr(x),qc.data_ptr<float>(),qs.data_ptr<float>(),kc.data_ptr<float>(),ks.data_ptr<float>(),half_mut_ptr(q),half_mut_ptr(k),half_mut_ptr(v),half_mut_ptr(g),B,N,H,C,cur_stream(x));
    TORCH_CHECK(rc==0,"qkvg_pope launch failed: ",rc);
    return {q,k,v,g};
}

torch::Tensor mel_mask_csr_fp16(const torch::Tensor& masks,const torch::Tensor& stft,const torch::Tensor& offsets,const torch::Tensor& indices,int64_t channels,bool zero_dc) {
    check_tensor_contract(masks,masks.device(),torch::kFloat16,4,"masks");
    check_tensor_contract(stft,masks.device(),torch::kComplexFloat,8,"stft");
    check_tensor_contract(offsets,masks.device(),torch::kInt32,4,"offsets");
    check_tensor_contract(indices,masks.device(),torch::kInt32,4,"indices");
    TORCH_CHECK(masks.dim()==5 && masks.size(4)==2 && stft.dim()==3 && channels>0 && channels<=2,"invalid Mel rank/channels");
    int64_t B=masks.size(0),S=masks.size(1),M=masks.size(2),T=masks.size(3),FC=stft.size(1);
    TORCH_CHECK(B>0 && S>0 && M>0 && T>0 && FC>0 && FC%channels==0 && stft.size(0)==B && stft.size(2)==T &&
        offsets.dim()==1 && offsets.numel()==FC+1 && indices.dim()==1 && indices.numel()==M,"Mel shape mismatch");
    TORCH_CHECK(B<=INT_MAX && S<=INT_MAX && M<=INT_MAX && T<=INT_MAX && FC<=INT_MAX &&
        B*S*FC*T<=static_cast<int64_t>(INT_MAX)*256,"Mel dimensions too large");
    c10::DeviceGuard guard(masks.device());
    auto out=torch::empty({B*S*channels,FC/channels,T},stft.options());
    int rc=rdna2_mel_mask_csr_fp16(half_ptr(masks),reinterpret_cast<const float2*>(stft.data_ptr<c10::complex<float>>()),offsets.data_ptr<int>(),indices.data_ptr<int>(),
        reinterpret_cast<float2*>(out.data_ptr<c10::complex<float>>()),B,S,FC/channels,T,channels,M,zero_dc,cur_stream(masks));
    TORCH_CHECK(rc==0,"mel CSR launch failed: ",rc);
    return out;
}

void register_seplab_v2(pybind11::module_& m) {
    m.def("abi_version",&seplab_abi_version);
    m.def("bias_gelu_fp16",&bias_gelu_fp16,pybind11::arg("x"),pybind11::arg("bias"),pybind11::arg("round_bias")=false,pybind11::arg("inplace")=false);
    m.def("l2norm_strided_fp16",&l2norm_strided_fp16);
    m.def("qkvg_rope",&qkvg_rope);
    m.def("qkvg_pope",&qkvg_pope);
    m.def("mel_mask_csr_fp16",&mel_mask_csr_fp16);
}
