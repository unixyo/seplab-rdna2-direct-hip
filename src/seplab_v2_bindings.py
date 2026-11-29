"""ABI-free bindings for the v2 operators; mirrors the C++ shape contracts."""
import ctypes
import torch


class SeplabV2Ctypes:
    def _init_v2(self, lib):
        p, i, z = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        specs = {
            "_abi_version": ("seplab_abi_version", []),
            "_bias_gelu": ("rdna2_bias_gelu_fp16", [p,p,p,z,i,i,p]),
            "_mel_csr": ("rdna2_mel_mask_csr_fp16", [p,p,p,p,p,i,i,i,i,i,i,i,p]),
            "_qkvg_rope": ("seplab_qkvg_rope_fp16", [p,p,p,p,p,p,p,i,i,i,i,i,p]),
            "_qkvg_pope": ("seplab_qkvg_pope_fp16", [p,p,p,p,p,p,p,p,p,i,i,i,i,p]),
            "_norm_strided": ("seplab_l2norm_strided_fp16", [p,p,p,i,i,i,z,z,p]),
        }
        for attr, (name, args) in specs.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, i
            setattr(self, attr, fn)

    def abi_version(self) -> int:
        return int(self._abi_version())

    @staticmethod
    def _rc(rc):
        if rc:
            raise RuntimeError(f"seplab v2 HIP launch failed: {rc}")

    def bias_gelu_fp16(self, x, bias, round_bias=False, inplace=False):
        if x.ndim < 1 or x.shape[-1] <= 0 or x.shape[-1] % 2 or x.shape[-1] > 2147483647:
            raise RuntimeError("invalid BiasGELU shape")
        self._check(x, x.device, torch.float16, 4, "x")
        self._check(bias, x.device, torch.float32, 8, "bias")
        if bias.numel() != x.shape[-1]:
            raise RuntimeError("bias size mismatch")
        if (inplace and x.numel() and x.data_ptr() < bias.data_ptr()+bias.numel()*4
                and bias.data_ptr() < x.data_ptr()+x.numel()*2):
            raise RuntimeError("in-place BiasGELU requires bias storage disjoint from x")
        y = x if inplace else torch.empty_like(x)
        with torch.cuda.device(x.device):
            self._rc(self._bias_gelu(x.data_ptr(), bias.data_ptr(), y.data_ptr(), x.numel(), x.shape[-1], int(round_bias), self._stream(x)))
        return y

    def l2norm_strided_fp16(self, x, gamma):
        if (x.ndim != 3 or x.stride(-1) != 1 or x.stride(0) < 0 or x.stride(1) < 0
                or x.stride(0) % 2 or x.stride(1) % 2 or x.dtype != torch.float16
                or not x.is_cuda or x.data_ptr() % 4):
            raise RuntimeError("invalid strided norm input")
        B, N, D = x.shape
        self._check(gamma, x.device, torch.float32, 8, "gamma")
        if D not in (192,256,384,512) or gamma.numel() != D or N <= 0 or B*N > 2147483647:
            raise RuntimeError("strided norm shape")
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        with torch.cuda.device(x.device):
            self._rc(self._norm_strided(x.data_ptr(),gamma.data_ptr(),y.data_ptr(),B,N,D,x.stride(0),x.stride(1),self._stream(x)))
        return y

    def _packed_check(self, x, H):
        self._check(x, x.device, torch.float16, 16, "qkvg")
        if (x.ndim != 3 or not 0 < H <= 4096 or x.shape[0] <= 0 or x.shape[1] <= 0
                or x.shape[0]*x.shape[1]*H > 2147483647 or x.shape[2] < 193*H or x.shape[2] % 8
                or x.shape[2] > 2147483647):
            raise RuntimeError("invalid packed QKVG shape")
        return x.shape

    def qkvg_rope(self, x, cos_f, sin_f, H, rot_dim):
        B,N,C = self._packed_check(x,H)
        for name,t in (("cos",cos_f),("sin",sin_f)):
            self._check(t,x.device,torch.float32,16,name)
        if tuple(cos_f.shape)!=(N,64) or sin_f.shape!=cos_f.shape or not 0<=rot_dim<=64 or rot_dim%2:
            raise RuntimeError("invalid rope tables")
        q = torch.empty((B*H,N,64),device=x.device,dtype=x.dtype)
        k,v = torch.empty_like(q),torch.empty_like(q)
        g = torch.empty((B,N,H),device=x.device,dtype=x.dtype)
        with torch.cuda.device(x.device):
            self._rc(self._qkvg_rope(x.data_ptr(),cos_f.data_ptr(),sin_f.data_ptr(),q.data_ptr(),k.data_ptr(),v.data_ptr(),g.data_ptr(),B,N,H,C,rot_dim,self._stream(x)))
        return q,k,v,g

    def qkvg_pope(self,x,qc,qs,kc,ks,H):
        B,N,C = self._packed_check(x,H)
        for t in (qc,qs,kc,ks):
            self._check(t,x.device,torch.float32,16,"PoPE table")
        if tuple(qc.shape)!=(N,64) or qs.shape!=qc.shape or tuple(kc.shape)!=(H,N,64) or ks.shape!=kc.shape:
            raise RuntimeError("invalid PoPE tables")
        q = torch.empty((B*H,N,128),device=x.device,dtype=x.dtype)
        k = torch.empty_like(q)
        v = torch.empty((B*H,N,64),device=x.device,dtype=x.dtype)
        g = torch.empty((B,N,H),device=x.device,dtype=x.dtype)
        with torch.cuda.device(x.device):
            self._rc(self._qkvg_pope(x.data_ptr(),qc.data_ptr(),qs.data_ptr(),kc.data_ptr(),ks.data_ptr(),q.data_ptr(),k.data_ptr(),v.data_ptr(),g.data_ptr(),B,N,H,C,self._stream(x)))
        return q,k,v,g

    def mel_mask_csr_fp16(self,masks,stft,offsets,indices,channels,zero_dc):
        self._check(masks,masks.device,torch.float16,4,"masks")
        self._check(stft,masks.device,torch.complex64,8,"stft")
        self._check(offsets,masks.device,torch.int32,4,"offsets")
        self._check(indices,masks.device,torch.int32,4,"indices")
        if masks.ndim!=5 or masks.shape[-1]!=2 or stft.ndim!=3 or channels not in (1,2):
            raise RuntimeError("invalid Mel rank/channels")
        B,S,M,T,_ = masks.shape
        FC = stft.shape[1]
        if (min(B,S,M,T,FC)<=0 or FC%channels or stft.shape[0]!=B or stft.shape[2]!=T
                or offsets.ndim!=1 or offsets.numel()!=FC+1 or indices.ndim!=1 or indices.numel()!=M
                or max(B,S,M,T,FC)>2147483647 or B*S*FC*T>2147483647*256):
            raise RuntimeError("Mel shape mismatch")
        out = torch.empty((B*S*channels,FC//channels,T),device=stft.device,dtype=stft.dtype)
        with torch.cuda.device(masks.device):
            self._rc(self._mel_csr(masks.data_ptr(),stft.data_ptr(),offsets.data_ptr(),indices.data_ptr(),out.data_ptr(),B,S,FC//channels,T,channels,M,int(zero_dc),self._stream(masks)))
        return out
