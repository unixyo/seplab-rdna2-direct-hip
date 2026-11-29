#!/usr/bin/env python3
"""Reproducible private HIP attention ablations; never modifies production source."""
from pathlib import Path
import argparse, ctypes, hashlib, json, math, os, re, statistics, subprocess
import torch
ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "hip" / "build" / "v2_attention"
FLOOR = Path("/tmp/seplab_v1_floor")

def resources(log):
    fields = {}
    for key, pat in {
        "scratch": r"ScratchSize \[bytes/lane\]: (\d+)",
        "vgpr_spill": r"VGPRs Spill: (\d+)",
        "sgpr_spill": r"SGPRs Spill: (\d+)",
        "lds": r"LDS Size \[bytes/block\]: (\d+)",
        "vgpr": r"VGPRs: (\d+)",
    }.items():
        vals = list(map(int, re.findall(pat, log)))
        fields[key + "_max"] = max(vals) if vals else None
    fields["warnings"] = len(re.findall(r"warning:", log))
    return fields

def pope128_slab(source):
    """Hold 128x128 Q in registers, stage 64 feature slabs through 16KiB LDS."""
    start = source.index("__launch_bounds__(256)\n__global__ void rdna2_flash_d64_128x64_swz_fwd_kernel")
    stop = source.index('\nextern "C" {', start)
    body = source[start:stop]
    body = body.replace("rdna2_flash_d64_128x64_swz_fwd_kernel", "rdna2_flash_pope_128x64_slab_fwd_kernel", 1)
    body = body.replace("constexpr int BM = 128, BN = 64, D = 64;", "constexpr int BM = 128, BN = 64, D = 128;")
    body = body.replace("const size_t k_base = static_cast<size_t>(bh) * NK * D;",
        "const size_t k_base = static_cast<size_t>(bh) * NK * D;\n    const size_t v_base = static_cast<size_t>(bh) * NK * 64;\n    const size_t o_base = static_cast<size_t>(bh) * NQ * 64;")
    a = body.index("    {\n        const int lr = tid >> 2")
    z = body.index("    float m0[4]", a)
    cache = """    half2_t q_cache[2][2][8];
    const int qlr = tid >> 2, qlc = (tid & 3) * 8;
    #pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int gr = q_start + h * 64 + qlr;
            const half2_t* qp = reinterpret_cast<const half2_t*>(Q + q_base + static_cast<size_t>(gr) * D + dh * 64) + qlc;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                q_cache[dh][h][i] = gr < NQ ? qp[i] : zero_h2();
        }
    }

"""
    body = body[:a] + cache + body[z:]
    a = body.index("        {\n            int gr = k_start + klr;")
    z = body.index("        int r0 = k_start + 2 * vrp", a)
    qk = body[a:z]
    declarations = """        float s0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        float s1[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
"""
    assert declarations in qk
    qk = qk.replace(declarations,"")
    qk = qk.replace("static_cast<size_t>(gr) * D) + klc;", "static_cast<size_t>(gr) * D + dh * 64) + klc;")
    stage = """        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kk = qlc + i;
                Q_s[kk][h * 64 + swz64(kk, qlr)] = q_cache[dh][h][i];
            }
        }
"""
    qk = declarations + "        #pragma unroll\n        for (int dh = 0; dh < 2; ++dh) {\n" + stage + qk + "        __syncthreads();\n        }\n\n"
    body = body[:a]+qk+body[z:]
    body = body.replace("V + k_base + static_cast<size_t>(r0) * D", "V + v_base + static_cast<size_t>(r0) * 64")
    body = body.replace("V + k_base + static_cast<size_t>(r1) * D", "V + v_base + static_cast<size_t>(r1) * 64")
    body = body.replace("O + q_base + static_cast<size_t>(gr0) * D", "O + o_base + static_cast<size_t>(gr0) * 64")
    body = body.replace("O + q_base + static_cast<size_t>(gr1) * D", "O + o_base + static_cast<size_t>(gr1) * 64")
    source = source[:stop]+body+source[stop:]
    source = source.replace(
        """hipLaunchKernelGGL((rdna2_flash_asym_64x64_fwd_kernel<128, 64, false>),
                               dim3(n_qblk, cur_bh)""",
        """hipLaunchKernelGGL(rdna2_flash_pope_128x64_slab_fwd_kernel,
                               dim3((static_cast<int64_t>(NQ) + 127) / 128, cur_bh)""")
    return source

def transpose_p(source):
    source=source.replace("P_s[64][32]", "P_s[32][64]")
    source=source.replace("P_s[pr][swz32(pr, tx * 2 + 0)]", "P_s[tx * 2 + 0][swz64(tx * 2 + 0, pr)]")
    source=source.replace("P_s[pr][swz32(pr, tx * 2 + 1)]", "P_s[tx * 2 + 1][swz64(tx * 2 + 1, pr)]")
    for q in ("q_off","q_off0"):
        for i in range(4):
            source=source.replace(f"P_s[{q}+{i}][swz32({q}+{i}, k2)]",f"P_s[k2][swz64(k2, {q}+{i})]")
            source=source.replace(f"P_s[{q}+{i}][swz32({q}+{i},k2)]",f"P_s[k2][swz64(k2,{q}+{i})]")
    return source

def wide_lds(source):
    source=source.replace("typedef __fp16 half2_t __attribute__((ext_vector_type(2)));",
        "typedef __fp16 half2_t __attribute__((ext_vector_type(2)));\ntypedef __fp16 half8_t __attribute__((ext_vector_type(8)));")
    source=source.replace("__shared__ half2_t", "__shared__ __align__(16) half2_t")
    # Four adjacent pairs are naturally sixteen-byte aligned after XOR-by-four swizzling.
    for prefix, arr, idx, col in [
        ("q", "Q_s", "qk", "q_off"),
        ("k", "KV_s", "kk", "k_off"),
        ("w", "KV_s", "k2", "k_off"),
        ("p", "P_s", "k2", "q_off"),
    ]:
        old1=f"half2_t {prefix}0 = {arr}[{idx}][swz64({idx}, {col} + 0)], {prefix}1 = {arr}[{idx}][swz64({idx}, {col} + 1)];"
        old2=f"half2_t {prefix}2 = {arr}[{idx}][swz64({idx}, {col} + 2)], {prefix}3 = {arr}[{idx}][swz64({idx}, {col} + 3)];"
        oldcompact1=f"half2_t {prefix}0 = {arr}[{idx}][swz64({idx}, {col}+0)], {prefix}1 = {arr}[{idx}][swz64({idx}, {col}+1)];"
        oldcompact2=f"half2_t {prefix}2 = {arr}[{idx}][swz64({idx}, {col}+2)], {prefix}3 = {arr}[{idx}][swz64({idx}, {col}+3)];"
        new=f"half8_t {prefix}v = *reinterpret_cast<const half8_t*>(&{arr}[{idx}][swz64({idx}, {col})]);\n                half2_t {prefix}0 = {prefix}v.s01, {prefix}1 = {prefix}v.s23, {prefix}2 = {prefix}v.s45, {prefix}3 = {prefix}v.s67;"
        source=source.replace(old1+"\n                "+old2,new).replace(oldcompact1+"\n            "+oldcompact2,new)
    # BM128 uses compact expressions and two Q row groups.
    for prefix,arr,idx,col,offset in [
        ("k","KV_s","kk","k_off",""),("q0","Q_s","kk","q_off0",""),("q1","Q_s","kk","q_off0","64+"),
    ]:
        parts=[f"{prefix}{i}={arr}[{idx}][{offset}swz64({idx},{col}+{i})]" for i in range(4)]
        old="half2_t "+", ".join(parts)+";"
        new=f"half8_t {prefix}v = *reinterpret_cast<const half8_t*>(&{arr}[{idx}][{offset}swz64({idx},{col})]);\n            half2_t {prefix}0={prefix}v.s01, {prefix}1={prefix}v.s23, {prefix}2={prefix}v.s45, {prefix}3={prefix}v.s67;"
        source=source.replace(old,new)
    old="""half2_t w0=KV_s[k2][swz64(k2,k_off+0)], w1=KV_s[k2][swz64(k2,k_off+1)];
            half2_t w2=KV_s[k2][swz64(k2,k_off+2)], w3=KV_s[k2][swz64(k2,k_off+3)];"""
    new="""half8_t wv = *reinterpret_cast<const half8_t*>(&KV_s[k2][swz64(k2,k_off)]);
            half2_t w0=wv.s01, w1=wv.s23, w2=wv.s45, w3=wv.s67;"""
    source = source.replace(old,new)
    oldp = re.sub(r"\bw", "p", old).replace("KV_s", "P_s").replace("k_off", "q_off0")
    newp = re.sub(r"\bw", "p", new).replace("KV_s", "P_s").replace("k_off", "q_off0")
    return source.replace(oldp,newp)

def compile_variant(name, source, arches):
    BUILD.mkdir(parents=True, exist_ok=True)
    src, lib, logpath = BUILD / (name+".hip"), BUILD / (name+".so"), BUILD / (name+".log")
    src.write_text(source)
    cmd = ["hipcc", "-O3", *["--offload-arch="+a for a in arches.split(";")],
           "-shared", "-fPIC", "-Wall", "-Wextra", "-Wno-unused-parameter",
           "-Rpass-analysis=kernel-resource-usage", str(src), "-o", str(lib)]
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    logpath.write_text(p.stdout)
    if p.returncode: raise RuntimeError(f"{name} build failed; see {logpath}")
    res = resources(p.stdout)
    print("BUILD", name, res, flush=True)
    return lib, res

class Lib:
    def __init__(self, path):
        self.handle = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
        self.d64 = self.handle.seplab_flash_d64_fwd
        self.d128 = self.handle.seplab_flash_pope_d128qk_d64v_fwd
        base = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_float]
        self.d64.argtypes = base + [ctypes.c_int, ctypes.c_void_p]
        self.d128.argtypes = base + [ctypes.c_void_p]
        self.d64.restype = self.d128.restype = ctypes.c_int
    def call(self, q,k,v,o,mode=0):
        bh,nq,d = q.shape
        args = [q.data_ptr(),k.data_ptr(),v.data_ptr(),o.data_ptr(),bh,nq,k.shape[1],1/math.sqrt(d)]
        stream = torch.cuda.current_stream().cuda_stream
        err = self.d64(*args,mode,stream) if d==64 else self.d128(*args,stream)
        if err: raise RuntimeError(f"HIP error {err}")

def timing(fn, repeats):
    a,b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(repeats): fn()
    b.record(); b.synchronize()
    return a.elapsed_time(b)/repeats

def bench(base, cand, repeats=20):
    cases = [(496,1723,1723,64,0), (496,948,948,64,0),
             (496,1151,1151,128,0), (9208,62,62,64,0),
             (9208,62,62,128,0), (3,37,65,64,0), (3,67,93,128,0)]
    out = []
    for bh,nq,nk,d,mode in cases:
        torch.manual_seed(20261129)
        q = torch.randn((bh,nq,d),device="cuda",dtype=torch.float16)
        k = torch.randn((bh,nk,d),device="cuda",dtype=torch.float16)
        v = torch.randn((bh,nk,64),device="cuda",dtype=torch.float16)
        a = torch.empty((bh,nq,64),device="cuda",dtype=torch.float16)
        b = torch.empty_like(a)
        fa,fb = lambda:base.call(q,k,v,a,mode), lambda:cand.call(q,k,v,b,mode)
        for _ in range(3): fa(); fb()
        torch.cuda.synchronize()
        pairs=[]
        for _ in range(3):
            ta1=timing(fa,repeats);tb1=timing(fb,repeats)
            tb2=timing(fb,repeats);ta2=timing(fa,repeats)
            pairs.append([ta1,tb1,tb2,ta2])
        err=(a.float()-b.float())
        maxabs=err.abs().max().item()
        snr=10*math.log10((a.float().square().mean().item()+1e-30)/(err.square().mean().item()+1e-30))
        v1=statistics.median([(x[0]+x[3])/2 for x in pairs])
        v2=statistics.median([(x[1]+x[2])/2 for x in pairs])
        row={"shape":[bh,nq,nk,d,64],"mode":mode,"v1_ms":v1,"v2_ms":v2,
             "speedup":v1/v2,"max_abs":maxabs,"snr_db":snr,"finite":bool(torch.isfinite(b).all()),
             "abba_ms":pairs}
        out.append(row); print(json.dumps(row),flush=True)
        assert row["finite"] and snr>=65
        del q,k,v,a,b,err
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variants",nargs="+",default=["u4","u8","u4_open","u8_open"])
    p.add_argument("--arches",default="gfx1030")
    p.add_argument("--repeats",type=int,default=15)
    p.add_argument("--existing",help="Benchmark one existing .so instead of creating variants")
    p.add_argument("--out",default="results/v2_attention_ablations.json")
    args=p.parse_args()
    source=(FLOOR/"hip/rdna2_seplab.hip").read_text()
    base=Lib(FLOOR/"hip/librdna2_seplab.so")
    report={"baseline":"09c0d28","baseline_source_sha256":hashlib.sha256(source.encode()).hexdigest(),"arches":args.arches,"variants":{}}
    for name in args.variants:
        if args.existing:
            path=Path(args.existing);res={}
        else:
            unroll=8 if "u8" in name else 4
            candidate=pope128_slab(source) if "slab" in name else source
            if "pt" in name: candidate=transpose_p(candidate)
            if "wide" in name: candidate=wide_lds(candidate)
            if "u0" not in name: candidate=candidate.replace("#pragma nounroll",f"#pragma unroll {unroll}")
            if "open" in name:
                candidate=candidate.replace("__builtin_amdgcn_sched_barrier(0);","// Allow the scheduler to pipeline independent LDS reads and dot products.")
            path,res=compile_variant(name,candidate,args.arches)
        if any(res.get(k,0) for k in ("scratch_max","vgpr_spill_max","sgpr_spill_max","warnings")) or res.get("lds_max",0)>32768:
            report["variants"][name]={"resources":res,"rejected":"resource gate"}
        else:
            report["variants"][name]={"resources":res,"cases":bench(base,Lib(path),args.repeats)}
        (ROOT/args.out).write_text(json.dumps(report,indent=2))
    print("Saved", ROOT/args.out,flush=True)
if __name__=="__main__": main()
