#!/usr/bin/env python3
"""Bounded offline rocBLAS FFN tuning with beta0/beta1 ABBA validation.

All generated files remain inside this clone. The frozen CSV contains only
measured winners, with native TunableOp version validators. Production never tunes.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time

# Offline tuning explicitly selects rocBLAS before importing torch. Runtime
# verification must start with untouched flags so it tests the production loader.
if "--verify-table" not in sys.argv:
    for name,value in (("PYTORCH_TUNABLEOP_ROCBLAS_ENABLED","1"),
                       ("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED","0")):
        if os.environ.get(name) not in (None,value):
            raise RuntimeError(f"Offline tuning conflicts with explicit {name}")
        os.environ.setdefault(name,value)
import torch
import torch.cuda.tunable as tunable

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/"hip"/"build"/"v2_tuning"
DEST=ROOT/"hip"/"tuning"/"gfx1030_80cu.csv"
SHAPES=[(106826,256),(213652,256),(71362,256),(58776,384),(56880,384)]

def actual_tier():
    prop=torch.cuda.get_device_properties(torch.cuda.current_device())
    arch=str(getattr(prop,"gcnArchName","")).split(":")[0]
    raw=int(prop.multi_processor_count)
    physical=raw*2 if arch.startswith("gfx103") and raw<=48 else raw
    info={"name":prop.name,"arch":arch,"raw_mp":raw,"physical_cus":physical}
    if arch!="gfx1030" or physical!=80:
        raise RuntimeError(f"Offline table requires actual gfx1030/80CU: {info}")
    return info

def timed(fn,repeats):
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        y=fn()
    end.record();end.synchronize()
    return begin.elapsed_time(end)/repeats,y

def compare(x,w,base,beta,repeats):
    def fn():
        return torch.mm(x,w.t()) if beta==0 else torch.addmm(base,x,w.t(),beta=1.0,alpha=1.0)
    pairs=[]
    for _ in range(3):
        tunable.enable(False)
        a1,ref=timed(fn,repeats)
        tunable.enable(True)
        b1,out=timed(fn,repeats)
        b2,rep=timed(fn,repeats)
        tunable.enable(False)
        a2,ref2=timed(fn,repeats)
        pairs.append([a1,b1,b2,a2])
    err=out.float()-ref.float()
    rms_ref=ref.float().square().mean().item()
    mse=err.square().mean().item()
    snr=10*math.log10((rms_ref+1e-30)/(mse+1e-30))
    maxabs=err.abs().max().item()
    finite=bool(torch.isfinite(out).all())
    repeat_equal=bool(torch.equal(out,rep))
    defaults=[(r[0]+r[3])/2 for r in pairs]
    tuned=[(r[1]+r[2])/2 for r in pairs]
    ratios=[a/b for a,b in zip(defaults,tuned)]
    row={"beta":beta,"default_ms":statistics.median(defaults),
         "tuned_ms":statistics.median(tuned),"speedup":statistics.median(ratios),
         "min_paired_speedup":min(ratios),"snr_db":snr,"max_abs":maxabs,
         "raw_nonfinite":int((~torch.isfinite(out)).sum().item()),
         "repeat_equal":repeat_equal,"abba_ms":pairs}
    row["numeric_pass"]=finite and repeat_equal and snr>=65.0 and maxabs<=0.01
    return row

def write_csv(path,validators,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        for k,v in sorted(validators.items()):
            w.writerow(("Validator",k,v))
        for record in records:
            w.writerow(record)

def verify_runtime(repeats):
    """Fresh-process smoke of the production tier/validator gate and frozen CSV."""
    sys.path.insert(0,str(ROOT/"src"))
    from seplab_v2_transformer import maybe_enable_tunable
    info=actual_tier()
    library_keys=("PYTORCH_TUNABLEOP_ROCBLAS_ENABLED","PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED")
    requested_library_flags={name:os.environ.get(name) for name in library_keys}
    tier={"tier":"flagship_80cu","gcn_arch":info["arch"],"physical_cus":info["physical_cus"]}
    with DEST.open(newline="") as f:
        rows=list(csv.reader(f))
    expected=[r for r in rows if r and r[0]!="Validator"]
    if not expected:
        raise RuntimeError("No measured table entries to validate")
    fake_root=BUILD/"validator_guard"
    fake_table=fake_root/"hip"/"tuning"/DEST.name
    fake_table.parent.mkdir(parents=True,exist_ok=True)
    wrong=[r[:] for r in rows]
    for r in wrong:
        if r[:2]==["Validator","PT_VERSION"]:
            r[2]="deliberate-incompatible-version-for-negative-test"
    with fake_table.open("w",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(wrong)
    invalid_version_rejected=not maybe_enable_tunable(tier,fake_root)
    fake_tier=dict(tier,tier="universal_gfx103x",physical_cus=40,effective_tier="flagship_80cu")
    tier_override_rejected=not maybe_enable_tunable(fake_tier,ROOT)
    forced_record_prior=os.environ.get("PYTORCH_TUNABLEOP_RECORD_UNTUNED")
    os.environ["PYTORCH_TUNABLEOP_RECORD_UNTUNED"]="1"
    forced_record_rejected=not maybe_enable_tunable(tier,ROOT)
    if forced_record_prior is None:
        os.environ.pop("PYTORCH_TUNABLEOP_RECORD_UNTUNED")
    else:
        os.environ["PYTORCH_TUNABLEOP_RECORD_UNTUNED"]=forced_record_prior
    library_override_rejected={}
    for name,bad_value in (("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED","1"),
                           ("PYTORCH_TUNABLEOP_ROCBLAS_ENABLED","0")):
        prior=os.environ.get(name)
        os.environ[name]=bad_value
        library_override_rejected[name]=not maybe_enable_tunable(tier,ROOT)
        assert os.environ[name]==bad_value
        if prior is None:
            os.environ.pop(name)
        else:
            os.environ[name]=prior
    enabled=maybe_enable_tunable(tier,ROOT)
    assert all(library_override_rejected.values())
    assert invalid_version_rejected and tier_override_rejected and forced_record_rejected
    assert enabled and not tunable.tuning_is_enabled() and not tunable.record_untuned_is_enabled()
    loaded=[list(r) for r in tunable.get_results()]
    assert {tuple(r[:3]) for r in loaded}=={tuple(r[:3]) for r in expected}
    batched=[]
    for dtype in (torch.float32,torch.float16):
        torch.manual_seed(20261129)
        x=torch.randn((1723,32,16),device="cuda",dtype=dtype).permute(1,0,2)
        w=torch.randn((32,16,256),device="cuda",dtype=dtype)*0.1
        bias=torch.randn((32,1,256),device="cuda",dtype=dtype)*0.1
        tunable.enable(False)
        ref=torch.baddbmm(bias,x,w)
        tunable.enable(True)
        out=torch.baddbmm(bias,x,w)
        repeat=torch.baddbmm(bias,x,w)
        torch.cuda.synchronize()
        check={"dtype":str(dtype),"shape":[32,1723,16,256],
               "max_abs":float((out-ref).abs().max().item()),
               "finite":bool(torch.isfinite(out).all()),"repeat_equal":bool(torch.equal(out,repeat))}
        assert check["finite"] and check["repeat_equal"] and check["max_abs"]==0.0
        batched.append(check)
        del x,w,bias,ref,out,repeat
    results=[]
    for entry in expected:
        # Native GEMM signature stores column-major n,m,k after tn.
        _,n,m,k,_,_lda,_ldb,_ldc=entry[1].split("_")
        m,n,k=int(m),int(n),int(k)
        torch.manual_seed(20261129+m+k)
        x=torch.randn((m,k),device="cuda",dtype=torch.float16)*0.5
        w=torch.randn((n,k),device="cuda",dtype=torch.float16)/math.sqrt(k)
        base=torch.randn((m,n),device="cuda",dtype=torch.float16)*0.25
        for _ in range(3):
            torch.mm(x,w.t())
        beta_rows=[compare(x,w,base,beta,repeats) for beta in (0,1)]
        assert all(r["numeric_pass"] for r in beta_rows)
        results.append({"record":entry,"measurements":beta_rows})
        del x,w,base
        torch.cuda.empty_cache()
    report={"enabled":enabled,"loaded_records":len(loaded),"invalid_version_rejected":invalid_version_rejected,
            "tier_override_rejected":tier_override_rejected,"forced_record_rejected":forced_record_rejected,
            "online_tuning":tunable.tuning_is_enabled(),"record_untuned":tunable.record_untuned_is_enabled(),
            "automatic_io_filename":tunable.get_filename(),
            "requested_library_flags":requested_library_flags,
            "effective_library_flags":{name:os.environ.get(name) for name in library_keys},
            "library_override_rejected":library_override_rejected,
            "untuned_baddbmm_checks":batched,"checks":results}
    tunable.enable(False)
    (ROOT/"results"/"v2_tunable_runtime_check.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--verify-table",action="store_true")
    p.add_argument("--max-iterations",type=int,default=5)
    p.add_argument("--max-duration-ms",type=int,default=10)
    p.add_argument("--shape-limit",type=int,default=len(SHAPES))
    p.add_argument("--report",default="results/v2_tunable_ffn.json")
    args=p.parse_args()
    if args.verify_table:
        verify_runtime(args.repeats)
        return
    if not (1<=args.max_iterations<=10 and 1<=args.max_duration_ms<=30):
        raise ValueError("Bounded offline budget exceeded")
    for name in ("PYTORCH_TUNABLEOP_ENABLED","PYTORCH_TUNABLEOP_TUNING",
                 "PYTORCH_TUNABLEOP_RECORD_UNTUNED","PYTORCH_TUNABLEOP_FILENAME"):
        if name in os.environ:
            raise RuntimeError(f"Unset process override {name} before offline ABBA tuning")
    BUILD.mkdir(parents=True,exist_ok=True)
    raw=BUILD/f"all_solutions_{os.getpid()}_{time.time_ns()}.csv"
    tunable.set_filename(str(raw),False)
    tunable.record_untuned_enable(False)
    tunable.set_max_tuning_iterations(args.max_iterations)
    tunable.set_max_tuning_duration(args.max_duration_ms)
    if (tunable.get_max_tuning_iterations()!=args.max_iterations
            or tunable.get_max_tuning_duration()!=args.max_duration_ms):
        raise RuntimeError("TunableOp environment overrides the bounded tuning budget")
    tunable.set_numerical_check_tolerances(True,atol=0.003,rtol=0.003)
    tunable.set_rotating_buffer_size(0)
    tunable.tuning_enable(False)
    tunable.enable(False)
    info=actual_tier()
    validators=dict(tunable.get_validators())
    report={"hardware":info,"validators":validators,"torch":torch.__version__,
            "torch_tunable_source_sha256":hashlib.sha256(Path(tunable.__file__).read_bytes()).hexdigest(),
            "max_iterations_per_solution":args.max_iterations,
            "max_duration_ms_per_solution":args.max_duration_ms,
            "native_preliminary_profile_iterations":[3,10],
            "budget_note":"5/10ms limits the final profile; installed TunableOp also runs native 3- then 10-iteration screening",
            "numeric_check_atol":0.003,"numeric_check_rtol":0.003,
            "signature_includes_alpha_beta":False,
            "installed_signature_source":"ATen/cuda/tunable/GemmCommon.h",
            "cases":[],"accepted_records":[]}
    accepted={}
    for m,d in SHAPES[:args.shape_limit]:
        for stage,k,n,primary_beta in [("ff1",d,4*d,0),("ff2",4*d,d,1)]:
            torch.manual_seed(20261129+m+k)
            x=(torch.randn((m,k),device="cuda",dtype=torch.float16)*0.5)
            w=(torch.randn((n,k),device="cuda",dtype=torch.float16)/math.sqrt(k))
            base=(torch.randn((m,n),device="cuda",dtype=torch.float16)*0.25)
            before={tuple(r[:2]) for r in tunable.get_results()}
            tunable.enable(False)
            for _ in range(3):
                torch.mm(x,w.t()) if primary_beta==0 else torch.addmm(base,x,w.t())
            torch.cuda.synchronize()
            tunable.enable(True);tunable.tuning_enable(True)
            t0=time.perf_counter()
            torch.mm(x,w.t()) if primary_beta==0 else torch.addmm(base,x,w.t())
            torch.cuda.synchronize()
            tune_sec=time.perf_counter()-t0
            tunable.tuning_enable(False)
            records=[list(r) for r in tunable.get_results() if tuple(r[:2]) not in before]
            beta_rows=[compare(x,w,base,beta,args.repeats) for beta in (0,1)]
            after={tuple(r[:2]) for r in tunable.get_results()}
            new_keys=after-before
            # Beta does not appear in the installed GEMM key. Both modes must
            # use the one new measured record and improve in every paired trial.
            stable=(len(records)==1 and len(new_keys)==1
                    and records[0][2].startswith("Gemm_Rocblas_")
                    and all(r["numeric_pass"] and r["min_paired_speedup"]>=1.01
                            and r["speedup"]>=1.03 for r in beta_rows))
            row={"stage":stage,"M":m,"K":k,"N":n,"primary_beta":primary_beta,
                 "offline_tune_sec":tune_sec,"records":records,
                 "same_signature_for_both_beta":len(new_keys)==1,
                 "measurements":beta_rows,"accepted":stable}
            report["cases"].append(row)
            if stable:
                accepted[tuple(records[0][:2])]=records[0]
            report["accepted_records"]=list(accepted.values())
            (ROOT/args.report).write_text(json.dumps(report,indent=2))
            write_csv(DEST,validators,list(accepted.values()))
            print(json.dumps(row),flush=True)
            del x,w,base
            torch.cuda.empty_cache()
    tunable.enable(False);tunable.tuning_enable(False)
    print(json.dumps({"saved_table":str(DEST),"accepted_records":len(accepted),
                      "report":str(ROOT/args.report)}),flush=True)

if __name__=="__main__":
    with torch.inference_mode():
        main()
