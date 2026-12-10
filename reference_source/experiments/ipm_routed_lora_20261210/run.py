"""Run one fixed LoRA fit or score the verification windows using the archived protocol."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from routed_lora import load_update, routed_model, update_state

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"PLAN.json").read_text())
ARCHIVE = HERE.parent/P["parents_run"]
sys.path.insert(0,str(ARCHIVE))
from paths import PLAN as ORIGINAL, PLAN_PATH, INPUTS_PATH, RUNS, read, require, sha, write
from runtime import configure, rows_for, parent_path, DEVICE
from fit_adaptation import standard_epoch

OUT = HERE/"runs"


def bound(target, seed):
    require(sha(PLAN_PATH)==P["parents_plan_sha"] and sha(INPUTS_PATH)==P["inputs_sha"], "Archive changed")
    group = "sasrec-"+target
    lock = RUNS/group/"FREEZE.json"
    require(sha(lock)==P["original_freeze"][target], "Original validation freeze changed")
    parent, parent_sha = parent_path(group,seed)
    info = {"group":group,"seed":seed,"parent_sha":parent_sha,"plan_sha":sha(HERE/"PLAN.json"),
            "run_code":sha(Path(__file__)),"model_code":sha(HERE/"routed_lora.py")}
    return group,parent,info


def add(train, counts, seed, cutoff, parent):
    return routed_model(train.model_for("S4a", counts, seed, cutoff, parent), P).to(DEVICE)


def fit(target,seed):
    group,parent,binding = bound(target,seed)
    folder = OUT/target/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    receipt = folder/"FIT.json"
    if receipt.exists():
        old = read(receipt)
        require(old["binding"]==binding and sha(folder/"adapter.pt")==old["adapter_sha"],"Completed fit changed")
        return
    train,_ = configure(group)
    counts,rows,cutoff,_ = rows_for(group,"fit",{target})
    model = add(train,counts,seed,cutoff,parent)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=P["lr"],weight_decay=P["adamw_weight_decay"])
    chk = folder/"resume.pt"
    curve,best,first = [],None,1
    if chk.exists():
        state = torch.load(chk,map_location="cpu",weights_only=True)
        require(state["binding"]==binding,"resume identity changed")
        load_update(model,state["model"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        curve,best,first=state["curve"],state["best"],state["epoch"]+1
    for epoch in range(first,P["epochs"]+1):
        row=standard_epoch(train,group,seed,"S4a",rows["train"][target],model,opt,epoch,P["batch_size"],None)
        require(math.isfinite(row["loss"]) and row["steps"]==ORIGINAL["groups"][group]["steps"],"training count or loss")
        if epoch % P["validation_interval"]==0:
            scores,*_=train.evaluate(model,target,rows["validation"][target],DEVICE,P["batch_size"])
            metric=scores["long_known"]
            require(metric["n"]==ORIGINAL["data"][ORIGINAL["groups"][group]["source"]]["long_covered_validation"][target]
                    and math.isfinite(metric["ndcg10"]), "selection metric")
            row["selection_ndcg"]=metric["ndcg10"]
            if best is None or metric["ndcg10"]>best["score"]:
                best={"epoch":epoch,"score":metric["ndcg10"],"model":update_state(model)}
        curve.append(row)
        state=dict(binding=binding,epoch=epoch,curve=curve,best=best,model=update_state(model),opt=opt.state_dict(),
                   cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        train.atomic(chk,lambda f:torch.save(state,f))
        print(json.dumps(row),flush=True)
    dest=folder/"adapter.pt"
    train.atomic(dest,lambda f:torch.save(best["model"],f))
    require(dest.stat().st_size<1048576,"storage cap")
    write(receipt,dict(binding=binding,curve=curve,selected_epoch=best["epoch"],selection_ndcg=best["score"],
                       update_bytes=dest.stat().st_size,adapter_sha=sha(dest)))


def freeze(target):
    # Equivalent to the seven-candidate policy, extended with exactly one exact candidate.
    group="sasrec-"+target
    path=RUNS/group/"FREEZE.json"
    require(sha(path)==P["original_freeze"][target],"original lock")
    original=read(path)["decisions"]["50"]
    means=dict(original["validation_means"])
    receipts={}; entries=[]
    for seed in P["seeds"]:
        folder=OUT/target/str(seed); fit=read(folder/"FIT.json")
        val=read(folder/"validation.json")
        require(val["fit_sha"]==sha(folder/"FIT.json") and val["phase"]=="validation" and val["binding"]==fit["binding"],"validation receipt")
        receipts[str(seed)]={"fit":sha(folder/"FIT.json"),"validation":sha(folder/"validation.json")}
        require(sha(folder/"validation_rank.npy")==val["target_rank_sha"],"validation ranks changed")
        entries.append(fit)
    means["LoRA"]={"ndcg":float(np.mean([e["selection_ndcg"] for e in entries])),
                   "bytes":max(e["update_bytes"] for e in entries),"retained":{k:{"delta_hit":0,"deep":0} for k in means["S0"]["retained"]}}
    exact=set(ORIGINAL["exact_methods"]+["LoRA"]); t=ORIGINAL["thresholds"]
    ordered=sorted(means,key=lambda m:(-means[m]["ndcg"],means[m]["bytes"] if m in exact else float("inf"),m))
    decisions=dict(unrestricted=ordered[0],joint=next(m for m in ordered if all(v["delta_hit"]>=t["delta_hit"] and v["deep"]<=t["deep"] for v in means[m]["retained"].values())),
                   exact=next(m for m in ordered if m in exact),capped=next(m for m in ordered if m in exact and means[m]["bytes"]<=t["bytes"]))
    result=dict(target=target,source_freeze=sha(path),plan_sha=sha(HERE/"PLAN.json"),receipts=receipts,decisions=decisions,validation_means=means)
    dest=OUT/target/"FREEZE.json"
    if dest.exists():require(read(dest)==result,"existing decision changed")
    else:write(dest,result)


def score_phase(target,seed,phase):
    group,parent,binding=bound(target,seed)
    folder=OUT/target/str(seed); fp=folder/"FIT.json"; fit=read(fp); dest=folder/(phase+".json")
    require(fit["binding"]==binding and sha(folder/"adapter.pt")==fit["adapter_sha"],"adapter identity")
    lock=folder.parent/"FREEZE.json"
    rank_file=folder/(phase+"_rank.npy")
    if phase=="test":
        locked=read(lock)
        require(locked["plan_sha"]==binding["plan_sha"] and locked["receipts"][str(seed)]=={"fit":sha(fp),"validation":sha(folder/"validation.json")},"validation lock")
    if dest.exists() and rank_file.exists():
        old=read(dest);require(old["fit_sha"]==sha(fp) and old["binding"]==binding and old["lock_sha"]==(sha(lock) if phase=="test" else None),"existing score changed")
        require(old["target_rank_sha"]==sha(rank_file),"saved target ranks changed")
        return
    train,_=configure(group)
    counts,rows,cutoff,data_sha=rows_for(group,phase)
    model=add(train,counts,seed,cutoff,parent)
    load_update(model,torch.load(folder/"adapter.pt",map_location="cpu",weights_only=True))
    base=train.model_for("S0",counts,seed,cutoff).to(DEVICE)
    base.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True)["model"])
    orig_folder=RUNS/group/str(seed)/phase
    orig=read(orig_folder/"COMPLETE.json")
    require(orig["data_sha"]==data_sha and orig["plan_sha"]==P["parents_plan_sha"],"original score manifest")
    results={}
    for domain,cohort in rows[phase].items():
        non_target=domain!=target
        metrics,ranks,equal,top=train.evaluate(model,domain,cohort,DEVICE,P["eval_batch_size"],reference=base if non_target else None,save_top=non_target)
        if non_target:
            pred=orig["horizons"]["50"]["S0"]["domains"][domain]["prediction"]; path=orig_folder/pred["file"]
            require(sha(path)==pred["sha256"],"Base ranks changed")
            with np.load(path) as z:
                require(np.array_equal(top,z["top10"]) and np.array_equal(ranks,z["rank"]) and equal["max_abs"]==0 and equal["mismatch_rows"]==0,"non-target preservation")
        else:
            expected=ORIGINAL["data"][ORIGINAL["groups"][group]["source"]]["long_covered_"+phase][target]
            require(metrics["long_known"]["n"]==expected and math.isfinite(metrics["long_known"]["ndcg10"]),"held-out cohort or score")
            pred_path=rank_file
            def save_rank(path):
                with path.open("wb") as f:np.save(f,ranks,allow_pickle=False)
            train.atomic(pred_path,save_rank)
        results[domain]=dict(metrics=metrics,identity=equal,rows=len(ranks),ordered_lists_equal=True if non_target else None)
    write(dest,dict(binding=binding,phase=phase,fit_sha=sha(fp),lock_sha=sha(lock) if phase=="test" else None,
                    data_sha=data_sha,domains=results,target_rank_sha=sha(folder/(phase+"_rank.npy"))))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("phase",choices=["fit","validation","freeze","test"])
    ap.add_argument("target",choices=P["targets"]);ap.add_argument("seed",nargs="?",type=int,choices=P["seeds"])
    a=ap.parse_args()
    if a.phase=="freeze":freeze(a.target)
    elif a.phase=="fit":fit(a.target,a.seed)
    else:score_phase(a.target,a.seed,a.phase)
