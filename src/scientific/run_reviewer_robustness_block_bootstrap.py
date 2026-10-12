#!/usr/bin/env python3
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, math
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"artifacts/scientific/results/exhaustive_formula_search/exhaustive_20260728_053912/33_aligned_semantic_financial_final_evaluation"
PRED=SRC/"01_predictions/semantic_financial_overlay_predictions_2026_t1.csv.gz"
MAN=SRC/"00_manifest/semantic_financial_final_evaluation_manifest_t1.json"
STAT=SRC/"03_statistics/semantic_financial_statistics_2026_t1.json"
OUT=ROOT/"artifacts/scientific/results/reviewer_robustness/r3_recommendation_3_20261011"
TMP=OUT.parent/".r3_recommendation_3_20261011_stage"
ITER,SEED=10000,20260809
BLOCKS=(5,10,20)
TICKERS={"AAPL","MSFT","NVDA","AMZN","GOOGL","META","AVGO","TSLA","AMD","NFLX"}
EXPECTED={"baseline":np.array([282,356,326,326]),"K20_A70":np.array([257,381,273,379])}
METRICS=("accuracy","precision","recall","specificity","f1","balanced_accuracy")

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def q(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    return np.divide(a,b,out=np.zeros(np.broadcast_shapes(a.shape,b.shape)),where=b!=0)

def cm(y,p):
    y,p=np.asarray(y,int),np.asarray(p,int)
    return np.array([
        np.sum((y==0)&(p==0)),np.sum((y==0)&(p==1)),
        np.sum((y==1)&(p==0)),np.sum((y==1)&(p==1))
    ],dtype=np.int64)

def mets(c):
    c=np.asarray(c,float); tn,fp,fn,tp=(c[...,i] for i in range(4))
    acc=q(tp+tn,tn+fp+fn+tp); pre=q(tp,tp+fp); rec=q(tp,tp+fn); spe=q(tn,tn+fp)
    f1=q(2*pre*rec,pre+rec); ba=(rec+spe)/2
    return dict(accuracy=acc,precision=pre,recall=rec,specificity=spe,f1=f1,balanced_accuracy=ba)

def row(model,c):
    m=mets(c); tn,fp,fn,tp=map(int,c)
    return dict(scope="overlay_1290",model=model,rows=tn+fp+fn+tp,
                **{k:float(m[k]) for k in METRICS},tn=tn,fp=fp,fn=fn,tp=tp)

def positions(n,L):
    rng=np.random.default_rng(SEED); nb=math.ceil(n/L)
    starts=rng.integers(0,n-L+1,size=(ITER,nb))
    return (starts[:,:,None]+np.arange(L)).reshape(ITER,-1)[:,:n]

def main():
    print("="*92); print("R3-3 | POST-HOC ROBUSTNESS: DATE-BLOCK BOOTSTRAP + ALWAYS-UP"); print("="*92)
    for p in (PRED,MAN,STAT):
        if not p.exists(): raise FileNotFoundError(p)
    if OUT.exists(): raise RuntimeError(f"Refusing to overwrite existing output: {OUT}")
    if TMP.exists(): raise RuntimeError(f"Previous stage exists: {TMP}")
    TMP.mkdir(parents=True)

    man=json.loads(MAN.read_text()); stat=json.loads(STAT.read_text())
    d=pd.read_csv(PRED)
    need={"ticker","date","target_date","target","baseline_prediction","semantic_activated","overlay_prediction"}
    if need-set(d.columns): raise RuntimeError(f"Missing columns: {sorted(need-set(d.columns))}")
    d["date"]=pd.to_datetime(d["date"],errors="raise")
    d["target_date"]=pd.to_datetime(d["target_date"],errors="raise")
    for c in ("target","baseline_prediction","overlay_prediction"):
        if d[c].isna().any() or not set(d[c].astype(int).unique()).issubset({0,1}): raise RuntimeError(f"Invalid binary column: {c}")
        d[c]=d[c].astype(int)

    print("\n[1/5] Canonical panel checks")
    if len(d)!=1290 or d[["ticker","date"]].duplicated().any(): raise RuntimeError("1290-row unique ticker-date panel check failed")
    if set(d.ticker)!=TICKERS: raise RuntimeError("Ticker universe mismatch")
    if man.get("configuration")!="K20_A70" or int(man.get("baseline_2026_rows",-1))!=1290: raise RuntimeError("Canonical manifest mismatch")
    if man.get("2026_used_for_configuration_selection") is not False or man.get("baseline_modified") is not False: raise RuntimeError("Frozen-design manifest check failed")
    dates=sorted(d.date.unique())
    if len(dates)!=129 or not (d.groupby("date").size()==10).all(): raise RuntimeError("Expected 129 dates x 10 companies")
    if not (d.groupby("date").ticker.apply(lambda s:set(s))==TICKERS).all(): raise RuntimeError("Ticker set differs by date")
    if not (d.groupby("date").target_date.nunique()==1).all(): raise RuntimeError("reference_date -> target_date is not unique")
    print(f"OK: 1290 rows | 129 dates | 10 tickers | {dates[0].date()} -> {dates[-1].date()}")

    print("\n[2/5] Canonical metrics + simple reference")
    bc=cm(d.target,d.baseline_prediction); hc=cm(d.target,d.overlay_prediction)
    if not np.array_equal(bc,EXPECTED["baseline"]): raise RuntimeError(f"Baseline CM mismatch: {bc.tolist()}")
    if not np.array_equal(hc,EXPECTED["K20_A70"]): raise RuntimeError(f"K20_A70 CM mismatch: {hc.tolist()}")
    up,down=int((d.target==1).sum()),int((d.target==0).sum())
    if (up,down)!=(652,638): raise RuntimeError(f"Class counts mismatch: up={up}, non_up={down}")
    ac=np.array([0,down,0,up])
    point=pd.DataFrame([row("baseline",bc),row("K20_A70",hc),row("always_up",ac)])
    point.to_csv(TMP/"reference_metrics_full_overlay_t1.csv",index=False)
    point[["scope","model","rows","tn","fp","fn","tp"]].to_csv(TMP/"confusion_matrices_full_overlay_t1.csv",index=False)
    print("OK: baseline TN/FP/FN/TP=282/356/326/326")
    print("OK: K20_A70  TN/FP/FN/TP=257/381/273/379")
    print("OK: always-up TN/FP/FN/TP=0/638/0/652")

    print("\n[3/5] Date-level paired panel")
    bd=np.vstack([cm(g.target,g.baseline_prediction) for _,g in d.groupby("date",sort=True)])
    hd=np.vstack([cm(g.target,g.overlay_prediction) for _,g in d.groupby("date",sort=True)])
    if not np.array_equal(bd.sum(0),bc) or not np.array_equal(hd.sum(0),hc): raise RuntimeError("Daily aggregation mismatch")
    print("OK: every sampled date keeps all 10 companies and both predictions paired")

    print("\n[4/5] Moving-block bootstrap: 10,000 reps, seed 20260809")
    bp,hp=mets(bc),mets(hc); summary=[]; repframes=[]
    for L in BLOCKS:
        pos=positions(len(dates),L); br=mets(bd[pos].sum(1)); hr=mets(hd[pos].sum(1))
        rep={"block_size_sessions":np.full(ITER,L),"iteration":np.arange(1,ITER+1)}
        for metric in METRICS:
            delta=hr[metric]-br[metric]; lo,hi=np.quantile(delta,[.025,.975]); rep["delta_"+metric]=delta
            summary.append(dict(scope="overlay_1290",method="paired_non_circular_moving_block_bootstrap_by_trading_date",
                block_size_sessions=L,primary_block_size=L==5,iterations=ITER,seed=SEED,metric=metric,
                point_delta=float(hp[metric]-bp[metric]),bootstrap_mean_delta=float(delta.mean()),
                ci95_low=float(lo),ci95_high=float(hi),interval_includes_zero=bool(lo<=0<=hi)))
        repframes.append(pd.DataFrame(rep)); r=summary[-1]
        print(f"block={L:>2} | dBA={r['point_delta']:+.6f} | CI95=[{r['ci95_low']:+.6f},{r['ci95_high']:+.6f}] | zero={r['interval_includes_zero']}")

    s=pd.DataFrame(summary); s.to_csv(TMP/"block_bootstrap_delta_metrics_t1.csv",index=False)
    pd.concat(repframes,ignore_index=True).to_csv(TMP/"block_bootstrap_replicates_t1.csv.gz",index=False,compression="gzip")

    original=stat["bootstrap_delta_balanced_accuracy"]["overlay_1290"]
    comp=[dict(method="original_paired_individual_observation_bootstrap",block_size_sessions=np.nan,
               iterations=int(stat["bootstrap_delta_balanced_accuracy"]["iterations"]),seed=int(stat["bootstrap_delta_balanced_accuracy"]["seed"]),
               delta_balanced_accuracy=float(original["delta"]),ci95_low=float(original["ci95_low"]),ci95_high=float(original["ci95_high"]),
               interval_includes_zero=bool(float(original["ci95_low"])<=0<=float(original["ci95_high"])))]
    ba=s[s.metric=="balanced_accuracy"].sort_values("block_size_sessions")
    for _,r in ba.iterrows():
        comp.append(dict(method=r.method,block_size_sessions=int(r.block_size_sessions),iterations=int(r.iterations),seed=int(r.seed),
                         delta_balanced_accuracy=float(r.point_delta),ci95_low=float(r.ci95_low),ci95_high=float(r.ci95_high),
                         interval_includes_zero=bool(r.interval_includes_zero)))
    pd.DataFrame(comp).to_csv(TMP/"balanced_accuracy_robustness_comparison_t1.csv",index=False)

    print("\n[5/5] Manifest + human-readable summary")
    outman=dict(artifact="reviewer_3_recommendation_3_posthoc_robustness_t1",created_at_utc=datetime.now(timezone.utc).isoformat(),
        status="post_hoc_complementary_reviewer_requested",scientific_primary_configuration="K20_A70",
        baseline_frozen=True,hybrid_predictions_frozen=True,retraining_performed=False,configuration_selection_performed=False,
        source_predictions=str(PRED.relative_to(ROOT)),source_predictions_sha256=sha(PRED),
        panel=dict(rows=1290,trading_dates=129,companies=10,rows_per_date=10,date_start=str(dates[0].date()),date_end=str(dates[-1].date()),up_rows=up,non_up_rows=down),
        block_bootstrap=dict(method="paired_non_circular_moving_block_bootstrap_by_trading_date",iterations=ITER,seed=SEED,
            primary_block_size_sessions=5,sensitivity_block_sizes_sessions=[10,20],
            rationale="5 sessions approximates one trading week; 10 and 20 sessions are two- and four-week sensitivity checks.",
            all_companies_from_each_sampled_date_kept_together=True,baseline_and_hybrid_predictions_kept_paired=True,wraparound=False),
        simple_reference=dict(name="always_up",definition="predict class 1 (up) for every company-date",published_up_count=652,published_total=1290),
        original_observation_bootstrap_preserved=stat["bootstrap_delta_balanced_accuracy"])
    (TMP/"reviewer_robustness_manifest_t1.json").write_text(json.dumps(outman,indent=2),encoding="utf-8")

    p=point.set_index("model"); lines=["REVIEWER 3 - RECOMMENDATION 3 - POST-HOC ROBUSTNESS","",
        "Frozen full overlay: 1,290 company-date observations; 129 trading dates; 10 companies.",
        "No retraining, no reselection, no modification of baseline or K20_A70.","","POINT METRICS"]
    for model in ("baseline","K20_A70","always_up"):
        r=p.loc[model]; lines.append(f"{model}: accuracy={r.accuracy:.4%}; precision={r.precision:.4%}; recall={r.recall:.4%}; specificity={r.specificity:.4%}; F1={r.f1:.4%}; balanced_accuracy={r.balanced_accuracy:.4%}; TN={int(r.tn)} FP={int(r.fp)} FN={int(r.fn)} TP={int(r.tp)}")
    lines += ["","BALANCED ACCURACY UNCERTAINTY",
              f"Original observation bootstrap: dBA={float(original['delta']):+.4%}; CI95=[{float(original['ci95_low']):+.4%},{float(original['ci95_high']):+.4%}]"]
    for _,r in ba.iterrows(): lines.append(f"Moving block {int(r.block_size_sessions)} sessions: dBA={float(r.point_delta):+.4%}; CI95=[{float(r.ci95_low):+.4%},{float(r.ci95_high):+.4%}]; includes_zero={bool(r.interval_includes_zero)}")
    lines += ["","INTERPRETATION","Complementary post-hoc reviewer-requested robustness analysis; not a new confirmatory experiment.",
              "Purpose: test robustness under temporal/cross-sectional dependence, not search for significance."]
    (TMP/"reviewer_robustness_summary_t1.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    TMP.rename(OUT)
    print(f"OK output: {OUT}\n")
    print((OUT/"reviewer_robustness_summary_t1.txt").read_text())

if __name__=="__main__":
    main()
