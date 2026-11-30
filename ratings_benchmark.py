"""Patient-held-out diameter benchmark on public LIDC reader assessments."""
import argparse
import ast
import hashlib
import json
import platform
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

BOOK = "https://raw.githubusercontent.com/deep-learning-with-pytorch/dlwpt-code/d6c0210143daa133bbdeddaffc8993b1e17b5174/data/part2/luna/"
DEEP = "https://raw.githubusercontent.com/uci-cbcl/DeepLung/caa79ca248e0684bd2b2df844c868eb772cf5012/nodcls/data/"
FILES = {
    "annotations.csv": (BOOK + "annotations.csv", "5ac2d735e7717b0ad508f3c760817a5c1b2fba1dee3a37b2d1974b41c8d11747"),
    "ratings.csv": (BOOK + "annotations_with_malignancy.csv", "d29a49d0a72aecfacbcce91587691005f19dfb361708e72111e58d944f36ee2a"),
    "mapping.txt": (DEEP + "LIDC-IDRI-mappingLUNA16", "36243c9962a4bbe81fc860edf4e8385333071e4a69233a6591c4a5effdd3a42b"),
}
METRICS = ["auc", "average_precision", "brier", "accuracy", "sensitivity", "specificity", "brier_difference_vs_train_prevalence"]

def input_files(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = folder / name
        data = path.read_bytes() if path.exists() else urlopen(url, timeout=90).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Input checksum mismatch: {name}")
        if not path.exists():
            path.write_bytes(data)

def partition(patient):
    value = int.from_bytes(hashlib.sha256(("LIDC-size-v1|" + patient).encode()).digest()[:8], "big")
    return "test" if value % 5 == 0 else "train"

def prepare(folder):
    input_files(folder)
    reference = pd.read_csv(folder / "annotations.csv")
    ratings = pd.read_csv(folder / "ratings.csv")
    mapping = pd.read_csv(folder / "mapping.txt", sep=r"\s+")
    keys = ["seriesuid", "coordX", "coordY", "coordZ"]
    for frame in [reference, ratings]:
        frame[keys[1:]] = frame[keys[1:]].round(4)
    frame = reference.merge(ratings[keys + ["mal_details"]], how="outer", on=keys,
                            validate="one_to_one", indicator=True)
    if (frame._merge == "right_only").any():
        raise ValueError("Reader record could not be aligned to the reference")
    frame = frame.merge(mapping[["SeriesInstanceUID", "PatientID"]], left_on="seriesuid",
                        right_on="SeriesInstanceUID", how="left", validate="many_to_one")
    if frame.PatientID.isna().any() or (frame.diameter_mm <= 0).any():
        raise ValueError("Missing patient or invalid reference diameter")
    votes = frame.mal_details.fillna("[]").map(ast.literal_eval)
    if any(any(v not in (1, 2, 3, 4, 5) for v in vs) for vs in votes):
        raise ValueError("Invalid reader rating")
    frame["reader_count"] = votes.map(len)
    frame["median"] = [np.median(v) if 3 <= len(v) <= 4 else np.nan for v in votes]
    frame["split"] = frame.PatientID.map(partition)
    frame["strict"] = np.select([frame["median"] <= 2, frame["median"] >= 4], [0., 1.], default=np.nan)
    frame["inclusive"] = np.where(frame["median"].isna(), np.nan, (frame["median"] >= 3).astype(float))
    patient_rows = []
    for patient, group in frame.groupby("PatientID"):
        # Any high-rated reference lesion is sufficient. All lesions must be low to assign negative.
        labels = group.strict
        label = 1. if (labels == 1).any() else (0. if (labels == 0).all() else np.nan)
        patient_rows.append([patient, group.split.iloc[0], group.diameter_mm.max(), label])
    patients = pd.DataFrame(patient_rows, columns=["PatientID", "split", "diameter_mm", "strict"])
    return frame, patients

def statistics(y, p, prior):
    positive = y == 1
    classified = p >= .5
    both = positive.any() and (~positive).any()
    brier = np.mean((y-p)**2)
    return [roc_auc_score(y, p) if both else np.nan,
            average_precision_score(y, p) if positive.any() else np.nan,
            brier, np.mean(classified == positive),
            classified[positive].mean() if positive.any() else np.nan,
            (~classified[~positive]).mean() if (~positive).any() else np.nan,
            brier - np.mean((y-prior)**2)]

def calibration(y, p):
    z = logit(np.clip(p, 1e-8, 1-1e-8))
    intercept = brentq(lambda a: np.mean(expit(a+z)-y), -60, 60)
    # Joint intercept and slope. The intercept above is separately estimated with slope fixed to one.
    def loss(ab):
        eta = ab[0] + ab[1]*z
        return np.sum(np.logaddexp(0., eta) - y*eta)
    fit = minimize(loss, [0., 1.], method="BFGS", tol=1e-5)
    slope = float(fit.x[1]) if fit.success else None
    return float(intercept), slope

def benchmark(frame, endpoint, repeats, name):
    frame = frame.dropna(subset=[endpoint]).copy()
    train, test = (frame[frame.split == part].copy() for part in ("train","test"))
    if set(train.PatientID) & set(test.PatientID):
        raise ValueError("Overlapping patients")
    model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000)
    model.fit(np.log(train[["diameter_mm"]]), train[endpoint])
    p = model.predict_proba(np.log(test[["diameter_mm"]]))[:, 1]
    y, prior = test[endpoint].to_numpy(int), float(train[endpoint].mean())
    estimate = statistics(y,p,prior)
    codes = test.PatientID.factorize()[0]
    blocks = [np.flatnonzero(codes == i) for i in range(codes.max()+1)]
    rng = np.random.default_rng(20261130)
    compare = name == "strict_nodule"
    if compare:
        alternative = HistGradientBoostingClassifier(max_iter=60, learning_rate=.06, max_leaf_nodes=4,
            min_samples_leaf=20, l2_regularization=1., early_stopping=False, random_state=42)
        alternative.fit(np.log(train[["diameter_mm"]]), train[endpoint])
        alt = alternative.predict_proba(np.log(test[["diameter_mm"]]))[:, 1]
    paired = []
    draws = []
    for _ in range(repeats):
        chosen = rng.integers(len(blocks),size=len(blocks))
        idx = np.concatenate([blocks[i] for i in chosen])
        measured = statistics(y[idx],p[idx],prior)
        draws.append(measured)
        if compare:
            other = statistics(y[idx],alt[idx],prior)
            paired.append([other[j]-measured[j] for j in (0,2)])

    draws = np.asarray(draws)
    bounds = np.nanquantile(draws,[.025,.975],axis=0)
    scores = {m: dict(value=float(estimate[i]),low=float(bounds[0,i]),high=float(bounds[1,i]),
                      usable=int(np.isfinite(draws[:,i]).sum())) for i,m in enumerate(METRICS)}
    citl, slope = calibration(y, p)
    bins = pd.cut(p,np.linspace(0,1,6),include_lowest=True)
    grouped = pd.DataFrame({"bin":bins,"p":p,"y":y}).groupby("bin",observed=True)
    rel = grouped.agg(n=("y","size"),mean_score=("p","mean"),observed_fraction=("y","mean")).reset_index()
    rel["bin"] = rel.bin.astype(str)
    rel.insert(0,"analysis",name)
    summary = dict(train_n=len(train),train_positive=int(train[endpoint].sum()),
                   test_n=len(y),test_positive=int(y.sum()),test_patients=test.PatientID.nunique(),
                   train_patients=train.PatientID.nunique(), metrics=scores,
                   calibration_in_the_large=citl,calibration_slope=slope,
                   model_intercept=float(model.intercept_[0]),model_log_diameter=float(model.coef_[0,0]),
                   tp=int(((p>=.5)&(y==1)).sum()),tn=int(((p<.5)&(y==0)).sum()),
                   fp=int(((p>=.5)&(y==0)).sum()),fn=int(((p<.5)&(y==1)).sum()))
    if compare:
        other = statistics(y,alt,prior)
        pair_ci = np.nanquantile(paired,[.025,.975],axis=0)
        summary["boosting_comparison"] = {}
        for k,j in enumerate((0,2)):
            summary["boosting_comparison"][METRICS[j]] = {"alternative":other[j],
                "difference":other[j]-estimate[j], "low":pair_ci[0,k], "high":pair_ci[1,k]}
    return summary, rel

def plot_reliability(reliability, out):
    fig, ax = plt.subplots(figsize=(6.8,4.0),layout="constrained")
    for name, label, marker, color in [("strict_nodule","Nodule","o","#125c77"),("strict_patient","Patient","s","#a94b29")]:
        cells=reliability[reliability.analysis==name]
        ax.plot(cells.mean_score,cells.observed_fraction,marker=marker,label=label,color=color,linewidth=1.7)
    ax.plot([0,1],[0,1],ls="--",color="#666666",label="Perfect agreement",linewidth=1)
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="Mean predicted probability of high reader suspicion",
           ylabel="Observed fraction",xticks=np.arange(0,1.01,.2),yticks=np.arange(0,1.01,.2))
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(out,dpi=260)
    plt.close(fig)

def plot_ratings(frame, out):
    counts = frame["median"].dropna().value_counts().sort_index()
    colors = ["#307588" if x <= 2 else "#ad593a" if x >= 4 else "#9ca7ab" for x in counts.index]
    fig, ax = plt.subplots(figsize=(7.0,3.1),layout="constrained")
    bars = ax.bar([f"{x:g}" for x in counts.index],counts.values,color=colors,width=.72)
    ax.bar_label(bars,padding=3,fontsize=9)
    ax.set(xlabel="Median LIDC radiologist suspicion rating", ylabel="Reference nodules",ylim=(0,480))
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out,dpi=260)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--repeats",type=int,default=2000)
    args=parser.parse_args()
    if args.repeats<2:
        parser.error("At least two resamples required")
    args.out.mkdir(parents=True,exist_ok=True)
    f,patients=prepare(args.data)
    eligible=f.dropna(subset=["median"])
    flow=dict(reference=len(f),matched=int(f.mal_details.notna().sum()),unmatched=int(f.mal_details.isna().sum()),
              excess_readings=int((f.reader_count>4).sum()),eligible=len(eligible),
              series=f.seriesuid.nunique(),patients=f.PatientID.nunique(),
              medians={str(k):int(v) for k,v in eligible["median"].value_counts().sort_index().items()},
              unresolved_patients=int(patients.strict.isna().sum()))
    summary={"cohort":flow,"bootstrap_replicates":args.repeats,"python":platform.python_version()}
    reliability=[]
    for name, data, endpoint in [("strict_nodule",f,"strict"),("strict_patient",patients,"strict"),
                                 ("inclusive_nodule",f,"inclusive")]:
        summary[name], bins = benchmark(data,endpoint,args.repeats,name)
        reliability.append(bins)
    rel=pd.concat(reliability,ignore_index=True)
    rel.to_csv(args.out/"reliability.csv",index=False)
    plot_reliability(rel,args.out/"reliability.png")
    plot_ratings(f,args.out/"ratings.png")
    (args.out/"benchmark.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")

if __name__ == "__main__":
    main()
