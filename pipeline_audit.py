"""Audit recorded patient exposure and full-volume outputs before official scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

def load_csv(path, columns):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(columns) - set(df)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df = df.loc[:,columns].apply(lambda s:s.str.strip())
    if (df == "").any().any():
        raise ValueError(f"{path}: blank required field")
    return df

def audit(manifest, mapping):
    log = load_csv(manifest,["seriesuid","stage","role"])
    ids = load_csv(mapping,["seriesuid","patient_id"])
    if ids.seriesuid.duplicated().any() or log.duplicated().any():
        raise ValueError("Duplicate series in mapping or duplicate exposure record")
    allowed = {"train","validation","calibration","threshold","test"}
    required = {"segmentation","detection","classification"}
    if set(log.stage) != required or not set(log.role) <= allowed:
        raise ValueError("Unexpected or missing stage or role")
    data = log.merge(ids,on="seriesuid",how="left",validate="many_to_one")
    if data.patient_id.isna().any():
        raise ValueError("Unmapped series")
    tests = {}
    dev = {}
    for stage, group in data.groupby("stage"):
        tests[stage] = set(group.loc[group.role == "test","patient_id"])
        dev[stage] = set(group.loc[group.role != "test","patient_id"])
        if not tests[stage] or not (group.role == "train").any():
            raise ValueError(f"Incomplete training/test records for {stage}")
    final = tests["classification"]
    detail = {stage:len(final & ids) for stage,ids in dev.items()}
    shared_test = all(final == ids for ids in tests.values())
    return {"stage_development_intersections_with_final_test":detail,
            "identical_test_patient_sets":shared_test, "final_test_patients":len(final),
            "passed":shared_test and not any(detail.values())}

def froc_export(ledger,candidates,expected,out):
    scanned = load_csv(ledger,["seriesuid","status"])
    series = load_csv(expected,["seriesuid"])
    if (not len(series) or series.seriesuid.duplicated().any() or scanned.seriesuid.duplicated().any()
        or set(scanned.seriesuid) != set(series.seriesuid) or set(scanned.status) != {"complete"}):
        raise ValueError("Every expected series, including a zero-detection scan, requires one completed run")
    cols=["seriesuid","coordX","coordY","coordZ","probability"]
    proposals=load_csv(candidates,cols)
    if not set(proposals.seriesuid) <= set(series.seriesuid):
        raise ValueError("Candidates outside the evaluation set")
    numbers=proposals[cols[1:]].apply(pd.to_numeric,errors="raise")
    if not np.isfinite(numbers.to_numpy()).all():
        raise ValueError("Nonfinite coordinates or confidence")
    proposals[cols[1:]]=numbers
    if proposals.duplicated(cols[:-1]).any():
        raise ValueError("Duplicate candidate location; resolve duplicate handling before export")
    out.mkdir(parents=True,exist_ok=True)
    proposals.to_csv(out/"CADResults.csv",index=False)
    series.to_csv(out/"seriesuids.csv",index=False,header=False)
    return {"scans":len(series),"no_proposals":len(set(series.seriesuid)-set(proposals.seriesuid)),
            "candidates":len(proposals)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    split=sub.add_parser("split")
    split.add_argument("manifest")
    split.add_argument("mapping")
    froc=sub.add_parser("froc-inputs")
    for name in ("ledger","candidates","expected"):
        froc.add_argument(name)
    froc.add_argument("out",type=Path)
    args=p.parse_args()
    result = (audit(args.manifest,args.mapping) if args.command=="split" else
              froc_export(args.ledger,args.candidates,args.expected,args.out))
    print(json.dumps(result,indent=2))
    if not result.get("passed",True):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
