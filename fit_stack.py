"""Fit a stack and sigmoid calibrator using disjoint patient roles and frozen base scores."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, brier_score_loss, roc_auc_score

SCORES = ["rbf10","rbf20","poly15","xgb"]
ROLES = {"stack_fit","calibration","threshold","test"}

def fit_stack(rows, exposure):
    required={"patient_id","unit_id","role","y",*SCORES}
    if not required <= set(rows) or not {"patient_id","use"} <= set(exposure):
        raise ValueError("Missing prediction or base-exposure columns")
    if rows[list(required)].isna().any().any() or exposure[["patient_id","use"]].isna().any().any():
        raise ValueError("Missing values")
    if rows.unit_id.duplicated().any() or (rows.groupby("patient_id").role.nunique()>1).any():
        raise ValueError("An evaluation unit is duplicated or a patient crosses roles")
    if set(rows.role)!=ROLES or not len(exposure) or not set(rows.y.unique()) <= {0,1}:
        raise ValueError("Incomplete roles, empty exposure manifest or nonbinary label")
    if set(rows.patient_id)&set(exposure.patient_id):
        raise ValueError("Patient appears in base-model development and downstream assessment")
    if not np.isfinite(rows[SCORES].to_numpy(dtype=float)).all():
        raise ValueError("Invalid base score")
    stack,cal,tune,test=(rows[rows.role==s] for s in ("stack_fit","calibration","threshold","test"))
    if any(part.y.nunique()<2 for part in [stack,cal,tune,test]):
        raise ValueError("Both labels required in each role for this evaluator")
    meta=LogisticRegression(C=1,max_iter=1000).fit(stack[SCORES],stack.y)
    sigmoid=LogisticRegression(C=1e6,max_iter=1000).fit(meta.decision_function(cal[SCORES])[:,None],cal.y)
    def predict(part):
        return sigmoid.predict_proba(meta.decision_function(part[SCORES])[:,None])[:,1]
    precision,recall,thresholds=precision_recall_curve(tune.y,predict(tune))
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    threshold=float(thresholds[np.flatnonzero(f1==f1.max())[-1]])
    scores=predict(test)
    report={"locked_threshold":threshold,"n_test":len(test),"test_patients":test.patient_id.nunique(),
            "test_prevalence":float(test.y.mean()),"auc":float(roc_auc_score(test.y,scores)),
            "brier":float(brier_score_loss(test.y,scores)),"stack_weights":meta.coef_[0].tolist(),
            "stack_intercept":float(meta.intercept_[0]),"sigmoid_slope":float(sigmoid.coef_[0,0]),
            "sigmoid_intercept":float(sigmoid.intercept_[0])}
    return report,test[["patient_id","unit_id","y"]].assign(score=scores,prediction=(scores>=threshold).astype(int))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["rows","exposure","out"]:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    summary,predictions=fit_stack(pd.read_csv(args.rows,dtype={"patient_id":str,"unit_id":str}),
                                  pd.read_csv(args.exposure,dtype={"patient_id":str}))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"stack_metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    predictions.to_csv(args.out/"test_predictions.csv",index=False)
