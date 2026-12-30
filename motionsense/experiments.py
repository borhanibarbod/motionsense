"""Finite, predefined candidate search. Test labels are used only after selection."""
import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits

from .data import LABELS, load_dataset, sha256, semantic_digest

SEED = 42


def candidates():
    def pipe(est, scaler="passthrough", pca="passthrough"):
        return Pipeline([("scale", scaler), ("reduce", pca), ("model", est)])

    return {
        "dummy": pipe(DummyClassifier(strategy="most_frequent")),
        "logistic": pipe(LogisticRegression(C=1, max_iter=3000, random_state=SEED), StandardScaler()),
        "linear_c01": pipe(LinearSVC(C=.1, dual=False, max_iter=8000, random_state=SEED), StandardScaler()),
        "linear_c1": pipe(LinearSVC(C=1, dual=False, max_iter=8000, random_state=SEED), StandardScaler()),
        "rbf_c10": pipe(SVC(C=10, gamma="scale"), MinMaxScaler()),
        "rbf_c1": pipe(SVC(C=1, gamma="scale"), MinMaxScaler()),
        "poly_original": pipe(OneVsRestClassifier(SVC(kernel="poly", C=1, gamma=.1, degree=3)), MinMaxScaler()),
        "poly_c01": pipe(OneVsRestClassifier(SVC(kernel="poly", C=.1, gamma=.1, degree=3)), MinMaxScaler()),
        "linear_pca95": pipe(LinearSVC(C=1, dual=False, max_iter=8000, random_state=SEED), StandardScaler(), PCA(.95, svd_solver="full")),
        "rbf_pca95": pipe(SVC(C=10, gamma="scale"), StandardScaler(), PCA(.95, svd_solver="full")),
        "linear_pca50": pipe(LinearSVC(C=1, dual=False, max_iter=8000, random_state=SEED), StandardScaler(), PCA(50, svd_solver="full")),
        "forest": pipe(RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=SEED, n_jobs=1)),
        "boosting": pipe(HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=SEED, early_stopping=False)),
    }


def splits(x, y, g, n, seed):
    result = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(x, y, g))
    for a, b in result:
        if set(g[a]) & set(g[b]) or set(y[a]) != set(LABELS) or set(y[b]) != set(LABELS):
            raise ValueError("Invalid group fold")
    return result


def compare(x, y, g, fold, jobs):
    rows = []
    for name, model in candidates().items():
        result = cross_validate(model, x, y, cv=fold, scoring={"f1":"f1_macro","accuracy":"accuracy"}, n_jobs=jobs, error_score="raise")
        rows.append({"candidate":name, "macro_f1": float(result["test_f1"].mean()), "f1_std": float(result["test_f1"].std()), "accuracy":float(result["test_accuracy"].mean()), "fold_macro_f1":result["test_f1"].tolist(), "mean_fit_seconds":float(result["fit_time"].mean())})
        print(name, round(rows[-1]["macro_f1"], 5), flush=True)
    return sorted(rows, key=lambda d: (-d["macro_f1"], d["candidate"]))


def metrics(y, p, groups):
    return {"accuracy":float(accuracy_score(y,p)), "macro_f1":float(f1_score(y,p,average="macro",labels=LABELS,zero_division=0)), "balanced_accuracy":float(balanced_accuracy_score(y,p)),
            "confusion_matrix":confusion_matrix(y,p,labels=LABELS).tolist(), "classification_report":classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0),
            "per_subject":[{"subject":int(i),"samples":int((groups==i).sum()),"accuracy":float(accuracy_score(y[groups==i],p[groups==i])),"macro_f1":float(f1_score(y[groups==i],p[groups==i],average="macro",labels=LABELS,zero_division=0))} for i in sorted(set(groups))]}


def run(data, output, jobs):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out/"models").mkdir(exist_ok=True)
    (out/"results").mkdir(exist_ok=True)
    train, test = load_dataset(data)
    (x,y,g,header),(xt,yt,gt,_) = train, test
    (out/"results/dataset_identity.json").write_text(json.dumps({"train":semantic_digest(train),"test":semantic_digest(test)},indent=2))
    nested = []
    predictions = np.empty(len(y), dtype=y.dtype)
    for i,(a,b) in enumerate(splits(x,y,g,3,SEED)):
        print(f"OUTER {i+1}/3",flush=True)
        ranking = compare(x[a],y[a],g[a],splits(x[a],y[a],g[a],3,SEED+i+1),jobs)
        name = ranking[0]["candidate"]
        p = clone(candidates()[name]).fit(x[a],y[a]).predict(x[b])
        predictions[b] = p
        nested.append({"outer_fold":i+1,"validation_subjects":sorted(set(g[b].tolist())),"training_subjects":sorted(set(g[a].tolist())),"winner":name,"outer_macro_f1":float(f1_score(y[b],p,average="macro")),"inner_ranking":ranking})
        (out/"results"/"nested_progress.json").write_text(json.dumps(nested,indent=2))
    print("FINAL DEVELOPMENT SEARCH",flush=True)
    development = compare(x,y,g,splits(x,y,g,5,SEED+100),jobs)
    winner = development[0]["candidate"]
    # Two artifacts chosen using training CV only: overall winner and best compressed candidate.
    compact = next(row["candidate"] for row in development if "_pca" in row["candidate"])
    selected = list(dict.fromkeys([winner,compact]))
    comparisons = {}
    for name in selected:
        model = clone(candidates()[name])
        start=time.perf_counter(); model.fit(x,y); fit_sec=time.perf_counter()-start
        artifact=out/"models"/f"{name}.joblib"
        joblib.dump(model, artifact, compress=3)
        p=model.predict(xt)
        for j in range(10): model.predict(x[j:j+1])
        durations=[]
        # Single-row prediction, fixed CPU thread configuration, including preprocessing.
        for j in range(200):
            start=time.perf_counter_ns();model.predict(x[j:j+1]);durations.append((time.perf_counter_ns()-start)/1e6)
        reduced=model.named_steps["reduce"]
        comparisons[name]={"test":metrics(yt,p,gt),"fit_seconds":fit_sec,"artifact_bytes":artifact.stat().st_size,"artifact_sha256":sha256(artifact),"features":561 if reduced=="passthrough" else int(reduced.n_components_),"explained_variance":None if reduced=="passthrough" else float(reduced.explained_variance_ratio_.sum()),"inference_ms":{"p50":float(np.percentile(durations,50)),"p95":float(np.percentile(durations,95)), "samples":200}}
        pd.DataFrame({"row_index":np.arange(len(yt)),"subject":gt,"actual":yt,"predicted":p}).to_csv(out/"results"/f"{name}_predictions.csv",index=False)
    report={"seed":SEED,"labels":LABELS,"dataset":{"train_sha256":sha256(Path(data)/"train.csv"),"test_sha256":sha256(Path(data)/"test.csv"),"train_rows":len(x),"test_rows":len(xt),"features":561,"train_subjects":21,"test_subjects":9},"runtime":{"python":platform.python_version(),"sklearn":sklearn.__version__,"platform":platform.platform(),"threads_per_fit":1},"protocol":{"outer_folds":3,"inner_folds":3,"final_development_folds":5,"metric":"macro_f1","historical_test_exposure":True,"tie_break":"candidate identifier (alphabetical)"},"nested":nested,"nested_oof":metrics(y,predictions,g),"development":development,"winner":winner,"best_compressed":compact,"selected_models":comparisons}
    (out/"results"/"evaluation.json").write_text(json.dumps(report,indent=2))
    (out/"results"/"feature_schema.json").write_text(json.dumps({"length":561,"features":[{"index":i,"id":f"f{i:03d}","name":n} for i,n in enumerate(header)]},indent=2))
    (out/"results"/"nested_progress.json").unlink()
    print("COMPLETE",winner,compact,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True)
    parser.add_argument("--output",default=".")
    parser.add_argument("--jobs",type=int,default=3)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data,args.output,args.jobs)
