import argparse
from pathlib import Path
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42

def run(output=None):
    wine = load_wine()
    X, y = wine.data, wine.target
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=.4, stratify=y, random_state=SEED)
    X_dev, X_test, y_dev, y_test = train_test_split(X_tmp, y_tmp, test_size=.5, stratify=y_tmp, random_state=SEED)
    out = []
    log = lambda s="": out.append(str(s))
    log("SHEET 5 - WINE DECISION TREE EXPERIMENT")
    log(f"Dataset: sklearn load_wine | samples={len(y)} | features={X.shape[1]} | classes={list(wine.target_names)}")
    log(f"Stratified split 60/20/20 (seed={SEED}): train={len(y_train)}, development={len(y_dev)}, test={len(y_test)}")
    log("\n1) Training-fold comparison: 5-fold stratified CV, macro F1")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for depth in [1,3,5]:
        scores = cross_val_score(DecisionTreeClassifier(max_depth=depth, random_state=SEED), X_train, y_train, cv=cv, scoring="f1_macro")
        log(f"depth={depth}: folds={np.round(scores,4).tolist()}, mean={scores.mean():.4f}")
    log("\n2) Shallow vs unrestricted tree")
    for label, model in [
        ("shallow depth=1", DecisionTreeClassifier(max_depth=1, random_state=SEED)),
        ("unrestricted", DecisionTreeClassifier(random_state=SEED))
    ]:
        model.fit(X_train,y_train)
        log(f"{label}: train_acc={accuracy_score(y_train,model.predict(X_train)):.4f}, dev_acc={accuracy_score(y_dev,model.predict(X_dev)):.4f}, train_macroF1={f1_score(y_train,model.predict(X_train),average='macro'):.4f}, dev_macroF1={f1_score(y_dev,model.predict(X_dev),average='macro'):.4f}")
    log("\n3) Development-fold grid search")
    grid = GridSearchCV(DecisionTreeClassifier(random_state=SEED),
        {"max_depth":[1,3,5,None], "min_samples_leaf":[1,2,4]},
        scoring="f1_macro", cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED))
    grid.fit(X_dev,y_dev)
    for p,m,s in zip(grid.cv_results_["params"],grid.cv_results_["mean_test_score"],grid.cv_results_["std_test_score"]):
        log(f"{p}: dev_cv_macroF1={m:.4f} +/- {s:.4f}")
    log(f"Selected tree: {grid.best_params_}; development CV macro F1={grid.best_score_:.4f}")
    X_fit=np.concatenate([X_train,X_dev]); y_fit=np.concatenate([y_train,y_dev])
    final=DecisionTreeClassifier(random_state=SEED,**grid.best_params_).fit(X_fit,y_fit)
    pred=final.predict(X_test)
    cm=confusion_matrix(y_test,pred,labels=[0,1,2])
    log("\n4) HELD-OUT TEST RESULT")
    log("Confusion matrix (rows=actual, columns=predicted; classes 0,1,2):")
    log(str(cm))
    log(f"Accuracy={accuracy_score(y_test,pred):.4f}; Macro F1={f1_score(y_test,pred,average='macro'):.4f}")
    log("Per-class precision / recall / F1:")
    log(classification_report(y_test,pred,target_names=wine.target_names,digits=4,zero_division=0))
    log("5) One class error")
    bad=np.flatnonzero(pred!=y_test)
    if len(bad):
        i=int(bad[0])
        log(f"Example test row {i}: actual {wine.target_names[y_test[i]]}, predicted {wine.target_names[pred[i]]}.")
        log("The tree's limited threshold-based splits can group samples with overlapping feature patterns into the same leaf.")
    else:
        log("No errors in this particular held-out split; inspect the confusion matrix for class-wise counts.")
    log("\n6) Separate numeric regression example")
    xr=np.array([[1],[2],[3],[4],[5],[6]],float); yr=np.array([3,5,7,9,11,13],float)
    reg=LinearRegression().fit(xr[:4],yr[:4]); actual=yr[4:]; estimate=reg.predict(xr[4:])
    log(f"Actual={actual.tolist()}, predicted={np.round(estimate,4).tolist()}")
    log(f"MAE={mean_absolute_error(actual,estimate):.4f}; RMSE={np.sqrt(mean_squared_error(actual,estimate)):.4f}; R2={r2_score(actual,estimate):.4f}")
    log("\nObservations: depth 1 may underfit; unrestricted trees can overfit. Macro F1 weights classes equally. The test set is held back until final evaluation.")
    result="\n".join(out)+"\n"
    print(result,end="")
    if output: Path(output).write_text(result,encoding="utf-8")
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="outputs/experiment_output.txt")
    run(ap.parse_args().output)
