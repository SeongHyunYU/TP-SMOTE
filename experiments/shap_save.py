"""
experiments/shap_save.py
Fig 4, 5 용 SHAP 값 저장. 최종 방법(TP-SMOTE = bs_final_noclip)만, 20 seeds x 5 folds.
SHAP 은 held-out 원본 샘플에서만 계산. 저장: case_shap (seed, case, feature), fold_imp (seed*fold, feature)
usage: PYTHONPATH=. python experiments/shap_save.py 20
"""
import sys, numpy as np, shap
from sklearn.model_selection import StratifiedKFold
from experiments.common import load, retype, augment, fit_predict

nseed = int(sys.argv[1]); M = 'bs_final_noclip'
X, y, names, ftm = load(); ftm = retype(names, ftm); n, p = X.shape
case_shap = np.zeros((nseed, n, p)); fold_imp = []
for s in range(nseed):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xa, ya = augment(M, X[tr], y[tr], ftm, s)
        _, model, sc = fit_predict(M, Xa, ya, X[te], s)
        sv = shap.TreeExplainer(model).shap_values(sc.transform(X[te]))
        sv = sv[1] if isinstance(sv, list) else sv
        case_shap[s][te] = sv; fold_imp.append(np.abs(sv).mean(0))
    print("seed", s, flush=True)
np.savez("results/shap_final_values.npz", case_shap=case_shap, fold_imp=np.array(fold_imp), X=X, y=y, names=np.array(names))
print("saved")
