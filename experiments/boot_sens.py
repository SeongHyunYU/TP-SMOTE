"""
experiments/boot_sens.py
(1) 케이스 단위 paired bootstrap : bench3_oof.npz 의 seed 평균 OOF 확률 사용
(2) feature 시점 민감도 분석 : compliance / 마취시간 / reversal agent 제거
usage: PYTHONPATH=. python experiments/boot_sens.py
"""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from experiments.common import load, retype, augment, fit_predict, pooled_metrics

rng = np.random.RandomState(0)
d = np.load("results/bench3_oof.npz")
y = d['y']; prev = y.mean()
P = {k: d[k].mean(0) for k in d.files if k != 'y'}   # seed 평균 OOF 확률


def stats(p, idx):
    yy, pp = y[idx], p[idx]
    pred = (pp >= 0.5).astype(int)
    tp = ((yy == 1) & (pred == 1)).sum(); fn = ((yy == 1) & (pred == 0)).sum()
    tn = ((yy == 0) & (pred == 0)).sum(); fp = ((yy == 0) & (pred == 1)).sum()
    return dict(AUC=roc_auc_score(yy, pp), PRAUC=average_precision_score(yy, pp),
                F1=f1_score(yy, pred, zero_division=0), Sens=tp / max(tp + fn, 1), Spec=tn / max(tn + fp, 1))


B = 2000
boots = []
while len(boots) < B:
    idx = rng.randint(0, len(y), len(y))
    if y[idx].sum() >= 3:
        boots.append(idx)
methods = ['noaug', 'classwt', 'smotenc', 'smote', 'bs_old', 'bs_v2', 'bs_final', 'bs_final_noclip', 'lr']
S = {m: pd.DataFrame([stats(P[m], i) for i in boots]) for m in methods}

print("=== (1a) seed 평균 OOF 확률 기준 point estimate + case-level bootstrap 95% CI (B=2000) ===")
print(f"prevalence = {prev:.4f}   (PR-AUC 무정보 기준선)")
rows = []
for m in methods:
    r = {'method': m}
    full = stats(P[m], np.arange(len(y)))
    for k in ['AUC', 'PRAUC', 'F1', 'Sens', 'Spec']:
        lo, hi = np.percentile(S[m][k], [2.5, 97.5])
        r[k] = f"{full[k]:.3f} [{lo:.3f}, {hi:.3f}]"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== (1b) paired difference (bs_final_noclip - other), bootstrap 95% CI, P(diff>0) ===")
rows = []
for o in ['classwt', 'noaug', 'smotenc', 'smote', 'bs_old', 'bs_v2', 'bs_final', 'lr']:
    r = {'vs': o}
    for k in ['AUC', 'PRAUC', 'F1']:
        df = S['bs_final_noclip'][k] - S[o][k]
        lo, hi = np.percentile(df, [2.5, 97.5])
        r[k] = f"{df.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] P>0={np.mean(df > 0):.2f}"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

# 양성 케이스 단위 정보
print("\n=== (1c) 양성 15건 중 TP (threshold 0.5, seed 평균 확률) ===")
for m in methods:
    pred = P[m] >= 0.5
    print(f"  {m:15s} TP={int((pred & (y == 1)).sum())}/15  FP={int((pred & (y == 0)).sum())}/123")

# ---------------- (2) 시점 민감도 ----------------
print("\n=== (2) Feature 시점 민감도 (고정 GB, 10 seeds, pooled OOF) ===")
X, y2, names, ftm = load(); ftm = retype(names, ftm)
groups = {
    'full (30)': [],
    '- Compliance': ['Compliance (mL/cmH20/kg)'],
    '- 마취시간(min, min post induction)': ['min', 'min post induction'],
    '- 위 두 그룹 모두': ['Compliance (mL/cmH20/kg)', 'min', 'min post induction'],
}
rows = []
for gname, drop in groups.items():
    keep = [i for i, n in enumerate(names) if n not in drop]
    Xs = X[:, keep]; ft = {j: ftm[i] for j, i in enumerate(keep)}
    for m in ['classwt', 'bs_final_noclip']:
        res = []
        for s in range(10):
            oof = np.zeros(len(y2))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xs, y2):
                Xa, ya = augment(m, Xs[tr], y2[tr], ft, s)
                oof[te] = fit_predict(m, Xa, ya, Xs[te], s)[0]
            res.append(pooled_metrics(y2, oof))
        r = pd.DataFrame(res).mean()
        rows.append(dict(features=gname, method=m, n_feat=len(keep), AUC=round(r.AUC, 3), PRAUC=round(r.PRAUC, 3),
                         F1=round(r.F1, 3), Sens=round(r.Sens, 3), Spec=round(r.Spec, 3)))
sens = pd.DataFrame(rows)
print(sens.to_string(index=False))
sens.to_csv("results/timing_sensitivity.csv", index=False)
