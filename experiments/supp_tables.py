"""results/supp_tables.py  Generates LaTeX table bodies for Supplementary Tables S1-S6 from the result files.
usage: PYTHONPATH=. python experiments/supp_tables.py   (writes supp_tables/*.tex)"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import os
OUT = "supp_tables/"; os.makedirs(OUT, exist_ok=True)
NAME = {'noaug': 'No augmentation', 'classwt': 'Class weighting', 'smote': 'SMOTE', 'smotenc': 'SMOTE-NC', 'borderline': 'Borderline-SMOTE',
        'adasyn': 'ADASYN', 'lr': 'Logistic regression', 'bs_final_noclip': 'TP-SMOTE (proposed)', 'bs_final': 'TP-SMOTE with clipping'}
ORDER = ['noaug', 'classwt', 'smote', 'smotenc', 'borderline', 'adasyn', 'lr', 'bs_final_noclip']
def w(name, s): open(OUT + name, "w").write(s)
def f(x, d=3): return f"{x:.{d}f}"
def sg(x, d=3): return f"{x:+.{d}f}".replace("-", "$-$")
def ng(x, d=2): return f"{x:.{d}f}".replace("-", "$-$")
def bold(s, b): return r"\textbf{" + s + "}" if b else s

# ---- S1
d = pd.read_csv("results/bench3_results.csv"); g = d.groupby('method'); mu, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
rows = []
for m in ORDER:
    b = m == 'bs_final_noclip'
    cells = [NAME[m]] + [bold(f"{mu.loc[m,k]:.3f} ({sd.loc[m,k]:.3f})", b) for k in ['AUC', 'PRAUC', 'F1', 'Sens', 'Spec', 'Brier']] + [bold(ng(mu.loc[m,'CalSlope']), b), bold(ng(mu.loc[m,'CalInt']), b)]
    rows.append(" & ".join(cells) + r" \\")
w("s1.tex", "\n".join(rows))

# ---- S2 case-level bootstrap
o = np.load("results/bench3_oof.npz"); y = o['y']; P = {k: o[k].mean(0) for k in o.files if k != 'y'}
rng = np.random.RandomState(0); boots = []
while len(boots) < 2000:
    i = rng.randint(0, len(y), len(y))
    if y[i].sum() >= 3: boots.append(i)
def st(p, i): return roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i]), f1_score(y[i], (p[i] >= .5).astype(int), zero_division=0)
S = {m: np.array([st(P[m], i) for i in boots]) for m in ORDER}; full = {m: st(P[m], np.arange(len(y))) for m in ORDER}
rows = []
for m in ORDER:
    b = m == 'bs_final_noclip'; cells = [NAME[m]]
    for k in range(2):
        lo, hi = np.percentile(S[m][:, k], [2.5, 97.5]); cells.append(bold(f"{full[m][k]:.3f} ({lo:.3f} to {hi:.3f})", b))
    for k in range(2):
        if b: cells.append("--"); continue
        dd = S['bs_final_noclip'][:, k] - S[m][:, k]; lo, hi = np.percentile(dd, [2.5, 97.5])
        cells.append(f"{sg(dd.mean())} ({sg(lo)} to {sg(hi)})" + (r"$^{*}$" if lo > 0 or hi < 0 else ""))
    rows.append(" & ".join(cells) + r" \\")
w("s2.tex", "\n".join(rows))
print("S2 check TP:", full['bs_final_noclip'], np.percentile(S['bs_final_noclip'][:, 0], [2.5, 97.5]))

# ---- S3 validity
v = pd.read_csv("results/bench3_validity.csv", index_col=0)
pf = d.groupby('method')[['AUC', 'PRAUC']].mean()
rows = []
for m, lab in [('smote', 'SMOTE'), ('borderline', 'Borderline-SMOTE'), ('adasyn', 'ADASYN'), ('smotenc', 'SMOTE-NC'), ('bs_final', 'TP-SMOTE with clipping'), ('bs_final_noclip', 'TP-SMOTE (proposed, no clipping)')]:
    b = m == 'bs_final_noclip'
    cells = [lab] + [bold(f"{100*v.loc[m,c]:.1f}", b) for c in ['position_invalid', 'binary_unobserved', 'ordinal_unobserved', 'BCS_unobserved']] + [bold(f"{pf.loc[m,'AUC']:.3f}", b), bold(f"{pf.loc[m,'PRAUC']:.3f}", b)]
    rows.append(" & ".join(cells) + r" \\")
w("s3.tex", "\n".join(rows))

# ---- S4 nested
n = pd.read_csv("results/nested_results.csv"); ns = sorted(n.seed.unique()); print("nested seeds", ns)
fx = d[d.seed.isin(ns)].groupby('method')[['AUC', 'PRAUC', 'F1', 'Sens', 'Spec', 'Brier']].mean()
rows = []
def row(lab, r, inner=None):
    return " & ".join([lab, inner if inner is not None else "--"] + [f"{r[k]:.3f}" for k in ['AUC', 'PRAUC', 'F1', 'Sens', 'Spec']]) + r" \\"
for m in ['bs_final_noclip', 'smotenc', 'classwt', 'noaug']:
    rows.append(row(NAME[m] + ", fixed", fx.loc[m]))
    for pr, lab in [('inner', 'tuned, augmentation inside inner folds'), ('pre', 'tuned, augmentation before inner split')]:
        q = n[(n.method == m) & (n.protocol == pr)]
        if len(q): rows.append(row(NAME[m] + ", " + lab, q.mean(numeric_only=True), f"{q.inner_PRAUC.mean():.3f}"))
    rows.append(r"\midrule")
w("s4.tex", "\n".join(rows[:-1]))

# ---- S5 timing
t = pd.read_csv("results/timing_sensitivity.csv")
lab = {'full (30)': 'All 30 input columns', '- Compliance': 'Without dynamic compliance', '- 위 두 그룹 모두': 'Without compliance, anesthesia duration, and time post induction'}
rows = []
for fs in t.features.unique():
    name = lab.get(fs, 'Without anesthesia duration and time post induction' if '마취시간' in fs else fs)
    for m in ['bs_final_noclip', 'classwt']:
        r = t[(t.features == fs) & (t.method == m)].iloc[0]
        rows.append(" & ".join([name if m == 'bs_final_noclip' else "", NAME[m], str(int(r.n_feat))] + [f"{r[k]:.3f}" for k in ['AUC', 'PRAUC', 'F1', 'Sens', 'Spec']]) + r" \\")
w("s5.tex", "\n".join(rows))

# ---- S6 SHAP by method (see results/shap_importance_by_method.csv from shap_rev.py)
print("done")
