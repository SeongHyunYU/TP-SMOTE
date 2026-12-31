"""results/drop_reversal.py : 길항제(Flumazenil, Naloxone) 제거 전/후, 전 방법 비교 (고정 GB, 30 seeds)"""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from experiments.common import load, augment, fit_predict, pooled_metrics

X, y, names, ftm = load(drop=[])   # keep all 32 variables here; the reversal agents are dropped below
drop = ['Flumazenil (ug/kg)', 'Naloxone (ug/kg)']
keep = [i for i, n in enumerate(names) if n not in drop]
Xr = X[:, keep]; ftr = {j: ftm[i] for j, i in enumerate(keep)}
METHODS = ['noaug', 'classwt', 'smote', 'smotenc', 'bs_v2', 'lr']
NS = 30
rows = []; oof = {}
for tag, (XX, ft) in {'full': (X, ftm), 'no_reversal': (Xr, ftr)}.items():
    for m in METHODS:
        O = np.zeros((NS, len(y)))
        for s in range(NS):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(XX, y):
                Xa, ya = augment(m, XX[tr], y[tr], ft, s)
                O[s, te] = fit_predict(m, Xa, ya, XX[te], s)[0]
            r = pooled_metrics(y, O[s]); r.update(set=tag, method=m, seed=s); rows.append(r)
        oof[(tag, m)] = O
df = pd.DataFrame(rows); df.to_csv("results/drop_reversal_results.csv", index=False)
cols = ['AUC', 'PRAUC', 'F1', 'Sens', 'Spec']
g = df.groupby(['method', 'set'])[cols].mean().round(3).unstack('set')
print("평균 (30 seeds)"); print(g.loc[METHODS].to_string())
print("\n제거 후 - 제거 전 (같은 seed끼리 paired 평균 ± sd, 승수)")
for m in METHODS:
    a = df[(df.method == m) & (df.set == 'no_reversal')].set_index('seed')
    b = df[(df.method == m) & (df.set == 'full')].set_index('seed')
    out = []
    for c in ['AUC', 'PRAUC', 'F1']:
        d = a[c] - b[c]; out.append(f"{c} {d.mean():+.3f}±{d.std():.3f} ({int((d>0).sum())}/30)")
    print(f"  {m:8s}", " | ".join(out))
# case-level bootstrap: v2 vs classwt without reversal
rng = np.random.RandomState(0)
from sklearn.metrics import roc_auc_score, average_precision_score
pv = oof[('no_reversal', 'bs_v2')].mean(0); pc = oof[('no_reversal', 'classwt')].mean(0); ps = oof[('no_reversal', 'smotenc')].mean(0)
res = {'classwt': [], 'smotenc': []}
while len(res['classwt']) < 2000:
    i = rng.randint(0, len(y), len(y))
    if y[i].sum() < 3: continue
    for k, q in [('classwt', pc), ('smotenc', ps)]:
        res[k].append((roc_auc_score(y[i], pv[i]) - roc_auc_score(y[i], q[i]), average_precision_score(y[i], pv[i]) - average_precision_score(y[i], q[i])))
print("\n길항제 제거 후, bs_v2 - 상대 (case-level bootstrap 95% CI)")
for k, v in res.items():
    v = np.array(v)
    for j, nm in enumerate(['AUC', 'PRAUC']):
        lo, hi = np.percentile(v[:, j], [2.5, 97.5]); print(f"  vs {k:8s} {nm}: {v[:, j].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
