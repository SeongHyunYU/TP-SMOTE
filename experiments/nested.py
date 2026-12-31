"""
experiments/nested.py
Nested CV 누수 감사. inner 3-fold 에서 하이퍼파라미터 선택 (16 config, 점수 = pooled inner PR-AUC).
protocol
  pre    : 기존 방식. outer train 전체를 먼저 증강한 뒤 inner split (합성 샘플이 inner train/val 양쪽에 존재)
  inner  : 올바른 방식. inner train 에서만 증강, inner val 은 원본 샘플만
methods : bs_v2, smotenc, classwt, noaug  (pre 는 증강 방법만 의미 있음)
usage: PYTHONPATH=. python experiments/nested.py 10
"""
import sys, time, itertools
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from experiments.common import load, retype, augment, fit_predict, pooled_metrics

GRID = [dict(n_estimators=a, max_depth=b, learning_rate=c, subsample=d)
        for a, b, c, d in itertools.product([100, 200], [2, 3], [0.05, 0.1], [0.7, 1.0])]

RUNS = [('bs_final_noclip', 'pre'), ('bs_final_noclip', 'inner'), ('smotenc', 'pre'), ('smotenc', 'inner'),
        ('classwt', 'inner'), ('noaug', 'inner')]


def inner_select(method, protocol, Xtr, ytr, ftm, seed):
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    scores = np.zeros(len(GRID))
    if protocol == 'pre':
        Xa, ya = augment(method, Xtr, ytr, ftm, seed)
        splits = [(Xa[a], ya[a], Xa[b], ya[b]) for a, b in inner.split(Xa, ya)]
    else:
        splits = []
        for a, b in inner.split(Xtr, ytr):
            Xa, ya = augment(method, Xtr[a], ytr[a], ftm, seed)
            splits.append((Xa, ya, Xtr[b], ytr[b]))
    for gi, gp in enumerate(GRID):
        ps, ts = [], []
        for Xa, ya, Xv, yv in splits:
            p, _, _ = fit_predict(method, Xa, ya, Xv, seed, gp)
            ps.append(p); ts.append(yv)
        scores[gi] = average_precision_score(np.concatenate(ts), np.concatenate(ps))
    best = int(np.argmax(scores))
    return GRID[best], float(scores[best])


if __name__ == "__main__":
    nseed = int(sys.argv[1])
    X, y, names, ftm = load()
    ftm = retype(names, ftm)
    n = len(y); rows = []; oof = {f"{m}|{pr}": np.zeros((nseed, n)) for m, pr in RUNS}
    t0 = time.time()
    for s in range(nseed):
        skf = StratifiedKFold(5, shuffle=True, random_state=s)
        inner_scores = {f"{m}|{pr}": [] for m, pr in RUNS}
        for tr, te in skf.split(X, y):
            for m, pr in RUNS:
                gp, sc = inner_select(m, pr, X[tr], y[tr], ftm, s)
                inner_scores[f"{m}|{pr}"].append(sc)
                Xa, ya = augment(m, X[tr], y[tr], ftm, s)
                p, _, _ = fit_predict(m, Xa, ya, X[te], s, gp)
                oof[f"{m}|{pr}"][s, te] = p
        for m, pr in RUNS:
            k = f"{m}|{pr}"
            r = pooled_metrics(y, oof[k][s]); r.update(seed=s, method=m, protocol=pr,
                                                      inner_PRAUC=float(np.mean(inner_scores[k])))
            rows.append(r)
        print(f"seed {s} done ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv("results/nested_results.csv", index=False)
    np.savez("results/nested_oof.npz", y=y, **oof)
    df = pd.DataFrame(rows)
    cols = ['inner_PRAUC', 'AUC', 'PRAUC', 'F1', 'Sens', 'Spec', 'Brier']
    g = df.groupby(['method', 'protocol'])[cols]
    print(pd.concat([g.mean().round(3), g.std().round(3).add_suffix('_sd')], axis=1).to_string())
