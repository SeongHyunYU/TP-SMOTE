"""
experiments/shap_rev.py
SHAP 재분석: 증강 유무/방법별 비교, top-k 빈도, 방법 간 순위 일치, compliance 임계값 bootstrap 불확실성.
SHAP 은 held-out 원본 샘플에서만 계산. 고정 GB, 20 seeds x 5 folds.
usage: PYTHONPATH=. python experiments/shap_rev.py 20
"""
import sys
import numpy as np, pandas as pd, shap
from scipy.stats import kendalltau
from sklearn.model_selection import StratifiedKFold
from experiments.common import load, retype, augment, fit_predict

nseed = int(sys.argv[1])
X, y, names, ftm = load()
ftm = retype(names, ftm)
n, p = X.shape
METHODS = ['noaug', 'classwt', 'smotenc', 'bs_final_noclip']
imp = {m: np.zeros((nseed, p)) for m in METHODS}        # seed 별 mean|SHAP|
fold_imp = {m: [] for m in METHODS}                      # (seed,fold) 별 mean|SHAP|
case_shap = {m: np.zeros((nseed, n, p)) for m in METHODS}

for s in range(nseed):
    accum = {m: np.zeros((n, p)) for m in METHODS}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        for m in METHODS:
            Xa, ya = augment(m, X[tr], y[tr], ftm, s)
            _, model, sc = fit_predict(m, Xa, ya, X[te], s)
            sv = shap.TreeExplainer(model).shap_values(sc.transform(X[te]))
            sv = sv[1] if isinstance(sv, list) else sv
            accum[m][te] = sv
            fold_imp[m].append(np.abs(sv).mean(0))
    for m in METHODS:
        imp[m][s] = np.abs(accum[m]).mean(0)
        case_shap[m][s] = accum[m]
    print("seed", s, flush=True)

names = np.array(names)
print("\n=== (a) 방법별 mean|SHAP| 상위 8 (20 seeds 평균) ===")
tab = pd.DataFrame({m: imp[m].mean(0) for m in METHODS}, index=names)
for m in METHODS:
    print(f"\n[{m}]"); print(tab[m].sort_values(ascending=False).head(8).round(3).to_string())
tab.to_csv("results/shap_importance_by_method.csv")

print("\n=== (b) top-5 포함 빈도 (seed x fold 100회 중 %) ===")
fr = {}
for m in METHODS:
    c = np.zeros(p)
    for v in fold_imp[m]:
        c[np.argsort(-v)[:5]] += 1
    fr[m] = 100 * c / len(fold_imp[m])
fr = pd.DataFrame(fr, index=names)
fr['max'] = fr.max(1)
print(fr.sort_values('max', ascending=False).head(10).round(0).drop(columns='max').to_string())

print("\n=== (c) 순위 일치 Kendall tau (seed 별 전체 중요도 비교, 20 seeds mean ± sd) ===")
def tau_between(a, b):
    return np.array([kendalltau(imp[a][s], imp[b][s])[0] for s in range(nseed)])
for a, b in [('bs_final_noclip', 'noaug'), ('bs_final_noclip', 'classwt'), ('bs_final_noclip', 'smotenc'), ('classwt', 'noaug')]:
    t = tau_between(a, b); print(f"  {a:8s} vs {b:8s}: tau = {t.mean():.3f} ± {t.std():.3f}")
for m in METHODS:
    ts = [kendalltau(imp[m][i], imp[m][j])[0] for i in range(nseed) for j in range(i + 1, nseed)]
    print(f"  within-method seed-to-seed [{m:8s}]: tau = {np.mean(ts):.3f} ± {np.std(ts):.3f}  (non-independent pairs, 기술통계로만 사용)")
for k in [3, 5, 10]:
    jac = []
    for s in range(nseed):
        A = set(np.argsort(-imp['bs_final_noclip'][s])[:k]); Bq = set(np.argsort(-imp['noaug'][s])[:k])
        jac.append(len(A & Bq) / len(A | Bq))
    print(f"  top-{k} Jaccard (bs_v2 vs noaug): {np.mean(jac):.3f} ± {np.std(jac):.3f}")

print("\n=== (d) compliance 임계값 불확실성 (bs_v2, seed 평균 case-level SHAP) ===")
ci = list(names).index('Compliance (mL/cmH20/kg)')
rng = np.random.RandomState(0)
for m in ['bs_final_noclip', 'noaug']:
    sv = case_shap[m].mean(0)[:, ci]; xv = X[:, ci]
    def crossing(idx, w=15):
        o = np.argsort(xv[idx]); xs = xv[idx][o]; ss = sv[idx][o]
        if len(xs) < w: return np.nan
        ma = np.convolve(ss, np.ones(w) / w, mode='valid'); xm = np.convolve(xs, np.ones(w) / w, mode='valid')
        pos = np.where(ma > 0)[0]
        if len(pos) == 0: return np.nan
        i = pos[0]
        nxt = np.where(ma[i:] <= 0)[0]
        if len(nxt) == 0: return np.nan
        j = i + nxt[0]
        return float(np.interp(0, [ma[j], ma[j - 1]], [xm[j], xm[j - 1]])) if j > 0 else np.nan
    est = crossing(np.arange(n))
    bs = np.array([crossing(rng.randint(0, n, n)) for _ in range(2000)])
    ok = bs[~np.isnan(bs)]
    print(f"  [{m}] 전체 표본 추정치 = {est:.3f}  | bootstrap median {np.median(ok):.3f}, 95% [{np.percentile(ok,2.5):.3f}, {np.percentile(ok,97.5):.3f}], "
          f"교차 없음 비율 {100*np.isnan(bs).mean():.0f}%")
    print(f"     compliance 범위 {xv.min():.2f} ~ {xv.max():.2f}, 중앙값 {np.median(xv):.2f}, 양성 중앙값 {np.median(xv[y==1]):.2f}, 음성 중앙값 {np.median(xv[y==0]):.2f}")
