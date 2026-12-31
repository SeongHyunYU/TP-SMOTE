"""results/make_fig3.py  Fig 3: (a) AUC / PR-AUC of 8 strategies from seed-averaged OOF predictions with case-level bootstrap CI,
(b) paired differences TP-SMOTE minus comparator (same resamples as boot_sens.py: RandomState(0), B=2000, >=3 events)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
import os
OUT = "figures/"; os.makedirs(OUT, exist_ok=True)
C_P, C_O = '#257de0', '#555555'; TXT = '#191919'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#BBBBBB', 'text.color': TXT, 'axes.labelcolor': TXT})
d = np.load("results/bench3_oof.npz"); y = d['y']; P = {k: d[k].mean(0) for k in d.files if k != 'y'}; prev = y.mean()
rng = np.random.RandomState(0); boots = []
while len(boots) < 2000:
    i = rng.randint(0, len(y), len(y))
    if y[i].sum() >= 3: boots.append(i)
F = 'bs_final_noclip'
ORDER = [(F, "TP-SMOTE (proposed)"), ('classwt', "Class weighting"), ('noaug', "No augmentation"), ('smotenc', "SMOTE-NC"), ('smote', "SMOTE"),
         ('adasyn', "ADASYN"), ('borderline', "Borderline-SMOTE"), ('lr', "Logistic regression")]
S = {k: np.array([[roc_auc_score(y[i], P[k][i]), average_precision_score(y[i], P[k][i])] for i in boots]) for k, _ in ORDER}
pt = {k: (roc_auc_score(y, P[k]), average_precision_score(y, P[k])) for k, _ in ORDER}
n = len(ORDER); yy = np.arange(n)[::-1]

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), gridspec_kw=dict(hspace=0.42, wspace=0.08))
# (a)
for m, (ax, name, ref) in enumerate([(axes[0, 0], "AUC", 0.5), (axes[0, 1], "PR-AUC", prev)]):
    for r, (k, lab) in enumerate(ORDER):
        lo, hi = np.percentile(S[k][:, m], [2.5, 97.5]); c = C_P if k == F else C_O
        ax.plot([lo, hi], [yy[r]] * 2, color=c, lw=2, solid_capstyle='butt'); ax.scatter(pt[k][m], yy[r], s=48, color=c, zorder=3, edgecolors='white', linewidths=0.6)
        ax.text(1.0 if m == 0 else 0.8, yy[r], f"{pt[k][m]:.3f} [{lo:.3f}, {hi:.3f}]", va='center', ha='right', fontsize=7.5, color='#444444') if False else None
    ax.axvline(ref, color='#B03A2E' if m else '#888888', lw=1, ls=':'); ax.set_title(f"{name}" + (f"   (dotted line: prevalence {prev:.3f})" if m else "   (dotted line: 0.5, no discrimination)"), fontsize=9, loc='left')
    ax.set_yticks(yy); ax.set_yticklabels([l for _, l in ORDER] if m == 0 else [], fontsize=9); ax.xaxis.grid(True, color='#E6E6E6', lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel(name + " (95% case-level bootstrap interval)", fontsize=8.5)
axes[0, 0].text(-0.62, 1.08, "a", transform=axes[0, 0].transAxes, fontsize=14, fontweight='bold')
# (b)
comps = ORDER[1:]; yb = np.arange(len(comps))[::-1]; tab = []
for m, (ax, name) in enumerate([(axes[1, 0], "AUC"), (axes[1, 1], "PR-AUC")]):
    for r, (k, lab) in enumerate(comps):
        df = S[F][:, m] - S[k][:, m]; lo, hi = np.percentile(df, [2.5, 97.5]); mean = df.mean(); sig = (lo > 0) or (hi < 0)
        ax.plot([lo, hi], [yb[r]] * 2, color=C_P, lw=2, solid_capstyle='butt')
        ax.scatter(mean, yb[r], s=52, facecolor=C_P if sig else 'white', edgecolor=C_P, linewidths=1.6, zorder=3)
        ax.text(0.99, yb[r] + 0.28, f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]", transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7.2, color='#444444')
        tab.append((name, lab, round(mean, 3), round(lo, 3), round(hi, 3)))
    ax.axvline(0, color='#888888', lw=1); ax.set_yticks(yb); ax.set_yticklabels([l for _, l in comps] if m == 0 else [], fontsize=9)
    ax.set_xlabel(f"{name} difference: TP-SMOTE minus comparator", fontsize=8.5); ax.xaxis.grid(True, color='#E6E6E6', lw=0.7); ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(comps) - 0.3)
axes[1, 0].text(-0.62, 1.08, "b", transform=axes[1, 0].transAxes, fontsize=14, fontweight='bold')
axes[1, 1].text(0.99, -0.27, "Filled marker: interval excludes zero. Open marker: interval includes zero.", transform=axes[1, 1].transAxes, ha='right', fontsize=7.8, color='#444444')
plt.savefig(OUT + "Fig3.png", dpi=220, bbox_inches='tight'); plt.savefig(OUT + "fig3.pdf", bbox_inches='tight'); plt.close()
for r in tab: print(r)
for k, l in ORDER: print(l, "AUC %.3f [%.3f,%.3f] PR %.3f [%.3f,%.3f]" % (pt[k][0], *np.percentile(S[k][:, 0], [2.5, 97.5]), pt[k][1], *np.percentile(S[k][:, 1], [2.5, 97.5])))
