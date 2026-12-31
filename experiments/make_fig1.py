"""results/make_fig1.py  Fig 1 (a: class distribution, b: 3D PCA of augmented training set (seed 0, fold 1), c: 27 variable distributions)
TP-SMOTE = bs_final_noclip. usage: PYTHONPATH=. python experiments/make_fig1.py"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from experiments.common import load, retype, augment

import os
OUT = "figures/"; os.makedirs(OUT, exist_ok=True)
C_N, C_A, C_S = '#257de0', '#f47230', '#00b894'   # validated categorical slots 1,2,3
TXT, GRID = '#191919', '#E6E6E6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#BBBBBB', 'text.color': TXT, 'axes.labelcolor': TXT})

X, y, names, ftm = load(); f2 = retype(names, ftm); n = len(y)
tr, te = next(iter(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)))
Xa, ya = augment('bs_final_noclip', X[tr], y[tr], f2, 0)
ntr = len(tr); src_syn = np.arange(len(Xa)) >= ntr
N_ = Xa[(~src_syn) & (ya == 0)]; A_ = Xa[(~src_syn) & (ya == 1)]; S_ = Xa[src_syn]
print("train", ntr, "orig normal", len(N_), "orig abnormal", len(A_), "synthetic", len(S_))

# variable list in Table 1 order: (label, kind, column(s))
V = [("Sex", 'd', 0), ("Brachycephalic breed", 'd', 1), ("Body weight (kg)", 'c', 2), ("Body condition score", 'd', 3), ("Age (years)", 'c', 4),
     ("ASA status", 'd', 5), ("Respiratory signs", 'd', 6), ("Soft palate elongation", 'd', 7), ("Morphological change", 'd', 8),
     ("Hydromorphone (mg/kg)", 'c', 10), ("Propofol (mg/kg)", 'c', 12), ("Alfaxalone (mg/kg)", 'c', 13), ("RMK", 'd', 11),
     ("Compliance (mL/cmH$_2$O/kg)", 'c', 26), ("Tidal volume (mL)", 'c', 27), ("Peak insp. pressure (cmH$_2$O)", 'c', 28),
     ("Hypotension", 'd', 14), ("Hypertension", 'd', 15), ("Hypercapnia", 'd', 16), ("Bronchospasm", 'd', 17), ("Bradycardia", 'd', 18),
     ("Hypothermia (grade)", 'd', 19), ("Intra-anes. hypoxemia (grade)", 'd', 20), ("Intra-anes. hypercapnia (grade)", 'd', 21),
     ("Body position (nominal)", 'p', [22, 23, 24, 25]), ("Anesthesia duration (min)", 'c', 9), ("Time post induction (min)", 'c', 29)]
assert len(V) == 27

fig = plt.figure(figsize=(13, 16))
outer = fig.add_gridspec(2, 1, height_ratios=[0.8, 2.7], hspace=0.10)
top = outer[0].subgridspec(1, 2, width_ratios=[0.55, 1.6], wspace=0.12)

# (a) class distribution
ax = fig.add_subplot(top[0]); cnt = [(y == 0).sum(), (y == 1).sum()]
ax.bar([0, 1], cnt, color=[C_N, C_A], width=0.55)
for i, c in enumerate(cnt): ax.text(i, c + 2, f"{c} ({c/n*100:.1f}%)", ha='center', fontsize=9)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Hypoxemia"]); ax.set_ylabel("Dogs"); ax.set_ylim(0, 145)
ax.set_title(f"Cohort (n = {n}), imbalance 1:{cnt[0]/cnt[1]:.1f}", fontsize=9, loc='left')
ax.text(-0.18, 1.06, "a", transform=ax.transAxes, fontsize=14, fontweight='bold')

# (b) 3D PCA
ax = fig.add_subplot(top[1], projection='3d', computed_zorder=False)
sc = StandardScaler().fit(Xa); P = PCA(3, random_state=0).fit(sc.transform(Xa)); Z = P.transform(sc.transform(Xa))
sel = lambda m: Z[m]
mN = (~src_syn) & (ya == 0); mA = (~src_syn) & (ya == 1)
ax.scatter(*sel(mN).T, c=C_N, s=14, alpha=0.35, depthshade=False, zorder=1)
ax.scatter(*sel(src_syn).T, c=C_S, s=26, marker='D', alpha=0.55, depthshade=False, zorder=2)
ax.scatter(*sel(mA).T, c=C_A, s=110, marker='*', edgecolors='black', linewidths=0.6, depthshade=False, zorder=5)
ev = P.explained_variance_ratio_ * 100
ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)", fontsize=8, labelpad=-4); ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)", fontsize=8, labelpad=-4); ax.set_zlabel(f"PC3 ({ev[2]:.1f}%)", fontsize=8, labelpad=-4)
ax.tick_params(labelsize=7, pad=-3); ax.view_init(22, -58)
ax.set_title(f"Augmented training set, fold 1 (original {ntr}, synthetic {len(S_)})", fontsize=9, loc='center', x=0.62)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C_N, alpha=0.6, label='Original normal'),
                   Line2D([], [], marker='*', ls='', color=C_A, mec='black', ms=11, label='Original abnormal'),
                   Line2D([], [], marker='D', ls='', color=C_S, label='TP-SMOTE synthetic abnormal')], fontsize=7.5, loc='upper left', bbox_to_anchor=(-0.12, 0.97), frameon=False)
ax.text2D(-0.16, 1.04, "b", transform=ax.transAxes, fontsize=14, fontweight='bold')

# (c) feature distributions
gs = outer[1].subgridspec(5, 6, hspace=0.8, wspace=0.55)
groups = [(N_, C_N, 'Original normal'), (A_, C_A, 'Original abnormal'), (S_, C_S, 'Synthetic abnormal')]
def posval(M): return M[:, [22, 23, 24, 25]].argmax(1)
for k, (lab, kind, col) in enumerate(V):
    ax = fig.add_subplot(gs[k // 6, k % 6])
    if kind == 'c':
        allv = np.concatenate([g[0][:, col] for g in groups]); lo, hi = allv.min(), allv.max()
        bins = np.linspace(lo, hi, 13) if hi > lo else 5
        for d, c, _ in groups:
            ax.hist(d[:, col], bins=bins, density=True, histtype='stepfilled', color=c, alpha=0.28, lw=0)
            ax.hist(d[:, col], bins=bins, density=True, histtype='step', color=c, lw=1.1)
        ax.set_ylabel("Density", fontsize=7)
    else:
        vals = (np.arange(4) if kind == 'p' else np.unique(np.concatenate([g[0][:, col] for g in groups])))
        w = 0.27
        for gi, (d, c, _) in enumerate(groups):
            v = posval(d) if kind == 'p' else d[:, col]
            fr = np.array([(v == u).mean() for u in vals])
            ax.bar(np.arange(len(vals)) + (gi - 1) * w, fr, w, color=c, alpha=0.85)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(["RL", "LL", "VD", "DV"] if kind == 'p' else [("%g" % u) for u in vals], fontsize=6.5, rotation=0 if len(vals) < 9 else 90)
        ax.set_ylabel("Proportion", fontsize=7)
    ax.set_title(lab, fontsize=7.2, loc='left'); ax.tick_params(labelsize=6.5)
    if k == 0: ax.text(-0.45, 1.35, "c", transform=ax.transAxes, fontsize=14, fontweight='bold')
axl = fig.add_subplot(gs[4, 3:]); axl.axis('off')
axl.legend(handles=[Patch(color=C_N, alpha=0.8, label=f'Original normal (n = {len(N_)})'), Patch(color=C_A, alpha=0.8, label=f'Original abnormal (n = {len(A_)})'),
                    Patch(color=C_S, alpha=0.8, label=f'TP-SMOTE synthetic abnormal (n = {len(S_)})')], loc='upper left', frameon=False, fontsize=8.5, bbox_to_anchor=(0.0, 1.0))
axl.text(0.0, 0.18, "Histograms: continuous variables. Bars: binary, ordinal, and nominal variables.\nBody position: RL right lateral, LL left lateral, VD ventro-dorsal, DV dorso-ventral.", fontsize=7.5, transform=axl.transAxes, va='top')
plt.savefig(OUT + "Fig1.png", dpi=200, bbox_inches='tight'); plt.savefig(OUT + "fig1.pdf", bbox_inches='tight'); plt.close()
print("saved")
