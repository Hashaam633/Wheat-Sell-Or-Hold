"""Figures from the v3 benchmark and decision analysis. Reads benchmark/*.csv; writes figures/fig6_*.png onwards."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from decisions_v3 import u, u_inv

from paths import RAW, COMPILED, DERIVED, RESULTS, ARCHIVE, FIGS, EXPLORATORY, COLAB  # noqa: F401
B = RESULTS
FIG = FIGS; os.makedirs(FIG, exist_ok=True)
C = {'blue': '#2a78d6', 'orange': '#eb6834', 'aqua': '#1baf7a', 'yellow': '#eda100', 'violet': '#6250d6', 'grey': '#8a8984', 'ink': '#0b0b0b', 'ink2': '#52514e'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9,
                     'axes.edgecolor': '#b5b4ae', 'axes.labelcolor': C['ink2'], 'xtick.color': C['ink2'], 'ytick.color': C['ink2'],
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'savefig.dpi': 300, 'axes.axisbelow': True})
W = 6.3
MAIN = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']

# ---------------------------------------------------------------- Figure 6: calibration and the value of the distribution
CV = pd.read_csv(B + 'calibration_value.csv', keep_default_na=False)
X = pd.read_csv(B + 'decisions_v3_rows.csv.gz')
X = X[(X.tier == 'primary') & (X.gamma == 2) & (X.rule == 'B') & (X.costs == 'base') & X.season.between(2013, 2025)
      & X.model.isin(MAIN + [m + '+R' for m in MAIN])]
ce = X.groupby(['model', 'form', 'season']).V.apply(lambda v: 100 * (u_inv(u(v.to_numpy(), 2).mean(), 2) - 1)).unstack('form')
G = (ce['prob'] - ce['point']).unstack('model')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.5), gridspec_kw={'width_ratios': [1, 1.25]})
col = {'R1': C['blue'], 'T2024': C['orange'], '2025': C['aqua']}
lab = {'R1': 'Support price, 2013–2023', 'T2024': 'Transition, 2024', '2025': '2025 season'}
for r in ['R1', 'T2024', '2025']:
    d = CV[CV.regime == r]
    raw, rec = d[~d.recal.astype(str).eq('True')], d[d.recal.astype(str).eq('True')]
    a1.scatter(raw.cov80, raw.gap_pp, s=22, facecolors='white', edgecolors=col[r], linewidths=1.1, zorder=3)
    a1.scatter(rec.cov80, rec.gap_pp, s=22, color=col[r], edgecolors='white', linewidths=0.6, zorder=3, label=lab[r])
a1.axvline(0.80, color=C['ink2'], lw=0.8, ls=':'); a1.axhline(0, color='#b5b4ae', lw=0.8)
YLO = float(np.floor(min(CV.gap_pp.min(), np.nanmin(G.to_numpy())) - 4)); YHI = float(np.ceil(max(CV.gap_pp.max(), np.nanmax(G.to_numpy())) + 3))
a1.text(0.81, YHI - 1, 'nominal 80%', fontsize=7, color=C['ink2'], va='top')
a1.set_xlabel('Coverage of 80% intervals (decision forecasts)'); a1.set_ylabel('Probabilistic minus point (CE, % points)')
a1.set_xlim(0.1, 1.03); a1.set_ylim(YLO, YHI)
h1 = a1.scatter([], [], s=22, facecolors='white', edgecolors=C['grey'], linewidths=1.1, label='as issued (hollow)')
h2 = a1.scatter([], [], s=22, color=C['grey'], label='recalibrated (filled)')
a1.legend(fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.3, columnspacing=0.8)
a1.set_title('(a) Calibration and decision value', fontsize=8.5, color=C['ink'], loc='left')

seasons = G.index.to_numpy()
rng = np.random.default_rng(3)
for i, s in enumerate(seasons):
    v = G.loc[s].to_numpy()
    jit = rng.uniform(-0.22, 0.22, len(v))
    a2.scatter(np.full(len(v), i) + jit, v, s=9, color=C['grey'], alpha=0.55, lw=0, zorder=2)
a2.plot(range(len(seasons)), G['ens+R'].to_numpy(), color=C['blue'], lw=1.4, marker='o', ms=3.5, zorder=4, label='Recalibrated ensemble (ens+R)')
a2.plot(range(len(seasons)), G['m5+R'].to_numpy(), color=C['orange'], lw=1.4, marker='o', ms=3.5, zorder=4, label='Regime-aware model (M5+R)')
a2.scatter([], [], s=9, color=C['grey'], label='Each of 24 forecasters')
a2.axhline(0, color='#b5b4ae', lw=0.8)
a2.set_xticks(range(len(seasons))); a2.set_xticklabels([str(s)[2:] for s in seasons])
a2.set_xlabel('Harvest season (20xx)'); a2.set_ylim(YLO, YHI)
a2.legend(fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1, handletextpad=0.3)
a2.set_title('(b) The same gap, season by season', fontsize=8.5, color=C['ink'], loc='left')
fig.tight_layout(); fig.savefig(FIG + 'fig3_calibration_value.png'); plt.close(fig)
print('fig6 written')

# ---------------------------------------------------------------- Figure 7 (paper v1.0 Figure 2): accuracy vs calibration, before/after recalibration
T = pd.read_csv(B + 'scores_by_tier_regime.csv')
T = T[(T.tier == 'primary') & (T.regime == 'All')].set_index('model')
short = {'snaive': 'S-naive', 'm0': 'M0', 'sarima': 'SARIMA', 'ets': 'ETS', 'ecm': 'ECM', 'msar': 'MS-AR', 'lgbm': 'LightGBM',
         'qrf': 'QRF', 'deepar': 'DeepAR', 'tft': 'TFT', 'm5': 'M5', 'ens': 'Ensemble'}
# v1.9: a second panel zooms on the crowded area near nominal coverage and labels every recalibrated model there
from matplotlib.patches import Rectangle
ZX, ZY = (0.615, 0.805), (0.0945, 0.1115)                    # zoom window (coverage, quantile score)
fig, (ax, az) = plt.subplots(2, 1, figsize=(W, 6.6), gridspec_kw={'height_ratios': [1.15, 1]})
for m in MAIN:
    x0, y0 = T.loc[m, 'cov80'], T.loc[m, 'qs']; x1, y1 = T.loc[m + '+R', 'cov80'], T.loc[m + '+R', 'qs']
    c = C['blue'] if m == 'm5' else (C['orange'] if m == 'ens' else C['grey'])
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=0.9, shrinkA=3, shrinkB=3, mutation_scale=7))
    az.plot([x0, x1], [y0, y1], color=c, lw=0.9, zorder=2)            # plain line, clipped at the panel edge
    az.annotate('', xy=(x1, y1), xytext=(x0 + 0.85 * (x1 - x0), y0 + 0.85 * (y1 - y0)),
                arrowprops=dict(arrowstyle='-|>', color=c, lw=0.9, shrinkA=0, shrinkB=3, mutation_scale=7))
    for a_ in (ax, az):
        a_.scatter([x0], [y0], s=26, facecolors='white', edgecolors=c, linewidths=1.1, zorder=3)
        a_.scatter([x1], [y1], s=26, color=c, edgecolors='white', linewidths=0.6, zorder=4)
    lab_pos = {'snaive': (-6, -2, 'right'), 'deepar': (0, 6, 'center'), 'tft': (-6, -2, 'right'), 'lgbm': (-6, -2, 'right'),
               'qrf': (-6, -2, 'right'), 'ets': None, 'm0': (-6, -2, 'right'), 'ecm': (-6, -4, 'right'),
               'sarima': None, 'msar': None, 'm5': (-6, -2, 'right'), 'ens': None}[m]
    if lab_pos:
        ax.annotate(short[m], (x0, y0), xytext=lab_pos[:2], textcoords='offset points', fontsize=7, color=C['ink2'], ha=lab_pos[2])
    end_pos = {'qrf': (6, 5, 'left'), 'lgbm': (6, -2, 'left'), 'ets': (-6, -3, 'right'), 'm0': (6, 1, 'left'), 'sarima': (-6, -3, 'right'),
               'msar': (6, 1, 'left'), 'ecm': (6, -2, 'left'), 'ens': (6, -3, 'left')}.get(m)
    if end_pos and ZX[0] <= x1 <= ZX[1] and ZY[0] <= y1 <= ZY[1]:
        az.annotate(short[m] + ' +R', (x1, y1), xytext=end_pos[:2], textcoords='offset points', fontsize=7, color=C['ink'], ha=end_pos[2], va='center')
for m, txt, off, ha in [('ets', 'ETS', (0, 9), 'center'), ('sarima', 'SARIMA', (-2, 9), 'center'), ('msar', 'MS-AR and ensemble', (5, 8), 'left')]:
    az.annotate(txt + ' (as issued)', (T.loc[m, 'cov80'], T.loc[m, 'qs']), xytext=off, textcoords='offset points', fontsize=6.5, color=C['ink2'], ha=ha)
ax.add_patch(Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec=C['ink2'], lw=0.7, ls='--', zorder=1))
ax.text(ZX[0] + 0.003, ZY[1] + 0.0008, '(b)', fontsize=7, color=C['ink2'], va='bottom')
for a_ in (ax, az):
    a_.axvline(0.80, color=C['ink2'], lw=0.8, ls=':')
ax.text(0.803, 0.141, 'nominal 80%', fontsize=7, color=C['ink2'], va='top')
ax.set_ylabel('Quantile score (log points, lower is better)')
ax.scatter([], [], s=26, facecolors='white', edgecolors=C['grey'], linewidths=1.1, label='as issued')
ax.scatter([], [], s=26, color=C['grey'], label='after adaptive recalibration')
ax.scatter([], [], s=26, color=C['blue'], label='M5 (regime-aware)'); ax.scatter([], [], s=26, color=C['orange'], label='Equal-weight ensemble')
ax.legend(fontsize=7, loc='lower left', ncol=2)
ax.set_xlim(0.22, 0.86); ax.set_ylim(0.078, 0.147)
ax.set_title('(a) All models: as issued (hollow) and after recalibration (filled)', fontsize=8.5, color=C['ink'], loc='left')
az.set_xlim(*ZX); az.set_ylim(*ZY)
az.set_xlabel('Coverage of 80% intervals (primary panel, all origins)'); az.set_ylabel('Quantile score (log points)')
az.set_title('(b) Detail of the dashed box: each recalibrated model labeled (+R)', fontsize=8.5, color=C['ink'], loc='left')
fig.tight_layout(); fig.savefig(FIG + 'fig2_accuracy_calibration.png'); plt.close(fig)
print('fig7 written')

# ---------------------------------------------------------------- Figure 8 (paper v1.0 Figure 4): M5 minus SARIMA by season, with ablations
A = pd.read_csv(B + 'ablation_decisions.csv')
A = A[(A.tier == 'primary') & (A.gamma == 2) & (A.form == 'prob')]
sc = A.groupby(['model', 'season']).V.apply(lambda v: 100 * (u_inv(u(v.to_numpy(), 2).mean(), 2) - 1)).unstack('model')
var = [('m5_full', 'Full M5', C['blue']), ('m5_nofloor', 'Without the support-price floor', C['aqua']), ('m5_nogap', 'Without the world-price term', C['grey'])]
fig, ax = plt.subplots(figsize=(W, 2.9))
xs = np.arange(len(sc.index)); wd = 0.26
for i, (m, lab, c) in enumerate(var):
    ax.bar(xs + (i - 1) * wd, (sc[m] - sc['sarima']).to_numpy(), width=wd - 0.03, color=c, label=lab, zorder=3)
ax.axhline(0, color='#b5b4ae', lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels([str(s) for s in sc.index], fontsize=7.5)
ax.set_ylabel('CE gain minus SARIMA (% points)'); ax.legend(fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(FIG + 'fig4_m5_ablation_by_season.png'); plt.close(fig)
print('fig8 written')

# ---------------------------------------------------------------- Paper Figure 5 (v1.10, exploratory): what the support price is worth, by harvest
SV = pd.read_csv(B + 'support_price_value.csv')
SV = SV[SV.model == 'm5_nofloor+R']
years = list(range(2013, 2028))
fig, axes = plt.subplots(2, 1, figsize=(W, 5.2), sharex=True, sharey=True)
panels = [('aug', '(a) Seen from August, nine months before harvest'), ('apr', '(b) Seen from April, one month before harvest')]
for ax, (lead, title) in zip(axes, panels):
    d = SV[SV.lead == lead].set_index('season')
    xs = np.array([years.index(s) for s in d.index])
    ax.bar(xs, d.transfer, width=0.66, color=C['blue'], edgecolor='white', linewidth=0.6, zorder=3,
           label='Transfer (support price above the expected price)')
    ax.bar(xs, d.insurance, bottom=d.transfer, width=0.66, color=C['aqua'], edgecolor='white', linewidth=0.6, zorder=3,
           label='Insurance (pays only because the price is uncertain)')
    ax.scatter(xs, d.point, marker='_', s=110, linewidths=1.6, color=C['ink'], zorder=5, label='Value with a single-number (median) forecast')
    rz = d.realized.dropna()
    ax.scatter([years.index(s) for s in rz.index], rz, s=24, color=C['orange'], edgecolors='white', linewidths=0.7, zorder=6,
               label='Realized gain from selling at the support price in May')
    ax.text(years.index(2025), 0.6, 'no support price', ha='center', va='bottom', rotation=90, fontsize=6.5, color=C['ink2'])
    if lead == 'apr':
        ax.text(years.index(2027), 0.6, 'not yet known', ha='center', va='bottom', rotation=90, fontsize=6.5, color=C['ink2'])
    else:
        v = d.loc[2027]
        ax.text(years.index(2027), v.payment + 0.5, f'{v.payment:.1f}', ha='center', va='bottom', fontsize=7, color=C['ink'])
    v24 = d.loc[2024]
    ax.text(years.index(2024) + 0.3, v24.realized, f'{v24.realized:.1f}', ha='left', va='center', fontsize=7, color=C['ink'])
    ax.set_title(title, fontsize=8.5, color=C['ink'], loc='left')
    ax.set_ylabel('Percent of the May price')
    ax.set_ylim(0, 26)
h, l = axes[0].get_legend_handles_labels()
order = [2, 3, 0, 1]
fig.legend([h[i] for i in order], [l[i] for i in order], fontsize=6.8, loc='upper center', ncol=2, handletextpad=0.4, columnspacing=1.2,
           bbox_to_anchor=(0.5, 1.0))
axes[1].set_xticks(range(len(years))); axes[1].set_xticklabels([str(s) for s in years], fontsize=7.5)
axes[1].set_xlabel('Harvest year')
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(FIG + 'fig5_support_price_value.png'); plt.close(fig)
print('fig5 written')

# ---------------------------------------------------------------- Paper Figure 6 (v1.11, exploratory): choosing the level of a price guarantee
import json as _json
SD = _json.load(open(B + 'support_price_design.json'))
MV = SD['main_model']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.9))
lv = SD['levels2027'][MV]
Ls = sorted(int(k) for k in lv)
cost = [lv[str(L)]['payment_rs'] for L in Ls]
val = [lv[str(L)]['value_rs'] for L in Ls]                                       # value to a farmer with gamma 2, Rs per 40 kg
a1.plot(Ls, val, color=C['aqua'], lw=2, marker='o', ms=3.5, label='Value to a risk-averse farmer (γ = 2)')
a1.plot(Ls, cost, color=C['blue'], lw=2, marker='o', ms=3.5, label='Expected cost to the government')
a1.axvline(4500, color=C['grey'], lw=0.9, ls='--')
a1.text(4520, 60, 'Rs4,500 set for 2027', fontsize=7, color=C['ink2'], va='bottom', ha='left')
a1.set_xlabel('Support price for 2027 (Rs per 40 kg)'); a1.set_ylabel('Rs per 40 kg')
a1.set_title('(a) The 2027 price, seen from August 2026', fontsize=8.5, color=C['ink'], loc='left')
a1.legend(fontsize=6.8, loc='upper left')
a1.set_xticks([3500, 4000, 4500, 5000, 5500]); a1.set_xticklabels(['3,500', '4,000', '4,500', '5,000', '5,500'])
cov = _json.load(open(B + 'guarantee_exposure.json'))['guarantee']          # v1.13: value per rupee at constant exposure (each harvest in % of its expected price)
cs = [0.70, 0.80, 0.85, 0.90, 1.00, 1.10]
for key, lab, col in [(f'{MV}|nov', 'M5 without floor+R', C['blue']), ('sarima+R|nov', 'SARIMA+R', C['orange']), ('ecm+R|nov', 'ECM+R', C['violet'])]:
    a2.plot([100 * c for c in cs], [cov[key][f'{c:.2f}']['value_per_rupee'] for c in cs], color=col, lw=2, marker='o', ms=3.5, label=lab)
a2.set_xlabel('Guarantee (% of expected May price)'); a2.set_ylabel('Value per rupee of expected cost')
a2.set_title('(b) Guarantees set at sowing, 2013–2026', fontsize=8.5, color=C['ink'], loc='left')
a2.legend(fontsize=6.8, loc='upper right'); a2.set_ylim(1, None)
fig.tight_layout(); fig.savefig(FIG + 'fig6_guarantee_level.png'); plt.close(fig)
print('fig6 written')

# ---------------------------------------------------------------- Paper Figure 7 (v1.11, exploratory): a guarantee set from the forecast, premiums and payouts by harvest
GR = pd.read_csv(B + 'support_price_design_rows.csv')
g = GR[(GR.model == MV) & (np.isclose(GR.c, 0.85)) & (GR.lead == 'nov') & (GR.season <= 2026)].groupby('season').agg(EP=('EP', 'mean'), prem=('prem', 'mean'), payout=('payout', 'mean'))
yrs = list(g.index)
fig, ax = plt.subplots(figsize=(W, 2.7))
xs = np.arange(len(yrs))
ax.bar(xs - 0.19, 100 * g.prem / g.EP, width=0.36, color=C['blue'], edgecolor='white', linewidth=0.6, zorder=3, label='Premium priced by the forecast')
ax.bar(xs + 0.19, 100 * g.payout / g.EP, width=0.36, color=C['orange'], edgecolor='white', linewidth=0.6, zorder=3, label='Payout at the May price')
for x, v in zip(xs + 0.19, 100 * g.payout / g.EP):
    if v > 0.5:
        ax.text(x, v + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=7, color=C['ink'])
ax.set_xticks(xs); ax.set_xticklabels([str(y) for y in yrs], fontsize=7.5)
ax.set_xlabel('Harvest year'); ax.set_ylabel('Percent of the expected May price')
ax.legend(fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(FIG + 'fig7_guarantee_payouts.png'); plt.close(fig)
print('fig7 written')

# ---------------------------------------------------------------- Paper Figure 8 (v1.11, exploratory): the support price and the full forecast as substitutes
FA = _json.load(open(B + 'floor_access.json'))
fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
for ax, (m, title) in zip(axes, [('ens+R', '(a) Ensemble, recalibrated'), ('m5+R', '(b) M5, recalibrated')]):
    a0 = FA['gap'][f'{m}|none']['by_season']; a1_ = FA['gap'][f'{m}|access_mayjun']['by_season']
    ss = sorted(int(s) for s in a0)
    xs = np.arange(len(ss))
    ax.bar(xs - 0.19, [a0[str(s)] for s in ss], width=0.36, color=C['grey'], edgecolor='white', linewidth=0.6, zorder=3, label='No access (as in the paper)')
    ax.bar(xs + 0.19, [a1_[str(s)] for s in ss], width=0.36, color=C['blue'], edgecolor='white', linewidth=0.6, zorder=3, label='Can sell at the support price in May–June')
    ax.axhline(0, color=C['ink2'], lw=0.6)
    ax.set_xticks(xs); ax.set_xticklabels([str(s)[2:] for s in ss], fontsize=7)
    ax.set_title(title, fontsize=8.5, color=C['ink'], loc='left'); ax.set_xlabel('Season (20xx)')
axes[0].set_ylabel('Full range minus single number (points)')
axes[0].set_ylim(-31, 13)
axes[1].text(len(ss) - 1.5, -28.7, '−28.7', ha='right', va='center', fontsize=6.5, color=C['ink2'])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(FIG + 'fig8_floor_access.png'); plt.close(fig)
print('fig8 written')


# ---------------------------------------------------------------- Paper Figure 9 (v1.15, exploratory): when point and probabilistic advice differ
J9 = json.load(open(B + 'decision_boundary.json'))
P9 = pd.read_csv(B + 'decision_boundary_points.csv.gz'); P9 = P9[P9.gamma == 2]
G9 = [0, 1, 2, 4]
sym9 = [J9['symmetric_same_month_by_gamma'][str(g)] for g in G9]
all9 = [J9['by_gamma_all'][str(g)]['same_month_pct'] for g in G9]
XL9, YL9 = (-6, 12), (-10, 24)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.4), gridspec_kw={'width_ratios': [1, 1.35]})
a1.plot(G9, sym9, '-o', color=C['violet'], lw=1.4, ms=5)
a1.plot(G9, all9, '--s', color=C['ink2'], lw=1.2, ms=4.5)
a1.text(4.2, sym9[-1], 'SARIMA and ETS\n(symmetric)', color=C['violet'], va='center', fontsize=8)
a1.text(4.2, all9[-1] - 1.5, 'All 24\nforecasters', color=C['ink2'], va='center', fontsize=8)
a1.set_xticks(G9); a1.set_xlim(-0.3, 6.4); a1.set_ylim(68, 102)
a1.set_xlabel('Risk aversion γ'); a1.set_ylabel('Same sale month (%)')
a1.set_title('Symmetric forecasts agree at γ = 1', loc='left', fontsize=9)
a2.fill_between([0, XL9[1]], [0, 0], [0, XL9[1]], color='#d9d8d3', alpha=0.6, lw=0)
a2.fill_between([XL9[0], 0], [XL9[0], 0], [0, 0], color='#d9d8d3', alpha=0.6, lw=0)
a2.axhline(0, color=C['grey'], lw=0.8); a2.plot(XL9, XL9, color=C['grey'], lw=0.8, ls='--')
ag9 = P9[~P9.disagree]
a2.scatter(100 * ag9.wedge, 100 * ag9.delta, s=3, color='#9c9b96', alpha=0.35, lw=0, label='Advice agrees', rasterized=True)
for rg, col, mk, lab in [('R1', C['blue'], 'o', 'Differs, 2013–2023'), ('2024', C['orange'], '^', 'Differs, 2024'), ('2025', C['aqua'], 's', 'Differs, 2025')]:
    d = P9[P9.disagree & (P9.regime.astype(str) == rg)]
    a2.scatter(100 * d.wedge, 100 * d.delta, s=11, color=col, marker=mk, lw=0.3, edgecolors='white', label=lab, zorder=3)
a2.set_xlim(*XL9); a2.set_ylim(*YL9)
a2.set_xlabel('Wedge: effect of the shape on waiting (%)'); a2.set_ylabel('Median gain from waiting (%)')
a2.set_title('Advice differs only near break-even', loc='left', fontsize=9)
a2.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=7, handletextpad=0.3, markerscale=1.3, columnspacing=1.2)
for ax_, lt, dx in [(a1, 'a', -0.22), (a2, 'b', -0.18)]:
    ax_.tick_params(labelsize=7)
    ax_.text(dx, 1.02, lt, transform=ax_.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='left')
fig.tight_layout(); fig.savefig(FIG + 'fig9_decision_boundary.png'); plt.close(fig)
out9 = (100 * P9.wedge < XL9[0]) | (100 * P9.wedge > XL9[1]) | (100 * P9.delta < YL9[0]) | (100 * P9.delta > YL9[1])
band9 = ((P9.delta >= 0) & (P9.delta <= P9.wedge)) | ((P9.delta <= 0) & (P9.delta >= P9.wedge))   # between 0 and the wedge
json.dump({'n_months': int(len(P9)), 'n_outside': int(out9.sum()), 'n_differ': int(P9.disagree.sum()),
           'n_differ_outside': int((out9 & P9.disagree).sum()), 'xlim_pct': list(XL9), 'ylim_pct': list(YL9),
           'n_differ_in_band': int((band9 & P9.disagree).sum()), 'n_agree_in_band': int((band9 & ~P9.disagree).sum())},
          open(B + 'fig9_axes.json', 'w'), indent=1)      # decision months beyond the axes of panel (b), for the caption
print('fig9 written')
