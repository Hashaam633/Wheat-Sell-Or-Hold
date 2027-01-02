"""
The six main-text figures and six supplement figures (the figure of scores and coverage by model, in the supplement since v1.30, comes from make_figures_v3.py).
Data: results of the scripts named in each part.
  fig1_prices.png              prices, support price and world price; the policy events of 2024-2026 by date
  fig3_value_by_season.png     figure 2: calibration and value (a); the 13 season differences of the two main comparisons (b)
  fig4_sixty_market_seasons.png figure 3: the same 60 market-seasons: sale month and value (rule B) and shortfall below cost (rule SF), three ways of advice
  fig_us_test.png              figure 4: the registered U.S. test by harvest year, and next to the Pakistani estimates (external_us/results)
  fig_value_split.png          figure 5 (new in v1.33, redrawn in v1.34 and v1.35): the gain over the median of the strategies between the median and the distribution; the lead of every version over half at harvest; average revenue and its swing (split_orders.py, us_orders.py, value_split.py, us_split.py, versions_over_half.py)
  fig_second_test.png          figure 6 (new in v1.36): the second registered U.S. test, on sorghum, barley, oats and spring wheat, next to the first three crops (external_us2/results/second_test.json, compare.json)
  fig_wrong_size.png           supplement since v1.35 (a panel of figure 5 in v1.33 and v1.34): what a wrong size of the risk costs (split_orders.py, us_orders.py)
  fig_risk_aversion.png        supplement since v1.33 (main text v1.30 to v1.32): the value of a description of risk to farmers with different risk aversion (utility_value.py, us_utility.py)
  fig_gains_and_losses.png     supplement since v1.33: how often and how far two ways of advice differ, and where their gains and losses cancel (gross_net.py, us_gross_net.py)
  fig5_m5_by_season.png        supplement since v1.28: M5 and its ablations minus SARIMA, with the share of two harvests
  fig6_guarantee_value.png     supplement since v1.26: what a price guarantee was worth in the forecasts, and the hypothetical shortfall
  figs_gap_by_harvest.png      supplement: the gap to the world price in May and what M5 did and earned, by harvest (v1.23)
The values drawn in each of the main-text figures are also written as tables to results/figure_data/ (csv, one per panel).
Usage: python code/make_figures_v123.py [output folder]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from decisions_v3 import u, u_inv
from paths import COMPILED, DERIVED, FIGS, RESULTS

B = RESULTS
OUT = (sys.argv[1].rstrip('/') + '/') if len(sys.argv) > 1 and __name__ == '__main__' else FIGS
C = {'blue': '#2a78d6', 'orange': '#d9541e', 'aqua': '#138a5f', 'grey': '#8a8984', 'light': '#b5b4ae', 'ink': '#0b0b0b', 'ink2': '#52514e'}
STYLE = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size': 9, 'axes.edgecolor': '#b5b4ae', 'axes.labelcolor': C['ink2'],
         'xtick.color': C['ink2'], 'ytick.color': C['ink2'], 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
         'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'legend.frameon': False, 'savefig.dpi': 300, 'axes.axisbelow': True}
W = 6.4
MONTHS = ['May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', 'Jan']
MARKETS = ['Lahore', 'Multan', 'Karachi', 'Peshawar', 'Quetta']


def data(name, table):
    """The values behind a figure, as a table a reader can open."""
    os.makedirs(B + 'figure_data', exist_ok=True); table.to_csv(B + f'figure_data/{name}.csv', index=False, float_format='%.6g')


def title(ax, letter, text):
    ax.set_title(f'({letter}) {text}', fontsize=8.5, color=C['ink'], loc='left')


def figure1():
    P = pd.read_csv(DERIVED + 'monthly_panel.csv'); P['date'] = pd.PeriodIndex(P['month'], freq='M').to_timestamp(); P = P.set_index('date')
    FL = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year')
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 5.0), gridspec_kw={'height_ratios': [1, 1.05]})
    xs, ys = [], []
    for s, row in FL.iterrows():
        if pd.notna(row.support_price_rs40):
            xs += [pd.Timestamp(f'{s}-04-01'), pd.Timestamp(f'{s + 1}-03-31')]; ys += [row.support_price_rs40] * 2
        else:
            xs += [pd.Timestamp(f'{s}-04-01')]; ys += [np.nan]
    pun = P['wfp_punjab_rs40'].loc[:'2026-08']
    for ax in (a, b):
        ax.plot(pun.index, pun, color=C['blue'], lw=1.6, label='Punjab wheat grain (WFP, mean of Lahore and Multan)')
        ax.plot(P.index, P['world_hrw_rs40'], color=C['orange'], lw=1.1, ls='--', label='U.S. hard red winter wheat in rupees')
        ax.plot(xs, ys, color=C['ink2'], lw=1.2, drawstyle='steps-post', label='Support price, by harvest year')
        ax.set_ylabel('Rupees per 40 kg')
    a.axvspan(pd.Timestamp('2023-04-01'), pd.Timestamp('2026-09-30'), color='#e6e5e0', alpha=0.7, lw=0); a.text(pd.Timestamp('2024-12-30'), 5650, 'panel b', ha='center', va='top', fontsize=7, color=C['ink2'])
    a.set_ylim(0, 5700); a.set_xlim(pd.Timestamp('2006-01-01'), pd.Timestamp('2026-10-31')); a.legend(loc='upper left', fontsize=7.5); title(a, 'a', 'January 2006 to August 2026')
    b.axvspan(pd.Timestamp('2025-05-01'), pd.Timestamp('2026-01-31'), color='#dbe8f8', alpha=0.8, lw=0)
    b.text(pd.Timestamp('2025-07-25'), 1330, 'last complete\ndecision season', ha='center', va='bottom', fontsize=7.5, color=C['ink2'])
    for d, n, kind in EVENTS:
        t = pd.Timestamp(d); b.axvline(t, color=C['ink2'], lw=0.8, ls='-' if kind == 'in force' else ':'); b.text(t, 5700, n, ha='center', va='bottom', fontsize=7.5, color=C['ink'])
    b.plot([], [], color=C['ink2'], lw=0.8, ls=':', label='announced'); b.plot([], [], color=C['ink2'], lw=0.8, label='in force from that day')
    h, l = b.get_legend_handles_labels(); b.legend(h[-2:], l[-2:], fontsize=7.5, loc='lower left', handlelength=1.8)
    b.set_xlim(pd.Timestamp('2023-04-01'), pd.Timestamp('2026-09-30')); b.set_ylim(1200, 5650)
    b.set_title('(b) Policy events by the day they became public', fontsize=8.5, color=C['ink'], loc='left', pad=14)
    sup = {pd.Period(f'{y_}-{m_:02d}', 'M'): r_.support_price_rs40 for y_, r_ in FL.iterrows() for m_ in range(4, 13)} | {pd.Period(f'{y_ + 1}-{m_:02d}', 'M'): r_.support_price_rs40 for y_, r_ in FL.iterrows() for m_ in range(1, 4)}
    q = pd.DataFrame({'month': P['month'], 'punjab_wheat_rs40': P['wfp_punjab_rs40'].where(P.index <= pd.Timestamp('2026-08-31')), 'us_hrw_rs40': P['world_hrw_rs40'], 'support_price_rs40': [sup.get(pd.Period(m_, 'M')) for m_ in P['month']]})
    data('figure1_prices', q); data('figure1b_events', pd.DataFrame(EVENTS, columns=['date', 'event', 'kind']))
    fig.tight_layout(); fig.savefig(OUT + 'fig1_prices.png'); return fig


# the day each event became public or took effect (sources: Sections 3.2 and 5.3 of the paper, benchmark_local.floor_for, trade timeline)
EVENTS = [('2024-05-09', '1', 'announced'), ('2024-07-11', '2', 'in force'), ('2025-04-01', '3', 'in force'), ('2025-10-19', '4', 'announced'), ('2025-12-24', '5', 'announced'),
          ('2026-02-22', '6', 'announced'), ('2026-04-01', '7', 'in force')]


def figure3():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.5), gridspec_kw={'width_ratios': [1, 1.35]})
    CV = pd.read_csv(B + 'calibration_value.csv', keep_default_na=False)
    for r, (lab, col, mk) in {'R1': ('Support price, 2013–2023', C['blue'], 'o'), 'T2024': ('Transition, 2024', C['orange'], '^'), '2025': ('2025 season', C['aqua'], 's')}.items():
        d = CV[CV.regime == r]; rec = d.recal.astype(str).eq('True')
        a.scatter(d[~rec].cov80, d[~rec].gap_pp, s=20, marker=mk, facecolors='white', edgecolors=col, linewidths=1.0, zorder=3)
        a.scatter(d[rec].cov80, d[rec].gap_pp, s=20, marker=mk, color=col, edgecolors='white', linewidths=0.5, zorder=3, label=lab)
    a.axvline(0.80, color=C['ink2'], lw=0.8, ls=':'); a.axhline(0, color=C['light'], lw=0.8)
    a.set_xlabel('Coverage of the 80% intervals'); a.set_ylabel('Distribution minus median\n(CE, points of the May price)')
    a.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.45, -0.2), handletextpad=0.3); title(a, 'a', 'Calibration and value')
    J = json.load(open(B + 'risk_pair.json')); T = json.load(open(B + 'risk_information.json'))['rules']['B']['recal']['ar_by_season']
    S = list(range(2013, 2026)); h1 = np.array([T[str(s)] for s in S]); pr = np.array([J['pr36 - recal']['mean']['by_season'][str(s)] for s in S]); y = np.arange(len(S))[::-1]
    for v, off, col, mk, lab in ((h1, 0.17, C['orange'], 's', 'Distribution minus median (H1)'), (pr, -0.17, C['blue'], '^', 'Recent errors minus distribution')):
        b.hlines(y + off, 0, v, color=col, lw=1.3, zorder=2)
        z = np.abs(v) < 1e-9
        b.scatter(v[~z], (y + off)[~z], s=24, marker=mk, color=col, zorder=3, label=lab); b.scatter(v[z], (y + off)[z], s=20, marker=mk, facecolors='white', edgecolors=col, linewidths=1.0, zorder=3)
    b.scatter([], [], s=20, marker='o', facecolors='white', edgecolors=C['grey'], label='Hollow: no market changed its sale month')
    b.axvline(0, color=C['light'], lw=0.8); b.set_yticks(y); b.set_yticklabels([str(s) for s in S]); b.set_ylim(-0.6, len(S) - 0.4); b.grid(axis='y', visible=False)
    for s in (2024, 2025):
        b.axhspan(y[S.index(s)] - 0.45, y[S.index(s)] + 0.45, color='#efeee9', lw=0, zorder=0)
    b.set_xlabel('Mean realized value, points of the May price'); b.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.45, -0.2), handletextpad=0.3); title(b, 'b', 'The 13 season differences')
    data('figure2a_calibration_value', CV[['model', 'recal', 'regime', 'cov80', 'gap_pp']]); data('figure2b_season_differences', pd.DataFrame({'season': S, 'distribution_minus_median_pp': h1, 'recent_errors_minus_distribution_pp': pr}))
    fig.tight_layout(); fig.savefig(OUT + 'fig3_value_by_season.png'); return fig


def figure4():
    X = pd.read_csv(B + 'safety_first_audit_rows.csv'); X = X[(X.setting == 'main') & (X.fallback == 'roy')]; W0 = pd.read_csv(B + 'risk_information_rows.csv.gz')
    seasons = list(range(2013, 2026)); pos, x, mid = {}, 0.0, {}
    for s in seasons:
        ms = [m for m in MARKETS if ((W0.season == s) & (W0.unique_id == f'wfp_wheat_{m}')).any()]
        for m in ms:
            pos[(f'wfp_wheat_{m}', s)] = x; x += 1
        mid[s] = x - len(ms) / 2 - 0.5; x += 0.9
    ways = {'median': ('Median alone', C['ink2'], 'o', 30), 'recal': ('Recalibrated distribution', C['orange'], 's', 17), 'pr36': ('Recent errors', C['blue'], '^', 20)}
    fig, (a, v, b) = plt.subplots(3, 1, figsize=(W, 6.2), sharex=True, gridspec_kw={'height_ratios': [1.4, 1.05, 0.95]})
    K = W0.pivot(index=['unique_id', 'season'], columns='way', values='k_B')
    for key, r in K.iterrows():
        k = r[['median', 'recal', 'pr36']].to_numpy(float); px = pos[key]
        if k.min() == k.max():
            a.scatter([px], [k[0]], s=13, color=C['light'], lw=0, zorder=2); continue
        a.vlines(px, k.min(), k.max(), color=C['light'], lw=0.9, zorder=1)
        a.scatter([px], [r['median']], s=34, marker='o', facecolors='white', edgecolors=C['ink2'], linewidths=1.0, zorder=3)
        for w in ('recal', 'pr36'):
            a.scatter([px], [r[w]], s=ways[w][3], marker=ways[w][2], color=ways[w][1], lw=0, zorder=4 if w == 'recal' else 5)
    a.set_yticks(range(9)); a.set_yticklabels(MONTHS); a.set_ylim(-0.6, 8.6); a.set_ylabel('Month of sale'); title(a, 'a', 'Monthly rule (rule B): when each market sells')
    a.scatter([], [], s=13, color=C['light'], label='All three the same'); a.scatter([], [], s=34, marker='o', facecolors='white', edgecolors=C['ink2'], label='Median alone')
    for w in ('recal', 'pr36'):
        a.scatter([], [], s=ways[w][3], marker=ways[w][2], color=ways[w][1], label=ways[w][0])
    a.legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.09), ncol=4, handletextpad=0.2, columnspacing=1.2)
    # value of the changed sales: recent errors minus distribution, by whose advice left the month of the other two (decision_accounting.py)
    T3 = pd.read_csv(B + 'three_way_cases.csv'); T3['unique_id'] = 'wfp_wheat_' + T3.market; J3 = json.load(open(B + 'decision_accounting.json'))['r_minus_d']
    kinds = {'only the recent errors': (C['blue'], '', 'Only the recent errors chose another month'), 'only the distribution': (C['orange'], '////', 'Only the distribution did'), 'all three differ': (C['aqua'], 'xxxx', 'All three months differ')}
    for kind, (col, ha, lab) in kinds.items():
        d = T3[T3.pattern == kind]; v.bar([pos[(q.unique_id, q.season)] for q in d.itertuples()], d.r_minus_d, width=0.8, facecolor='white' if ha else col, edgecolor=col, hatch=ha, linewidth=0.8, label=lab, zorder=3)
    two = T3[(T3.season == 2025) & (T3.r_minus_d > 1)]; assert sorted(two.market) == ['Lahore', 'Multan']
    for q, (dx, ha_) in zip(two.sort_values('market').itertuples(), ((-0.7, 'right'), (0.7, 'left'))):
        v.text(pos[(q.unique_id, q.season)] + dx, q.r_minus_d - 1, f'{q.market}\n{q.r_minus_d:+.1f}', ha=ha_, va='top', fontsize=7.5, color=C['ink'])
    q1, q2 = J3['sales'], J3['seasons']
    v.text(0.012, 0.95, f"{q1['changed']} of 60 sales differ: {q1['better']} better, {q1['worse']} worse with recent errors\n13 harvests: {q2['better']} better, {q2['worse']} worse, {q2['equal']} equal", transform=v.transAxes, fontsize=7.5, va='top', color=C['ink2'])
    v.axhline(0, color=C['light'], lw=0.8); v.set_ylim(-28, 70); v.set_ylabel('Recent errors minus\ndistribution (points)'); title(v, 'b', 'Monthly rule: what the changed sales earned'); v.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(0.0, 0.80), handletextpad=0.5, labelspacing=0.3)
    R = {w: X[X.way == w].set_index(['unique_id', 'season']) for w in ways}
    for key, px in pos.items():
        d = {w: 100 * max(R[w].loc[key].b - R[w].loc[key].V, 0) for w in ways}; fb = {w: bool(R[w].loc[key].any_fallback) for w in ways}
        if max(d.values()) < 1e-9 and not any(fb.values()):
            b.scatter([px], [0], s=13, color=C['light'], lw=0, zorder=2); continue
        b.vlines(px, 0, max(d.values()), color=C['light'], lw=0.9, zorder=1)
        for (w, (lab, col, mk, sz)), dx in zip(ways.items(), (0, -0.0, 0.0)):
            b.scatter([px + dx], [d[w]], s=sz if w != 'median' else 34, marker=mk, facecolors='white' if fb[w] else col, edgecolors=col, linewidths=1.0, zorder={'median': 3, 'recal': 4, 'pr36': 5}[w])
    b.scatter([], [], s=24, marker='D', facecolors='white', edgecolors=C['grey'], label='Hollow: the rule needed its fallback'); b.scatter([], [], s=24, marker='D', color=C['grey'], label='Filled: it did not')
    b.set_ylabel('Shortfall below cost\n(% of the May price)'); b.set_ylim(-1.8, None); title(b, 'c', 'Safety-first rule: sales below the cost of production'); b.legend(fontsize=7.5, loc='upper left', handletextpad=0.2)
    for ax in (a, v, b):
        ax.grid(axis='x', visible=False)
        for i, s in enumerate(seasons):
            if i % 2 == 0:
                q = [v for (u, t), v in pos.items() if t == s]; ax.axvspan(min(q) - 0.95, max(q) + 0.95, color='#f4f3ef', lw=0, zorder=0)
    b.set_xticks([mid[s] for s in seasons]); b.set_xticklabels([str(s) for s in seasons]); [ax.tick_params(axis='x', length=0) for ax in (a, v, b)]; b.set_xlim(-1, x + 1.6)
    kind_of = {(q.unique_id, q.season): (q.pattern, q.r_minus_d) for q in T3.itertuples()}
    data('figure3_sixty_market_seasons', pd.DataFrame([dict(market=u_.replace('wfp_wheat_', ''), season=s_, whose_month_differs=kind_of.get((u_, s_), ('none', 0.0))[0], recent_errors_minus_distribution_pp=kind_of.get((u_, s_), ('none', 0.0))[1], **{f'sale_month_{w}': MONTHS[int(K.loc[(u_, s_), w])] for w in ways},
                                                            **{f'shortfall_pct_{w}': 100 * max(R[w].loc[(u_, s_)].b - R[w].loc[(u_, s_)].V, 0) for w in ways}, **{f'fallback_{w}': bool(R[w].loc[(u_, s_)].any_fallback) for w in ways}) for u_, s_ in pos]))
    fig.tight_layout(); fig.savefig(OUT + 'fig4_sixty_market_seasons.png'); return fig


def figure5():
    A = pd.read_csv(B + 'ablation_decisions.csv'); A = A[(A.tier == 'primary') & (A.gamma == 2) & (A.form == 'prob')]
    sc = A.groupby(['model', 'season']).V.apply(lambda v: 100 * (u_inv(u(v.to_numpy(), 2).mean(), 2) - 1)).unstack('model'); H = json.load(open(B + 'world_price_checks.json'))['concentration']
    fig, ax = plt.subplots(figsize=(W, 2.9)); xs = np.arange(len(sc.index)); wd = 0.26
    for i, (m, lab, c, ha) in enumerate((('m5_full', 'Full M5', C['blue'], ''), ('m5_nofloor', 'Without the support-price floor', C['aqua'], '////'), ('m5_nogap', 'Without the world-price term', C['grey'], ''))):
        ax.bar(xs + (i - 1) * wd, (sc[m] - sc['sarima']).to_numpy(), width=wd - 0.03, facecolor='white' if ha else c, edgecolor=c, hatch=ha, linewidth=0.8, label=lab, zorder=3)
    assert abs((sc['m5_full'] - sc['sarima']).mean() - H['mean']) < 1e-6
    ax.axhline(0, color=C['light'], lw=0.8); ax.set_xticks(xs); ax.set_xticklabels([str(s) for s in sc.index]); ax.set_ylabel('CE gain minus SARIMA (points)'); ax.grid(False, axis='x'); ax.legend(fontsize=7.5, loc='upper left', frameon=True, facecolor='white', edgecolor='none', framealpha=1)
    ax.text(0.40, 0.60, f"Full M5: mean {H['mean']:+.2f} points.\n2022 and 2025 give {H['two_year_share_pct']:.0f}% of the total;\nwithout them the mean is {H['mean_without']:+.2f}.", transform=ax.transAxes, fontsize=7.5, color=C['ink'], va='center', ha='left', bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
    data('figureS_m5_by_season', pd.DataFrame({'season': sc.index, 'full_m5_pp': (sc.m5_full - sc.sarima).to_numpy(), 'without_floor_pp': (sc.m5_nofloor - sc.sarima).to_numpy(), 'without_world_price_pp': (sc.m5_nogap - sc.sarima).to_numpy()}))
    fig.tight_layout(); fig.savefig(OUT + 'fig5_m5_by_season.png'); return fig


def figure6():
    SV = pd.read_csv(B + 'support_price_value.csv'); SV = SV[SV.model == 'm5_nofloor+R']; years = list(range(2013, 2027)); at = {y: i for i, y in enumerate(years)}; at[2027] = len(years) + 0.8
    fig, axes = plt.subplots(2, 1, figsize=(W, 5.2), sharex=True, sharey=True)
    for ax, (lead, t, l) in zip(axes, (('aug', 'Seen from August, nine months before the harvest', 'a'), ('apr', 'Seen from April, one month before the harvest', 'b'))):
        d = SV[SV.lead == lead].set_index('season'); xs = np.array([at[s] for s in d.index])
        ax.bar(xs, d.transfer, width=0.66, color=C['blue'], edgecolor='white', linewidth=0.6, zorder=3, label='Transfer: support price above the expected price')
        ax.bar(xs, d.insurance, bottom=d.transfer, width=0.66, facecolor='#bfe3d5', edgecolor=C['aqua'], linewidth=0.7, zorder=3, label='Insurance: pays only because the price is uncertain')
        ax.scatter(xs, d.point, marker='_', s=110, linewidths=1.6, color=C['ink'], zorder=5, label='Value with the median forecast alone')
        rz = d.realized.dropna(); ax.scatter([at[s] for s in rz.index], rz, s=26, marker='D', color=C['orange'], edgecolors='white', linewidths=0.7, zorder=6, label='Hypothetical shortfall at the May price, full access')
        ax.text(at[2025], 0.6, 'no support price', ha='center', va='bottom', rotation=90, fontsize=7, color=C['ink2']); ax.axvline(at[2026] + 0.9, color=C['grey'], lw=0.8, ls='--')
        if lead == 'aug':
            ax.text(at[2027], d.loc[2027].payment + 0.5, f"{d.loc[2027].payment:.1f}", ha='center', va='bottom', fontsize=7.5, color=C['ink']); ax.text(at[2027], 25.6, 'forecast\nonly', ha='center', va='top', fontsize=7, color=C['ink2'])
        else:
            ax.text(at[2027], 0.6, 'not yet known', ha='center', va='bottom', rotation=90, fontsize=7, color=C['ink2'])
        ax.text(at[2024] + 0.3, d.loc[2024].realized, f"{d.loc[2024].realized:.1f}", ha='left', va='center', fontsize=7.5, color=C['ink'])
        title(ax, l, t); ax.set_ylabel('Percent of the May price'); ax.set_ylim(0, 26)
    h, lb = axes[0].get_legend_handles_labels(); o = [lb.index(x) for x in ('Transfer: support price above the expected price', 'Insurance: pays only because the price is uncertain', 'Value with the median forecast alone', 'Hypothetical shortfall at the May price, full access')]
    fig.legend([h[i] for i in o], [lb[i] for i in o], fontsize=7.5, loc='upper center', ncol=2, handletextpad=0.4, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    axes[1].set_xticks([at[y] for y in years + [2027]]); axes[1].set_xticklabels([str(y) for y in years + [2027]]); axes[1].set_xlabel('Harvest year')
    data('figureS_guarantee_value', SV[SV.lead.isin(['aug', 'apr'])].rename(columns={'season': 'harvest', 'point': 'value_at_median_pct', 'realized': 'hypothetical_shortfall_pct', 'transfer': 'transfer_pct', 'insurance': 'insurance_pct'})[['lead', 'harvest', 'transfer_pct', 'insurance_pct', 'value_at_median_pct', 'hypothetical_shortfall_pct']])
    fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(OUT + 'fig6_guarantee_value.png'); return fig


def figure_gap():
    G = pd.read_csv(B + 'gap_by_harvest.csv'); x = np.arange(len(G)); col = [C['orange'] if y in (2022, 2025) else C['blue'] for y in G.season]
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(W * 0.86, 4.6), sharex=True, gridspec_kw={'height_ratios': [1, 0.75, 1]})
    a.bar(x, G.gap_pct, width=0.62, color=col, zorder=3); a.set_ylabel('Percent'); title(a, 'a', 'Gap to the world price in May, relative to its average up to then')
    b.bar(x, G.m5_later, width=0.62, color=col, zorder=3); b.bar(x, -G.m5_earlier, width=0.62, facecolor='white', edgecolor=col, hatch='////', linewidth=0.8, zorder=3)
    b.set_yticks([-3, 0, 3]); b.set_yticklabels(['3 earlier', '0', '3 later']); b.set_ylim(-4, 5); b.set_ylabel('Markets'); title(b, 'b', 'Markets in which M5 sold later or earlier than SARIMA')
    c.bar(x, G.gain, width=0.62, color=col, zorder=3); c.set_ylabel('Points'); title(c, 'c', 'M5 minus SARIMA, seasonal CE')
    for ax in (a, b, c):
        ax.axhline(0, color=C['grey'], lw=0.8, zorder=4); ax.grid(axis='x', visible=False); ax.tick_params(axis='x', length=0)
    for ax, v, dy in ((a, G.gap_pct, 3), (c, G.gain, 2)):
        for i, z in enumerate(v):
            ax.text(i, z + (dy if z >= 0 else -dy), (f'{z:+.0f}' if abs(z) >= 9.5 else f'{z:+.1f}' if abs(z) > 0.05 else '0').replace('-', '−'), ha='center', va='bottom' if z >= 0 else 'top', fontsize=7, color=C['ink2'])
    a.set_ylim(-62, 72); c.set_ylim(-13, 46); c.set_xticks(x); c.set_xticklabels([str(y) for y in G.season]); c.set_xlabel('Harvest')
    data('figureS_gap_by_harvest', G[['season', 'markets', 'gap_pct', 'plain_gap_pct', 'different_months', 'm5_later', 'm5_earlier', 'gain']]); fig.tight_layout(); fig.savefig(OUT + 'figs_gap_by_harvest.png'); return fig


def figure_us():
    """The registered U.S. test: 42 yearly differences (a); its estimates and combined intervals next to those of the Pakistani sample (b).
    v1.29: a third Pakistani row with the inputs of the U.S. test for the two tree models; the comparison U2 is in the table only."""
    U = json.load(open(B + '../external_us/results/us_results.json')); K = json.load(open(B + '../external_us/results/bridge_pakistan.json')); A = U['all crops']; P = A['primary']
    S = json.load(open(B + 'same_inputs.json'))['contrasts']['seven']['A']                          # v1.29: the seven model families with the inputs of the U.S. test
    pk = lambda q, r: [(f'Pakistan, {n}', 'pk', K[k][q]['mean']['mean'], *K[k][q]['mean']['ci90']) for n, k in (('eleven models', 'eleven models (paper)'), ('seven models, original inputs', 'seven price-only models'))] + [('Pakistan, seven models, U.S. inputs', 'pk', S[r]['mean'], *S[r]['ci90'])]
    us = lambda lab, d, kind='us': (lab, kind, d['mean'], *d['wide90']); crops = [us(f'     {c} alone', U[c]['primary'], 'crop') for c in ('wheat', 'corn', 'soybeans')]
    G = [('Recent errors minus the distribution (main test)', pk('pr36 - recal', 'R - D') + [us('United States, seven models', P)] + crops),
         ('Distribution minus the median (H1 and U1)', pk('recal - median', 'D - M') + [us('United States, seven models', A['secondary']['S1'])])]
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 5.2), gridspec_kw={'height_ratios': [1, 1.62]}); yr = sorted(P['by_season']); d = np.array([P['by_season'][y] for y in yr]); x = np.arange(len(yr))
    a.bar(x, d, width=0.7, color=[C['blue'] if v > 0 else C['grey'] for v in d], zorder=3); a.axhline(0, color=C['grey'], lw=0.8, zorder=4)
    a.set_xticks([i for i, y in enumerate(yr) if int(y) % 5 == 0]); a.set_xticklabels([y for y in yr if int(y) % 5 == 0]); a.set_ylabel('Points of the harvest price'); a.grid(False, axis='x'); a.set_ylim(-5.4, 5.4); a.set_xlim(-0.8, len(yr) - 0.2)
    a.text(0.4, 5.1, 'recent errors earned more', fontsize=7.5, color=C['blue'], va='top'); a.text(0.4, -5.1, 'distribution earned more', fontsize=7.5, color=C['ink2'], va='bottom'); title(a, 'a', 'The 42 U.S. harvests: recent errors minus the distribution')
    y, rows, LX, L, WD = 0.0, [], -0.93, 0.405, 0.36                       # LX: left edge of the labels in units of the panel's width
    b.axvspan(-1, 1, color='#e6e5e0', alpha=0.75, lw=0, zorder=0); b.axvline(0, color=C['grey'], lw=0.8, zorder=1)
    for head, group in G:
        b.text(LX, y, head, transform=b.get_yaxis_transform(), fontsize=8, color=C['ink'], va='center', ha='left'); y -= 1
        for lab, kind, m, lo, hi in group:
            col, mk, ms, fc = {'pk': (C['orange'], 's', 4.4, 'white'), 'us': (C['blue'], 'o', 5.6, C['blue']), 'crop': (C['blue'], 'o', 4.0, 'white')}[kind]
            b.plot([lo, hi], [y, y], color=col, lw=2.0 if kind == 'us' else 1.2, zorder=3, solid_capstyle='butt'); b.plot([m], [y], mk, ms=ms, mfc=fc, mec=col, mew=1.2, zorder=4)
            b.text(6.55, y, f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'.replace('-', '−').replace('+0.00 (', '0.00 (').replace('−0.00 (', '0.00 ('), fontsize=7.5, va='center', ha='left', color=C['ink'])
            b.text(LX + 0.03, y, lab, transform=b.get_yaxis_transform(), fontsize=7.5, va='center', ha='left', color=C['ink2']); rows.append((head, lab.strip(), m, lo, hi)); y -= 1
        y -= 0.45
    b.set_ylim(y + 0.7, 0.8); b.set_xlim(-3, 6.4); b.set_yticks([]); b.grid(False); b.grid(True, axis='x'); b.spines['left'].set_visible(False); b.set_xlabel('Points of the harvest price')
    b.set_title('(b) Pakistan, 13 harvests, and the United States, 42 harvests', fontsize=8.5, color=C['ink'], loc='left', x=LX); b.text(1.12, 0, 'gray band: margin of one point', fontsize=7, color=C['ink2'], ha='left', va='center', bbox=dict(facecolor='white', edgecolor='none', pad=1.2))
    data('figure4_us_test_by_harvest', pd.DataFrame({'harvest': yr, 'recent_errors_minus_distribution_pp': d})); data('figure4_us_test_intervals', pd.DataFrame(rows, columns=['comparison', 'sample', 'mean_pp', 'lower_90', 'upper_90']))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.957, bottom=0.085, hspace=0.27); q = b.get_position(); b.set_position([L, q.y0, WD, q.height]); fig.savefig(OUT + 'fig_us_test.png'); return fig


def figure_split():
    """What the strategies between the median and the distribution gain over the median's advice, for risk aversion 1 to 5 (a, b); the lead of every version over half at harvest at both times of decision, with
    and without the harvest of 2008 (c); average revenue next to its swing between harvests (d)."""
    NOW, LAG, G4 = 'in the month of the sale', 'a month before the sale', 4; read = lambda f: json.load(open(B + f)); U, K, E = read('../external_us/results/us_orders.json')[NOW], read('split_orders.json')[NOW], read('versions_over_half.json')
    T = {'United States': read('../external_us/results/us_split.json')[NOW], 'Pakistan': read('value_split.json')[NOW]}
    g = np.arange(1, 6); rows = []; who = [('half at harvest, no forecast of the risk', C['orange'], 'D', 'white'), ('size of the risk, in parts', C['blue'], 'o', C['blue']), ('whole distribution, in parts', C['aqua'], 's', C['aqua'])]
    fig = plt.figure(figsize=(W, 5.55)); ax = [fig.add_axes(r) for r in ([0.082, 0.647, 0.405, 0.303], [0.575, 0.647, 0.405, 0.303], [0.292, 0.118, 0.318, 0.350], [0.705, 0.118, 0.285, 0.350])]
    for q, J, where, key, lim in ((ax[0], U, 'United States', 'wide90', (-1.9, 3.95)), (ax[1], K, 'Pakistan', 'ci90', (-3.6, 5.6))):
        q.axhline(0, color=C['grey'], lw=0.8, zorder=1); gain = [[J['gamma'][str(x)]['half at harvest over the median']['sure'] for x in g], [J['gamma'][str(x)]['the size over the median']['sure'] for x in g], [T[where]['gamma'][str(x)]['total']['sure'] for x in g]]
        for i, ((name, col, mk, fc), o) in enumerate(zip(who, gain)):
            x = g + (i - 1) * 0.2; m = np.array([v['mean'] for v in o]); e = np.array([v[key] for v in o])
            q.vlines(x, e[:, 0], e[:, 1], color=col, lw=1.1, alpha=0.8, zorder=2); q.plot(x, m, ls='', marker=mk, ms=4.4 if mk != 'D' else 4.0, color=col, mfc=fc, mew=1.1, zorder=4)
            rows += [{'panel': where, 'risk_aversion': int(a), 'farmer': name, 'gain_percent_of_the_harvest_price': v['mean'], 'lower_90': v[key][0], 'upper_90': v[key][1]} for a, v in zip(g, o)]
        q.set_xticks(g); q.set_xlim(0.55, 5.45); q.set_ylim(*lim); q.set_xlabel('Relative risk aversion'); q.grid(False, axis='x')
    ax[0].set_ylabel('Gain over the median, percent'); title(ax[0], 'a', 'United States, 42 harvests'); title(ax[1], 'b', 'Pakistan, 13 harvests')
    fig.legend([plt.Line2D([], [], color=c, marker=m, ms=4.6, lw=1.1, mfc=f) for _, c, m, f in who], [n for n, *_ in who], loc='upper center', bbox_to_anchor=(0.525, 0.582), ncol=3, fontsize=7.4, handlelength=1.8, columnspacing=1.6)
    q = ax[2]; lines = [('Pakistan', 'N', 'size of the forecast, in parts'), ('United States', 'N', 'size of the forecast, in parts'), ('United States', 'D', 'whole distribution, in parts'), ('United States', 'O', 'size of the forecast, one sale'), ('United States', 'Z', 'size of past errors, in parts'),
                        ('United States', 'Y', 'usual size, in parts'), ('United States', 'S', 'discount, one sale')]
    q.axvline(0, color=C['grey'], lw=0.8, zorder=1); at = [7.55] + [5.4 - k for k in range(6)]
    for y, (land, n, name) in zip(at, lines):
        for time, off, col, fc in ((NOW, 0.17, C['blue'], C['blue']), (LAG, -0.17, C['ink2'], 'white')):
            o = E[land][time]['over half at harvest'][n]['4']; z = o['all harvests']; lo, hi = z.get('wide90', z['ci90']); q.hlines(y + off, lo, hi, color=col, lw=1.1, alpha=0.8, zorder=2); q.plot([z['mean']], [y + off], 'o', ms=4.0, color=col, mfc=fc, mew=1.0, zorder=4); no8 = o.get('without 2008')
            if no8:
                q.plot([no8['mean']], [y + off], '|', ms=6.2, mew=1.5, color=C['ink'], zorder=5)
            rows.append({'panel': f'lead over half at harvest, risk aversion 4, {land}, every decision {time}', 'risk_aversion': 4, 'farmer': name, 'gain_percent_of_the_harvest_price': z['mean'], 'lower_90': lo, 'upper_90': hi, 'gain_without_2008': no8['mean'] if no8 else None})
        q.text(-0.035, y, name, transform=q.get_yaxis_transform(), fontsize=7.3, color=C['ink'], ha='right', va='center')
    for y, land in ((8.35, 'Pakistan'), (6.2, 'United States')):
        q.text(-0.035, y, land, transform=q.get_yaxis_transform(), fontsize=7.3, color=C['ink2'], ha='right', va='center', style='italic')
    key = [plt.Line2D([], [], color=C['blue'], marker='o', ms=4.0, lw=1.1), plt.Line2D([], [], color=C['ink2'], marker='o', ms=4.0, lw=1.1, mfc='white'), plt.Line2D([], [], color=C['ink'], marker='|', ms=6.2, mew=1.5, ls='')]
    q.legend(key, ['decisions in the\nmonth of the sale', 'a month earlier', 'without 2008'], loc='lower right', bbox_to_anchor=(1.09, 0.13), fontsize=6.9, handlelength=1.5, handletextpad=0.5, labelspacing=0.45, frameon=True, facecolor='white', edgecolor='none', framealpha=1).set_zorder(1.2)      # behind the intervals, in front of the grid
    q.set_yticks([]); q.spines['left'].set_visible(False); q.grid(False, axis='y'); q.set_ylim(-0.1, 8.8); q.set_xlim(-1.45, 2.1); q.set_xticks([-1, 0, 1, 2]); q.set_xlabel('Lead, percent of the harvest price'); q.set_title('(c) Lead over half at harvest, risk aversion 4', fontsize=8.5, color=C['ink'], loc='left', x=-0.845)
    q, R = ax[3], T['United States']['average revenue and its swing']['4']; v = {k: (R[k]['sd'], R[k]['mean']) for k in ('M', 'H', 'N', 'D')}; v['0'] = (0.0, 0.0); q.plot([0, v['M'][0]], [0, v['M'][1]], color=C['light'], lw=1.4, zorder=1)
    X = pd.read_csv(B + '../external_us/results/us_orders_sales.csv.gz'); y = X[(X.before == 0) & (X.gamma == G4) & (X.farmer == 'O')].groupby(['season', 'group']).V.mean().groupby('season').mean(); v['O'] = (100 * float(y.std(ddof=1)), 100 * float(y.mean() - 1))
    text = {'0': ('sale at harvest', C['ink2'], 'o', C['ink2'], (0.55, -0.13), 'left', False), 'H': ('half at harvest', C['orange'], 'D', 'white', (4.75, 0.78), 'left', False), 'M': ('median', C['ink2'], 'o', C['ink2'], (8.05, 2.02), 'center', False), 'O': ('size, one sale', C['blue'], '^', C['blue'], (4.3, 2.24), 'center', True),
            'N': ('size,\nin parts', C['blue'], 'o', C['blue'], (2.35, 1.80), 'center', True), 'D': ('distribution,\nin parts', C['aqua'], 's', C['aqua'], (2.05, 1.27), 'center', True)}
    for k, (name, col, mk, fc, xy, ha, lead) in text.items():
        q.plot(*v[k], ls='', marker=mk, ms={'D': 4.0, 's': 4.6, 'o': 4.2, '^': 4.8}[mk], color=col, mfc=fc, mew=1.0, zorder=4 if k != 'N' else 5)
        q.annotate(name, v[k], xytext=xy, textcoords='data', fontsize=7.2, color=C['ink'], ha=ha, va='center', linespacing=0.95, arrowprops=dict(arrowstyle='-', color=C['grey'], lw=0.7, shrinkA=1, shrinkB=3) if lead else None, zorder=3)
        rows.append({'panel': 'United States, risk aversion 4: annual averages of revenue', 'risk_aversion': 4, 'farmer': name.replace('\n', ' '), 'mean_over_a_harvest_sale_pp': v[k][1], 'standard_deviation_between_harvests_pp': v[k][0]})
    q.set_xlim(-0.5, 9.4); q.set_ylim(-0.28, 2.5); q.set_xticks([0, 2, 4, 6, 8]); q.set_xlabel('Standard deviation of\nannual averages, points'); q.set_ylabel('Mean, points'); title(q, 'd', 'U.S. revenue over a harvest sale')
    data('figure5_value_split', pd.DataFrame(rows)); fig.savefig(OUT + 'fig_value_split.png'); return fig


def figure_wrong_size():
    """What a wrong size of the risk costs a farmer who sells in parts by a normal distribution: the value with the size of the forecast minus the value with another size, risk aversion 4."""
    NOW = 'in the month of the sale'; read = lambda f: json.load(open(B + f)); U, K = read('../external_us/results/us_orders.json')[NOW], read('split_orders.json')[NOW]; F = ['0', '0.25', '0.5', '0.75', '1', '1.25', '1.5', '2', '3']; x = np.array([float(k) for k in F]); rows = []
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={'wspace': 0.2})
    for q, J, where, key, col, lim, letter, n in ((ax[0], U, 'United States', 'wide90', C['blue'], (-0.75, 2.65), 'a', 42), (ax[1], K, 'Pakistan', 'ci90', C['ink2'], (-2.6, 5.2), 'b', 13)):
        o = [J['gamma']['4']['the size over the median']['sure'] if k == '0' else None if k == '1' else J['right size minus a wrong size'][k]['4']['sure'] for k in F]; m = np.array([0.0 if v is None else v['mean'] for v in o]); e = [(0.0, 0.0) if v is None else v[key] for v in o]
        q.axhline(0, color=C['grey'], lw=0.8, zorder=1); q.axvline(1, color=C['light'], lw=1.4, zorder=0); q.vlines(x, [a for a, _ in e], [b for _, b in e], color=col, lw=1.1, alpha=0.8, zorder=2); q.plot(x, m, lw=1.1, marker='o', ms=4.4, color=col, mfc=col if where != 'Pakistan' else 'white', mew=1.0, zorder=4)
        rows += [{'country': where, 'size_that_the_farmer_believes_in': float(k), 'cost_percent_of_the_harvest_price': a, 'lower_90': b[0], 'upper_90': b[1]} for k, a, b in zip(F, m, e)]
        q.set_xticks(x[[0, 2, 4, 6, 7, 8]]); q.set_xticklabels(['0\nmedian,\nwhole crop', '0.5', '1\nas in the\nforecast', '1.5', '2', '3']); q.set_xlim(-0.14, 3.14); q.set_ylim(*lim); q.grid(False, axis='x'); q.set_xlabel('Size of the risk that the farmer believes in'); title(q, letter, f'{where}, {n} harvests')
        q.annotate('worse than the\nforecast’s size', (0.735, 0.97), xycoords='axes fraction', fontsize=7.2, color=C['ink2'], ha='left', va='top', linespacing=0.95); q.annotate('', (0.71, 0.97), (0.71, 0.83), xycoords='axes fraction', arrowprops=dict(arrowstyle='->', color=C['ink2'], lw=0.8))
    ax[0].set_ylabel('Cost of a wrong size, percent')
    data('figureS_wrong_size', pd.DataFrame(rows)); fig.subplots_adjust(left=0.082, right=0.99, top=0.92, bottom=0.285); fig.savefig(OUT + 'fig_wrong_size.png'); return fig


def figure_second_test():
    """The second registered U.S. test (external_us2): the comparisons of the first three crops next to those of the new crops, and the lead of sales in parts by the size of the risk over half at harvest in every crop. Risk aversion 4."""
    J = json.load(open(B + '../external_us2/results/compare.json')); K = json.load(open(B + '../external_us2/results/second_test.json'))['registered']; OLD1 = json.load(open(B + 'versions_over_half.json'))['United States']['a month before the sale']['over half at harvest']['N']['4']['all harvests']; T1 = next(v for k, v in K['other tests'].items() if k.startswith('T1'))
    P = J['pairs']; pair = lambda k: (P[k]['first three crops'], P[k]['new crops']); rows = [('whole distribution\nover its median (T3)', *pair('D - M')), ('Step 1: size of the forecast,\nin parts, over half at harvest', *pair('N - H')), ('the same, decisions\na month earlier (T1)', OLD1, T1), ('size of past errors, in parts,\nover half at harvest (T2)', *pair('Z - H')), ('size of the forecast, one sale,\nover half at harvest', *pair('O - H')),
                                                                                             ('size of today over\nthe usual size', *pair('N - Y')), ('Step 2: shape of\nthe distribution', *pair('D - N'))]
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.45), gridspec_kw={'wspace': 0.42, 'width_ratios': [1.25, 1]}); T = []
    q = ax[0]; n = len(rows)
    for i, (label, a, b) in enumerate(rows):
        y = n - 1 - i
        for o, dy, col, face, who in ((a, 0.17, C['ink2'], 'white', 'winter wheat, corn, soybeans'), (b, -0.17, C['blue'], C['blue'], 'sorghum, barley, oats, spring wheat')):
            q.hlines(y + dy, *o['wide90'], color=col, lw=1.2, zorder=2); q.plot(o['mean'], y + dy, 'o', ms=4.4, color=col, mfc=face, mew=1.0, zorder=3, label=who if i == 0 else None); T.append({'panel': 'a', 'row': label.replace('\n', ' '), 'crops': who, 'mean': o['mean'], 'lower_90': o['wide90'][0], 'upper_90': o['wide90'][1]})
    q.axvspan(-0.25, 0.25, ymin=0.0, ymax=1.02 / n, color=C['light'], alpha=0.55, zorder=0, lw=0); q.axvline(0, color=C['grey'], lw=0.8, zorder=1); q.set_yticks(range(n)); q.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.4, linespacing=0.95); q.set_ylim(-0.52, n - 0.45); q.grid(False, axis='y'); q.set_xlabel('Percent of the harvest price'); title(q, 'a', 'First crops and new crops')
    q = ax[1]; S = J['single crops, N - H']; order = [('winter wheat', 'wheat'), ('corn', 'corn'), ('soybeans', 'soybeans'), ('sorghum', 'sorghum'), ('barley', 'barley'), ('oats', 'oats'), ('spring wheat', 'spring_wheat')]
    for i, (label, k) in enumerate(order):
        y, old = len(order) - 1 - i, k in ('wheat', 'corn', 'soybeans'); o = S[k]; col = C['ink2'] if old else C['blue']; q.hlines(y, *o['wide90'], color=col, lw=1.2, zorder=2); q.plot(o['mean'], y, 'o', ms=4.4, color=col, mfc='white' if old else col, mew=1.0, zorder=3)
        T.append({'panel': 'b', 'row': label, 'crops': 'first' if old else 'new', 'mean': o['mean'], 'lower_90': o['wide90'][0], 'upper_90': o['wide90'][1]})
    q.axvline(0, color=C['grey'], lw=0.8, zorder=1); q.set_yticks(range(len(order))); q.set_yticklabels([a for a, _ in order][::-1], fontsize=7.4); q.set_ylim(-0.55, len(order) - 0.45); q.grid(False, axis='y'); q.set_xlabel('Percent of the harvest price'); title(q, 'b', 'Step 1 in single crops')
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, fontsize=7.4, frameon=False, bbox_to_anchor=(0.55, -0.012), handletextpad=0.4, columnspacing=2.0)
    data('figure6_second_test', pd.DataFrame(T)); fig.subplots_adjust(left=0.212, right=0.99, top=0.932, bottom=0.198); fig.savefig(OUT + 'fig_second_test.png'); return fig


def figure_risk():
    """What a description of risk is worth to a farmer who is scored by the utility that he decides by, for risk aversion 1 to 5 (a, b), and the worst fifth of the sales (c)."""
    U, K = json.load(open(B + '../external_us/results/us_utility.json')), json.load(open(B + 'utility_value.json')); g = np.arange(1, 6); rows = []
    ways = [('D - M', 'recal', 'full distribution', C['blue'], 'o', C['blue']), ('R - M', 'pr36', 'median with recent errors', C['aqua'], 's', C['aqua']),
            ('A - M', 'pr', 'median with all past errors', C['aqua'], 's', 'white'), ('S - M', 'one number', 'median with a risk discount', C['orange'], 'D', C['orange'])]   # all past errors: since v1.31, the color of the recent errors with an open marker
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.75), gridspec_kw={'width_ratios': [1.1, 1.1, 1], 'wspace': 0.3})
    for q, J, where, key, lim in ((ax[0], U, 'United States', 'wide90', (-1.5, 3.6)), (ax[1], K, 'Pakistan', 'ci90', (-4.4, 6.9))):
        q.axhline(0, color=C['grey'], lw=0.8, zorder=1)
        for i, (lab, w, name, col, mk, fc) in enumerate(ways):
            o = [J['gamma'][str(x)]['utility'][lab] for x in g]; x = g + (i - 1.5) * 0.16; m = np.array([v['mean'] for v in o]); e = np.array([v[key] for v in o])
            q.vlines(x, e[:, 0], e[:, 1], color=col, lw=1.0, alpha=0.75, zorder=2); q.plot(x, m, ls='', marker=mk, ms=4.4 if mk != 'D' else 3.8, color=col, mfc=fc, mew=1.0, zorder=4)
            rows += [{'panel': where, 'risk_aversion': int(a), 'way': name, 'gain_over_the_median_in_utility_pp': v['mean'], 'lower_90': v[key][0], 'upper_90': v[key][1], 'gain_in_average_revenue_pp': J['gamma'][str(a)]['money'][lab]['mean']} for a, v in zip(g, o)]
        q.plot(g, [J['gamma'][str(x)]['money']['D - M']['mean'] for x in g], color=C['ink2'], lw=1.0, ls=(0, (4, 2)), zorder=3)
        q.set_xticks(g); q.set_xlim(0.55, 5.45); q.set_ylim(*lim); q.set_xlabel('Relative risk aversion'); q.grid(False, axis='x')
    ax[0].set_ylabel('Gain over the median\n(scaled utility points)'); title(ax[0], 'a', 'United States, 42 harvests'); title(ax[1], 'b', 'Pakistan, 13 harvests')
    q = ax[2]
    for w, name, col, mk, fc in [('median', 'median treated as certain', C['ink2'], None, C['ink2'])] + [(w, n, c, m, f) for _, w, n, c, m, f in ways]:
        v = [U['gamma'][str(x)]['tails'][w]['worst fifth'] for x in g]; q.plot(g, v, color=col, lw=1.2, marker=mk, ms=4.0, mfc=fc, mew=1.0, zorder=3); rows += [{'panel': 'United States, worst fifth of sales', 'risk_aversion': int(a), 'way': name, 'mean_over_a_harvest_sale_pp': x} for a, x in zip(g, v)]
    q.set_xticks(g); q.set_xlim(0.55, 5.45); q.set_ylim(-12.5, 0); q.set_xlabel('Relative risk aversion'); q.set_ylabel('Points over a sale at harvest'); q.grid(False, axis='x'); title(q, 'c', 'U.S., worst fifth of sales')
    h = [plt.Line2D([], [], color=c, marker=m, ms=4.6, lw=1.0, mfc=f) for _, _, _, c, m, f in ways] + [plt.Line2D([], [], color=C['ink2'], lw=1.0, ls=(0, (4, 2))), plt.Line2D([], [], color=C['ink2'], lw=1.2)]
    fig.legend(h, [n for _, _, n, _, _, _ in ways] + ['full distribution, average revenue (a, b)', 'median treated as certain (c)'], loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=7.4, handlelength=1.8, columnspacing=1.6, labelspacing=0.35)
    data('figureS_risk_aversion', pd.DataFrame(rows)); fig.subplots_adjust(left=0.09, right=0.99, top=0.91, bottom=0.31); fig.savefig(OUT + 'fig_risk_aversion.png'); return fig


def figure_same_average():
    """Two ways of using one forecast, compared sale by sale: how often they differ (a), how far (b), gains and losses (c), and where the gross difference cancels (d)."""
    K = json.load(open(B + 'gross_net.json'))['comparisons']; U = json.load(open(B + '../external_us/results/us_gross_net.json'))['comparisons']; us = lambda k: U[k]['states, crops, harvests']
    noise = {'Pakistan, eleven models': json.load(open(B + 'utility_value.json'))['noise']['0.01'], 'United States, seven models': json.load(open(B + '../external_us/results/us_utility.json'))['noise']['0.01']}   # v1.30: a random shift of one percent
    G = [('Distribution minus median', [('Pakistan, eleven models', K['D - M, eleven']), ('Pakistan, seven (original inputs)', K['D - M, seven']), ('United States, seven models', us('D - M'))]),
         ('Recent errors minus distribution', [('Pakistan, eleven models', K['R - D, eleven']), ('Pakistan, seven (original inputs)', K['R - D, seven']), ('United States, seven models', us('R - D'))])]
    ramp = {'unique_id': ('#c5e3d6', 'markets of a harvest (U.S.: states of a crop)'), 'crop': ('#7dbd9f', 'crops of a harvest'), 'season': ('#2f7f5f', 'harvests')}
    fig, ax = plt.subplots(1, 4, figsize=(W, 3.35), gridspec_kw={'width_ratios': [0.58, 0.58, 1.18, 1.12], 'wspace': 0.14}); a, b, c, e = ax; y, rows, num = 0.0, [], lambda v, d=1: f'{v:.{d}f}'.replace('-', '−')
    for head, group in G:
        a.text(-2.47, y, head, transform=a.get_yaxis_transform(), fontsize=8, color=C['ink'], va='center', ha='left'); y -= 0.92
        for lab, o in group:
            a.text(-2.38, y, lab, transform=a.get_yaxis_transform(), fontsize=7.5, color=C['ink2'], va='center', ha='left')
            for q, v, d in ((a, o['weighted_share_changed_pct'], 0), (b, o['gross_when_changed'], 1)):
                q.plot([0, v], [y, y], color=C['light'], lw=1.2, zorder=2); q.plot([v], [y], 'o', ms=4.6, color=C['ink2'], zorder=3); q.text(v, y + 0.2, num(v, d), fontsize=7.5, color=C['ink'], va='bottom', ha='center')
            if lab in noise:
                [q.plot([v, v], [y - 0.36, y + 0.2 if q is a else y + 0.36], color=C['orange'], lw=1.6, zorder=2.5, solid_capstyle='butt') for q, v in ((a, noise[lab]['different, percent']), (e, noise[lab]['gross']))]
            c.barh(y, o['gains'], height=0.5, color=C['blue'], zorder=2); c.barh(y, o['losses'], height=0.5, color=C['light'], zorder=2); c.plot([o['net']], [y], 'D', ms=4.2, color=C['ink'], mec='white', mew=0.6, zorder=4)
            c.text(o['gains'] + 0.1, y, f"{o['net']:+.2f}".replace('-', '−'), fontsize=7.5, color=C['ink'], va='center', ha='left')
            left = 0.0
            for k, (col, _) in ramp.items():
                v = o['cancels'].get(k, 0.0); e.barh(y, v, left=left, height=0.5, color=col, zorder=2); left += v
            e.barh(y, abs(o['net']), left=left, height=0.5, color=C['ink'], zorder=2); e.text(max(o['gross'], noise[lab]['gross'] if lab in noise else 0) + 0.1, y, num(o['gross'], 2), fontsize=7.5, color=C['ink'], va='center', ha='left')
            rows.append({'comparison': head, 'sample': lab, 'sales': o['sales'], 'sales_that_differ': o['changed'], 'share_that_differs_pct': o['weighted_share_changed_pct'], 'distance_when_different_pp': o['gross_when_changed'], 'gains_pp': o['gains'], 'losses_pp': o['losses'],
                         'net_pp': o['net'], 'gross_pp': o['gross'], 'random_shift_of_1_percent_differs_pct': noise.get(lab, {}).get('different, percent'), 'random_shift_of_1_percent_gross_pp': noise.get(lab, {}).get('gross'), 'cancels_between_markets_or_states_pp': o['cancels']['unique_id'], 'cancels_between_crops_pp': o['cancels'].get('crop'), 'cancels_between_harvests_pp': o['cancels']['season']}); y -= 0.92
        y -= 0.3
    for q in ax:
        q.set_ylim(y + 0.75, 0.45); q.set_yticks([]); q.grid(False); q.grid(True, axis='x'); q.spines['left'].set_visible(False)
    a.set_xlim(0, 42); b.set_xlim(0, 25); a.set_xticks([0, 20, 40]); b.set_xticks([0, 10, 20]); c.set_xlim(-1.75, 4.55); c.axvline(0, color=C['grey'], lw=0.8, zorder=3); e.set_xlim(0, 5.45)
    title(a, 'a', 'How often'); title(b, 'b', 'How far'); title(c, 'c', 'Gains, losses and net'); title(e, 'd', 'Where they cancel')
    a.set_xlabel('Percent of sales', fontsize=7.5); [q.set_xlabel('Points', fontsize=7.5) for q in (b, c, e)]
    h = [plt.Rectangle((0, 0), 1, 1, color=C['blue']), plt.Rectangle((0, 0), 1, 1, color=C['light']), plt.Line2D([], [], marker='D', ls='', ms=4.2, color=C['ink'], mec='white', mew=0.6)]
    fig.text(0.0, 0.012, 'Orange lines in panels a and d: the distribution against itself after a random shift of all its forecasts (standard deviation 1 percent).', fontsize=7.2, color=C['ink'])
    fig.legend(h, ['gains', 'losses', 'net difference'], loc='upper left', bbox_to_anchor=(0.0, 0.215), fontsize=7.2, handlelength=1.1, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.0, title='Panel c', title_fontsize=7.2, alignment='left')
    h = [plt.Rectangle((0, 0), 1, 1, color=col) for col, _ in ramp.values()] + [plt.Rectangle((0, 0), 1, 1, color=C['ink'])]
    fig.legend(h, ['cancels between ' + s for _, s in ramp.values()] + ['is left: the net difference without its sign'], loc='upper right', bbox_to_anchor=(1.0, 0.215), fontsize=7.2, handlelength=1.1, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.0, ncol=2, columnspacing=1.4, title='Panel d: part of the gross difference that', title_fontsize=7.2, alignment='left')
    data('figureS_gains_and_losses', pd.DataFrame(rows)); fig.subplots_adjust(left=0.275, right=0.985, top=0.93, bottom=0.345); fig.savefig(OUT + 'fig_gains_and_losses.png'); return fig


FIGURES = {'fig1_prices': figure1, 'fig3_value_by_season': figure3, 'fig4_sixty_market_seasons': figure4, 'fig5_m5_by_season': figure5, 'fig6_guarantee_value': figure6, 'figs_gap_by_harvest': figure_gap, 'fig_us_test': figure_us, 'fig_value_split': figure_split, 'fig_second_test': figure_second_test, 'fig_wrong_size': figure_wrong_size, 'fig_risk_aversion': figure_risk, 'fig_gains_and_losses': figure_same_average}
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); plt.rcParams.update(STYLE)
    for n, f in FIGURES.items():
        plt.close(f()); print(n, 'written')
    T = pd.read_csv(B + 'scores_by_tier_regime.csv'); T = T[(T.tier == 'primary') & (T.regime == 'All')].set_index('model'); base = [m for m in T.index if m + '+R' in T.index and m not in ('rw',) and not m.startswith(('chronos', 'timesfm'))]
    data('figureS_accuracy_calibration', pd.DataFrame([dict(model=m, coverage80_as_issued=T.cov80[m], coverage80_recalibrated=T.cov80[m + '+R'], quantile_score_as_issued=T.qs[m], quantile_score_recalibrated=T.qs[m + '+R']) for m in base]))
