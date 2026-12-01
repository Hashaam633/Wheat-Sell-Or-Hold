"""
Exploratory (not in the analysis plan; added in v1.11), after advice from H. Michelson and L. Cardell (University of Illinois) and
M. F. Ali (PIDE):
 (1) Cash needs and credit access. The farmer must pay C (share of the May value of the crop) in month kT.
     - no credit: if still holding grain at kT, sell enough grain then to raise C (at that month's price);
     - costly credit: borrow C at kT at the farmer's base rate plus a premium, repaid when the grain is sold.
     Before kT the rolling rule (rule B) looks ahead to the forced sale or the loan; forecasts for different months are
     paired quantile by quantile (comonotonic paths). Cash need dates: July (kT = 2, kharif planting) and November
     (kT = 6, wheat planting). C = 0.25 or 0.5. Credit premium over the base rate (policy rate + 5): 10, 25 or 50 points.
 (2) Farm-gate margin through the season. Farm-gate price = market price x (1 - m_k). A constant margin leaves every
     decision unchanged (only ratios to May matter). Scenarios: an extra harvest discount d (5 or 10 points in May, fading
     to zero by August) on top of a 10 percent margin, and a margin that widens by 5 points towards January.
Rule B, gamma 2, base costs, primary panel, seasons 2013-2025.
(3) Market and wholesale prices: WFP grain prices against the PBS wholesale series where both exist (mean of WFP/PBS - 1 over the
    months both report, and the correlation of monthly log changes), and the gap between the reported farm-gate prices at the 2025
    harvest (Rs2,100-2,300 per 40 kg; Wattoo & Ahmad, Dawn, 25 Aug 2025; Profit, 24 Apr 2025) and the May 2025 market prices.
Output: results/cash_credit_farmgate_decisions.csv, results/cash_credit_farmgate_summary.csv, results/cash_credit_farmgate.json
"""
import json
import numpy as np, pandas as pd
import decisions_v3 as DV
import score_benchmark as SB
from paths import DERIVED, RESULTS

G = 2
spread, LAM = DV.COSTS['base']
MODELS = ['ens+R', 'ens', 'm5', 'm5+R', 'sarima', 'sarima+R', 'm0', 'ecm']


def margin_factor(kind, d):
    k = np.arange(9.0)
    m = 0.10
    if kind == 'harvest':
        mk = m + d * np.maximum(0.0, 1 - k / 3)
    elif kind == 'late':
        mk = m + d * np.minimum(1.0, k / 8)
    else:
        mk = np.full(9, m)
    return (1 - mk) / (1 - mk[0])


SCEN = {'base': dict()}
for kT, tlab in [(2, 'Jul'), (6, 'Nov')]:
    for C in (0.25, 0.5):
        SCEN[f'cash{int(C*100)}_{tlab}_nocredit'] = dict(kT=kT, C=C, prem=None)
        for prem in (0.10, 0.25, 0.50):
            SCEN[f'cash{int(C*100)}_{tlab}_credit+{int(prem*100)}'] = dict(kT=kT, C=C, prem=prem)
for kind, d in [('harvest', 0.05), ('harvest', 0.10), ('late', 0.05)]:
    SCEN[f'margin_{kind}{int(d*100)}'] = dict(g=margin_factor(kind, d))


def run(R, Fq, form, r, sc):
    gf = sc.get('g', np.ones(9))
    kT, C, prem = sc.get('kT'), sc.get('C', 0.0), sc.get('prem')
    Rf = R * gf
    dist = {km: (np.exp(Fq[km][:, 9:10]) if form == 'point' else np.exp(DV.to100(Fq[km]))) for km in Fq}
    val = lambda Rk, k: DV.value(Rk, k, r, LAM)

    def loan_cost(k):                               # PV of the extra cost of a loan of C taken at kT, repaid at k
        return C / (1 + r) ** (kT / 12) * (((1 + r + prem) / (1 + r)) ** ((k - kT) / 12) - 1)

    realized, g, pending, loan, forced = 0.0, 1.0, kT is not None, False, 0.0
    for km in range(9):
        if pending and km == kT:
            pending = False
            if prem is None:
                s = min(g, C / (Rf[km] * (1 - LAM) ** km)); realized += s * val(Rf[km], km); g -= s; forced = s
            else:
                loan = True
        if g <= 1e-12:
            return realized, km, forced
        lc_now = loan_cost(km) if loan else 0.0
        if km == 8:
            return realized + g * val(Rf[8], 8) - lc_now, 8, forced
        now = DV.u(np.array([realized + g * val(Rf[km], km) - lc_now]), G).mean()
        best = -np.inf
        for k in range(km + 1, 9):
            Rk = R[km] * dist[km][k - km - 1] * gf[k]
            if pending and k > kT:
                if prem is None:
                    RT = R[km] * dist[km][kT - km - 1] * gf[kT]
                    s = np.minimum(g, C / (RT * (1 - LAM) ** kT))
                    V = realized + s * val(RT, kT) + (g - s) * val(Rk, k)
                else:
                    V = realized + g * val(Rk, k) - loan_cost(k)
            else:
                V = realized + g * val(Rk, k) - (loan_cost(k) if loan else 0.0)
            best = max(best, DV.u(V, G).mean())
        if now >= best:
            return realized + g * val(Rf[km], km) - lc_now, km, forced
    raise RuntimeError


D, price, pol = DV.load()
D = D[D.unique_id.isin(SB.PRIMARY) & D.model.isin(MODELS)]
cases = DV.build_cases(D, price)
rows = []
for (m, uid, s), (R, Fq) in cases.items():
    if not 2013 <= s <= 2025:
        continue
    r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
    for name, sc in SCEN.items():
        for form in ('point', 'prob'):
            V, k, forced = run(R, Fq, form, r, sc)
            rows.append((name, m, form, uid, s, V, k, forced))
X = pd.DataFrame(rows, columns=['scenario', 'model', 'form', 'unique_id', 'season', 'V', 'k', 'forced'])
X.to_csv(RESULTS + 'cash_credit_farmgate_decisions.csv', index=False, float_format='%.10g')

# check: the base scenario must reproduce the paper's rule-B decisions
ref = pd.read_csv(SB.B + 'decisions_v3_summary.csv')
ref = ref[(ref.tier == 'primary') & (ref.gamma == 2) & (ref.costs == 'base') & (ref.rule == 'B')].set_index(['model', 'form']).ce_gain_pct
ce = lambda v: 100 * (DV.u_inv(DV.u(np.asarray(v, float), G).mean(), G) - 1)
pooled = X.groupby(['scenario', 'model', 'form']).V.apply(ce)
chk = {f'{m}|{f}': (round(pooled[('base', m, f)], 4), round(ref[(m, f)], 4)) for m in ['ens+R', 'm5', 'sarima'] for f in ('point', 'prob')}
print('base check (ours, paper):', chk)

sce = X.groupby(['scenario', 'model', 'form', 'season']).V.apply(ce)
out = []
for name in SCEN:
    row = {'scenario': name}
    for m in ['m5', 'm5+R', 'ens+R', 'sarima', 'm0', 'ecm']:
        for f in ('point', 'prob'):
            row[f'{m}|{f}'] = pooled[(name, m, f)]
    for m in ['ens+R', 'm5', 'm5+R', 'sarima']:
        x = (sce.loc[(name, m, 'prob')] - sce.loc[(name, m, 'point')]).dropna()
        row[f'gap_{m}'] = x.mean(); row[f'p_gap_{m}'] = DV.signflip_p(x.to_numpy())
        row[f'w_{m}'] = int((x > 1e-9).sum()); row[f'l_{m}'] = int((x < -1e-9).sum())
    x = (sce.loc[(name, 'm5', 'prob')] - sce.loc[(name, 'sarima', 'prob')]).dropna()
    row['m5_vs_sarima'] = x.mean(); row['p_m5_vs_sarima'] = DV.signflip_p(x.to_numpy())
    q = X[(X.scenario == name) & (X.model == 'm5') & (X.form == 'prob')]
    row['m5_prob_forced_share'] = float((q.forced > 0).mean()); row['m5_prob_mean_k'] = float(q.k.mean())
    q = X[(X.scenario == name) & (X.model == 'ens+R') & (X.form == 'prob')]
    row['ensR_prob_forced_share'] = float((q.forced > 0).mean())
    out.append(row)
T = pd.DataFrame(out)
T.to_csv(RESULTS + 'cash_credit_farmgate_summary.csv', index=False, float_format='%.10g')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
cols = ['scenario', 'm5|point', 'm5|prob', 'ens+R|point', 'ens+R|prob', 'sarima|prob', 'm0|prob']
print(T[cols].round(2).to_string(index=False))
cols = ['scenario', 'gap_ens+R', 'p_gap_ens+R', 'w_ens+R', 'l_ens+R', 'gap_m5', 'p_gap_m5', 'w_m5', 'l_m5', 'gap_m5+R', 'p_gap_m5+R', 'm5_vs_sarima', 'p_m5_vs_sarima', 'm5_prob_forced_share', 'm5_prob_mean_k']
print(T[cols].round(3).to_string(index=False))

# ---------------------------------------------------------------- numbers for the paper (Section 4.2 and Section 7.9)
for k, (ours, paper) in chk.items():
    assert abs(ours - paper) < 1e-9, (k, ours, paper)       # the base scenario reproduces the paper's rule-B results
TT = T.set_index('scenario')
LAB = {'nocredit': 'No credit', 'credit+10': 'Credit, +10 points', 'credit+25': 'Credit, +25 points', 'credit+50': 'Credit, +50 points'}
MON = {'Jul': 'July', 'Nov': 'November'}
cash = []
for C in (25, 50):
    for tl in ('Jul', 'Nov'):
        for cr in ('nocredit', 'credit+10', 'credit+25', 'credit+50'):
            r = TT.loc[f'cash{C}_{tl}_{cr}']
            cash.append(dict(C=C, T=MON[tl], credit=LAB[cr], m5=r['m5|prob'], ens=r['ens+R|prob'], gap_ens=r['gap_ens+R'], p_gap_ens=r['p_gap_ens+R'],
                             gap_m5=r['gap_m5'], p_gap_m5=r['p_gap_m5'], m5s=r['m5_vs_sarima'], p_m5s=r['p_m5_vs_sarima'], forced=r['m5_prob_forced_share']))
MLAB = [('base', 'Constant margin (as in the paper)'), ('margin_harvest5', 'Extra 5-point discount at harvest, fading by August'),
        ('margin_harvest10', 'Extra 10-point discount at harvest, fading by August'), ('margin_late5', 'Margin widens by 5 points by January')]
margin = [dict(label=lab, m5=TT.loc[k, 'm5|prob'], ens=TT.loc[k, 'ens+R|prob'], gap_ens=TT.loc[k, 'gap_ens+R'], p_gap_ens=TT.loc[k, 'p_gap_ens+R'],
               gap_m5=TT.loc[k, 'gap_m5'], p_gap_m5=TT.loc[k, 'p_gap_m5'], m5s=TT.loc[k, 'm5_vs_sarima'], p_m5s=TT.loc[k, 'p_m5_vs_sarima']) for k, lab in MLAB]
cr = [r for r in cash if r['credit'] != 'No credit']
summary = dict(n_cash=len(cash), m5s_pos=sum(r['m5s'] > 0 for r in cash), m5s_sig=sum(r['m5s'] > 0 and r['p_m5s'] < 0.05 for r in cash),
               ens_gap_pos_credit=sum(r['gap_ens'] > 0 for r in cr), n_credit=len(cr), ens_gap_sig=sum(r['p_gap_ens'] < 0.05 for r in cash),
               m5_gap_pos=sum(r['gap_m5'] > 0 for r in cash), m5_gap_sig=sum(r['p_gap_m5'] < 0.05 for r in cash),
               ens_gap_max=max(r['gap_ens'] for r in cash), ens_gap_min=min(r['gap_ens'] for r in cash),
               forced_jul=[min(r['forced'] for r in cash if r['T'] == 'July' and r['credit'] == 'No credit'), max(r['forced'] for r in cash if r['T'] == 'July' and r['credit'] == 'No credit')],
               forced_nov=[min(r['forced'] for r in cash if r['T'] == 'November' and r['credit'] == 'No credit'), max(r['forced'] for r in cash if r['T'] == 'November' and r['credit'] == 'No credit')],
               base_m5=TT.loc['base', 'm5|prob'], base_ens=TT.loc['base', 'ens+R|prob'], base_m5s=TT.loc['base', 'm5_vs_sarima'], base_p_m5s=TT.loc['base', 'p_m5_vs_sarima'])
# WFP grain prices against the PBS wholesale series (all months both report)
pan = pd.read_csv(DERIVED + 'colab_panel.csv'); pan['ym'] = pd.PeriodIndex(pd.to_datetime(pan.ds), freq='M')
wvp = {}
for c in ('Lahore', 'Multan', 'Peshawar'):
    w = pan[pan.unique_id == f'wfp_wheat_{c}'].set_index('ym').y; b = pan[pan.unique_id == f'pbs_whsl_{c}'].set_index('ym').y
    j = pd.concat([w, b], axis=1, keys=['w', 'b']).dropna()
    wvp[c] = dict(premium_pct=float(100 * (j.w / j.b - 1).mean()), corr_dlog=float(np.log(j).diff().dropna().corr().iloc[0, 1]), months=int(len(j)))
may25 = {c: float(pan[(pan.unique_id == f'wfp_wheat_{c}') & (pan.ym == pd.Period('2025-05', 'M'))].y.iloc[0]) for c in ('Lahore', 'Multan')}
FARMGATE = [2100, 2300]          # reported farm-gate prices at the 2025 harvest, Rs per 40 kg (Wattoo & Ahmad, Dawn 2025; Profit 2025)
below = {c: [100 * (1 - FARMGATE[0] / may25[c]), 100 * (1 - FARMGATE[1] / may25[c])] for c in may25}
# M5 with the full range by season, and its mean sale month (months after May), without a cash need and for a July need of 25 percent
# met with credit: costly credit moves sales earlier, which helps in seasons when holding did not pay
SB_ = ['base', 'cash25_Jul_nocredit', 'cash25_Jul_credit+10', 'cash25_Jul_credit+25', 'cash25_Jul_credit+50']
m5_by_season = {name: {int(s): float(v) for s, v in sce.loc[(name, 'm5', 'prob')].items()} for name in SB_}
m5_mean_k = {name: float(TT.loc[name, 'm5_prob_mean_k']) for name in SB_}
J = dict(base_check={k: list(v) for k, v in chk.items()}, wfp_vs_pbs=wvp, may25=may25, farmgate=FARMGATE, below=below, cash=cash, margin=margin, summary=summary,
         m5_by_season=m5_by_season, m5_mean_k=m5_mean_k)
json.dump(J, open(RESULTS + 'cash_credit_farmgate.json', 'w'), indent=1, default=float)
