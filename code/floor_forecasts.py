"""
Forecasts of wheat prices from models that do not build in the support-price floor, shared by the exploratory analyses of the
support price (support_price_value.py, v1.10; support_price_design.py, v1.11).

M5 without its floor (SARIMA plus the world-price pull; the 'm5_nofloor' variant of ablation_m5_v3.py) is rebuilt from the stored
SARIMA forecasts with the same code path as the ablation; the full M5 is rebuilt as a check against the stored M5. SARIMA and the
error-correction regression (ECM) come from local_forecasts.csv.gz. All are turned into log ratios to the origin price and
recalibrated exactly as in score_benchmark.py (origins from January 2010).

build() returns a dict with
  FK      {(model, unique_id, origin Period, h): 19 log-ratio quantiles}, models MODELS (raw and recalibrated)
  price   {(unique_id, month Period): price, Rs per 40 kg}
  imputed set of (unique_id, month Period) that are imputed in the panel
  rebuild_err  max |log difference| between the rebuilt and the stored full M5
"""
import numpy as np
import pandas as pd

import benchmark_local as BL
import score_benchmark as SBM
from paths import DERIVED, RESULTS

QC = SBM.QC
PUNJAB = ['wfp_wheat_Lahore', 'wfp_wheat_Multan']
SERIES = SBM.PRIMARY
MAIN = 'm5_nofloor+R'
MODELS = [MAIN, 'sarima+R', 'ecm+R', 'm5_nofloor']


def build():
    # ------------------------------------------------------------ M5 without its floor, rebuilt as in the ablation
    LF = pd.read_csv(RESULTS + 'local_forecasts.csv.gz')
    LF = LF[LF.unique_id.isin(SERIES) & LF.model.isin(['sarima', 'ecm', 'm5'])].copy()
    LF['o'] = pd.PeriodIndex(LF.origin, freq='M')
    rows = []
    for uid, g in LF[LF.model == 'sarima'].groupby('unique_id'):
        s = BL.LOGP[uid]
        g = g.sort_values(['o', 'h'])
        for cut, gc in g.groupby(g.o.map(lambda p: pd.Period(f'{BL.season_of(p)}-04', 'M'))):
            sar = {o: np.log(go[QC].to_numpy(float)) - s[o] for o, go in gc.groupby('o') if len(go) == BL.H}
            orgs = sorted(sar)
            for name, use_floor in [('m5_nofloor', False), ('m5_full', True)]:
                res = BL.m_m5(s, cut, orgs, uid, sar, use_gap=True, use_floor=use_floor)
                for o, Q in res.items():
                    lvl = np.exp(s[o] + np.sort(Q, axis=1))
                    for h in range(BL.H):
                        rows.append((name, uid, str(o), h + 1, *lvl[h]))
    V = pd.DataFrame(rows, columns=['model', 'unique_id', 'origin', 'h'] + QC)

    # check: the rebuilt full model reproduces the stored M5 (same code path as ablation_m5_v3.py)
    chk = V[V.model == 'm5_full'].merge(LF[LF.model == 'm5'][['unique_id', 'origin', 'h'] + QC], on=['unique_id', 'origin', 'h'], suffixes=('', '_st'))
    rebuild_err = float(np.abs(np.log(chk[QC].to_numpy(float) / chk[[c + '_st' for c in QC]].to_numpy(float))).max())
    assert rebuild_err < 1e-5, rebuild_err          # stored forecasts are rounded to about 6 significant digits

    # ------------------------------------------------------------ log ratios to the origin price and recalibration, as in score_benchmark.py
    panel = pd.read_csv(DERIVED + 'colab_panel.csv'); panel['ym'] = pd.PeriodIndex(pd.to_datetime(panel.ds), freq='M')
    flags = pd.read_csv(DERIVED + 'panel_flags.csv'); flags['ym'] = pd.PeriodIndex(pd.to_datetime(flags.ds), freq='M')
    price = {(a, p): y for a, p, y in zip(panel.unique_id, panel.ym, panel.y)}
    imputed = {(a, p) for a, p, f in zip(flags.unique_id, flags.ym, flags.imputed) if f}
    F = pd.concat([V[V.model == 'm5_nofloor'], LF[LF.model.isin(['sarima', 'ecm'])][V.columns]], ignore_index=True)
    F['o'] = pd.PeriodIndex(F.origin, freq='M')
    p0 = np.array([price.get((a, o), np.nan) for a, o in zip(F.unique_id, F.o)])
    tgt = [o + int(h) for o, h in zip(F.o, F.h)]
    p1 = np.array([price.get((a, t), np.nan) for a, t in zip(F.unique_id, tgt)])
    F['masked'] = [((a, o) in imputed) or ((a, t) in imputed) for a, o, t in zip(F.unique_id, F.o, tgt)]
    F[QC] = np.sort(np.log(F[QC].to_numpy(float) / p0[:, None]), axis=1); F['y'] = np.log(p1 / p0)
    F = F[['model', 'unique_id', 'o', 'h'] + QC + ['y', 'masked']]
    F = F[F.o >= pd.Period('2010-01', 'M')]
    F = SBM.recalibrate(F)
    F = F[F.model.isin(MODELS)]
    FK = {(m, a, o, int(h)): q for m, a, o, h, q in zip(F.model, F.unique_id, F.o, F.h, F[QC].to_numpy(float))}
    return dict(FK=FK, price=price, imputed=imputed, rebuild_err=rebuild_err)
