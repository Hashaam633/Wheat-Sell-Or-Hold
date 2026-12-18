"""
Center or shape? Which part of a better forecast pays in the sell-or-wait decision (exploratory, v1.15)

For a pair of forecasters (A, B) and each forecast, split the 19 log-ratio quantiles into a center (the median) and a shape
(each quantile minus the median). Two hybrids swap them: A's center with B's shape, and B's center with A's shape. All four
are then used for rule B decisions exactly as in decisions_v3.py (primary panel, seasons 2013-2025, gamma 2, base costs,
probabilistic form). The 2 x 2 design splits A - B exactly into a center effect and a shape effect, each averaged over the two
ways of holding the other part fixed; the interaction is how much the center effect changes with the shape it is paired with. Season-level differences of the certainty-equivalent gain are tested
with the exact sign-flip test, as in the paper. Point advice uses only the center, so its A - B difference is the center
effect under point advice.

Pairs: M5 and SARIMA (H6), M5+R and SARIMA+R (H6b), M5+R and the recalibrated ensemble (the forecaster of H1).
M5's shape includes its support-price floor in the years the floor applies.
Outputs: results/swap_test.json, results/swap_test_rows.csv.gz
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
from paths import RESULTS

B = RESULTS
PAIRS = [('m5', 'sarima'), ('m5+R', 'sarima+R'), ('m5+R', 'ens+R')]
G = 2


def hybrid(Fc, Fs):
    """Center (median column) of Fc with the shape of Fs, for every origin month."""
    return {km: Fc[km][:, 9:10] + (Fs[km] - Fs[km][:, 9:10]) for km in Fc}


def season_ce(d):
    return d.groupby('season').V.apply(lambda v: DV.u_inv(DV.u(v.to_numpy(), G).mean(), G) - 1)


def test(x):
    x = np.asarray(x, float); lo, hi = DV.signflip_ci(x)
    return dict(mean_pp=100 * x.mean(), p_one_sided=DV.signflip_p(x), ci90_lo=100 * lo, ci90_hi=100 * hi,
                wins=int((x > 1e-9).sum()), losses=int((x < -1e-9).sum()), seasons=int(len(x)))


if __name__ == '__main__':
    D, price, pol = DV.load()
    models = sorted({m for p in PAIRS for m in p})
    D = D[D.unique_id.isin(DV.PRIMARY) & D.model.isin(models)].copy()
    cases = DV.build_cases(D, price)
    spread, lam = DV.COSTS['base']
    rows = []
    for A, Bm in PAIRS:
        keys = sorted({(u, s) for (m, u, s) in cases if m == A} & {(u, s) for (m, u, s) in cases if m == Bm})
        for (uid, s) in keys:
            if not 2013 <= s <= 2025:
                continue
            R, FA = cases[(A, uid, s)]; R2, FB = cases[(Bm, uid, s)]
            assert np.allclose(R, R2)
            r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
            arms = {'A': FA, 'B': FB, 'Acenter_Bshape': hybrid(FA, FB), 'Bcenter_Ashape': hybrid(FB, FA)}
            for arm, F in arms.items():
                DIST = {'point': {km: np.exp(F[km][:, 9:10]) for km in F}, 'prob': {km: np.exp(DV.to100(F[km])) for km in F}}
                for form in ['point', 'prob']:
                    V, k = DV.decide(R, DIST, G, r, lam, form, 'B')
                    rows.append(dict(pair=f'{A} vs {Bm}', arm=arm, form=form, unique_id=uid, season=s, V=V, k=k))
    X = pd.DataFrame(rows)
    X.to_csv(B + 'swap_test_rows.csv.gz', index=False, compression='gzip', float_format='%.8f')

    out = {}
    for pair, d in X.groupby('pair'):
        ce = {(arm, form): season_ce(g) for (arm, form), g in d.groupby(['arm', 'form'])}
        P = lambda arm: ce[(arm, 'prob')]
        full = P('A') - P('B')
        center = 0.5 * ((P('A') - P('Bcenter_Ashape')) + (P('Acenter_Bshape') - P('B')))
        shape = 0.5 * ((P('A') - P('Acenter_Bshape')) + (P('Bcenter_Ashape') - P('B')))
        res = {'full_prob': test(full), 'center_effect': test(center), 'shape_effect': test(shape),
               'interaction_pp': 100 * float(((P('A') - P('Bcenter_Ashape')) - (P('Acenter_Bshape') - P('B'))).mean()),   # center effect with A's shape minus with B's
               'center_with_B_shape': test(P('Acenter_Bshape') - P('B')), 'center_with_A_shape': test(P('A') - P('Bcenter_Ashape')),
               'shape_with_A_center': test(P('A') - P('Acenter_Bshape')), 'shape_with_B_center': test(P('Bcenter_Ashape') - P('B')),
               'center_point_form': test(ce[('A', 'point')] - ce[('B', 'point')]),
               'pooled_ce_pct': {f'{arm}|{form}': 100 * float(DV.u_inv(DV.u(g.V.to_numpy(), G).mean(), G) - 1)
                                 for (arm, form), g in d.groupby(['arm', 'form'])},
               'same_month_hybrids_vs_A_pct': 100 * float((d[(d.arm == 'Acenter_Bshape') & (d.form == 'prob')].k.to_numpy()
                                                           == d[(d.arm == 'A') & (d.form == 'prob')].k.to_numpy()).mean()),
               'n_market_seasons': int(len(d) // 8)}
        out[pair] = res
    json.dump(out, open(B + 'swap_test.json', 'w'), indent=1)
    for pair, res in out.items():
        print(f"{pair}: full {res['full_prob']['mean_pp']:+.2f} (p {res['full_prob']['p_one_sided']:.3f}) = center {res['center_effect']['mean_pp']:+.2f} "
              f"(p {res['center_effect']['p_one_sided']:.3f}) + shape {res['shape_effect']['mean_pp']:+.2f} (p {res['shape_effect']['p_one_sided']:.3f}) "
              f"(interaction {res['interaction_pp']:+.2f}); point-form center {res['center_point_form']['mean_pp']:+.2f}")
