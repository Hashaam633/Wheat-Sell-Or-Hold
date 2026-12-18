"""
Monthly state of Pakistan's wheat import and export channels, as a forecaster could know it at the end of each month
(exploratory, v1.15). Input: data/compiled/trade_policy_timeline.csv (51 dated decisions, 2007-2026, checked by the co-authors).

Coding rules (fixed before the trade-aware M5 was scored)
  - A channel is closed only in months when the timeline records a ban, a regulatory duty or an expired permit for that
    direction of trade; otherwise it is open. Government imports (TCP) count as an open import channel.
  - A decision counts from the month of its public date: a forecast made at the end of month m uses every decision made
    public by then, even one that takes effect later.
  - Each change of state is triggered by one row of the timeline (TRIGGERS); every other row is listed in KEEPS with the
    reason it leaves the state unchanged, so that any new or edited row stops this script until it is coded.

Import channel
  open   from the start of the data (no restriction recorded before October 2014)
  closed from 2014-10 (T12: 20% regulatory duty, raised to 25%, 40% and 60% by T15, T16, T18)
  open   from 2020-01 (T24: duty-free private imports; the 60% duty abolished in June-July 2020, T25-T28)
  closed from 2024-03 (T36: the deadline for private imports passed on 31 March 2024; state imports had stopped, T35;
                       imports banned from 11 July 2024, T37, still in force in December 2025, T38)
  open   from 2026-07 (T39: ECC approves government imports of up to 1 million t through TCP)
Export channel
  closed from the start of the data (exports banned in May 2004, then taxed at 15%; T01's measure)
  open   from 2007-01 (T01: the 15% export duty abolished and exports authorized in January 2007)
  closed from 2007-05 (T02: export ban of 25 May 2007; kept in October 2010, T43)
  open   from 2010-12 (T09: the ban lifted; private exports open through 2014, T11; subsidized provincial exports 2015-2018)
  closed from 2019-07 (T23: export ban; again June 2020, T26, and July 2024, T37; still in force in December 2025, T38)

Output: results/trade_state_monthly.csv (month, import_open, export_open, the row that set each state)
"""
import pandas as pd

from paths import COMPILED, RESULTS

START, END = pd.Period('2006-01', 'M'), pd.Period('2027-12', 'M')

# (channel, row id, new state): the row's public month is when the new state starts
TRIGGERS = [('import', 'T12', 0), ('import', 'T24', 1), ('import', 'T36', 0), ('import', 'T39', 1),
            ('export', 'T01', 1), ('export', 'T02', 0), ('export', 'T09', 1), ('export', 'T23', 0)]
INITIAL = {'import': (1, 'none recorded'), 'export': (0, 'T01 (measure: banned May 2004, then a 15% duty)')}

KEEPS = {
    'T41': 'export open: a further duty-free private export quota (March 2007)',
    'T42': 'import open: government import announced (September 2007)', 'T03': 'import open: government import tender',
    'T04': 'export closed: 35% duty on wheat-product exports during the grain export ban',
    'T05': 'import open: more government imports', 'T06': 'import open: more government imports',
    'T07': 'import open: private imports allowed (November 2008); flour exports allowed while the grain export ban stays',
    'T08': 'import open: government import tender', 'T43': 'export closed: the 2007 ban kept (October 2010)',
    'T11': 'export open: no general ban on private exports, December 2010 to 2014', 'T10': 'export open: PASSCO export sale',
    'T13': 'export open: subsidized provincial exports', 'T14': 'export open: flour exports allowed',
    'T15': 'import closed: duty raised to 25%', 'T44': 'export open: export window extended', 'T16': 'import closed: duty raised to 40%',
    'T45': 'export open: subsidized provincial exports', 'T17': 'export open: export rebate raised',
    'T18': 'import closed: duty raised to 60%', 'T46': 'export open: subsidized exports extended',
    'T19': 'import closed by the 60% duty; FAO-recorded import ban not confirmed, not coded as a ban',
    'T20': 'export open: subsidized provincial exports', 'T21': 'export open: subsidized PASSCO exports',
    'T22': 'export open: the subsidy ends but exports stay allowed', 'T47': 'export open: a further subsidized export',
    'T25': 'import open: private imports without limit, 60% duty abolished', 'T26': 'export closed (ban); import open (duties waived)',
    'T27': 'import open: private imports without limit', 'T28': 'import open: duty abolished (SRO 633)',
    'T29': 'import open: government import', 'T31': 'import open: duty-free imports approved for 2021/22',
    'T48': 'import open: procurement rules eased for imports', 'T30': 'import open: duty re-zeroed (SRO 903)',
    'T49': 'import open: import ceiling raised', 'T32': 'import open: government import', 'T50': 'import open: government-to-government import',
    'T33': 'import open: private imports allowed', 'T34': 'import open: government import for reserves',
    'T35': 'import open: state imports stop but private imports stay allowed until 31 March 2024',
    'T37': 'import and export closed: both banned (July 2024)', 'T51': 'domestic policy only (no trade measure)',
    'T38': 'import and export closed: bans in force (December 2025)', 'T40': 'import open: government import tender',
}


def timeline():
    T = pd.read_csv(COMPILED + 'trade_policy_timeline.csv')
    T['pm'] = pd.PeriodIndex(pd.to_datetime(T.public_date), freq='M')
    ids = set(T.id)
    used = {r for _, r, _ in TRIGGERS} | set(KEEPS)
    assert ids == used, f'timeline rows not coded: {sorted(ids - used)}; coded rows missing: {sorted(used - ids)}'
    assert not ({r for _, r, _ in TRIGGERS} & set(KEEPS))
    return T


def build():
    T = timeline().set_index('id')
    months = pd.period_range(START, END, freq='M')
    out = pd.DataFrame({'month': months.astype(str)})
    for ch in ['import', 'export']:
        trig = sorted([(T.loc[r, 'pm'], r, st) for c, r, st in TRIGGERS if c == ch])
        st0, src0 = INITIAL[ch]
        state, source = [], []
        for m in months:
            cur = [(st, r) for pm, r, st in trig if pm <= m]
            st, src = (cur[-1][0], cur[-1][1]) if cur else (st0, src0)
            state.append(st); source.append(src)
        out[f'{ch}_open'] = state; out[f'{ch}_set_by'] = source
    return out


TABLE = None


def state_at(o):
    """(import_open, export_open) known at the end of month o (a pandas Period)."""
    global TABLE
    if TABLE is None:
        t = build(); TABLE = {pd.Period(m, 'M'): (a, b) for m, a, b in zip(t.month, t.import_open, t.export_open)}
    return TABLE[o]


if __name__ == '__main__':
    S = build()
    S.to_csv(RESULTS + 'trade_state_monthly.csv', index=False)
    chg = S[(S.import_open.diff() != 0) | (S.export_open.diff() != 0)]
    print(chg.to_string(index=False))
    for ch in ['import', 'export']:
        print(ch, 'closed months 2006-01 to 2026-03:', int((S[S.month <= '2026-03'][f'{ch}_open'] == 0).sum()), 'of',
              int((S.month <= '2026-03').sum()))
