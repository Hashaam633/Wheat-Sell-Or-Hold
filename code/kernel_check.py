"""
Added in v1.22 (docs/analysis_spec_v1.22.md, part 5): the maximum-likelihood models under another processor setting.

OpenBLAS picks its matrix routines from the processor. The stored forecasts use the AVX-512 routines (OPENBLAS_CORETYPE=SkylakeX,
see run_all.sh); this script refits SARIMA, ETS, MS-AR and M5 with whatever setting it is started with and stores them apart, so
that theory_checks.py can list which sale decisions move and how close they were to the action threshold.
Usage: OPENBLAS_CORETYPE=Haswell python code/kernel_check.py
Output: results/other_kernel_forecasts.csv.gz (log price ratios are rebuilt from these price levels)
"""
import os
from multiprocessing import Pool

import pandas as pd

import benchmark_local as BL
from paths import RESULTS

KEEP = ['sarima', 'ets', 'msar', 'm5']

if __name__ == '__main__':
    print('OPENBLAS_CORETYPE =', os.environ.get('OPENBLAS_CORETYPE'))
    BL.UNI = {k: v for k, v in BL.UNI.items() if k in KEEP}
    with Pool(2) as pool:
        res = pool.map(BL.run_series, BL.SERIES)
    D = pd.DataFrame([r for rr, _ in res for r in rr], columns=['model', 'unique_id', 'origin', 'h'] + [f'q{q:.2f}' for q in BL.QL])
    D.to_csv(RESULTS + 'other_kernel_forecasts.csv.gz', index=False, compression='gzip', float_format='%.3f')
    print(D.groupby('model').size().to_string(), '| failures', sum(len(f) for _, f in res))
