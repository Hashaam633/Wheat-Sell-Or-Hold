"""
Train the paper's two neural networks again: DeepAR and the temporal fusion transformer (TFT).

Works on Windows, macOS and Linux. Made for a computer with an NVIDIA graphics card; without one it runs on the processor, which
takes much longer. The runs are defined in docs/analysis_spec_v1.23.md, written before any of them was made:

    paper        the settings of the paper
    no_average   the same, without the Lahore-Multan average in the training data
    larger       the library's default size and training length (input 36 months, 1,000 steps, TFT hidden size 128)

each from five random starts (seeds 1 to 5), refitted every April from 2010 to 2026, with forecasts from every month for the next
12 months. The code of the model and of the forecasts is that of colab/wheat_benchmark_colab.ipynb.

    python retrain_deep_models.py --test     checks the installation and estimates the time (a few minutes)
    python retrain_deep_models.py            the whole job; stop it with Ctrl+C at any time and start it again: it goes on
                                             where it stopped
    python retrain_deep_models.py --pack     packs what is finished into one small file

Data: panel.csv next to this file (a copy of data/derived/colab_panel.csv).
Results: output/<version>/seed<number>/<year>.csv.gz, output/run_info.json and, at the end, wheat_networks_results.zip.
"""
import argparse
import gc
import hashlib
import io
import json
import logging
import lzma
import os
import platform
import re
import sys
import time
import traceback
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
ZIP = HERE / 'wheat_networks_results.zip'

H = 12                                              # forecast horizon in months
QL = [round(0.05 * i, 2) for i in range(1, 20)]     # quantile levels 0.05 ... 0.95
MIN_CONTEXT = 36                                    # at least 3 years of prices before a series is forecast
MIN_TRAIN = 48                                      # at least 4 years before a series enters the training data
NAMES = ['DeepAR', 'TFT']
SEEDS = [1, 2, 3, 4, 5]
AVERAGE = 'wfp_wheat_Punjab'                        # the mean of Lahore and Multan
PRIMARY = [f'wfp_wheat_{c}' for c in ('Lahore', 'Multan', 'Karachi', 'Peshawar', 'Quetta')]
VERSIONS = {
    'paper': dict(input_size=24, max_steps=300, tft_hidden=32, leave_out=[]),
    'no_average': dict(input_size=24, max_steps=300, tft_hidden=32, leave_out=[AVERAGE]),
    'larger': dict(input_size=36, max_steps=1000, tft_hidden=128, leave_out=[]),
}
JOBS = [(v, s) for s in SEEDS for v in ('no_average', 'paper')] + [('larger', s) for s in SEEDS]      # the most useful runs first
PANEL_SHA256 = '56fc97d79bcc6d19508b596b4a58c2f52dde3c91990f4121b142987840e18239'     # everybody works with the same prices


def panel_path():
    for p in (HERE / 'panel.csv', HERE.parent / 'data' / 'derived' / 'colab_panel.csv'):
        if p.exists():
            return p
    sys.exit('panel.csv is missing. It must be in the same folder as this program.')


def load_panel():
    import pandas as pd
    p = panel_path()
    text = p.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(text).hexdigest() != PANEL_SHA256:
        sys.exit(f'{p} is not the file that belongs to this program. Please unpack the folder again.')
    df = pd.read_csv(io.BytesIO(text), parse_dates=['ds'])
    return df.sort_values(['unique_id', 'ds']).reset_index(drop=True)


def load_libraries():
    print('Loading the libraries (the first time takes a minute or two) ...', flush=True)
    import neuralforecast  # noqa: F401
    import pytorch_lightning  # noqa: F401
    for n in list(logging.root.manager.loggerDict):
        if n.split('.')[0] in ('pytorch_lightning', 'lightning', 'lightning_fabric', 'lightning_utilities', 'neuralforecast'):
            logging.getLogger(n).setLevel(logging.ERROR)


def device():
    import torch
    return ('gpu', torch.cuda.get_device_name(0)) if torch.cuda.is_available() else ('cpu', platform.processor() or 'processor')


def build_models(version, seed, steps=None):
    from neuralforecast.losses.pytorch import DistributionLoss, MQLoss
    from neuralforecast.models import TFT, DeepAR
    c = VERSIONS[version]
    common = dict(h=H, input_size=c['input_size'], max_steps=steps or c['max_steps'], scaler_type='robust', random_seed=seed,
                  enable_progress_bar=False, enable_model_summary=False, logger=False, accelerator=device()[0], devices=1)
    return [DeepAR(loss=DistributionLoss(distribution='StudentT', quantiles=QL), **common),
            TFT(loss=MQLoss(quantiles=QL), hidden_size=c['tft_hidden'], **common)]


def quantile_columns(fc, name):
    """The 19 forecast columns of one network, from the 0.05 to the 0.95 quantile."""
    cols = {}
    for c in fc.columns:
        if not c.startswith(name + '-'):
            continue
        if c.endswith('-median'):
            cols[0.5] = c
        m = re.search(r'-(lo|hi)-([0-9.]+)$', c)
        if m:
            lvl = float(m.group(2)); q = (100 - lvl) / 200 if m.group(1) == 'lo' else 1 - (100 - lvl) / 200
            cols[round(q, 4)] = c
    out = [cols[min(cols, key=lambda k: abs(k - q))] for q in QL]
    assert len(set(out)) == len(QL), f'{name}: {sorted(cols)}'
    return out


def refit(df, version, seed, cut, steps=None):
    """One yearly refit: train on prices up to `cut`, then forecast from each of the next 12 months. Returns the forecasts."""
    import numpy as np
    import pandas as pd
    import torch
    from neuralforecast import NeuralForecast
    df = df[~df.unique_id.isin(VERSIONS[version]['leave_out'])]
    train = df[df.ds <= cut]
    n = train.groupby('unique_id').size()
    train = train[train.unique_id.isin(n[n >= MIN_TRAIN].index)]
    nf = NeuralForecast(models=build_models(version, seed, steps), freq='MS')
    nf.fit(df=train)
    for m in nf.models:                                                        # both networks were trained to the last step
        assert m.train_trajectories[-1][0] >= (steps or VERSIONS[version]['max_steps']) - 1, (type(m).__name__, m.train_trajectories[-1])
    rec = []
    for origin in pd.date_range(cut, min(cut + pd.DateOffset(months=11), df.ds.max()), freq='MS'):
        hist = df[df.ds <= origin]
        g = hist.groupby('unique_id').ds; last, size = g.max(), g.size()
        ok = [u for u in last.index if last[u] == origin and size[u] >= MIN_CONTEXT]
        if not ok:
            continue
        fc = nf.predict(df=hist[hist.unique_id.isin(ok)])
        if 'unique_id' not in fc.columns:
            fc = fc.reset_index()
        fc = fc.sort_values(['unique_id', 'ds'])
        for name in NAMES:
            qc = quantile_columns(fc, name)
            for uid, d in fc.groupby('unique_id', sort=True):
                q = np.sort(d[qc].to_numpy(dtype='float64')[:H], axis=1)
                assert q.shape == (H, len(QL)) and np.isfinite(q).all() and list(d.ds)[0] == origin + pd.DateOffset(months=1), (name, uid, origin)
                rec += [(name.lower(), uid, origin.strftime('%Y-%m'), h + 1, *q[h]) for h in range(H)]
    del nf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(rec, columns=['model', 'unique_id', 'origin', 'h'] + [f'q{q:.2f}' for q in QL])


def cutoffs(df):
    import pandas as pd
    return list(pd.date_range('2010-04-01', df.ds.max(), freq='12MS'))


def file_of(version, seed, cut):
    return OUT / version / f'seed{seed}' / f'{cut.year}.csv.gz'


def info():
    """What the runs were made with."""
    import importlib.metadata as md

    import torch
    kind, name = device()
    d = dict(system=platform.platform(), python=platform.python_version(), processor=platform.processor(), processor_threads=os.cpu_count(), device=kind, device_name=name,
             cuda=torch.version.cuda, packages={p: md.version(p) for p in ('neuralforecast', 'torch', 'pytorch-lightning', 'numpy', 'pandas', 'coreforecast', 'utilsforecast')},
             panel_sha256=PANEL_SHA256, program_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(), versions=VERSIONS)
    if kind == 'gpu':
        d['graphics_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return d


def save_info(update):
    p = OUT / 'run_info.json'
    J = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'sessions': [], 'refits': {}, 'errors': []}
    update(J)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.tmp'); t.write_text(json.dumps(J, indent=1), encoding='utf-8'); os.replace(t, p)


def hours(s):
    return 'less than a minute' if s < 60 else f'about {s / 60:.0f} min' if s < 5400 else f'about {s / 3600:.1f} hours'


def say_device():
    kind, name = device()
    if kind == 'gpu':
        print(f'Graphics card found: {name}')
    else:
        print('NO NVIDIA graphics card found. The program works on the processor, but the whole job then takes very long.')
        print('If this computer has an NVIDIA card, see "No graphics card found" in the instructions.')
    return kind


def test(df):
    import pandas as pd
    say_device()
    cut = pd.Timestamp('2018-04-01'); left = {}
    refit(df, 'paper', 1, cut, steps=2)                                        # the first call is slower than all others
    short, long = (2, 102) if device()[0] == 'gpu' else (2, 12)
    for version in ('paper', 'larger'):
        t0 = time.time(); a = refit(df, version, 1, cut, steps=short); t1 = time.time(); refit(df, version, 1, cut, steps=long); t2 = time.time()
        per_step = max((t2 - t1) - (t1 - t0), 0.0) / (long - short)
        left[version] = (t1 - t0) + per_step * VERSIONS[version]['max_steps']
        print(f'  {version}: one yearly refit takes about {left[version]:.0f} seconds ({len(a):,} forecasts)', flush=True)
    n = len(cutoffs(df)); small, large = 2 * len(SEEDS) * n * left['paper'], len(SEEDS) * n * left['larger']
    print(f'\nTEST PASSED. On this computer the whole job will take {hours(small + large)}:')
    print(f'  part 1 (paper and no_average, 10 runs): {hours(small)}\n  part 2 (larger, 5 runs): {hours(large)}')


def run(df, jobs):
    kind = say_device()
    todo = [(v, s, c) for v, s in jobs for c in cutoffs(df) if not file_of(v, s, c).exists()]
    total = len(jobs) * len(cutoffs(df))
    print(f'{total - len(todo)} of {total} yearly refits are already finished; {len(todo)} to do.\n')
    start = time.strftime('%Y-%m-%d %H:%M:%S')
    save_info(lambda J: J['sessions'].append({'start': start, **info()}))
    spent = {'small': [], 'large': []}; size = lambda v: 'large' if v == 'larger' else 'small'
    failed = []
    for i, (v, s, c) in enumerate(todo):
        t0 = time.time(); p = file_of(v, s, c)
        try:
            D = refit(df, v, s, c)
        except (KeyboardInterrupt, SystemExit):                                # Lightning turns Ctrl+C into SystemExit
            print('\nStopped. Nothing is lost: start the program again and it goes on from here.', flush=True); os._exit(0)
        except Exception as e:                                                 # noted, and tried again at the next start
            failed.append((v, s, c.year)); traceback.print_exc()
            note = {'version': v, 'seed': s, 'year': c.year, 'error': repr(e)[:500], 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
            save_info(lambda J: J['errors'].append(note))
            if len(failed) >= 3:
                sys.exit('\nThree refits failed. Please send the text above and output/run_info.json.')
            continue
        p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(p.name + '.part')
        D.to_csv(t, index=False, compression='gzip', float_format='%.3f'); os.replace(t, p)             # never leaves half a file
        sec = time.time() - t0; spent[size(v)].append(sec)
        save_info(lambda J: J['refits'].update({f'{v}/seed{s}/{c.year}': {'seconds': round(sec, 1), 'device': kind, 'rows': len(D)}}))
        mean = {k: sum(x) / len(x) for k, x in spent.items() if x}; rest = todo[i + 1:]
        eta = sum(mean.get(size(a), 5 * mean.get('small', sec)) for a, _, _ in rest)
        print(f'[{total - len(rest)}/{total}] {v}, start {s}, {c.year}: {sec:.0f} s. Time left: {hours(eta)}.', flush=True)
    if failed:
        print(f'\n{len(failed)} refits failed: {failed}. Start the program once more; it tries only these again.')
    return not failed


def pack():
    """One small file with the five markets of the main analysis. Everything else stays in the folder output."""
    import pandas as pd
    J = json.loads((OUT / 'run_info.json').read_text(encoding='utf-8')); done = {}
    part = ZIP.with_name(ZIP.name + '.part')
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_STORED) as z:
        for v in VERSIONS:
            for s in SEEDS:
                files = sorted((OUT / v / f'seed{s}').glob('????.csv.gz'))
                if not files:
                    continue
                D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True); D = D[D.unique_id.isin(PRIMARY)]
                b = D.to_csv(index=False, float_format='%.2f', lineterminator='\n').encode()
                name = f'{v}_seed{s}.csv.xz'; z.writestr(name, lzma.compress(b, preset=6))
                done[name] = {'years': [int(f.name[:4]) for f in files], 'rows': len(D), 'sha256_of_csv': hashlib.sha256(b).hexdigest()}
        J['packed'] = done
        z.writestr('run_info.json', json.dumps(J, indent=1))
    os.replace(part, ZIP)
    full = sum(len(d['years']) == 17 for d in done.values())
    print(f'\nPacked {full} complete runs of {len(JOBS)} into {ZIP.name} ({ZIP.stat().st_size / 1e6:.1f} MB).')
    print('Please send this file to Hashaam, and keep the folder "output" until the paper is published.')


def main():
    a = argparse.ArgumentParser(description='Train DeepAR and the TFT again for the wheat paper.')
    a.add_argument('--test', action='store_true', help='check the installation and estimate the time')
    a.add_argument('--pack', action='store_true', help='only pack what is finished')
    a.add_argument('--versions', default=','.join(VERSIONS), help='run only these, for example paper,no_average')
    a.add_argument('--seeds', default=','.join(map(str, SEEDS)), help='run only these random starts, for example 1,2')
    a = a.parse_args()
    if a.pack:
        return pack()
    df = load_panel()
    load_libraries()
    if a.test:
        return test(df)
    versions, seeds = a.versions.split(','), [int(x) for x in a.seeds.split(',')]
    assert set(versions) <= set(VERSIONS) and set(seeds) <= set(SEEDS), 'unknown version or seed'
    jobs = [(v, s) for v, s in JOBS if v in versions and s in seeds]
    ok = run(df, jobs)
    pack()
    if ok and len(jobs) == len(JOBS):
        print('ALL DONE. Thank you!')


if __name__ == '__main__':
    main()
