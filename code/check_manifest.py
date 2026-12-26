"""
Added in v1.27 after an outside audit: compares this copy of the repository with the record of a full run (docs/run_manifest_*.json).

Every input and output of the record is compared twice: its bytes and, for compressed files, their content. The bytes of a .gz file hold the
time at which it was written, so a rerun gives other bytes and the same content. Files that the run rebuilds but the repository does not store
are listed apart if they are missing. Use it before a rerun (is the copy complete and unchanged?) and after it (did the run give the same?).
It changes nothing and ends with an error code if a file differs or if a stored file is missing.
Usage, from the repository root:  python code/check_manifest.py [docs/run_manifest_v1.28.json]
"""
import glob
import json
import os
import sys

from run_manifest import ROOT, sha


def compare(M, root=ROOT):
    """{path: 'same bytes' | 'same content' | 'different' | 'missing' | 'not stored'} for every file of the record."""
    out, content, apart = {}, M.get('contents', {}), set(M.get('rebuilt but not stored in the repository') or [])
    for p, s in {**M['inputs'], **M['outputs']}.items():
        f = os.path.join(root, p)
        out[p] = ('not stored' if p in apart else 'missing') if not os.path.exists(f) else 'same bytes' if sha(f) == s else 'same content' if p in content and sha(f, True) == content[p] else 'different'
    return out


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(ROOT, 'docs', 'run_manifest_*.json')))[-1]
    M = json.load(open(path)); R = compare(M)
    print(os.path.basename(path), '| commit', M['commit'], '|', len(R), 'files')
    for k in ('same bytes', 'same content', 'not stored', 'missing', 'different'):
        n = [p for p, v in R.items() if v == k]; print(f'{k:>13}: {len(n)}' + (('  ' + ', '.join(n[:20])) if n and k in ('not stored', 'missing', 'different') else ''))
    bad = any(v in ('missing', 'different') for v in R.values()) or not R
    print('THE COPY DOES NOT MATCH THE RECORD' if bad else 'the copy matches the record'); sys.exit(1 if bad else 0)
