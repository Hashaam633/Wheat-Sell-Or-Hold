"""
The trail of evidence of the U.S. test (added in v1.28; docs/analysis_spec_v1.28.md, part 4). Standard library only; reads and compares, computes no result.
Not one of the 21 registered files.

  1. the 21 registered files are those of the registered PDF: SHA-256 against registered_checksums.txt, which was copied from the section "Files and Checksums" of the PDF
  2. the four downloaded files are those that the run read: against results/input_checksums.txt, written before the run started
  3. the stored results are those that the run wrote: against results/output_checksums.txt (the forecasts of the single models, 138 MB, are not stored; since v1.30
     any other missing file is an error, also a missing download)
  4. the events are in the right order: registration, first price file, start and end of the run
  5. in a copy with its git history: the commit from which the test ran holds the same 21 files
What a person has to check on the page of the registration is printed at the end. Ends with an error code if something does not fit.
Output: results/evidence_trail.json
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); RES = os.path.join(HERE, 'results')
PKT = timezone(timedelta(hours=5))                                                      # Pakistan time
# events that no file of the repository records by itself; source: external_us/LOG.md
REGISTERED = datetime(2026, 12, 25, 20, 38, tzinfo=PKT)          # shown on https://osf.io/wr69y as "Dec 25, 2026, 8:38 PM"
FIRST_PRICE_FILE = datetime(2026, 12, 25, 21, 30, tzinfo=PKT)    # time of the saved file on the computer of the first author
FILED = {'OSF_Registration_US_Test_v2c.pdf': 'b6c9959f5abf864587e3be1adf74d67c1190eff49db44dd018e5041fe8b56982',     # the registered text
         'OSF_US_Test_Code_v2d.zip': '735ce266b729a36a6995dacca77d9e88be8793209155a5922885aa226ae51d90'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def listed(name):
    return [line.split(None, 1) for line in open(os.path.join(HERE, name)).read().strip().split('\n')]


def compare(pairs):
    out = {}
    for h, f in pairs:
        p = os.path.join(ROOT, f.strip()); out[f.strip()] = 'not stored' if not os.path.exists(p) else 'same' if sha(open(p, 'rb').read()) == h else 'DIFFERENT'
    return out


def missing(checks):
    """Files that belong to the repository and are not there. Only the forecasts of the single models may be missing."""
    return [f for part in checks for f, v in part.items() if v == 'not stored' and not re.fullmatch(r'external_us/results/us_forecasts_(wheat|corn|soybeans)\.csv\.gz', f)]


def main():
    times = dict(line.split(' ', 1) for line in open(os.path.join(RES, 'run_times.txt')).read().strip().split('\n')); start, commit = times['started'].split(', code ')
    utc = lambda s: datetime.strptime(s.strip(), '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc).astimezone(PKT)
    ev = [('Protocol and code registered on OSF', REGISTERED), ('First price file saved', FIRST_PRICE_FILE), ('Registered test started', utc(start)), ('Registered test ended', utc(times['finished']))]
    J = {'registered files': compare(listed('registered_checksums.txt')), 'downloaded files': compare(listed('results/input_checksums.txt')), 'results of the run': compare(listed('results/output_checksums.txt')),
         'events': [{'event': e, 'date': f'{t:%B} {t.day}, {t.year}', 'time': f'{t:%H:%M}', 'minutes after the registration': round((t - REGISTERED).total_seconds() / 60)} for e, t in ev], 'commit of the run': commit.strip(), 'filed on OSF': FILED}
    git = lambda *a: subprocess.run(['git', '-C', ROOT, *a], capture_output=True)
    there = git('cat-file', '-e', commit.strip() + '^{commit}').returncode == 0
    past = {f.strip(): sha(git('show', f'{commit.strip()}:{f.strip()}').stdout) == h for h, f in listed('registered_checksums.txt')} if there else {}
    bad = [f for k in ('registered files', 'downloaded files', 'results of the run') for f, v in J[k].items() if v == 'DIFFERENT'] + [f for f, ok in past.items() if not ok]
    bad += [f'{f} is missing' for f in missing([J[k] for k in ('registered files', 'downloaded files', 'results of the run')])]
    bad += [] if all(a[1] < b[1] for a, b in zip(ev, ev[1:])) and len(J['registered files']) == 21 and set(J['registered files'].values()) == {'same'} else ['order of events or number of files']
    json.dump(J, open(os.path.join(RES, 'evidence_trail.json'), 'w'), indent=1)
    for k in ('registered files', 'downloaded files', 'results of the run'):
        v = list(J[k].values()); print(f"{k}: {v.count('same')} of {len(v)} have the recorded SHA-256" + (f", {v.count('not stored')} not stored" if 'not stored' in v else ''))
    for e in J['events']:
        print(f"  {e['date']}, {e['time']}  {e['event']} ({e['minutes after the registration']} minutes after the registration)")
    print('files at the commit of the run:', f'{sum(past.values())} of 21 as registered' if there else 'this copy has no git history, not checked')
    print('to be checked by a person: (a) https://osf.io/wr69y shows December 25, 2026, 8:38 PM (Pakistan time) as the time of the registration;\n  (b) the two files downloaded from that page have the SHA-256 ' + ' and '.join(f'{h[:16]}... ({f})' for f, h in FILED.items())
          + ';\n  (c) the three price files on the computer that downloaded them were saved after that time; (d) a new export from https://quickstats.nass.usda.gov gives the same prices')
    print('everything fits' if not bad else f'DOES NOT FIT: {bad}'); return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
