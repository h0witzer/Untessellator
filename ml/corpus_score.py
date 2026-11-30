#!/usr/bin/env python3
"""
corpus_score.py - score a folder of STEP files against a gallery test corpus, by the gallery's match rule.

    python ml/corpus_score.py <corpus folder> <your STEP folder>

The corpus is the download from https://gallery.untessellator.com/ (onshape300-v1: stl/<id>.stl,
original/<id>.step, labels/<id>.json, results-<commit>.csv). Your folder holds one STEP per part, named after
its STL: <id>.step or <id>.stp. A part with no STEP counts as "no export".

A part matches when step_match.py says so: the same solids, the same faces of the same surface types paired one
to one, every pair within 1 µm both ways on the trimmed faces, and the same volume within a 1 µm skin.

Prints how many matched, why the rest missed, and the parts that changed against the corpus's baseline (the
results-<commit>.csv of the Untessellator commit the corpus was published with). Writes <your folder>/results.csv
in the baseline's columns, so two runs can be compared line by line.

Needs Python 3.10+ with numpy and OpenCASCADE's Python bindings: pip install numpy cadquery-ocp
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

COLUMNS = ['id', 'result', 'reason', 'faces', 'types', 'export_faces', 'export_types', 'max_dev_mm']


def reason_key(rep):
    """The gallery's short reason for a miss (the first of step_match's reasons), or None for a match."""
    if rep is None:
        return 'no export'
    if rep.get('match'):
        return None
    first = (rep.get('reason') or '').split(';')[0]
    return ('a face is more than the tolerance off' if first.startswith('a face is') else
            'volume differs' if first.startswith('volume') else
            'not the same solids' if first.startswith('export is not') else first or 'unknown')


def types_text(types):
    return ' '.join(f'{k}:{v}' for k, v in sorted((types or {}).items()) if v)


def row(pid, rep, truth=None):
    """One results.csv row. `truth` ({'faces', 'types'}) fills in the original when there is no report."""
    t = (rep or {}).get('truth') or truth or {}
    o = (rep or {}).get('ours') or {}
    dev = (rep or {}).get('max_dev_mm')
    return {'id': pid, 'result': 'match' if rep and rep.get('match') else 'miss', 'reason': reason_key(rep) or '',
            'faces': t.get('faces', ''), 'types': types_text(t.get('types')),
            'export_faces': o.get('faces', ''), 'export_types': types_text(o.get('types')),
            'max_dev_mm': f'{dev:.3g}' if dev is not None else ''}


def score_one(job):
    from step_match import match
    pid, ours, original, tol = job
    if ours is None:
        return pid, None
    try:
        return pid, match(ours, original, tol)
    except Exception as e:                                  # an OCCT failure is a miss, not a crash
        return pid, {'match': False, 'reason': f'verifier error: {e}'}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('corpus', type=Path, help='the corpus folder (holds original/ and stl/)')
    ap.add_argument('steps', type=Path, help='your STEP files, <id>.step or <id>.stp')
    ap.add_argument('--tol', type=float, default=1e-3, help="largest face-to-face distance, mm (default: the "
                    "originals' declared uncertainty, 1 µm)")
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    originals = sorted((args.corpus / 'original').glob('*.step'))
    if not originals:
        print(f'no original/*.step in {args.corpus}')
        return 2
    jobs = []
    for o in originals:
        ours = next((p for p in (args.steps / f'{o.stem}.step', args.steps / f'{o.stem}.stp') if p.exists()), None)
        jobs.append((o.stem, str(ours) if ours else None, str(o), args.tol))
    print(f'scoring {sum(1 for j in jobs if j[1])} STEP files against {len(jobs)} originals, {args.jobs} at once')
    t0 = time.time()
    reps = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, (pid, rep) in enumerate(pool.map(score_one, jobs), 1):
            reps[pid] = rep
            if i % 25 == 0:
                print(f'  {i}/{len(jobs)}')

    baseline = {}
    base_csv = next(iter(sorted(args.corpus.glob('results-*.csv'))), None)
    if base_csv:
        with open(base_csv, newline='', encoding='utf-8') as f:
            baseline = {r['id']: r for r in csv.DictReader(f)}
    truth = {pid: {'faces': int(r['faces']), 'types': dict((kv.split(':')[0], int(kv.split(':')[1]))
                                                            for kv in r['types'].split())}
             for pid, r in baseline.items() if r.get('faces')}
    rows = [row(pid, reps[pid], truth.get(pid)) for pid in sorted(reps)]
    out = args.steps / 'results.csv'
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)

    matched = [r['id'] for r in rows if r['result'] == 'match']
    misses = {}
    for r in rows:
        if r['reason']:
            misses[r['reason']] = misses.get(r['reason'], 0) + 1
    print(f'\nmatched {len(matched)} of {len(rows)} in {time.time() - t0:.0f} s')
    for k, n in sorted(misses.items(), key=lambda kv: -kv[1]):
        print(f'  {n:4}  {k}')
    if baseline:
        was = {pid for pid, r in baseline.items() if r['result'] == 'match'}
        gained = sorted(set(matched) - was)
        lost = sorted(was - set(matched))
        print(f'\nagainst {base_csv.name} ({len(was)} matched): {len(gained)} new, {len(lost)} lost')
        for pid in gained:
            print(f'  + {pid}')
        for pid in lost:
            print(f"  - {pid}  ({next(r['reason'] for r in rows if r['id'] == pid)})")
    print(f'\nwrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
