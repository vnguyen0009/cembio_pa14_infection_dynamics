"""Rename `pmk-1_*` / `km25_*` image files to the standard `pmk1_*` label.

Everything else in the project - the count files, both sample manifests, the segmentation
annotations and the notebooks - already says `pmk1`. Only the images on the acquisition drive
still carry the old label.

    python src/rename_pmk1_images.py            # dry run, prints what it would do
    python src/rename_pmk1_images.py --apply    # perform the renames

Only the *sample label* part of a name changes; timepoints, channels and extensions are
untouched. A JSON log of every rename is written beside this script so it can be reversed.
Walks bottom-up, so renaming a directory cannot invalidate a path not yet visited.

**Drive letters move.** External volumes do not keep a fixed letter between sessions, and the
manifest records one. Rather than trust it, each experiment's folder is looked for under its
recorded `base_dir` first and then by name on every other fixed drive.
"""
import argparse
import json
import os
import re
import string
import sys
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(REPO, 'references', 'HandKAchip_sample_manifest_WIN.json')

RENAME = {'pmk-1_cembio': 'pmk1_cembio', 'pmk-1_op50': 'pmk1_op50',
          'km25_cembio': 'pmk1_cembio', 'km25_op50': 'pmk1_op50'}
PATTERN = re.compile('|'.join(re.escape(k) for k in RENAME))


def standardise(name):
    """'pmk-1_op50_T=19.tif' -> 'pmk1_op50_T=19.tif'; other names come back unchanged."""
    return PATTERN.sub(lambda m: RENAME[m.group(0)], name)


def find_base_dir(base_dir):
    """The experiment folder, wherever its volume happens to be mounted today."""
    if os.path.isdir(base_dir):
        return base_dir
    folder = os.path.basename(base_dir.rstrip('/' + '\\'))
    for letter in string.ascii_uppercase:
        candidate = f'{letter}:/{folder}'
        if os.path.isdir(candidate):
            return candidate + '/'
    return None


def experiment_roots():
    """(experiment, resolved path or None) for every experiment in the manifest."""
    with open(MANIFEST, encoding='utf-8') as fh:
        manifest = json.load(fh)
    out = []
    for exp, entry in manifest.items():
        base = entry.get('base_dir')
        out.append((exp, base, find_base_dir(base) if base else None))
    return out


def plan(roots):
    """Every path needing a rename, deepest first so parents are handled last."""
    jobs = []
    for root in roots:
        for base, dirs, files in os.walk(root, topdown=False):
            for name in files + dirs:
                new = standardise(name)
                if new != name:
                    jobs.append((os.path.join(base, name), os.path.join(base, new)))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true', help='perform the renames')
    args = ap.parse_args()

    roots = []
    for exp, recorded, resolved in experiment_roots():
        if resolved is None:
            print(f'  not mounted : {exp}  ({recorded})')
        else:
            moved = '' if os.path.normcase(resolved.rstrip('/' + '\\')) == \
                os.path.normcase((recorded or '').rstrip('/' + '\\')) else '   <- MOVED'
            print(f'  found       : {exp}  -> {resolved}{moved}')
            roots.append(resolved)
    if not roots:
        print('\nno experiment folder is reachable; connect the drive and re-run')
        return 1

    jobs = plan(roots)
    if not jobs:
        print('\nnothing to rename - every image already uses the pmk1 label')
        return 0

    print(f'\n{len(jobs)} path(s) to rename:')
    for old, new in jobs[:10]:
        print(f'  {os.path.basename(old)}  ->  {os.path.basename(new)}')
    if len(jobs) > 10:
        print(f'  ... and {len(jobs) - 10} more')

    clashes = [n for _, n in jobs if os.path.exists(n)]
    if clashes:
        print(f'\nABORT: {len(clashes)} target name(s) already exist, e.g. {clashes[:3]}')
        return 1

    if not args.apply:
        print('\ndry run - nothing changed. Re-run with --apply to perform the renames.')
        return 0

    done = []
    try:
        for old, new in jobs:
            os.rename(old, new)
            done.append((old, new))
    finally:
        log = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           f'pmk1_rename_log_{datetime.now():%Y%m%d_%H%M%S}.json')
        with open(log, 'w', encoding='utf-8') as fh:
            json.dump(done, fh, indent=1)
        print(f'\nrenamed {len(done)} path(s); log -> {log}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
