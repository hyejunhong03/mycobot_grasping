#!/usr/bin/env python3
"""Verify additional rollouts and combine with unchanged original M1 evidence.

--seal creates the NEW supplement's initial manifest once. It never rewrites the
original manifest or regenerates an existing supplement integrity baseline.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from verify_m1 import (digest, read, require, hash_check, structure_check,
                       timeseries_check, load_signals, success_check,
                       replay_check, teacher_events, cluster_paths)
from m1_additional import path_evidence


def inventory(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*')) if p.is_file()}


def seal(root):
    import hashlib
    require(not (root/'manifest.csv').exists() and not (root/'file_sha256.json').exists(),
            'Supplement already sealed: do not replace its integrity baseline')
    progress = read(root/'progress.json')
    require(progress['completed'] and len(progress['episodes']) == 2 and len(progress['replays']) == 2,
            'Supplement collection incomplete')
    rows = []
    for entry in progress['episodes']:
        path = root/'episodes'/Path(entry['path']).name
        meta = read(path/'metadata.json')
        require(meta['split'] == 'verification_only', 'Supplement must stay outside training data')
        rgb = sorted((path/'rgb').glob('*.png'))
        aggregate = hashlib.sha256()
        for file in rgb:
            aggregate.update(bytes.fromhex(digest(file)))
        with np.load(path/'steps.npz',allow_pickle=False) as data:
            n = len(data['t_obs'])
        rows.append(dict(episode_id=path.name,scene=meta['scene'],scene_family=meta['scene_family'],
                         camera_view_id=meta['camera']['view_id'],split=meta['split'],language=meta['language'],
                         path=str(path.relative_to(root)),frames=len(rgb),steps=n,
                         steps_sha256=digest(path/'steps.npz'),signals_sha256=digest(path/'signals.npz'),
                         rgb_sequence_sha256=aggregate.hexdigest(),
                         raw_bag_sha256=digest(next((path/'raw').glob('*.db3'))),
                         metadata_sha256=digest(path/'metadata.json')))
    with (root/'manifest.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (root/'file_sha256.json').open('x') as f:
        # Exclude the hash inventory itself (the just-opened empty file).
        hashes = inventory(root)
        hashes.pop('file_sha256.json')
        json.dump(hashes,f,indent=2)


def verify(args):
    base, extra, output = args.baseline.resolve(), args.supplement.resolve(), args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    old = read(args.baseline_report)
    expected = read(args.baseline_files)
    require(inventory(base) == expected, 'Original dataset files changed since pre-run snapshot')
    require(old['baseline_manifest_sha256'] == digest(base/'manifest.csv'), 'Original audit manifest differs')
    require(digest(args.baseline_report.parent/'verify_m1.py') == old['verification_script_sha256'],
            'Original verifier archive differs')
    require(all(old['stages'][s]['passed'] for s in ('1','2','3','5')), 'Original audit has unresolved failures')
    require(not old['stages']['4']['errors'], 'Original replay errors remain')
    require(old['dataset'] == str(base), 'Wrong original audit dataset')
    extra_hashes = read(extra/'file_sha256.json')
    actual = inventory(extra)
    actual.pop('file_sha256.json')
    require(actual == extra_hashes, 'Supplement files differ from sealed baseline')
    print(f'Integrity: {len(expected)} original files unchanged, {len(extra_hashes)} supplemental files match',flush=True)
    with (base/'manifest.csv').open() as f:
        base_rows = list(csv.DictReader(f))
    with (extra/'manifest.csv').open() as f:
        extra_rows = list(csv.DictReader(f))
    require(len(base_rows)==30 and {r['episode_id'] for r in extra_rows}=={'R4_00','R5_00'}, 'Unexpected episode set')
    for row in base_rows:
        hash_check(base,row)
    progress = read(extra/'progress.json')
    plan = progress['plan']
    base_progress = read(base/'progress.json')
    for key in ('alignment','camera_view_id','place_xy','object_id','object_size_m','instruction'):
        require(plan[key] == base_progress['plan'][key], 'Supplement changed contract: '+key)
    for key,value in base_progress['plan']['replay'].items():
        if key not in ('s0_gate_count','other_scene_checks'):
            require(plan['replay'][key] == value, 'Supplement changed replay threshold: '+key)
    additional = {}
    for row in extra_rows:
        path = extra/row['path']
        meta = read(path/'metadata.json')
        signals = load_signals(path)
        require(row['split']==meta['split']=='verification_only', 'Supplement entered training split')
        require(meta['camera'] == read(base/'episodes/S0_00/metadata.json')['camera'], 'Camera changed')
        require(meta['contract'] == read(base/'episodes/S0_00/metadata.json')['contract'], 'Joint contract changed')
        alignment = read(path/'alignment.json')
        require(alignment['missing_fraction'] < plan['alignment']['max_missing_fraction'], 'Sample exclusion limit')
        with np.load(path/'steps.npz',allow_pickle=False) as steps:
            additional[path.name] = {
                '1':hash_check(extra,row), '2':structure_check(path,row,meta,steps),
                '3':timeseries_check(path,meta,steps,signals),
                '5':success_check(path,meta,plan,signals),
                'alignment':alignment,
            }
        print(f'{path.name}: hash/structure/raw signals/teacher success passed',flush=True)
    replays = []
    signatures = {}
    for root, state in ((base,base_progress),(extra,progress)):
        for entry in state['replays']:
            replays.append(replay_check(root,entry,state['plan']))
            signatures[entry['source']] = teacher_events(root/'episodes'/entry['source'])
    require(len(replays)==9 and len(signatures)==9, 'Expected 7 original and 2 additional replays')
    groups = cluster_paths(signatures)
    require(len(groups)>=5, 'Fewer than five distinct paths')
    references = [base/'episodes'/f'{s}_00' for s in ('S0','S1','S2')]
    differences = {}
    for name in ('R4_00','R5_00'):
        path = extra/'episodes'/name
        differences[name] = path_evidence(path,references)
        references.append(path)
    require(inventory(base) == expected, 'Original dataset changed during verification')
    report = dict(date='2026-11-17',all_five_stages_passed=True,
                  baseline=str(base),supplement=str(extra),original_dataset_unchanged=True,
                  baseline_manifest_sha256=digest(base/'manifest.csv'),
                  supplemental_manifest_sha256=digest(extra/'manifest.csv'),
                  baseline_files_sha256=digest(args.baseline_files),
                  supplement_files_sha256=digest(extra/'file_sha256.json'),
                  original_file_count=len(expected),supplemental_file_count=len(extra_hashes),
                  original_audit=str(args.baseline_report.resolve()),
                  original_audit_sha256=digest(args.baseline_report),
                  reused_evidence='Original stages 2/3/5 from prior audit; all original files unchanged. Hashes and all 9 replay signals rechecked.',
                  training_episodes=30,additional_verification_episodes=2,
                  stages={str(i):dict(passed=True,original_episodes=30,additional_episodes=2) for i in (1,2,3,5)},
                  additional_episode_details=additional,distinctness=differences,
                  verification_script_sha256=digest(Path(__file__)))
    report['stages']['4'] = dict(passed=True,recorded_replays=len(replays),
                               distinct_nominal_paths=len(groups),groups=groups,
                               sensitivity_counts={str(t):len(cluster_paths(signatures,t)) for t in (.0001,.001,.005,.01)},
                               details=replays)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'verify_m1_additional.py').write_bytes(Path(__file__).read_bytes())
    print(f'PASS: all five stages; {len(groups)} distinct paths, {len(replays)} successful replays',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--baseline-report',type=Path,required=True)
    parser.add_argument('--baseline-files',type=Path,required=True)
    parser.add_argument('--supplement',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seal',action='store_true',help='Create the supplement integrity baseline once')
    args=parser.parse_args()
    if args.seal:
        seal(args.supplement.resolve())
    verify(args)
