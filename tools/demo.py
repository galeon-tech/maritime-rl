#!/usr/bin/env python3
"""Package or install the reproducible public demo without overwriting runs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def install(source, destination):
    """Verify every bundled file before copying; preserve existing local runs."""
    manifest = json.loads((source / 'manifest.json').read_text())
    for name, entry in manifest['files'].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError('Invalid artifact path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Artifact checksum mismatch: {name}')
    installed = []
    for directory in sorted((source / 'rl').iterdir()):
        target = destination / directory.name
        if target.exists():
            continue
        shutil.copytree(directory, target)
        installed.append(directory.name)
    reports = [('existing-cases.json', 'version-comparison/cases.json'),
               ('stress-cases.json', 'v4-comparison/stress-cases.json'),
               ('v5.json', 'v5-comparison/report.json'),
               ('v6.json', 'v6-comparison/report.json')]
    for name, target in reports:
        origin = source / 'evaluation' / name
        path = destination / target
        if origin.exists() and not path.exists():
            copy(origin, path)
    return installed


SNAPSHOTS = (0, 32768, 98304, 196608, 200704, 327680, 458752, 602112)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def package_run(source, destination, expected_hash, *, final_only=False):
    """Select fixed training steps, never favourable outcomes."""
    policy = source / 'policy.zip'
    if hashlib.sha256(policy.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'Checkpoint does not match evaluation: {source.name}')
    for name in ('policy.zip', 'training.json', 'curriculum.json', 'source-hashes.json'):
        if (source / name).exists():
            copy(source / name, destination / name)
    if final_only:
        # Historical compact demos retain only their final checkpoint.
        if source.name == 'first-ppo':
            return
        steps = 200704 if source.name == 'expanded-ppo' else 602112
        filename = f'checkpoint-{steps}.zip'
        copy(policy, destination / filename)
        write_json(destination / 'history.json', {
            'checkpoints': [{'steps': steps, 'file': filename}], 'episodes': [],
            'scope': 'Final checkpoint only; reproduce full history locally.',
        })
        return
    history = json.loads((source / 'history.json').read_text())
    history['checkpoints'] = [c for c in history['checkpoints'] if c['steps'] in SNAPSHOTS]
    if {c['steps'] for c in history['checkpoints']} != set(SNAPSHOTS):
        raise ValueError(f'Missing fixed snapshots: {source}')
    recorded = [e for e in history['episodes'] if e['sample']]
    if not recorded:
        raise ValueError(f'Missing recorded episodes: {source}')
    selected = {min(recorded, key=lambda e: abs(e['start_step'] - step))['episode']
                for step in SNAPSHOTS}
    for episode in history['episodes']:
        if episode['episode'] in selected:
            copy(source / 'samples' / episode['sample'], destination / 'samples' / episode['sample'])
        else:
            episode['sample'] = None
    for checkpoint in history['checkpoints']:
        copy(source / checkpoint['file'], destination / checkpoint['file'])
    history['scope'] = 'All episode summaries; fixed-step checkpoints and nearest recorded samples. No outcome-based selection.'
    write_json(destination / 'history.json', history)


def package(source, output):
    """Rebuild the complete bundle in a new directory; never overwrite artifacts."""
    if output.exists():
        raise ValueError('Output already exists. Choose a new directory to preserve artifacts.')
    reports = {version: json.loads((source / directory / 'report.json').read_text())
               for version, directory in [('v5', 'v5-comparison'), ('v6', 'v6-comparison'),
                                          ('v7', 'v7-readiness')]}
    if len(reports['v5']['runs']) != 1130 or len(reports['v6']['runs']) != 452:
        raise ValueError('Complete paired evaluation reports are required')
    for version, name in [('v1', 'first-ppo'), ('v2', 'expanded-ppo'),
                          ('v3', 'curriculum-ppo'), ('v4', 'sustained-ppo'),
                          ('v5', 'aligned-ppo'), ('v6', 'unfiltered-ppo')]:
        report = reports['v6' if version == 'v6' else 'v5']
        package_run(source / name, output / 'rl' / name,
                    report['checkpoint_sha256'][version], final_only=version in ('v1', 'v2', 'v3', 'v4'))
    for arm in ('raw', 'filtered'):
        for seed in (42, 43, 44):
            relative = Path('v7-readiness') / arm / f'seed-{seed}'
            package_run(source / relative, output / 'rl' / relative,
                        reports['v7']['checkpoint_sha256'][arm][str(seed)])
    for name in ('manifest.json', 'cases.json', 'report.json', 'retention.json'):
        copy(source / 'v7-readiness' / name, output / 'rl/v7-readiness' / name)
    for name, relative in [('existing-cases.json', 'version-comparison/cases.json'),
                           ('stress-cases.json', 'v4-comparison/stress-cases.json')]:
        copy(source / relative, output / 'evaluation' / name)
    for version in ('v5', 'v6'):
        write_json(output / 'evaluation' / f'{version}.json',
                   {k: v for k, v in reports[version].items() if k != 'runs'})
    copy(ROOT / 'artifacts/README.md', output / 'README.md')
    files = {str(p.relative_to(output)): {
        'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()
    } for p in sorted(output.rglob('*')) if p.is_file() and p != output / 'manifest.json'}
    write_json(output / 'manifest.json', {'scope': 'Synthetic simulation and project-trained weights',
                                        'snapshots': SNAPSHOTS, 'files': files})
    print(f'Packaged {len(files)} files, {sum(v["bytes"] for v in files.values()) / 1e6:.1f} MB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    installer = commands.add_parser('install', help='Verify bundle and copy missing local runs')
    installer.add_argument('--source', type=Path, default=ROOT / 'artifacts')
    installer.add_argument('--destination', type=Path, default=ROOT / 'results/rl')
    packager = commands.add_parser('package', help='Rebuild all demo versions from completed experiments')
    packager.add_argument('--source', type=Path, default=ROOT / 'results/rl')
    packager.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    if args.command == 'install':
        print('Installed demo runs:', ', '.join(install(args.source, args.destination))
              or 'existing local runs preserved')
    else:
        package(args.source, args.output)


if __name__ == '__main__':
    main()
