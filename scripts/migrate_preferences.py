"""Replay an archived TPE preference bank and write a separate verified copy.

Every pair is checked against the current reference logits, geometry and GT
judge. Historical files and their hashes are never rewritten in place.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil

import torch

from kb2_preference_optimization.artifacts import atomic_json, sha256, tensor_digest
from kb2_preference_optimization.conditional import code_fingerprints
from kb2_preference_optimization.conditional.policy import ConditionalAdapter, configure_numerics
from kb2_preference_optimization.hybrid.bank import Bank
from kb2_preference_optimization.hybrid.source import source_provenance


def check_identity(recorded, current):
    for key in ('model', 'source_kind', 'source_sha256', 'objective_version', 'transform_version'):
        if recorded.get(key) != current.get(key):
            raise ValueError(f'Cannot migrate a different reference/objective: {key}')
    if recorded['dataset']['sha256'] != current['dataset']['sha256']:
        raise ValueError('Cannot migrate a different dataset')
    for key in ('versions', 'ultralytics_code_sha256'):
        if recorded['runtime'][key] != current['runtime'][key]:
            raise ValueError(f'Runtime changed: {key}; regenerate preferences')


def migrate(root, output, device='cpu'):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; original bank stays immutable')
    manifest_path = root/'manifest.json'
    old = json.loads(manifest_path.read_text())
    current = source_provenance('yolov8n')
    check_identity(old['provenance'], current)
    original_hash = sha256(manifest_path)
    for name in ('pairs', 'contexts'):
        if sha256(root/f'{name}.jsonl') != old[f'{name}_sha256']:
            raise ValueError(f'Archived {name} changed')
    configure_numerics()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    adapter = ConditionalAdapter(current['source_checkpoint'], device)
    if tensor_digest(adapter.model) != old['reference_state_sha256']:
        raise ValueError('Reference state changed')
    updated = deepcopy(old)
    updated['provenance'] = current
    updated['conditional_code_sha256'] = code_fingerprints()
    output.mkdir(parents=True)
    try:
        for name in ('pairs.jsonl', 'contexts.jsonl'):
            shutil.copy2(root/name, output/name)
        atomic_json(output/'manifest.json', updated)
        bank = Bank(output)
        # Recheck every stored decision, not just the trainer's small audit sample.
        replay = bank.replay(adapter, bank.records)
        if sha256(manifest_path) != original_hash:
            raise ValueError('Original bank changed during migration')
        updated['migration'] = {
            'original_bank': str(root), 'original_manifest_sha256': original_hash,
            'original_provenance': old['provenance'], 'replay': replay,
            'device': device, 'all_pairs_replayed': True,
            'reason': 'Code relocation and removal of unused experiment engines',
        }
        atomic_json(output/'manifest.json', updated)
        print(json.dumps({'event': 'migration_complete', 'pairs': replay['pairs'],
                          'output': str(output), 'max_logit_error': replay['max_logit_error']}), flush=True)
        return updated
    except BaseException:
        shutil.rmtree(output)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--tpe-root', type=Path)
    args = parser.parse_args(argv)
    if args.tpe_root:
        from kb2_preference_optimization.hybrid import source
        source.TPE_ROOT = args.tpe_root.resolve()
    migrate(args.bank, args.output, args.device)


if __name__ == '__main__':
    main()
