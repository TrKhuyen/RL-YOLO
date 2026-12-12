"""Guard reference/data identity across the repository handover."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kb2_preference_optimization import artifacts
from kb2_preference_optimization.hybrid import source
from scripts.migrate_preferences import check_identity


class HandoverTests(unittest.TestCase):
    def provenance(self):
        return {'model': 'yolov8n', 'source_kind': 'kb3_tpe_winner',
                'source_sha256': 'tpe-weights', 'objective_version': 'keep-drop',
                'transform_version': 'fixed-preprocessing', 'dataset': {'sha256': 'data'},
                'runtime': {'versions': {'torch': 'version'}, 'ultralytics_code_sha256': {'loss': 'hash'}}}

    def test_migration_rejects_other_reference_dataset_and_runtime(self):
        current = self.provenance()
        check_identity(current, copy.deepcopy(current))
        for field in ['source_sha256', 'source_kind', 'objective_version', 'transform_version']:
            changed = copy.deepcopy(current)
            changed[field] = 'different'
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_identity(changed, current)
        for field in ['versions', 'ultralytics_code_sha256']:
            changed = copy.deepcopy(current)
            changed['runtime'][field] = {}
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_identity(changed, current)
        changed = copy.deepcopy(current)
        changed['dataset']['sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'dataset'):
            check_identity(changed, current)

    def test_tpe_dpo_provenance_does_not_require_supervised_weights(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(artifacts, 'source_checkpoint', return_value=Path(directory)/'absent.pt'), \
             patch.object(artifacts, 'dataset_manifest', return_value={'sha256': 'data'}), \
             patch.object(artifacts, 'runtime_manifest', return_value={'versions': {}}), \
             patch.object(artifacts, 'code_fingerprints', return_value={}), \
             patch.object(source, 'resolve_tpe', return_value={
                 'checkpoint': 'winner.pt', 'checkpoint_sha256': 'tpe-weights', 'dataset_sha256': 'data'}):
            result = source.source_provenance('yolov8n')
        self.assertEqual(result['source_checkpoint'], 'winner.pt')
        self.assertEqual(result['source_sha256'], 'tpe-weights')
        self.assertIsNone(result['shared_S0'])


if __name__ == '__main__':
    unittest.main()
