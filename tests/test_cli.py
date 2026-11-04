import contextlib
import copy
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from skillcir.cli import image_features, main, rank_features
from skillcir.demo import demo_manifest


class CliTests(unittest.TestCase):
    def test_demo_runs_without_network_and_marks_provenance(self):
        out = io.StringIO()
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('network forbidden')):
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(['demo', '--evaluate', '--top-k', '2']), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result['provenance'], 'synthetic_demo')
        self.assertEqual(result['evaluation_scope'], 'synthetic demo')
        self.assertEqual(len(result['queries']), 2)
        for query in result['queries']:
            for hit in query['rankings']:
                self.assertAlmostEqual(hit['score'], sum(hit['contributions'].values()))

    def test_labels_never_change_rankings(self):
        original = demo_manifest()
        changed = copy.deepcopy(original)
        for row in changed['queries']:
            row['relevant_ids'] = ['shells']
        a = rank_features(original, top_k=2, evaluate=True)
        b = rank_features(changed, top_k=2, evaluate=True)
        self.assertEqual(a['queries'], b['queries'])
        self.assertNotEqual(a['metrics'], b['metrics'])

    def test_output_preserved_without_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            path.write_text('keep me')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['demo', '--output', str(path)]), 2)
            self.assertEqual(path.read_text(), 'keep me')
            self.assertEqual(main(['demo', '--output', str(path), '--overwrite']), 0)
            self.assertEqual(json.loads(path.read_text())['provenance'], 'synthetic_demo')

    def test_top_level_invalid_images_do_not_load_model_or_traceback(self):
        for value in (None, [], 12, 'string'):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'input.json'
                path.write_text(json.dumps(value))
                error = io.StringIO()
                with patch('skillcir.encoders.OpenCLIPEncoder') as encoder:
                    with contextlib.redirect_stderr(error):
                        result = main(['images', '--input', str(path), '--model-name', 'test',
                                       '--pretrained', 'test'])
                    encoder.assert_not_called()
                self.assertEqual(result, 2)
                self.assertIn('manifest must be an object', error.getvalue())
                self.assertNotIn('Traceback', error.getvalue())

    def test_features_missing_target_and_invalid_exclusion_fail(self):
        manifest = demo_manifest()
        del manifest['queries'][0]['features']['target']
        with self.assertRaises(TypeError):
            rank_features(manifest)
        manifest = demo_manifest()
        manifest['queries'][0]['exclude_ids'] = ['absent']
        with self.assertRaises(ValueError):
            rank_features(manifest)

    def test_metrics_require_usable_labels(self):
        for relevant in ([], ['absent'], ['green_ray', 'green_ray']):
            manifest = demo_manifest()
            manifest['queries'][0]['relevant_ids'] = relevant
            with self.subTest(relevant=relevant), self.assertRaises(ValueError):
                rank_features(manifest, evaluate=True)
        manifest = demo_manifest()
        manifest['queries'][0]['exclude_ids'] = ['green_ray']
        with self.assertRaises(ValueError):
            rank_features(manifest, evaluate=True)

    def test_image_path_uses_supplied_plans_no_labels(self):
        class Encoder:
            encoder_id = 'fake-contract-test'
            def __init__(self):
                self.texts = []
                self.paths = []
            def encode_texts(self, texts):
                self.texts.extend(texts)
                return np.array([[1., 0.] for _ in texts])
            def encode_images(self, paths):
                self.paths.extend(paths)
                return np.array([[0., 1.] for _ in paths])
        encoder = Encoder()
        manifest = {'format': 'skillcir.images.v1', 'gallery': [
            {'id': 'a', 'path': 'a.png'}, {'id': 'b', 'path': 'b.png'}],
            'queries': [{'id': 'q', 'target_description': 'blue coat',
                         'instruction': 'make the coat blue', 'removal_phrase': 'hat',
                         'reference_image': 'ref.png', 'relevant_ids': ['b'],
                         'active_skills': ['TextSkill', 'InstSkill', 'RefSkill', 'EntityNeg']}]}
        converted = image_features(manifest, Path('fixtures'), encoder)
        self.assertEqual(encoder.texts, ['blue coat', 'make the coat blue', 'hat'])
        self.assertEqual(encoder.paths, ['fixtures/a.png', 'fixtures/b.png', 'fixtures/ref.png'])
        self.assertEqual(set(converted['queries'][0]['features']),
                         {'target', 'instruction', 'remove', 'reference'})
        self.assertEqual(converted['queries'][0]['relevant_ids'], ['b'])

    def test_bad_json_and_nonfinite_input_exit_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            for contents in ('{broken', '[]'):
                path.write_text(contents)
                error = io.StringIO()
                with contextlib.redirect_stderr(error):
                    self.assertEqual(main(['rank', '--input', str(path)]), 2)
                self.assertNotIn('Traceback', error.getvalue())
            manifest = demo_manifest()
            manifest['gallery']['features'][0][0] = float('nan')
            path.write_text(json.dumps(manifest))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['rank', '--input', str(path)]), 2)


if __name__ == '__main__':
    unittest.main()
