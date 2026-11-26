"""Frozen seven-input noticeability selected for neuromatics on 26 Nov 2026.

The original release, finished-video predictions, and neuro M/R stay intact.
No fitting or provider requests occur when loading this adapter.
"""
import hashlib
import json
from pathlib import Path

BUNDLE_DIR = Path(__file__).resolve().parent / 'neuromatics_policy' / '20261126'
SCORING_VERSION = 'aipm-0719-refined-20261117-neuro-n7-actual-demo-pack-20261126'
MODEL_LABEL = 'Нейроматики · 7 признаков N · 26.11.2026'


def artifact_hashes():
    hashes = json.loads((BUNDLE_DIR / 'artifacts.json').read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((BUNDLE_DIR / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Selected neuromatics artifact mismatch: ' + name)
    return hashes


def load_models(release):
    artifact_hashes()
    manifest = json.loads((BUNDLE_DIR / 'manifest.json').read_text())
    if manifest['scoring_version'] != SCORING_VERSION:
        raise ValueError('Unexpected selected neuromatics scoring version')

    class SelectedModels(release.Models):
        def attribution_background(self, task, frame):
            if task != 'n':
                return super().attribution_background(task, frame)
            # Excluded physical values are irrelevant, even when unavailable.
            source = self.heads['n'].leaves[0].settings['state_source']
            result = frame.loc[frame[source].isin([0., 1.])].copy()
            if result.empty:
                raise ValueError('No valid attribution background rows')
            return result

    model = SelectedModels('neuromatics')
    leaves = []
    for index, name in enumerate(manifest['mixture']):
        folder = BUNDLE_DIR / 'models' / name
        policy = json.loads((folder / 'neuro_policy.json').read_text())
        head = release.native.Head.load(folder)
        # Reuse the existing release's output quantile reference without
        # republishing training outcomes or a per-row linkage in this bundle.
        head.state['raw_y'] = sorted(model.heads['n'].leaves[index].state['raw_y'])
        leaves.append(release.NeuroNoticeability(head, policy['settings'], policy['constants']))
    model.heads['n'] = release.Mixture(leaves, list(manifest['mixture'].values()), 'n')
    return model
