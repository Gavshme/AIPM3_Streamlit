"""N7 inference, excluded inputs, explanation visibility and cache isolation."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aipm3 import latest_runtime as runtime
from aipm3 import selected_neuromatics as selected


def test_independently_exported_synthetic_n7_predictions():
    # Artificial input combinations, not observations of real materials.
    # Expected outputs exported from the separately selected offline experiment.
    frame = pd.DataFrame([dict(record='synthetic-N7', family='synthetic-family',
        brand='Avito', vertical='Goods', repeat=i + 1, phys__duration=20.,
        total_video_duration_sec=20., character_close_up_seconds=5., is_celeb=0.,
        monologue_to_camera=float(i % 2), pack_shot_duration_seconds=float(i + 1),
        panel__first_core_claim_time_band=float(i), product_demo_seconds=float(i + 4),
        state_transformation_present=0., state_transformation=1.) for i in range(3)])
    expected = [0.34235999999999994, 0.3695363157649448, 0.40094736842105266]
    np.testing.assert_allclose(runtime.load_models('neuromatics').heads['n'].predict(frame),
                               expected, rtol=1e-12, atol=1e-14)


def frames():
    fixtures = json.loads((Path(__file__).parent / 'fixtures/aipm0719.json').read_text())
    fixture = next(f for f in fixtures if f['material_kind'] == 'neuromatics' and f['repeat_count'] == 5)
    return {task: pd.DataFrame(rows) for task, rows in fixture['frames'].items()}


def test_physical_features_absent_and_unnecessary_closeups_fixed():
    model = runtime.load_models('neuromatics')
    head = model.heads['n'];frame = frames()['n']
    excluded = ['phys__motion_mean', 'phys__audio_dynamic_range_db']
    assert not set(excluded) & set(head.state['columns'])
    assert head.neutralized_features == {'character_close_up_seconds'}
    np.testing.assert_array_equal(head.predict(frame), head.predict(frame.drop(columns=excluded)))
    changed = frame.copy();changed[excluded] = [1e10, float('nan')]
    changed['character_close_up_seconds'] = np.arange(len(changed)) * 1000
    np.testing.assert_array_equal(head.predict(frame), head.predict(changed))
    for leaf in head.leaves:
        assert leaf.state['spec']['round_time_band'] is True
        raw = leaf.raw(frame)
        for feature in ['product_demo_seconds', 'pack_shot_duration_seconds', 'monologue_to_camera']:
            np.testing.assert_array_equal(raw[:, leaf.state['columns'].index(feature)], frame[feature])
    background = model.attribution_background('n', frame.drop(columns=excluded))
    assert len(background) == len(frame)


def test_old_neuro_cache_rejected_finished_release_hashes_unchanged():
    current = runtime.score_feature_rows(frames(), material_kind='neuromatics', repeat_count=5)
    assert runtime.validate_cached_result(current)['scores'] == current['scores']
    stale = deepcopy(current)
    stale['scoring_version'] = runtime.SCORING_VERSION + '-neuromatics'
    with pytest.raises(ValueError, match='версией'):
        runtime.validate_cached_result(stale)
    original = {'release_20261117/' + k: v for k, v in runtime.release_module().artifact_hashes().items()}
    assert runtime.artifact_hashes_for('finished') == original
    assert runtime.artifact_hashes_for('neuromatics') != original


def test_actual_demo_and_packshot_visible_in_profile():
    from aipm3.latest_interpretation import build_latest_interpretation
    from aipm3.latest_profile_ui import profile_rows
    result = runtime.score_feature_rows(frames(), material_kind='neuromatics', repeat_count=5)
    interpretation = build_latest_interpretation(result)
    visible = {r['feature'] for r in profile_rows(interpretation)['n']}
    assert {'product_demo_seconds', 'pack_shot_duration_seconds'} <= visible
    assert not {'character_close_up_seconds', 'phys__motion_mean', 'phys__audio_dynamic_range_db'} & visible


def test_selected_artifact_tamper_fails_before_loading(tmp_path, monkeypatch):
    import shutil
    shutil.copytree(selected.BUNDLE_DIR, tmp_path / 'selected')
    monkeypatch.setattr(selected, 'BUNDLE_DIR', tmp_path / 'selected')
    path = selected.BUNDLE_DIR / 'models/svr/neuro_policy.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='artifact mismatch'):
        selected.load_models(runtime.release_module())


def test_selected_artifacts_exclude_training_rows_and_only_reuse_public_output_reference():
    for kind, original in [('svr', 'historical55_refit'),
                           ('cat', 'cat_babeb05eaf1e__exclude2_refit')]:
        state = json.loads((selected.BUNDLE_DIR / 'models' / kind / 'state.json').read_text())
        public = json.loads((runtime.RELEASE_BUNDLE_DIR / 'models' / original / 'state.json').read_text())
        assert not {'history', 'training_families', 'raw_y'} & set(state)
        loaded = runtime.load_models('neuromatics').heads['n'].leaves[0 if kind == 'svr' else 1]
        assert loaded.state['raw_y'] == sorted(public['raw_y'])
