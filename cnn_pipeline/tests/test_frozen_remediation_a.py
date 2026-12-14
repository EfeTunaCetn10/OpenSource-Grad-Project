"""Disposable reproductions of the two Stage 2 P1 audit findings."""
import copy
import json
import os
import shutil
from pathlib import Path

import pytest
import torch

import inspect_frozen_artifacts as inspector
from calibration import sha256
from frozen_ptq_to_netprog import write_model
import frozen_output_safety as safety
from generate_stage2_programs import generate
from test_inspect_frozen_artifacts import artifacts  # noqa: F401
from test_generate_stage2_programs import synthetic_golden  # noqa: F401

REAL = Path(os.environ.get(
    'STAGE2_TEST_SOURCE_ROOT',
    str(Path(__file__).resolve().parents[3] / 'OpenSource-Grad-Project')))
PTQ = REAL / 'cnn_pipeline/outputs/model_v3_48_deep_pool_refine_seed123_cpu_60epochs/insects/ptq'

@pytest.fixture
def real_copy(tmp_path):
    dest = tmp_path / 'ptq'
    shutil.copytree(PTQ, dest)
    return dest

def rewrite_manifest(ptq):
    m = json.loads((ptq / 'artifact_manifest.json').read_text())
    m['files'] = {name: sha256(ptq / name) for name in inspector.PAYLOADS}
    (ptq / 'artifact_manifest.json').write_text(json.dumps(m))

def test_modified_weight_and_adjacent_manifest_rejected(real_copy):
    weights = torch.load(real_copy / 'weights_int8.pt', weights_only=True)
    t = weights['features.0.weight'].clone()
    t[0, 0, 0, 0] = 0 if int(t[0, 0, 0, 0]) else 1
    weights['features.0.weight'] = t
    torch.save(weights, real_copy / 'weights_int8.pt')
    rewrite_manifest(real_copy)
    with pytest.raises(ValueError, match='trusted payload identity'):
        inspector.inspect(real_copy, source_root=REAL)

@pytest.mark.parametrize('kind', ['input', 'source', 'interpolation', 'scale', 'statistics', 'class'])
def test_invalid_frozen_metadata_rejected(real_copy, monkeypatch, kind):
    qpath = real_copy / 'qparams.json'
    q = json.loads(qpath.read_text())
    if kind == 'input':
        q['input_sha256'].pop(next(iter(q['input_sha256'])))
    elif kind == 'source':
        q['source_sha256'].pop(next(iter(q['source_sha256'])))
    elif kind == 'interpolation':
        q['calibration']['preprocessing']['interpolation'] = 'nearest'
    elif kind == 'scale':
        q['layers'][0]['s_w'][0] *= 2
    elif kind == 'statistics':
        (real_copy / 'statistics.json').write_text('[]')
    else:
        report = json.loads((real_copy / 'validation_metrics.json').read_text())
        report['class_names'][0] = 'changed'
        (real_copy / 'validation_metrics.json').write_text(json.dumps(report))
    qpath.write_text(json.dumps(q))
    rewrite_manifest(real_copy)
    if kind in ('interpolation', 'scale', 'statistics', 'class'):
        anchor = copy.deepcopy(inspector.trusted_identity())
        anchor['payload_sha256'] = json.loads((real_copy / 'artifact_manifest.json').read_text())['files']
        monkeypatch.setattr(inspector, 'trusted_identity', lambda: anchor)
    with pytest.raises(ValueError):
        inspector.inspect(real_copy, source_root=REAL)

def test_relocated_payload_directory_valid(real_copy):
    assert inspector.inspect(real_copy, source_root=REAL)['checkpoint_sha256'] == inspector.CHECKPOINT_SHA256

def test_checkpoint_hardlink_and_relocated_alias_rejected(artifacts, tmp_path):
    root, ptq, q, _, save = artifacts
    checkpoint = root / q['checkpoint']['path']
    out = tmp_path / 'hardlink.json'
    os.link(checkpoint, out)
    before = sha256(checkpoint)
    with pytest.raises(ValueError, match='aliases protected input'):
        write_model(ptq, out, source_root=root)
    assert sha256(checkpoint) == before
    relocated = root / 'relocated.pt'
    shutil.copyfile(checkpoint, relocated)
    q['checkpoint']['path'] = str(relocated.relative_to(root))
    save(q)
    with pytest.raises(ValueError, match='aliases protected input'):
        write_model(ptq, relocated, source_root=root)
    assert sha256(relocated) == before

def test_task5_alias_and_preflight(synthetic_golden, tmp_path):
    root, ptq, golden = synthetic_golden
    output = tmp_path / 'programs'
    output.mkdir()
    source = golden / 'sample_1.json'
    (output / 'stage2_real_1_exp.mem').symlink_to(source)
    before = sha256(source)
    with pytest.raises(ValueError, match='aliases protected input'):
        generate(ptq, root, golden, output)
    assert sha256(source) == before
    assert not (output / 'frozen_netprog_model.json').exists()

def test_deterministic_regeneration(artifacts, tmp_path):
    root, ptq, *_ = artifacts
    out = tmp_path / 'model.json'
    write_model(ptq, out, source_root=root)
    first = out.read_bytes()
    write_model(ptq, out, source_root=root)
    assert out.read_bytes() == first


def test_atomic_publication_cleans_temporary_file_on_failure(tmp_path, monkeypatch):
    output = tmp_path / 'output.json'
    output.write_text('old')
    def fail_replace(*args):
        raise OSError('injected replace failure')
    monkeypatch.setattr(safety.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='injected'):
        safety.publish_bytes(output, b'new')
    assert output.read_text() == 'old'
    assert list(tmp_path.iterdir()) == [output]
