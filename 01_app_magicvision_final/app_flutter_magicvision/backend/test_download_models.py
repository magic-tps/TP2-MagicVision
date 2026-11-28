"""Offline tests. Hub metadata/downloads and checkpoint loading are mocked."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import download_models as sync


@pytest.fixture
def hub(tmp_path, monkeypatch):
    # Deliberately fake, generated per test; never a real credential.
    credential = 'unit-test-' + uuid4().hex
    destination = tmp_path / 'new' / 'models'
    remote = tmp_path / 'mock-hub'
    remote.mkdir()
    contents = {name: ('synthetic-' + name).encode() for name in sync.FILES}
    state = SimpleNamespace(token=credential, dest=destination, contents=contents,
        calls=[], downloads=[], verifies=[], revision='a' * 40, error=None, corrupt=False, git_files={'config.json', 'labels.txt'})
    monkeypatch.setenv('HF_TOKEN', credential)
    monkeypatch.setenv('MODEL_CACHE_DIR', str(destination))
    monkeypatch.setenv('HF_MODEL_REPO', sync.DEFAULT_REPO)
    class Api:
        def __init__(self, **kwargs):
            assert kwargs['endpoint'] == 'https://huggingface.co'

        def model_info(self, repo, **kwargs):
            state.calls.append((repo, kwargs))
            assert kwargs['token'] == credential
            assert kwargs['files_metadata'] is True
            if state.error:
                # Check that third-party output and exception details stay private.
                print(credential)
                raise RuntimeError(credential)
            siblings = []
            for name, data in contents.items():
                oid = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
                lfs = None if name in state.git_files else SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
                siblings.append(SimpleNamespace(rfilename=name, size=len(data), blob_id=oid, lfs=lfs))
            return SimpleNamespace(sha=state.revision, private=True, siblings=siblings)

    def download(**kwargs):
        assert kwargs['repo_id'] == sync.DEFAULT_REPO
        assert kwargs['repo_type'] == 'model' and kwargs['revision'] == state.revision
        assert kwargs['token'] == credential and kwargs['force_download'] is False
        state.downloads.append(kwargs['filename'])
        target = remote / str(len(state.downloads))
        target.write_bytes(b'bad' if state.corrupt else contents[kwargs['filename']])
        return str(target)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=Api, hf_hub_download=download))
    monkeypatch.setattr(sync, 'verify_checkpoints', lambda paths: state.verifies.append(dict(paths)))
    return state


def populate(hub):
    hub.dest.mkdir(parents=True, exist_ok=True)
    for name, data in hub.contents.items():
        (hub.dest / name).write_bytes(data)


def test_token_required_when_files_missing(hub, monkeypatch, capsys):
    monkeypatch.delenv('HF_TOKEN')
    assert sync.main([]) == 1
    assert sync.TOKEN_REQUIRED in capsys.readouterr().err
    assert not hub.calls and not hub.dest.exists()


@pytest.mark.parametrize('flags,expected', [([], sync.FILES), (['--all'], sync.FILES),
    (['--detector-only'], sync.FILES[:3]), (['--depth', 's'], ('yolo26s-depth.pt',)),
    (['--depth', 'm'], ('yolo26m-depth.pt',))])
def test_private_repo_selective_download_and_manifest(hub, flags, expected, capsys):
    assert not hub.dest.exists()
    assert sync.main(flags) == 0
    assert set(hub.downloads) == set(expected)
    assert hub.calls[0][0] == sync.DEFAULT_REPO
    assert set(hub.verifies[0]) == set(expected)  # Automatically smoke-test downloaded bytes.
    manifest = json.loads((hub.dest / 'model_manifest.json').read_text())
    assert manifest['repository'] == sync.DEFAULT_REPO and manifest['revision'] == hub.revision
    assert set(manifest['files']) == set(expected)
    assert manifest['downloaded_at'] and manifest['synced_at']
    for name in expected:
        data = (hub.dest / name).read_bytes()
        assert manifest['files'][name] == {'remote_name': name, 'size': len(data),
                                           'sha256': hashlib.sha256(data).hexdigest()}
    output = capsys.readouterr()
    assert 'Visibility: private' in output.out
    assert 'Real remote filenames:' in output.out
    assert hub.token not in output.out + output.err + json.dumps(manifest)


def test_missing_remote_names_never_guessed_or_installed(hub, capsys):
    hub.contents['mejor.pt'] = hub.contents.pop('best.pt')
    assert sync.main([]) == 1
    output = capsys.readouterr()
    assert 'mejor.pt' in output.out and '--map' in output.err
    assert not hub.downloads and not hub.dest.exists()
    assert sync.main(['--map', 'best.pt=mejor.pt']) == 0
    assert (hub.dest / 'best.pt').read_bytes() == hub.contents['mejor.pt']
    manifest = json.loads((hub.dest / 'model_manifest.json').read_text())
    assert manifest['files']['best.pt']['remote_name'] == 'mejor.pt'


def test_identical_files_no_download_both_lfs_and_git(hub):
    populate(hub)
    assert sync.main(['--verify']) == 0
    assert not hub.downloads and len(hub.verifies) == 1
    manifest = json.loads((hub.dest / 'model_manifest.json').read_text())
    assert manifest['downloaded_at'] is None


def test_different_best_is_preserved_without_force(hub, capsys):
    populate(hub)
    old = b'previous-verified-checkpoint'
    (hub.dest / 'best.pt').write_bytes(old)
    assert sync.main([]) == 1
    assert 'Local model differs from Hugging Face version.' in capsys.readouterr().err
    assert (hub.dest / 'best.pt').read_bytes() == old
    assert not hub.downloads and not (hub.dest / 'model_manifest.json').exists()


def test_force_replaces_only_different_file(hub):
    populate(hub)
    (hub.dest / 'best.pt').write_bytes(b'previous-checkpoint')
    assert sync.main(['--force']) == 0
    assert hub.downloads == ['best.pt']
    assert (hub.dest / 'best.pt').read_bytes() == hub.contents['best.pt']


def test_local_first_without_token_or_sdk_does_not_claim_remote_provenance(hub, monkeypatch):
    populate(hub)
    monkeypatch.delenv('HF_TOKEN')
    monkeypatch.delitem(sys.modules, 'huggingface_hub')
    assert sync.main(['--verify']) == 0
    assert not hub.calls and not hub.downloads
    assert not (hub.dest / 'model_manifest.json').exists()


def test_local_only_works_even_if_token_present_and_hub_unavailable(hub):
    populate(hub)
    hub.error = True
    assert sync.main(['--local-only', '--verify']) == 0
    assert not hub.calls


def test_explicit_remote_check_needs_token_even_with_local_files(hub, monkeypatch, capsys):
    populate(hub)
    monkeypatch.delenv('HF_TOKEN')
    assert sync.main(['--check-remote']) == 1
    assert sync.TOKEN_REQUIRED in capsys.readouterr().err


def test_sdk_exception_and_debug_output_never_expose_token(hub, capsys):
    hub.error = True
    assert sync.main([]) == 1
    captured = capsys.readouterr()
    assert hub.token not in captured.out + captured.err
    assert 'Cannot read Hugging Face repository' in captured.err


def test_corrupt_download_does_not_replace_existing_files(hub):
    populate(hub)
    (hub.dest / 'best.pt').write_bytes(b'old')
    hub.corrupt = True
    assert sync.main(['--force']) == 1
    assert (hub.dest / 'best.pt').read_bytes() == b'old'
    assert not (hub.dest / 'model_manifest.json').exists()


def test_checkpoint_smoke_failure_does_not_publish(hub, monkeypatch):
    populate(hub)
    (hub.dest / 'best.pt').write_bytes(b'old')
    def reject(paths):
        raise sync.SyncError('Invalid checkpoint task')
    monkeypatch.setattr(sync, 'verify_checkpoints', reject)
    assert sync.main(['--force']) == 1
    assert (hub.dest / 'best.pt').read_bytes() == b'old'


def test_partial_manifest_only_claims_selected_revision(hub):
    assert sync.main(['--all']) == 0
    hub.revision = 'b' * 40
    assert sync.main(['--depth', 's']) == 0
    manifest = json.loads((hub.dest / 'model_manifest.json').read_text())
    assert set(manifest['files']) == {'yolo26s-depth.pt'} and manifest['revision'] == hub.revision
    assert (hub.dest / 'best.pt').is_file()


@pytest.mark.parametrize('mapping', ['best.pt=../escape', 'unknown.pt=best.pt', 'best.pt=/absolute',
                                  'best.pt=', 'best.pt=folder\\bad.pt'])
def test_reject_invalid_mappings(hub, mapping):
    assert sync.main(['--map', mapping]) == 1
    assert not hub.calls


def test_real_smoke_validator_loads_tasks_and_labels_without_predict(tmp_path, monkeypatch):
    paths = {n: tmp_path / n for n in sync.FILES}
    for path in paths.values():
        path.write_bytes(b'fixture')
    paths['labels.txt'].write_text('person\nstairs\n')
    paths['config.json'].write_text(json.dumps({'imgsz': 640, 'confidence': .3, 'iou': .65, 'max_det': 100}))
    calls = []
    def load(path):
        calls.append(Path(path).name)
        return SimpleNamespace(task='detect' if Path(path).name == 'best.pt' else 'depth',
                               names={0: 'person', 1: 'stairs'})
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=load))
    sync.verify_checkpoints(paths)
    assert calls == ['best.pt', 'yolo26s-depth.pt', 'yolo26m-depth.pt']
    paths['labels.txt'].write_text('wrong\n')
    with pytest.raises(sync.SyncError, match='labels.txt'):
        sync.verify_checkpoints(paths)
