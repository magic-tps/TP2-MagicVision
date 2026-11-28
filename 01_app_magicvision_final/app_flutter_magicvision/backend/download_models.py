"""Prepare local MagicVision checkpoints from a private Hugging Face model repo.

Never imported by the server. No credentials in files, manifests or diagnostics.
Downloads are staged and checked before any serving file is replaced.
"""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = 'magia1709/magicvision-models'
FILES = ('best.pt', 'config.json', 'labels.txt', 'yolo26s-depth.pt', 'yolo26m-depth.pt')
TOKEN_REQUIRED = 'HF_TOKEN is required to download models from private Hugging Face repository.'


class SyncError(Exception):
    """A diagnostic safe to show; never contains an upstream exception payload."""


def file_identity(path):
    """SHA256 for the manifest; Git blob SHA1 for ordinary non-LFS Hub files."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha256.update(block)
            git_sha1.update(block)
    return {'size': size, 'sha256': sha256.hexdigest(), 'git_blob_sha1': git_sha1.hexdigest()}


def matches_remote(identity, remote):
    if remote.size is not None and identity['size'] != remote.size:
        return False
    if remote.lfs is not None:
        return identity['sha256'] == remote.lfs.sha256
    if remote.blob_id:
        return identity['git_blob_sha1'] == remote.blob_id
    # Unknown remote digest: download to cache and compare the actual bytes.
    return None


@contextmanager
def quiet_dependencies():
    """SDK debug/retry messages can contain request details; show our own errors."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            yield
    finally:
        logging.disable(previous)


def verify_checkpoints(paths):
    """CPU checkpoint/task/labels smoke test. No predict, training or downloading."""
    if not any(name.endswith('.pt') for name in paths):
        return
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    try:
        with quiet_dependencies():
            from ultralytics import YOLO
            for name, path in paths.items():
                if not name.endswith('.pt'):
                    continue
                if not path.is_file():
                    raise SyncError(f'Checkpoint missing: {name}')
                model = YOLO(str(path))
                expected = 'detect' if name == 'best.pt' else 'depth'
                if model.task != expected:
                    raise SyncError(f'Checkpoint task mismatch: {name}; expected {expected}.')
                if name == 'best.pt':
                    labels = paths['labels.txt'].read_text(encoding='utf-8').splitlines()
                    if [model.names[i] for i in range(len(model.names))] != labels:
                        raise SyncError('labels.txt does not match best.pt.')
                    config = json.loads(paths['config.json'].read_text(encoding='utf-8'))
                    if (type(config.get('imgsz')) is not int or not 320 <= config['imgsz'] <= 1280
                            or not 0 < config.get('confidence', 0) < 1
                            or not 0 < config.get('iou', 0) <= 1
                            or type(config.get('max_det')) is not int or not 1 <= config['max_det'] <= 300):
                        raise SyncError('config.json has invalid inference parameters.')
                del model
    except SyncError:
        raise
    except ImportError:
        raise SyncError('Verification requires the existing Ultralytics runtime; install requirements-depth.txt for Depth.') from None
    except Exception:
        raise SyncError('Checkpoint verification failed. Check the files and the pinned Ultralytics runtime (8.4.159 for Depth).') from None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--all', action='store_true', help='All five files (default)')
    group.add_argument('--detector-only', action='store_true')
    group.add_argument('--depth', choices=['s', 'm'])
    p.add_argument('--verify', action='store_true', help='Also verify checkpoints already present locally')
    p.add_argument('--force', action='store_true', help='Explicitly allow replacing different local files')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--local-only', action='store_true', help='Never contact the Hub, even with HF_TOKEN')
    mode.add_argument('--check-remote', action='store_true', help='Require authenticated remote comparison even if local files exist')
    p.add_argument('--revision', default='main', help='Branch, tag or commit; downloads pin the resolved commit')
    p.add_argument('--map', action='append', default=[], metavar='LOCAL=REMOTE',
                   help='Explicit filename mapping after inspecting real remote names; never guessed')
    return p


def parse_mapping(entries):
    mapping = dict(zip(FILES, FILES))
    seen = set()
    for entry in entries:
        local, separator, remote = entry.partition('=')
        parts = PurePosixPath(remote).parts
        if (not separator or local not in FILES or local in seen or not parts
                or remote.startswith('/') or '\\' in remote or '..' in parts
                or any(ord(c) < 32 for c in remote)):
            raise SyncError('Invalid --map. Use an expected local filename and a relative Hub filename.')
        mapping[local] = remote
        seen.add(local)
    return mapping


def sync_models(args):
    repo = os.environ.get('HF_MODEL_REPO', DEFAULT_REPO)
    token = os.environ.get('HF_TOKEN')
    destination = Path(os.environ.get('MODEL_CACHE_DIR', str(HERE / 'artifacts/depth-model'))).resolve()
    selected = FILES[:3] if args.detector_only else (f'yolo26{args.depth}-depth.pt',) if args.depth else FILES
    mapping = parse_mapping(args.map)

    def say(message):
        # Defense in depth: even misconfigured paths or remote names cannot echo the secret.
        print(str(message).replace(token, '[redacted]') if token else str(message))

    say(f'MagicVision Hugging Face model sync\n\nRepository:\n{repo}\n\nDestination:\n{destination}')
    local = {}
    for name in selected:
        path = destination / name
        if path.exists() and not path.is_file():
            raise SyncError(f'Expected a regular file: {name}')
        if path.is_file():
            local[name] = file_identity(path)
    complete = len(local) == len(selected)
    if args.local_only or (not token and complete and not args.check_remote):
        if not complete:
            raise SyncError('Local files are missing; run authenticated preparation first.')
        if args.verify:
            verify_checkpoints({n: destination / n for n in selected})
        say('\nLocal-only: remote names/revision were NOT checked. Existing manifest is unchanged.')
        print_files(local, say)
        say('\nLocal models ready. No Hugging Face connection was used.')
        return None
    if not token:
        raise SyncError(TOKEN_REQUIRED)

    # Official SDK only; explicit token avoids fallback to a stored login.
    os.environ['HF_DEBUG'] = '0'
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    try:
        with quiet_dependencies():
            from huggingface_hub import HfApi, hf_hub_download
            info = HfApi(endpoint='https://huggingface.co').model_info(
                repo, revision=args.revision, files_metadata=True, token=token, timeout=30)
    except ImportError:
        raise SyncError('Install the preparation dependency: python -m pip install -r backend/requirements-hub.txt') from None
    except Exception:
        raise SyncError('Cannot read Hugging Face repository. Check HF_TOKEN permissions, repository, revision and connectivity.') from None
    revision = info.sha
    if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise SyncError('Hugging Face did not return an immutable commit revision.')
    remote_files = {entry.rfilename: entry for entry in info.siblings or []}
    say(f'\nVisibility: {"private" if info.private else "public"}\nRevision: {revision}\nReal remote filenames:')
    for name in sorted(remote_files):
        say(f'  {name}')
    missing = [mapping[n] for n in selected if mapping[n] not in remote_files]
    if missing:
        say('Missing expected remote files: ' + ', '.join(missing))
        raise SyncError('Remote filenames differ or files are missing. Review the list; use --map LOCAL=REMOTE explicitly if needed.')
    for name in selected:
        if mapping[name] != name:
            say(f'Explicit mapping: {mapping[name]} -> {name}')
        if name in local and matches_remote(local[name], remote_files[mapping[name]]) is False and not args.force:
            say(f'Conflicting file: {name}')
            raise SyncError('Local model differs from Hugging Face version. Use --force to replace it.')

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.model-sync-', dir=destination) as temporary:
        stage = Path(temporary)
        ready, identities, changed = {}, {}, []
        for name in selected:
            remote = remote_files[mapping[name]]
            if name in local and matches_remote(local[name], remote) is True:
                ready[name], identities[name] = destination / name, local[name]
                continue
            say(f'Preparing {name}...')
            try:
                with quiet_dependencies():
                    cached = hf_hub_download(repo_id=repo, filename=mapping[name], repo_type='model',
                        revision=revision, token=token, cache_dir=destination / '.hf-cache',
                        endpoint='https://huggingface.co', force_download=False)
            except Exception:
                raise SyncError(f'Download failed for {name}. Serving files have not been replaced.') from None
            candidate = Path(cached)
            if not candidate.is_file():
                raise SyncError(f'Download did not produce a file: {name}')
            identity = file_identity(candidate)
            if identity['size'] == 0 or matches_remote(identity, remote) is False:
                raise SyncError(f'Download integrity check failed: {name}')
            if name in local and identity['sha256'] == local[name]['sha256']:
                ready[name], identities[name] = destination / name, local[name]
                continue
            if name in local and not args.force:
                raise SyncError('Local model differs from Hugging Face version. Use --force to replace it.')
            ready[name] = stage / name
            shutil.copyfile(candidate, ready[name])
            if file_identity(ready[name]) != identity:
                raise SyncError(f'Staged file integrity check failed: {name}')
            identities[name] = identity
            changed.append(name)
        # Always smoke-test new bytes; --verify additionally checks reused bytes.
        if changed or args.verify:
            verify_checkpoints(ready)
        # Do not replace a file another process changed during this sync.
        for name in selected:
            path = destination / name
            current = file_identity(path) if path.is_file() else None
            if current != local.get(name):
                raise SyncError('Local files changed during sync. Retry after stopping other preparation processes.')
        for name in changed:
            say(f'{"Replacing (--force)" if name in local else "Installing"}: {name}')
            os.replace(ready[name], destination / name)
        final = {n: file_identity(destination / n) for n in selected}
        if any(final[n] != identities[n] for n in selected):
            raise SyncError('Final local file verification failed; manifest was not updated.')
        now = datetime.now(timezone.utc).isoformat()
        manifest = {'repository': repo, 'repo_type': 'model', 'revision': revision,
                    'synced_at': now, 'downloaded_at': now if changed else None,
                    'files': {n: {'remote_name': mapping[n], 'sha256': final[n]['sha256'],
                                  'size': final[n]['size']} for n in selected}}
        # A partial sync describes only the selected files, never unrelated revisions.
        manifest_path = stage / 'model_manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        os.replace(manifest_path, destination / 'model_manifest.json')
    print_files(final, say)
    say('\nModel sync completed successfully.')
    return manifest


def print_files(identities, say):
    say('\nFiles:')
    for name, identity in identities.items():
        say(f'[OK] {name}\n     size: {identity["size"]}\n     sha256: {identity["sha256"]}')


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        sync_models(args)
        return 0
    except SyncError as error:
        message = str(error)
    except Exception:
        # No raw SDK/OS exception or traceback: they may include request details.
        message = 'Model preparation failed. Check local paths, permissions and available storage.'
    token = os.environ.get('HF_TOKEN')
    print('ERROR: ' + (message.replace(token, '[redacted]') if token else message), file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
