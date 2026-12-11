"""Verify appendix hashes/privacy and optionally apply patches in memory only."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def apply_in_memory(base, patch):
    original = base.decode().splitlines(keepends=True)
    lines = patch.decode().splitlines(keepends=True)
    result, cursor, i = [], 0, 0
    while i < len(lines):
        match = re.match(r'@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@', lines[i])
        if not match:
            i += 1
            continue
        position = int(match.group(1)) - 1
        need(position >= cursor, 'Overlapping patch hunks')
        result.extend(original[cursor:position])
        old, new = [], []
        i += 1
        while i < len(lines) and not lines[i].startswith('@@ '):
            line = lines[i]
            if line.startswith((' ', '-')):
                old.append(line[1:])
            if line.startswith((' ', '+')):
                new.append(line[1:])
            i += 1
        need(original[position:position + len(old)] == old, 'Patch context differs from pinned source')
        result.extend(new)
        cursor = position + len(old)
    result.extend(original[cursor:])
    return ''.join(result).encode()


def verify(root, vllm_source=None, aiter_source=None):
    manifest = json.loads((root / 'manifest.json').read_text())
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        need(sha((root / name).read_bytes()) == expected, 'Checksum differs: ' + name)
    for name, identity in manifest['files'].items():
        data = (root / name).read_bytes()
        need(sha(data) == identity['public_sha256'] and len(data) == identity['bytes'], 'Source identity differs')
        need(identity['original_sha256'] == identity['public_sha256'] and identity['transformation'] == 'none', 'Unexpected source transformation')
        if name.endswith(('.py', '.reference')):
            ast.parse(data.decode(), name)
    head = ast.dump(ast.parse((root / 'preinit/sitecustomize.head.py.reference').read_text()))
    worker = ast.dump(ast.parse((root / 'preinit/sitecustomize.worker.py.reference').read_text()))
    need(head == worker, 'Preinit implementations differ semantically')
    applied = []
    for patch in manifest['patch_targets']:
        text = (root / patch['patch']).read_text()
        headers = [line for line in text.splitlines() if line.startswith(('--- ', '+++ '))]
        need(headers == ['--- a/' + patch['target'], '+++ b/' + patch['target']], 'Patch headers are not public relative paths')
        source = vllm_source if patch['source'] == 'vllm' else aiter_source
        if source:
            before = (source / patch['target']).read_bytes()
            need(sha(before) == patch['base_sha256'], 'Base source differs from pinned revision')
            after = apply_in_memory(before, text.encode())
            need(sha(after) == patch['tested_patched_sha256'], 'In-memory patched bytes differ from tested runtime')
            applied.append(patch['target'])
    # Generic temporary evidence directories and OS proc interfaces in the
    # byte-identical helpers are intentional public-safe paths.
    forbidden = [r'\b(?:\d{1,3}\.){3}\d{1,3}\b', r'/(?:home|mnt)/[A-Za-z0-9_.-]+',
                 r'\blocalhost/[A-Za-z0-9_./:-]+', r'\b(?:frame|halo|mint)[-_]?\d+\b',
                 r'\b[A-Za-z0-9_.-]+@(?:\d|[A-Za-z0-9_.-]+\.)']
    for path in root.rglob('*'):
        if path.is_file():
            text = path.read_text()
            need(not any(re.search(pattern, text, re.I) for pattern in forbidden), 'Private infrastructure identifier found')
    return {'status': 'HASH_REFERENCE_PRIVACY_CHECKS_PASS', 'source_files': len(manifest['files']),
            'preinit_AST_equivalent': True, 'patches_applied_in_memory': applied,
            'source_files_modified': False, 'GPU_host_network_calls': 0,
            'container_build_or_new_runtime_validation': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--vllm-source', type=Path)
    parser.add_argument('--aiter-source', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.vllm_source, args.aiter_source), indent=2))
