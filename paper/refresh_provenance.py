"""Refresh the recorded SHA-256 hashes in the Section 4 provenance files.

``rebuild_omode_figdata.py`` rewrites ``figdata/omode_vqe.json`` and
``results_figures/current_residual_audit.json``, which invalidates the hashes
stored in ``results_figures/provenance.json`` and
``results_figures/notebook_provenance.json``. This script recomputes only those
hashes, in place.

It deliberately does not touch the interpreter and library versions, the figure
list, or ``max_uniform_frequency_error_percent``: those describe how the
extraordinary-mode and vacuum-benchmark figures were produced, and those
figures were not regenerated. It records which figures were re-exported instead.

Usage (from the repository root, WSL project environment):
    ./.venv/bin/python paper/refresh_provenance.py
"""
import hashlib
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
OUT = PAPER / 'results_figures'

REEXPORTED = ['gaussian_modes', 'ordinary_fields', 'field_residuals',
              'extraordinary_frequencies', 'extraordinary_real_fields']

# Only inputs whose figures were actually re-exported may have their hash
# updated. For any other input, the recorded hash describes the file as it was
# when its figures were made, and must be preserved even if the file on disk has
# since changed — otherwise the manifest would claim a provenance that does not
# correspond to the exported figures.
REFRESHABLE = {'ordinary', 'residuals', 'extraordinary'}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh_flat(path):
    """results_figures/provenance.json: {filename: sha256, ...} plus scalars."""
    data = json.loads(path.read_text())
    changed = []
    for key in list(data):
        if not key.endswith('.json'):
            continue                       # scalar entries are left alone
        target = PAPER / 'figdata' / key
        if not target.exists():
            raise SystemExit(f'{path.name}: cannot find {target}')
        digest = sha256(target)
        if digest != data[key]:
            changed.append((key, data[key], digest))
            data[key] = digest
    path.write_text(json.dumps(data, indent=2))
    return changed


def refresh_manifest(path):
    """notebook_provenance.json: inputs[name] = {path, sha256}."""
    data = json.loads(path.read_text())
    changed, drifted = [], {}
    for name, entry in data['inputs'].items():
        target = ROOT / entry['path']
        if not target.exists():
            raise SystemExit(f'{path.name}: cannot find {target}')
        digest = sha256(target)
        if digest == entry['sha256']:
            continue
        if name in REFRESHABLE:
            changed.append((name, entry['sha256'], digest))
            entry['sha256'] = digest
        else:
            # The file changed without its figures being regenerated. Keep the
            # recorded hash, which is the one the figures were made from, and
            # say so rather than silently overwriting it.
            drifted[name] = {'recorded_sha256': entry['sha256'],
                             'current_sha256': digest}
    if drifted:
        data['stale_inputs'] = {
            'note': ('These inputs have changed on disk since their figures were '
                     'exported. The recorded hashes above still describe the data '
                     'the exported figures were made from. Regenerate those '
                     'figures before relying on the current file.'),
            'inputs': drifted,
        }
    else:
        data.pop('stale_inputs', None)
    data['reexported'] = {
        'date': date.today().isoformat(),
        'figures': REEXPORTED,
        'by': 'paper/regen_omode_figures.py and regen_xmode_figures.py, after the rebuild_*_figdata.py scripts',
        'note': ('Only the ordinary-mode figures were re-exported. The interpreter '
                 'and library versions recorded above describe the original export '
                 'of the extraordinary-mode and vacuum-benchmark figures, which '
                 'were not regenerated.'),
    }
    path.write_text(json.dumps(data, indent=2))
    return changed


def main():
    for path, refresh in ((OUT / 'provenance.json', refresh_flat),
                          (OUT / 'notebook_provenance.json', refresh_manifest)):
        changed = refresh(path)
        print(f'{path.relative_to(ROOT)}')
        if not changed:
            print('  all hashes already current')
        for key, old, new in changed:
            print(f'  {key}\n    {old}\n    -> {new}')


if __name__ == '__main__':
    main()
