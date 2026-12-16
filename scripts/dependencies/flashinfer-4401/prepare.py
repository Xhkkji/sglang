"""Create an isolated 0.6.18 + upstream #4401 overlay, never pip-install it."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sysconfig
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('destination', type=Path)
args = parser.parse_args()
dest = args.destination.resolve()
source = Path(sysconfig.get_paths()['purelib']) / 'flashinfer'
patch = Path(__file__).resolve().with_name('upstream.diff')
assert hashlib.sha256(patch.read_bytes()).hexdigest() == '7e104daaba07fa6cf9a26c8671c2f933e33cf7821db42744e62ef91c1e2445dc'
meta = {}
exec((source / '_build_meta.py').read_text(), meta)
assert meta['__version__'] == '0.6.18'
assert meta['__git_commit__'] == '69ff11fc4954396d98326656dc85debd2223f637'
dest.mkdir(parents=True, exist_ok=False)
package = dest / 'python/flashinfer'
shutil.copytree(source, package, symlinks=False,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
# Patch paths are repository-relative. Keep a temporary real source layout;
# only the new private package is modified.
staging = dest / 'patch-layout'
staging.mkdir()
# Apply via a real layout, excluding test files (downloaded separately).
shutil.move(str(package), str(staging / 'flashinfer'))
shutil.move(str(staging / 'flashinfer/data/include'), str(staging / 'include'))
subprocess.run(['git', 'apply', '--check', '--exclude=tests/*', str(patch)], cwd=staging, check=True)
subprocess.run(['git', 'apply', '--exclude=tests/*', str(patch)], cwd=staging, check=True)
subprocess.run(['git', 'apply', '--reverse', '--check', '--exclude=tests/*', str(patch)], cwd=staging, check=True)
shutil.move(str(staging / 'include'), str(staging / 'flashinfer/data/include'))
shutil.move(str(staging / 'flashinfer'), str(package))
staging.rmdir()
# Installed flashinfer-jit-cache takes precedence over JIT. This private copy
# must never select an old prebuilt kernel even with a fresh workspace base.
env = package / 'jit/env.py'
text = env.read_text()
needle = 'FLASHINFER_AOT_DIR: pathlib.Path = _get_aot_dir()'
assert text.count(needle) == 1
env.write_text(text.replace(needle,
    'FLASHINFER_AOT_DIR: pathlib.Path = _package_root / "data" / "aot-4401-empty"'))
(package / 'data/aot-4401-empty').mkdir(exist_ok=False)
hashes = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in package.rglob('*') if p.is_file()}
(dest / 'manifest.json').write_text(json.dumps(dict(
    original_package=str(source), original_version=meta['__version__'],
    original_commit=meta['__git_commit__'],
    upstream_fix='d7f2c64647585b641590e309c75974519dea17db',
    private_aot_override='jit/env.py: FLASHINFER_AOT_DIR', files=hashes), indent=2) + '\n')
print(dest)
