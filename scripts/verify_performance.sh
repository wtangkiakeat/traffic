#!/bin/sh
# Verify the frozen performance bundle without running SUMO or training.
set -eu
cd "$(dirname "$0")/.."
.venv/bin/python scripts/performance_report.py --verify-only
.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
manifest=json.loads(Path('results/performance/final/verification.json').read_text())
for path,expected in manifest['artifacts_sha256'].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise SystemExit('Changed artifact: '+path)
if not manifest['performance_goal_met']:
    raise SystemExit('Performance goal is open')
print('Verified the frozen target and every delivered performance artifact')
PY
