# Set up the simulator and DQN

Use Python 3.12 and install dependencies inside the project virtual environment.
`requirements.txt` pins the simulator and analysis packages. `requirements-rl.txt`
adds the packages required for DQN training and evaluation.

## macOS and Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
source scripts/env.sh
python -m pip check
python tests/test_supervisor.py
python scripts/demo_features.py
```

Source `scripts/env.sh` from the project root in every new shell. It locates the
SUMO pip package and adds the virtual environment and SUMO binaries to `PATH`.
Headless runs use libsumo. They require no display or local TCP connection.

For the GUI on macOS, start XQuartz and use its display:

```sh
DISPLAY=:0 python scripts/demo_features.py --gui
```

The GUI uses TraCI over a local socket. Restrictive process sandboxes must allow
that socket and the XQuartz display. Headless runs use the same supervisor logic.

## Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tests\test_supervisor.py
.\.venv\Scripts\python.exe scripts\demo_features.py
```

## Complete the study

After setting the environment, run:

```sh
python scripts/run_m7.py --jobs 2
python scripts/run_m7.py --verify-only --out-dir results/m7
```

On Windows, replace `python` with `.\.venv\Scripts\python.exe`.
The default study saves its own five models, training logs, episode ledgers, report,
and comparison figure under `results/m7`. A changed protocol or executable source
requires a fresh output directory. Existing valid models and rows can resume an
interrupted run with the same inputs.

For the shorter smoke flow used in CI:

```sh
python scripts/run_m7.py --smoke --out-dir scratch/m7_smoke --jobs 2
python scripts/run_m7.py --verify-only --out-dir scratch/m7_smoke
```

Read [M7_GUIDE.md](M7_GUIDE.md) for the frozen experiment and result interpretation.
The verifier detects smoke mode from saved evidence. It does not train or simulate
when `--verify-only` is selected.

## Train one model

```sh
python scripts/train_dqn.py --timesteps 100000 --tag local --seed 0
python scripts/verify_project.py --policy results/local_policy --out-dir scratch/local_verification
```

Training preserves existing outputs. Use a fresh tag for a new run. The training
metadata records the precise source and input hashes; code changes can require a
fresh model for current-source verification. Historical M6 artifacts stay intact.

The GitHub Actions workflow is configured for the behavioral checks and M7 smoke
flow. Local verification does not prove that the hosted workflow has run.
