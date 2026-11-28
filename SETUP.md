# Setup

Verified on this machine on 2026-11-28. Every statement below was checked by running it, not assumed.

## What is installed

| Thing | Version | Note |
| --- | --- | --- |
| Python | 3.14.7 | `C:\Python314\python.exe`. The 3.12 fallback was not needed. |
| Eclipse SUMO | 1.28.0 | Installed with pip, no system installer and no administrator rights. |
| libsumo | 1.28.0 | Fast headless stepping, used for training. |
| traci | 1.28.0 | Socket interface, used for the GUI demo. |
| sumolib | 1.28.0 | Network parsing in Python. |
| numpy, pandas, matplotlib | 2.5.5, 3.1.1, 3.11.2 | Metrics and plots. |

The SUMO build reports these features: `Windows-10.0.26100 AMD64 MSVC Release FMI Proj GUI FMT Intl SWIG Parquet Eigen GDAL FFmpeg OSG GL2PS JuPedSim`. GUI and JuPedSim both matter later, the first for the demo and the second as an alternative pedestrian model.

The reinforcement learning packages are deliberately not installed yet. `gymnasium` and `stable-baselines3` pull in PyTorch, which is a large download, and nothing before milestone M6 needs them. Install them at M6 and append to `requirements.txt` then.

## Setting up a second machine

Run these from the project root.

```powershell
C:\Python314\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If pip cannot resolve a wheel on 3.14, use the 3.12 interpreter at `C:\Users\willi\AppData\Local\Programs\Python\Python312\python.exe` instead. It was not necessary here.

## Every shell needs SUMO_HOME

The pip install puts SUMO inside the virtual environment, so `SUMO_HOME` points there and not at a system directory.

```powershell
. .\scripts\env.ps1
```

That script sets `SUMO_HOME`, adds the SUMO binaries to `PATH`, and prints the version so you know it worked. Run it in every new shell. The Python tools under `$SUMO_HOME\tools`, including `randomTrips.py`, fail without it.

## M0 definition of done, and the evidence

M0 is complete. The checks that prove it:

1. `sumo --version` reports Eclipse SUMO 1.28.0.
2. `netgenerate` built a throwaway 3 by 3 grid with guessed traffic lights.
3. `randomTrips.py` generated and validated routes with `--seed 42`.
4. `sumo` ran 900 seconds of that scenario and wrote `scratch/tripinfo.xml` with 362 records, plus `scratch/stats.xml`.
5. `statistic-output` reports `teleports total="0"`, which confirms `--time-to-teleport -1` is doing its job.

Everything in `scratch/` is throwaway and git-ignores itself. The real network arrives at M1 under `scenarios/net/`.

## Measured simulation rate

Stepping the smoke scenario through libsumo, with about 360 vehicles on a congested grid:

```
1000 simulated seconds took 0.45 s wall clock
ratio: 2228 x faster than real time
estimated for 20000 simulated s per episode: 9.0 s
```

Read that carefully before planning the training budget. It measures the simulator stepping alone, with no TraCI round trips, no observation building, and no policy inference. The training loop will be slower, and by how much is the number to measure at M6. What this does establish is that the simulator is not the bottleneck, so an episode count in the hundreds is affordable on this CPU.

## One warning about this folder

The project sits inside OneDrive, and `.venv` contains thousands of small files that OneDrive will try to sync. It is git-ignored but not sync-ignored. Either exclude `.venv` in the OneDrive settings, or move the virtual environment outside the OneDrive tree and keep only the source here. Leaving it as is will work and will waste bandwidth.
