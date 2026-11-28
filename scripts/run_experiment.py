"""The experiment runner. One command regenerates every number in the results table.

This is the only way a controller enters the comparison. A controller that runs in
a personal notebook does not exist, because nothing can check that it saw the same
traffic as the others.

Every arm gets identical treatment:
  the same network and detectors,
  the same committed route file for a given scenario and seed,
  the same --time-to-teleport -1, so the worst trips are never deleted,
  the same --max-depart-delay, so insertion backlog is treated the same way,
  the same warm-up window, discarded in metrics.py and not here.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\run_experiment.py --controller fixed_time --scenarios all --seeds eval
    .\\.venv\\Scripts\\python.exe scripts\\run_experiment.py --native-program actuated --scenarios balanced --seeds 101
    .\\.venv\\Scripts\\python.exe scripts\\run_experiment.py --controller fixed_time --scenarios balanced --seeds 101 --steps
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import os
import sys
import time

# libsumo is a drop-in replacement for traci and is much faster headless. This
# environment variable must be set before anything imports traci.
if "--gui" not in sys.argv:
    os.environ["LIBSUMO_AS_TRACI"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "src", "controllers"))
sys.path.insert(0, HERE)

import metrics  # noqa: E402
import phases  # noqa: E402
from adapter import SumoAdapter  # noqa: E402
from config import (SIM_CAP_SECONDS, MAX_DEPART_DELAY, WAIT_REFRESH_STEPS,
                    ACT_MAX_GAP, MP_MARGIN)
from actuated import ActuatedController  # noqa: E402
from dqn_policy import DqnPolicyController  # noqa: E402
from fixed_time import FixedTimeController  # noqa: E402
from max_pressure import MaxPressureController  # noqa: E402
from supervisor import SafetySupervisor  # noqa: E402
from make_routes import EVAL_SEEDS, SCENARIOS, TRAINING_SEEDS  # noqa: E402

NET = os.path.join("scenarios", "net", "intersection.net.xml")
ADD = os.path.join("scenarios", "net", "intersection.add.xml")
ROUTE_DIR = os.path.join("scenarios", "routes")
RESULTS = "results"
SCRATCH = "scratch"

CONTROLLERS = {
    "fixed_time": FixedTimeController,
    "actuated": ActuatedController,
    "max_pressure": MaxPressureController,
    "dqn": DqnPolicyController,
}


def controller_config(name, policy_path=None):
    return {
        "fixed_time": {"green_seconds": 30.0},
        "actuated": {"max_gap": float(os.environ.get("ACT_MAX_GAP", ACT_MAX_GAP))},
        "max_pressure": {"margin": int(os.environ.get("MP_MARGIN", MP_MARGIN))},
        "dqn": {"path": policy_path or os.environ.get("DQN_POLICY", "results/performance/models/seed_0/performance_seed_0_policy")},
    }[name]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hash():
    digest = hashlib.sha256()
    inputs = [*Path("src").rglob("*.py"), *Path("scripts").glob("*.py"),
              *Path("tests").glob("test_*.py"),
              Path(NET), Path(ADD)]
    for path in sorted(inputs):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


# Programs defined in the additional file, and whether each ever serves the
# pedestrian crossing at index 16.
NATIVE_PROGRAMS = {"fixed": False, "fixed_ped": True, "actuated": False}


def route_path(scenario, seed):
    return os.path.join(ROUTE_DIR, "%s.seed%03d.rou.xml" % (scenario, seed))


def scenario_has_pedestrians(path):
    with open(path, encoding="utf-8") as handle:
        return "<person" in handle.read()


def common_args(tripinfo, statistics, personinfo):
    """Options every arm gets. SumoAdapter already supplies --no-step-log,
    --time-to-teleport -1 and --pedestrian.model striping. Repeating an option here
    makes SUMO refuse the whole command line with 'Could not parse commandline
    options', which names no offending option, so do not add them again."""
    return [
        "--max-depart-delay", str(MAX_DEPART_DELAY),
        "--duration-log.statistics",
        "--tripinfo-output", tripinfo,
        "--tripinfo-output.write-unfinished",
        "--tripinfo-output.write-undeparted",
        "--statistic-output", statistics,
        "--personinfo-output", personinfo,
        "--end", str(SIM_CAP_SECONDS),
    ]


def run_one(controller_name, native_program, scenario, seed, binary, write_steps,
            no_fairness=False, policy_path=None):
    routes = route_path(scenario, seed)
    if not os.path.exists(routes):
        raise SystemExit("missing route file %s. Run scripts/make_routes.py --all" % routes)

    # The M1 carry-over. A program that never gives the crossing green will leave
    # pedestrians waiting forever, and the run would look fine in the vehicle
    # numbers. Refuse the combination rather than rely on anyone remembering.
    if native_program and scenario_has_pedestrians(routes):
        if not NATIVE_PROGRAMS.get(native_program, False):
            raise SystemExit(
                "refusing to run: scenario %s has pedestrian demand and native program "
                "'%s' never serves the crossing, so pedestrians would wait forever. "
                "Use 'fixed_ped' or a Python controller behind the supervisor."
                % (scenario, native_program))

    tag = "%s_%s_%03d" % (controller_name or ("native_" + native_program), scenario, seed)
    os.makedirs(SCRATCH, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix=tag + "_", dir=SCRATCH)
    tripinfo = os.path.join(run_dir, "tripinfo.xml")
    statistics = os.path.join(run_dir, "stats.xml")
    personinfo = os.path.join(run_dir, "personinfo.xml")
    params = controller_config(controller_name, policy_path) if controller_name else {}
    controller = CONTROLLERS[controller_name](**params) if controller_name else None

    step_writer = None
    if write_steps:
        step_writer = metrics.StepWriter(
            os.path.join(run_dir, "steps.csv"),
            controller_name or native_program, scenario, seed)

    started = time.perf_counter()
    adapter = SumoAdapter(binary, NET, ADD, routes,
                          extra_args=common_args(tripinfo, statistics, personinfo)
                          + ["--seed", str(seed)],
                          wait_refresh_steps=WAIT_REFRESH_STEPS)
    supervisor = SafetySupervisor(fairness_enabled=not no_fairness)
    try:
        adapter.start()
        sumo_version = adapter.version
        if native_program:
            # Hand the signal back to SUMO and just step. No supervisor involved.
            adapter.set_program(native_program)
            while adapter.running() and adapter.time < SIM_CAP_SECONDS:
                adapter.step()
        else:
            while adapter.running() and adapter.time < SIM_CAP_SECONDS:
                obs = adapter.observe(supervisor.phase, supervisor.decision_elapsed)
                action = supervisor.step(obs, controller.decide(obs))
                adapter.apply(action.state)
                if action.phase_name in ("ns_green", "ew_green",
                                         "ew_green_walk", "ew_green_ped_clear"):
                    adapter.note_green(
                        "ns" if action.phase_name.startswith("ns") else "ew", obs.time)
                if step_writer:
                    step_writer.write(obs, action)
                adapter.step()
    finally:
        try:
            adapter.close()
        finally:
            if step_writer:
                step_writer.close()
    wall = time.perf_counter() - started

    row = {
        "controller": (controller_name + ("_nofair" if no_fairness else ""))
                      if controller_name else ("native_" + native_program),
        "scenario": scenario,
        "seed": seed,
        "override_rate": round(supervisor.override_rate, 4) if not native_program else "",
        "fallback_activations": supervisor.fallback_activations if not native_program else "",
        "decisions": supervisor.decision_count if not native_program else "",
        "sim_cap": SIM_CAP_SECONDS,
        "controller_config": json.dumps(dict(params, fairness_enabled=not no_fairness), sort_keys=True),
        "policy_sha256": "",
        "route_sha256": file_hash(routes),
        "source_sha256": source_hash(),
        "sumo_version": sumo_version,
        "wall_clock_s": round(wall, 1),
    }
    if controller_name == "dqn":
        policy_file = Path(params["path"])
        if not policy_file.is_file():
            policy_file = Path(str(policy_file) + ".zip")
        row["policy_sha256"] = file_hash(policy_file)
    row["demanded"] = len(ET.parse(routes).getroot().findall("vehicle"))
    row.update(metrics.parse_tripinfo(tripinfo))
    row.update(metrics.parse_statistics(statistics))
    row["uninserted"] = row["demanded"] - row["inserted"]
    if row["uninserted"] < 0:
        raise ValueError("inserted count exceeds committed vehicle demand")
    if not row["collisions"] and not row["teleports"]:
        if row["arrived_total"] + row["running"] != row["inserted"]:
            raise ValueError("trip and vehicle counters do not reconcile")
    measurement_seconds = max(0.0, row["sim_end"] - metrics.WARMUP_SECONDS)
    row["throughput_veh_per_h"] = round(
        row["arrived"] * 3600.0 / measurement_seconds, 1) if measurement_seconds else 0.0
    for key in ("mean_time_loss", "worst_approach_mean_wait", "mean_waiting_time",
                "mean_duration", "mean_depart_delay", "total_depart_delay",
                "mean_wait_N2C", "mean_wait_E2C", "mean_wait_S2C", "mean_wait_W2C"):
        row[key] = round(row[key], 2)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=sorted(CONTROLLERS))
    parser.add_argument("--native-program", choices=sorted(NATIVE_PROGRAMS))
    parser.add_argument("--scenarios", default="all")
    parser.add_argument("--seeds", default="eval",
                        help="'eval', 'train', or a comma separated list")
    parser.add_argument("--steps", action="store_true", help="also write the per-step CSV")
    parser.add_argument("--no-fairness", action="store_true",
                        help="disable the fairness floor, for the ablation")
    parser.add_argument("--gui", action="store_true", help="run with sumo-gui, one run only")
    parser.add_argument("--policy", help="DQN checkpoint path, defaults to the M7 learner-0 policy")
    parser.add_argument("--out", default=os.path.join(RESULTS, "experiments", "episodes.csv"))
    args = parser.parse_args()

    if bool(args.controller) == bool(args.native_program):
        parser.error("pass exactly one of --controller or --native-program")

    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise SystemExit("SUMO_HOME is not set. Dot-source scripts/env.ps1 first.")
    # libsumo links the simulation into this process, so it wants a plain label as
    # the first argument and fails to parse an absolute path there. Only the GUI
    # path, which goes through real traci, needs the executable.
    gui_name = "sumo-gui.exe" if os.name == "nt" else "sumo-gui"
    binary = os.path.join(sumo_home, "bin", gui_name) if args.gui else "sumo"

    scenarios = sorted(SCENARIOS) if args.scenarios == "all" else args.scenarios.split(",")
    if args.seeds == "eval":
        seeds = EVAL_SEEDS
    elif args.seeds == "train":
        seeds = TRAINING_SEEDS
    else:
        seeds = [int(s) for s in args.seeds.split(",")]

    if not scenarios or any(s not in SCENARIOS for s in scenarios):
        parser.error("unknown or empty scenario selection")
    if len(scenarios) != len(set(scenarios)) or not seeds or len(seeds) != len(set(seeds)):
        parser.error("scenarios and seeds must be nonempty and unique")
    if any(seed < 0 or seed >= 2**31 for seed in seeds):
        parser.error("seeds must be between 0 and 2147483647")
    if args.gui and len(scenarios) * len(seeds) != 1:
        parser.error("GUI mode requires one scenario and one seed")
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(SCRATCH, exist_ok=True)

    rows = []
    total = len(scenarios) * len(seeds)
    done = 0
    for scenario in scenarios:
        for seed in seeds:
            row = run_one(args.controller, args.native_program, scenario, seed,
                          binary, args.steps, args.no_fairness, args.policy)
            rows.append(row)
            metrics.write_episodes([row], args.out)
            done += 1
            print("[%2d/%2d] %-10s seed %3d  timeLoss %7.2f  worstWait %7.2f (%s)  "
                  "unfinished %3d  %.1fs"
                  % (done, total, scenario, seed, row["mean_time_loss"],
                     row["worst_approach_mean_wait"], row["worst_approach"],
                     row["unfinished"], row["wall_clock_s"]))

    print("\nwrote %d rows to %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
