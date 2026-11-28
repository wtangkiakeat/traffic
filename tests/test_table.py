import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import metrics
import make_table


def episode(seed=101, controller="fixed_time", **changes):
    row = dict.fromkeys(metrics.EPISODE_FIELDS, 0)
    row.update(controller=controller, scenario="balanced", seed=seed,
               mean_time_loss=12, worst_approach_mean_wait=5,
               worst_approach="N2C", demanded=10, loaded=10,
               inserted=10, arrived_total=10, arrived=8,
               sim_end=600, sim_cap=5400, override_rate=0.2,
               throughput_veh_per_h=96, controller_config="{}",
               policy_sha256="", route_sha256="route-%s" % seed,
               source_sha256="source", sumo_version="1.28.0")
    row.update(changes)
    return row


class TableTests(unittest.TestCase):
    def test_override_rate_uses_all_seeds(self):
        text = make_table.build_table([
            episode(101, override_rate=0.2),
            episode(102, override_rate=0.8),
        ], allow_partial=True)
        self.assertIn("50.0%", text)
        self.assertNotIn("20.0%", text)

    def test_partial_input_requires_explicit_label(self):
        rows = [episode()]
        with self.assertRaises(ValueError):
            make_table.build_table(rows)
        text = make_table.build_table(rows, allow_partial=True)
        self.assertTrue(text.startswith("# Smoke/custom results"))
        self.assertNotIn("# Held-out results", text)

    def test_complete_held_out_seed_group_is_accepted(self):
        text = make_table.build_table([episode(s) for s in range(101, 111)])
        self.assertTrue(text.startswith("# Held-out results"))
        self.assertIn("| balanced | 10 |", text)

    def test_duplicate_rows_do_not_inflate_seed_count(self):
        with self.assertRaises(ValueError):
            make_table.build_table([episode(), episode()], allow_partial=True)

    def test_comparison_rejects_unpaired_seeds(self):
        with self.assertRaises(ValueError):
            make_table.build_table([
                episode(101), episode(102, controller="dqn", policy_sha256="policy")
            ], allow_partial=True)

    def test_report_uses_actual_nonzero_safety_and_demand_counts(self):
        text = make_table.build_table([
            episode(unfinished=1, uninserted=2, inserted=8,
                    running=1, arrived_total=7, collisions=3, teleports=4)
        ], allow_partial=True)
        self.assertIn("unfinished=1, uninserted=2, teleports=4, collisions=3", text)
        self.assertNotIn("zero everywhere", text)

    def test_mixed_models_are_rejected(self):
        with self.assertRaises(ValueError):
            make_table.build_table([
                episode(101, controller="dqn", policy_sha256="a"),
                episode(102, controller="dqn", policy_sha256="b"),
            ], allow_partial=True)

    def test_different_routes_for_same_seed_are_rejected(self):
        with self.assertRaises(ValueError):
            make_table.build_table([
                episode(101),
                episode(101, controller="dqn", policy_sha256="policy", route_sha256="other"),
            ], allow_partial=True)

    def test_invalid_override_rate_is_rejected(self):
        with self.assertRaises(ValueError):
            make_table.build_table([episode(override_rate=1.2)], allow_partial=True)

    def test_incomplete_demand_accounting_is_rejected(self):
        with self.assertRaises(ValueError):
            make_table.build_table([episode(demanded=11)], allow_partial=True)

    def test_nonfinite_measurement_is_rejected(self):
        with self.assertRaises(ValueError):
            make_table.build_table([episode(mean_time_loss=float("nan"))], allow_partial=True)


if __name__ == "__main__":
    unittest.main()
