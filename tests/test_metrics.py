import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def xml(self, name, text):
        path = self.path / name
        path.write_text(text)
        return path

    def row(self, loss=12):
        row = dict.fromkeys(metrics.EPISODE_FIELDS, 0)
        row.update(controller="fixed_time", scenario="balanced", seed=101,
                   mean_time_loss=loss)
        return row

    def test_unfinished_before_warmup_stays_in_episode_accounting(self):
        path = self.xml("trips.xml", """<tripinfos>
          <tripinfo id="N2C_early" depart="5" arrival="-1" departDelay="3"/>
          <tripinfo id="N2C_done" depart="310" arrival="350" departDelay="2"
                    timeLoss="12" waitingTime="4" duration="40"/>
        </tripinfos>""")
        result = metrics.parse_tripinfo(path)
        self.assertEqual(result["unfinished"], 1)
        self.assertEqual(result["arrived"], 1)
        self.assertEqual(result["total_depart_delay"], 5)

    def test_never_inserted_trip_is_separate_from_completed_cohort(self):
        path = self.xml("trips.xml", """<tripinfos>
          <tripinfo id="N2C_pending" depart="-1" arrival="-1" departDelay="200"/>
          <tripinfo id="N2C_early" depart="5" arrival="20" departDelay="1"
                    timeLoss="2" waitingTime="0" duration="15"/>
          <tripinfo id="N2C_done" depart="310" arrival="350" departDelay="2"
                    timeLoss="12" waitingTime="4" duration="40"/>
        </tripinfos>""")
        result = metrics.parse_tripinfo(path)
        self.assertEqual(result["arrived_total"], 2)
        self.assertEqual(result["undeparted_records"], 1)
        self.assertEqual(result["arrived"], 1)
        self.assertEqual(result["unfinished"], 0)
        self.assertEqual(result["mean_time_loss"], 12)

    def test_statistics_preserve_actual_time_demand_and_safety(self):
        path = self.xml("stats.xml", """<statistics>
          <performance end="3695"/>
          <vehicles loaded="12" inserted="10" running="2" waiting="1"/>
          <teleports total="1"/>
          <safety collisions="2" emergencyStops="3" emergencyBraking="4"/>
        </statistics>""")
        result = metrics.parse_statistics(path)
        self.assertEqual(result["sim_end"], 3695)
        self.assertEqual(result["loaded"], 12)
        self.assertEqual(result["inserted"], 10)
        self.assertEqual(result["running"], 2)
        self.assertEqual(result["waiting"], 1)
        self.assertEqual(result["collisions"], 2)
        self.assertEqual(result["emergency_stops"], 3)
        self.assertEqual(result["emergency_braking"], 4)

    def test_missing_statistics_cannot_look_like_zero_teleports(self):
        with self.assertRaises(FileNotFoundError):
            metrics.parse_statistics(self.path / "missing.xml")

    def test_incomplete_statistics_fail(self):
        path = self.xml("stats.xml", "<statistics><teleports total='0'/></statistics>")
        with self.assertRaises(ValueError):
            metrics.parse_statistics(path)

    def test_rerunning_an_episode_replaces_its_row(self):
        path = self.path / "episodes.csv"
        metrics.write_episodes([self.row(12)], path)
        metrics.write_episodes([self.row(15)], path)
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(float(rows[0]["mean_time_loss"]), 15)

    def test_duplicate_episode_in_one_batch_is_rejected(self):
        with self.assertRaises(ValueError):
            metrics.write_episodes([self.row(), self.row()], self.path / "episodes.csv")

    def test_old_schema_is_rejected_without_overwriting_file(self):
        path = self.path / "episodes.csv"
        before = "controller,scenario,seed\nfixed_time,balanced,101\n"
        path.write_text(before)
        with self.assertRaises(ValueError):
            metrics.write_episodes([self.row()], path)
        self.assertEqual(path.read_text(), before)


if __name__ == "__main__":
    unittest.main()
