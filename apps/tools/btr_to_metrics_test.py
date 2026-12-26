"""BTR 変換の CLI 試験。リポジトリの根で python apps/tools/btr_to_metrics_test.py を実行する。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from metrics_source import open_metrics_text, resolve_metrics_path


class BtrToMetricsTest(unittest.TestCase):
    def test_eval_steps_keep_the_gap_left_by_an_empty_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "converted"
            np.save(root / "Experiment.npy", [[6, 20], [2, 10]])
            np.save(root / "Evaluation.npy", [[1, 5], [0, 0], [5, 7]])
            subprocess.run([
                sys.executable, str(Path(__file__).with_name("btr_to_metrics.py")),
                "--btr-run", str(root), "--out", str(output),
                "--thresholds", "5", "--skip-checkpoints",
            ], check=True, capture_output=True, text=True)
            with open_metrics_text(resolve_metrics_path(output)) as stream:
                records = [json.loads(line) for line in stream]
            definitions = json.loads((output / "json" / "metrics.scalar.defs.json").read_text(encoding="utf-8"))
            self.assertIn(definitions, records)
            expected = {
                "10_game_score_mean": [3, 6],
                "11_game_score_mean_ema": [3, (0.9 * 3 + 6) / 1.9],
                "16_game_score_max": [5, 7],
                "40_game_score_ge5": [0.5, 1],
                "41_game_score_ge5_ema": [0.5, (0.9 * 0.5 + 1) / 1.9],
            }
            self.assertEqual({tag for tag in definitions["data"] if tag.startswith("52_eval2/")},
                             {"52_eval2/" + name for name in expected})
            for name, values in expected.items():
                tag = "52_eval2/" + name
                with self.subTest(tag=tag):
                    definition = definitions["data"][tag]
                    self.assertEqual(definition["step_axis"], "exp_step")
                    self.assertEqual(definition["eval_episodes"], 2)
                    rows = [r for r in records if r.get("tag") == tag and r["type"] == "scalar"]
                    self.assertEqual([r["step"] for r in rows], [250000, 750000])
                    for row, expected_value in zip(rows, values):
                        self.assertAlmostEqual(row["value"], expected_value)


if __name__ == "__main__":
    unittest.main()
