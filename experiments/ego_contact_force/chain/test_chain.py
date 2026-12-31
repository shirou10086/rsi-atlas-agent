import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from chain.prepare import label_for


class Timeline(unittest.TestCase):
    def test_target_and_cutoff(self):
        force = np.ones(11)
        force[4], force[10] = 0.25, 0.4
        self.assertEqual([label_for(k, force) for k in "ABC"], [1, 1, 0])
        force[8:] = np.nan
        self.assertEqual([label_for(k, force) for k in "ABC"], [1, 1, None])

    def test_sustained_and_margin(self):
        force = np.ones(11)
        self.assertIsNone(label_for("B", force))
        force[4], force[0] = 0.3, 0
        self.assertIsNone(label_for("B", force))
        force[7] = 0
        self.assertEqual(label_for("A", force), 0)
        force[7] = np.nan
        self.assertIsNone(label_for("A", force))


class DirectAnswers(unittest.TestCase):
    def test_repeated_answers(self):
        from chain.compare import compare

        labels = {"a": 1, "b": 0}
        a = {"sample_id": "a", "prediction": 1}
        b = {"sample_id": "b", "prediction": 0}
        self.assertEqual(
            compare(labels, [a, b], [b, dict(a, prediction=0)]),
            {"count": 2, "correct": [2, 1], "agreement": 1},
        )
        for bad in (
            [a],
            [a, b, a],
            [a, dict(b, prediction=True)],
            [a, dict(b, prediction=2)],
        ):
            with self.assertRaises(ValueError):
                compare(labels, [a, b], bad)


class VisualRouting(unittest.TestCase):
    def test_profile_is_passed_and_checked(self):
        from chain.infer import infer

        def respond(cmd, **kwargs):
            self.assertEqual(cmd[cmd.index("-m") + 1], "gpt-6.2-astra")
            self.assertIn('model_reasoning_effort="xhigh"', cmd)
            self.assertEqual(Path(cmd[cmd.index("-i") + 1]).name, "clip.jpg")
            kwargs["stdout"].write(
                f"model: gpt-6.2-astra\nreasoning effort: {reported}\n"
            )
            Path(cmd[cmd.index("-o") + 1]).write_text('{"answer":0}')

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("chain.infer.subprocess.run", side_effect=respond),
        ):
            root = Path(tmp)
            for reported in ("xhigh", "low"):
                image = root / (reported + ".jpg")
                image.write_bytes(b"fixture")
                if reported == "low":
                    with self.assertRaises(ValueError):
                        infer(image, "test", root, "astra62")
                else:
                    self.assertEqual(
                        infer(image, "test", root, "astra62")["prediction"], 0
                    )
