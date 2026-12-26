import json
import shutil
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from sentiment import ARTIFACTS, ROOT, predict_review


def luminance(color):
    channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
    return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


class ThemeTests(unittest.TestCase):
    def test_light_and_dark_text_contrast(self):
        with (ROOT / ".streamlit" / "config.toml").open("rb") as config:
            themes = tomllib.load(config)["theme"]
        for mode in ("light", "dark"):
            theme = themes[mode]
            self.assertEqual(theme["chartCategoricalColors"][-1], theme["textColor"])
            for name, palette in (("dashboard", theme), ("sidebar", theme["sidebar"])):
                for surface in ("backgroundColor", "secondaryBackgroundColor"):
                    with self.subTest(mode=mode, area=name, surface=surface):
                        darker, lighter = sorted(map(luminance, (palette["textColor"], palette[surface])))
                        self.assertGreaterEqual((lighter + 0.05) / (darker + 0.05), 4.5)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        data_dir = Path(temporary.name)
        for name in ("baseline", "roberta"):
            report_dir = data_dir / name
            report_dir.mkdir()
            shutil.copyfile(ARTIFACTS / name / "metrics.json", report_dir / "metrics.json")
        patched = patch("sentiment.ARTIFACTS", data_dir)
        patched.start()
        self.addCleanup(patched.stop)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)

    def test_benchmark_switch_keeps_live_model_available(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.selectbox(key="benchmark_run").value, "roberta")
        self.assertEqual(self.app.selectbox(key="inference_model").value, "baseline")
        fine_tuned = json.loads((ARTIFACTS / "roberta" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(self.app.metric[0].value, f"{fine_tuned['test']['accuracy']:.2%}")
        self.assertEqual(len(self.app.get("vega_lite_chart")), 3)

        self.app.selectbox(key="benchmark_run").select("baseline").run()
        self.assertFalse(self.app.exception)
        baseline = json.loads((ARTIFACTS / "baseline" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(self.app.metric[0].value, f"{baseline['test']['accuracy']:.2%}")
        self.assertEqual(self.app.selectbox(key="inference_model").value, "baseline")

    def test_review_form_validates_text_and_renders_prediction(self):
        scores = {"Negative": 0.03, "Neutral": 0.07, "Positive": 0.9}
        tokenizer, model = object(), Mock()
        with (
            patch("sentiment.load_roberta", return_value=(tokenizer, model)) as load,
            patch("sentiment.predict_review", return_value=scores) as predict,
        ):
            self.app.run()
            analyze = next(button for button in self.app.button if button.label == "Analyze sentiment")
            analyze.click().run()
            self.assertIn("Enter a customer review", self.app.warning[0].value)
            load.assert_not_called()

            sample = next(button for button in self.app.button if button.label == "Positive example")
            sample.click().run()
            review = self.app.text_area(key="review_text").value
            self.assertTrue(review)
            analyze = next(button for button in self.app.button if button.label == "Analyze sentiment")
            analyze.click().run()
            self.assertFalse(self.app.exception)
            load.assert_called_once_with(None)
            predict.assert_called_once_with(review, tokenizer, model.eval.return_value)
            self.assertIn(("Sentiment", "Positive"), [(metric.label, metric.value) for metric in self.app.metric])
            self.assertEqual(len(self.app.get("progress")), 3)


class InferenceRuntimeTests(unittest.TestCase):
    def test_small_roberta_runs_in_the_serving_environment(self):
        import torch
        from transformers import BatchEncoding, RobertaConfig, RobertaForSequenceClassification

        model = RobertaForSequenceClassification(RobertaConfig(
            vocab_size=12, hidden_size=12, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=24, num_labels=3,
        )).eval()

        def tokenize(_text, **_options):
            return BatchEncoding({"input_ids": torch.tensor([[0, 5, 2]])})

        scores = predict_review("Good battery life.", tokenize, model)
        self.assertEqual(tuple(scores), ("Negative", "Neutral", "Positive"))
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
