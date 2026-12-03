#!/usr/bin/env python3
"""Unit tests for data leakage prevention, Devanagari tokenization, and perturbations."""
import unittest

import pandas as pd

from run_classical_comparison import perturb_text, phonetic_romanize_token
from run_demo import clean_splits
from run_lstm_comparison import tokenize


class TestPipeline(unittest.TestCase):
    def test_clean_splits_priority_and_conflicts(self):
        splits = {
            "train": pd.DataFrame(
                {
                    "text": ["shared test", "shared val", "conflict", "conflict", "only train", "only train", ""],
                    "label": ["positive", "neutral", "positive", "negative", "positive", "positive", "neutral"],
                }
            ),
            "val": pd.DataFrame(
                {
                    "text": ["shared test", "shared val", "only val"],
                    "label": ["negative", "positive", "neutral"],
                }
            ),
            "test": pd.DataFrame(
                {
                    "text": ["shared test", "only test"],
                    "label": ["positive", "negative"],
                }
            ),
        }
        cleaned, conflicts = clean_splits(splits)
        self.assertEqual(conflicts["train"], 1)
        self.assertEqual(set(cleaned["test"]["text"]), {"shared test", "only test"})
        self.assertEqual(set(cleaned["val"]["text"]), {"shared val", "only val"})
        self.assertEqual(set(cleaned["train"]["text"]), {"only train"})

    def test_bilstm_tokenize_preserves_devanagari_combining_marks(self):
        hin = tokenize("यह प्रेरणादायक फिल्म सकारात्मक है!")
        self.assertEqual(hin, ["यह", "प्रेरणादायक", "फिल्म", "सकारात्मक", "है", "!"])
        mar = tokenize("शुभेच्छा आणि हार्दिक अभिनंदन.")
        self.assertEqual(mar, ["शुभेच्छा", "आणि", "हार्दिक", "अभिनंदन", "."])

    def test_perturb_text_preserves_devanagari_matras_and_handles_modes(self):
        mar_text = "हा चित्रपट चांगला आहे."
        cm = perturb_text(mar_text, "code_mixing", 3, "Marathi", seed=42)
        self.assertIn("good", cm)
        self.assertIn("is", cm)
        self.assertIn("चित्रपट", cm)

        rom = perturb_text("यह फिल्म अच्छी है", "romanization", 3, "Hindi", seed=42)
        self.assertTrue(rom.isascii())

        rep = perturb_text("movie", "repetition", 3, "English", seed=42)
        self.assertGreaterEqual(len(rep), len("movie"))

        spl = perturb_text("wonderful", "spelling", 3, "English", seed=42)
        self.assertLessEqual(len(spl), len("wonderful"))

    def test_phonetic_romanization_preserves_schwa_and_emojis(self):
        self.assertEqual(phonetic_romanize_token("संभव"), "sambhav")
        self.assertEqual(phonetic_romanize_token("सरकार"), "sarkar")
        self.assertEqual(phonetic_romanize_token("सत्य"), "satya")
        self.assertEqual(phonetic_romanize_token("स्वतःला"), "svatahla")
        rom_ph = perturb_text("यह संभव है👍 😀", "romanization_phonetic", 3, "Hindi", seed=42)
        self.assertIn("sambhav", rom_ph)
        self.assertIn("👍", rom_ph)
        self.assertIn("😀", rom_ph)


if __name__ == "__main__":
    unittest.main()
