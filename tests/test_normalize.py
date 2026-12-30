import unittest

from urdu_asr_eval import normalize, score


class TestNormalize(unittest.TestCase):
    def test_diacritics_removed(self):
        self.assertEqual(normalize("بِسْمِ ٱللَّهِ"), normalize("بسم الله"))

    def test_arabic_urdu_letter_variants_unified(self):
        # Arabic yeh/kaf vs Urdu yeh/keheh should score as identical.
        self.assertEqual(score("يہ كتاب ہے", "یہ کتاب ہے").wer, 0.0)

    def test_punctuation_and_case(self):
        self.assertEqual(normalize("Assalam-o-Alaikum, bhai!"), "assalam o alaikum bhai")

    def test_whitespace_collapsed(self):
        self.assertEqual(normalize("  main   theek  hun "), "main theek hun")


if __name__ == "__main__":
    unittest.main()
