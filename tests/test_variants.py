import unittest

from urdu_asr_eval import canonicalize_roman_urdu, normalize, score


class TestRomanVariants(unittest.TestCase):
    def test_canonical_forms(self):
        self.assertEqual(
            canonicalize_roman_urdu("achha bhai boht thik hy"),
            "acha bhai bohat theek hai",
        )

    def test_unknown_and_urdu_script_untouched(self):
        self.assertEqual(canonicalize_roman_urdu("mera naam محمد hai"), "mera naam محمد hai")
        self.assertEqual(canonicalize_roman_urdu(""), "")

    def test_opt_in_only(self):
        # Default scoring stays strict: spelling variants are substitutions.
        strict = score("aaj mausam acha hai", "aaj mausam achha hy")
        self.assertEqual(strict.substitutions, 2)
        relaxed = score(
            "aaj mausam acha hai", "aaj mausam achha hy", roman_variants=True
        )
        self.assertEqual(relaxed.wer, 0.0)
        self.assertEqual(relaxed.cer, 0.0)

    def test_real_errors_still_count(self):
        result = score(
            "main uni ja raha hun", "main uni ja rha tha", roman_variants=True
        )
        self.assertEqual(result.substitutions, 1)  # hun/tha only

    def test_normalize_flag(self):
        self.assertEqual(normalize("Boht Acha!", roman_variants=True), "bohat acha")
        self.assertEqual(normalize("Boht Acha!"), "boht acha")


if __name__ == "__main__":
    unittest.main()
