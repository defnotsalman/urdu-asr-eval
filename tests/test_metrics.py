import unittest

from urdu_asr_eval import score


class TestScore(unittest.TestCase):
    def test_perfect_match(self):
        result = score("mera naam gambler hai", "mera naam gambler hai")
        self.assertEqual(result.wer, 0.0)
        self.assertEqual(result.cer, 0.0)

    def test_one_substitution(self):
        result = score("main uni ja raha hun", "main uni ja raha tha")
        self.assertEqual(result.substitutions, 1)
        self.assertAlmostEqual(result.wer, 0.2)

    def test_deletion_and_insertion(self):
        deleted = score("aaj mausam acha hai", "aaj mausam acha")
        self.assertEqual(deleted.deletions, 1)
        inserted = score("aaj mausam acha hai", "aaj mausam bohat acha hai")
        self.assertEqual(inserted.insertions, 1)

    def test_empty_hypothesis(self):
        result = score("kuch bol bhai", "")
        self.assertEqual(result.wer, 1.0)
        self.assertEqual(result.deletions, 3)

    def test_empty_reference(self):
        self.assertEqual(score("", "").wer, 0.0)
        self.assertEqual(score("", "extra words").wer, 1.0)

    def test_urdu_script(self):
        result = score("میرا نام محمد ہے", "میرا نام احمد ہے")
        self.assertEqual(result.substitutions, 1)
        self.assertAlmostEqual(result.wer, 0.25)


if __name__ == "__main__":
    unittest.main()
