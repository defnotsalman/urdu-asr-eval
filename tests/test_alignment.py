import json
import unittest

from urdu_asr_eval import align, format_alignment, score
from urdu_asr_eval.alignment import DELETION, INSERTION, MATCH, SUBSTITUTION
from urdu_asr_eval.cli import main


class TestAlign(unittest.TestCase):
    def kinds(self, ref, hyp, **kw):
        return [op.kind for op in align(ref, hyp, **kw)]

    def test_identical_is_all_match(self):
        self.assertEqual(self.kinds("main uni ja raha hun", "main uni ja raha hun"), [MATCH] * 5)

    def test_substitution(self):
        ops = align("mera naam salman hai", "mera naam ahmed hai")
        self.assertEqual([op.kind for op in ops], [MATCH, MATCH, SUBSTITUTION, MATCH])
        self.assertEqual((ops[2].reference, ops[2].hypothesis), ("salman", "ahmed"))

    def test_deletion_and_insertion(self):
        ops = align("main kal uni jaon ga", "main uni jaon ga kal")
        kinds = [op.kind for op in ops]
        self.assertIn(DELETION, kinds)
        self.assertIn(INSERTION, kinds)
        deleted = [op for op in ops if op.kind == DELETION]
        inserted = [op for op in ops if op.kind == INSERTION]
        self.assertTrue(all(op.hypothesis is None for op in deleted))
        self.assertTrue(all(op.reference is None for op in inserted))

    def test_empty_sides(self):
        self.assertEqual(align("", ""), [])
        self.assertEqual(self.kinds("", "salam duniya"), [INSERTION, INSERTION])
        self.assertEqual(self.kinds("salam duniya", ""), [DELETION, DELETION])

    def test_counts_agree_with_score(self):
        pairs = [
            ("میرا نام محمد ہے", "میرا نام احمد ہے"),
            ("main uni ja raha hun", "main uni ja raha tha aaj"),
            ("aaj mausam acha hai", "aaj mausam bohat acha"),
            ("", "extra words here"),
        ]
        for ref, hyp in pairs:
            ops = align(ref, hyp)
            result = score(ref, hyp)
            self.assertEqual(sum(op.kind == SUBSTITUTION for op in ops), result.substitutions)
            self.assertEqual(sum(op.kind == DELETION for op in ops), result.deletions)
            self.assertEqual(sum(op.kind == INSERTION for op in ops), result.insertions)

    def test_normalization_applies(self):
        # Arabic ي in hypothesis vs Urdu ی in reference: match after normalize.
        self.assertEqual(self.kinds("میرا نام", "ميرا نام"), [MATCH, MATCH])
        self.assertIn(SUBSTITUTION, self.kinds("میرا نام", "ميرا نام", normalize_text=False))

    def test_format_alignment_view(self):
        view = format_alignment(align("mera naam salman hai", "mera naam salmaan hai aaj"))
        lines = view.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("REF:"))
        self.assertTrue(lines[1].startswith("HYP:"))
        self.assertIn("S", lines[2])
        self.assertIn("I", lines[2])
        self.assertIn("***", lines[0])  # insertion placeholder on REF row

    def test_cli_align_flag(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--reference", "main uni ja raha hun",
                       "--hypothesis", "main uni ja raha tha", "--align"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        entry = payload["per_utterance"][0]
        self.assertEqual(entry["alignment"][-1]["kind"], SUBSTITUTION)
        self.assertIn("REF:", entry["alignment_view"])


if __name__ == "__main__":
    unittest.main()
