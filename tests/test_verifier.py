#!/usr/bin/env python3
"""Unit tests for VeriCompile core deterministic neuro-symbolic verifier (zero deps).

Prevents:
1. Hallucinated quotes or fabricated numbers passing verification.
2. Parenthesized negative accounting figures being misparsed as positive.
3. Silent cross-currency arithmetic (RMB + USD) or coarse headline unit substitution.
4. Statutory article mismatch hallucination (quoting wrong article number).
5. Character-offset corruption during Traditional/Simplified CJK or Unicode normalization.
6. Non-deterministic replay divergence.
"""
from __future__ import annotations

import unittest

from vericompile import (
    execute_program,
    extract_json_program,
    normalize_1to1,
    verify_multi_docs,
    verify_raw_output,
)


class VerifierCoreTests(unittest.TestCase):
    def test_exact_value_and_character_offsets(self) -> None:
        doc = "FY2018 Consolidated Income Statement (RMB yuan): Revenue 73,638,872,388.03."
        res = execute_program(doc, {"op": "VALUE", "args": [{"quote": "73,638,872,388.03"}]})
        self.assertEqual(res["status"], "ANSWER")
        self.assertEqual(res["value"], "73638872388.03")
        ev = res["evidence"][0]
        self.assertEqual(doc[ev["start"] : ev["end"]], "73,638,872,388.03")

    def test_parenthesized_negative_addition_and_exact_decimal(self) -> None:
        doc = (
            "Q3 Non-GAAP net profit reconciliation (RMB millions): "
            "GAAP net profit 43,870, SBC 6,342, fair-value adjustment (4,120)."
        )
        res = verify_raw_output(
            doc,
            '{"op":"ADD","args":[{"quote":"43,870"},{"quote":"6,342"},{"quote":"(4,120)"}],"reason":"reconcile"}',
            question="Compute Q3 Non-GAAP net profit in RMB millions.",
        )
        self.assertEqual(res["status"], "ANSWER")
        self.assertEqual(res["value"], "46092")
        self.assertTrue(res["symbolic"]["replay_identical"])
        for ev in res["evidence"]:
            self.assertEqual(doc[ev["start"] : ev["end"]], ev["quote"])

    def test_hallucinated_quote_rejected(self) -> None:
        doc = "FY2018 Revenue: 73,638,872,388.03."
        res = execute_program(doc, {"op": "VALUE", "args": [{"quote": "77,199,384,110.22"}]})
        self.assertEqual(res["status"], "REJECTED")

    def test_placeholder_dash_rejected_and_absent_accepted(self) -> None:
        doc = "| Item | 2018 |\n| --- | --- |\n| Right-of-use assets | — |"
        bad = execute_program(doc, {"op": "VALUE", "args": [{"quote": "—"}]})
        self.assertEqual(bad["status"], "REJECTED")

        good = execute_program(doc, {"op": "ABSENT", "args": [], "reason": "placeholder dash"})
        self.assertEqual(good["status"], "ABSENT")
        self.assertIsNone(good["value"])

    def test_cross_currency_firewall_rejects_rmb_plus_usd(self) -> None:
        doc = "Domestic sales were RMB 10,000 million and overseas sales were USD 2,500 million."
        res = execute_program(doc, {"op": "ADD", "args": [{"quote": "RMB 10,000"}, {"quote": "USD 2,500"}]})
        self.assertEqual(res["status"], "REJECTED")

    def test_traditional_simplified_1to1_preserves_exact_indices(self) -> None:
        doc = "綜合財務狀況表（2019年）：使用權資產為 10,847 百萬元。"
        self.assertEqual(len(normalize_1to1(doc)), len(doc))
        res = execute_program(doc, {"op": "VALUE", "args": [{"quote": "使用权资产为 10,847"}]})
        self.assertEqual(res["status"], "ANSWER")
        self.assertEqual(res["value"], "10847")
        ev = res["evidence"][0]
        self.assertEqual(doc[ev["start"] : ev["end"]], "使用權資產為 10,847")

    def test_compare_max_and_min_and_count_and_conflict(self) -> None:
        doc = "Quarterly revenue: Q1 410,200; Q2 467,288; Q3 425,110; Q4 422,830."
        res = execute_program(
            doc,
            {
                "op": "COMPARE",
                "mode": "max",
                "args": [
                    {"quote": "410,200", "label": "Q1"},
                    {"quote": "467,288", "label": "Q2"},
                    {"quote": "425,110", "label": "Q3"},
                ],
            },
        )
        self.assertEqual(res["status"], "ANSWER")
        self.assertEqual(res["value"], "Q2")

        cnt_doc = "Core modules include: Parser, Verifier, and Executor."
        cnt = execute_program(
            cnt_doc,
            {"op": "COUNT", "args": [{"quote": "Parser"}, {"quote": "Verifier"}, {"quote": "Executor"}]},
        )
        self.assertEqual(cnt["status"], "ANSWER")
        self.assertEqual(cnt["value"], "3")

        conf_doc = "Roadshow deck states R&D was 8,600 million, while audit note states 7,920 million."
        conf = execute_program(
            conf_doc,
            {"op": "CONFLICT", "args": [{"quote": "8,600 million"}, {"quote": "7,920 million"}]},
        )
        self.assertEqual(conf["status"], "CONFLICT")

    def test_statutory_article_mismatch_guard(self) -> None:
        doc = "《会计法》第四十二条规定，可处三千元以上五万元以下的罚款。"
        res = execute_program(
            doc,
            {"op": "VALUE", "args": [{"quote": "五万元"}]},
            question="《会计法》第999条罚款上限是多少？",
        )
        self.assertEqual(res["status"], "REJECTED")
        self.assertIn("STATUTORY_ARTICLE_NOT_IN_DOC", res["reason"])

    def test_unit_precision_coarse_headline_guard(self) -> None:
        doc = "主席报告摘要：2019年经调整净利润约 115 亿元。"
        res = execute_program(
            doc,
            {"op": "VALUE", "args": [{"quote": "115 亿元"}]},
            question="2019年经调整净利润是多少千元？",
        )
        self.assertEqual(res["status"], "REJECTED")
        self.assertIn("UNIT_PRECISION_TOO_COARSE_FOR_ASKED_UNIT", res["reason"])

    def test_word_numerals_and_nearby_units_and_multi_docs(self) -> None:
        doc = (
            "Fifty physicians completed a 13-week trial. "
            "Median OS was 15.9 (95% CI 13.2-19.7) months versus 14.1 (95% CI 12.1-16.8) months."
        )
        r1 = execute_program(doc, {"op": "VALUE", "args": [{"quote": "50 physicians"}]})
        self.assertEqual(r1["status"], "ANSWER")
        self.assertEqual(r1["value"], "50")
        self.assertEqual(doc[r1["evidence"][0]["start"] : r1["evidence"][0]["end"]], "Fifty physicians")

        r2 = execute_program(doc, {"op": "SUB", "args": [{"quote": "15.9 months"}, {"quote": "14.1 months"}]})
        self.assertEqual(r2["status"], "ANSWER")
        self.assertEqual(r2["value"], "1.8")

        multi = verify_multi_docs(
            {"DOC_2019": "2019 Revenue: 85,429.57", "DOC_2016": "2016 Revenue: 38,862.19"},
            {
                "op": "SUB",
                "args": [
                    {"doc_id": "DOC_2019", "quote": "85,429.57"},
                    {"doc_id": "DOC_2016", "quote": "38,862.19"},
                ],
            },
        )
        self.assertEqual(multi["status"], "ANSWER")
        self.assertEqual(multi["value"], "46567.38")

    def test_extract_json_program_strips_think_and_markdown_fences(self) -> None:
        raw = '<think>checking...</think>\n```json\n{"op":"VALUE","args":[{"quote":"42"}]}\n```'
        prog = extract_json_program(raw)
        self.assertIsNotNone(prog)
        assert prog is not None
        self.assertEqual(prog["op"], "VALUE")


if __name__ == "__main__":
    unittest.main()
