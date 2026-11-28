#!/usr/bin/env python3
"""Unit tests for lossless wide-table column focusing & long-table row pruning.

Prevents:
1. Empty leading table cells (`|| 2025 | 2024 |`) shifting columns left.
2. Row pruning dropping target financial lines or adjacent sub-lines.
3. Pruning cross-row/cross-column aggregation queries (`总和` / `highest` / `which`).
4. False ABSENT skip failing to trigger when omitted rows actually contain query tokens.
"""
from __future__ import annotations

import unittest

from vericompile.prompt import (
    focus_wide_tables_for_prompt,
    prune_long_tables_for_prompt,
    should_retry_unpruned_absent,
)


class TableFocusingTests(unittest.TestCase):
    def test_empty_leading_cell_no_column_shift(self) -> None:
        tbl = (
            "|| 2025 | 2024 | 2023 | 2022 |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Revenue | 100 | 90 | 80 | 70 |\n"
            "| Net Profit | 25 | 20 | 18 | 15 |\n"
        )
        focused = focus_wide_tables_for_prompt(tbl, "What was Revenue in 2024?")
        self.assertIn("2024", focused)
        self.assertIn("| Revenue | 90 |", focused)
        self.assertNotIn("70", focused)

    def test_long_table_row_pruning_preserves_target_and_neighbors(self) -> None:
        rows = [f"| Line Item {i} | {i * 100} | {i * 90} |" for i in range(1, 40)]
        rows[14] = "| 一、营业总收入 | 77,199,384,110.22 | 61,062,756,574.16 |"
        rows[15] = "| 其中：营业收入 | 73,638,872,388.03 | 58,217,869,927.51 |"
        doc = "| 项目 | 2018年 | 2017年 |\n| --- | --- | --- |\n" + "\n".join(rows)

        pruned, did_prune = prune_long_tables_for_prompt(doc, "2018年营业收入是多少元？")
        self.assertTrue(did_prune)
        self.assertIn("73,638,872,388.03", pruned)
        self.assertIn("77,199,384,110.22", pruned)
        self.assertLess(len(pruned), len(doc) * 0.65)

        # Cross-row aggregation query must never prune rows
        untouched, did2 = prune_long_tables_for_prompt(doc, "上述所有项目的总和是多少？")
        self.assertFalse(did2)
        self.assertEqual(untouched, doc)

    def test_absent_unpruned_retry_predicate(self) -> None:
        full_doc = "| 项目 | 2018 |\n| --- | --- |\n| 营业收入 | 100 |\n| 云计算服务 | 42 |"
        pruned_doc = "| 项目 | 2018 |\n| --- | --- |\n| 营业收入 | 100 |"
        self.assertTrue(should_retry_unpruned_absent("2018年云计算服务收入是多少？", full_doc, pruned_doc))
        # Conservatively triggers when an omitted row shares a query bigram ("计算")
        self.assertTrue(should_retry_unpruned_absent("2018年量子计算收入是多少？", full_doc, pruned_doc))
        # Skips redundant retry when omitted rows contain zero query tokens
        self.assertFalse(should_retry_unpruned_absent("2018年无人机配送收入是多少？", full_doc, pruned_doc))


if __name__ == "__main__":
    unittest.main()
