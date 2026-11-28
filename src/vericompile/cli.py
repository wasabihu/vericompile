#!/usr/bin/env python3
"""Zero-dependency CLI for VeriCompile deterministic verification and replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import (
    SYSTEM_PROMPT,
    __version__,
    build_user_prompt,
    execute_program,
    verify_raw_output,
)


def _read_text_arg(val: str) -> str:
    p = Path(val)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return val


def _cmd_demo() -> int:
    cases = [
        (
            "1. Non-GAAP reconciliation with parenthesized negative (ADD)",
            "Q3 Financial Highlights (RMB millions): GAAP net profit was 43,870; share-based compensation +6,342; fair-value adjustment (4,120).",
            "What is Non-GAAP net profit in RMB millions?",
            '{"op":"ADD","args":[{"quote":"43,870"},{"quote":"6,342"},{"quote":"(4,120)"}],"reason":"GAAP + SBC + fair-value adj"}',
        ),
        (
            "2. Clinical bilingual cross-arm subtraction (SUB)",
            "Median overall survival was 11.1 months with NALIRIFOX versus 9.2 months with nab-paclitaxel-gemcitabine.",
            "How many months longer was median OS for NALIRIFOX minus control?",
            '{"op":"SUB","args":[{"quote":"11.1"},{"quote":"9.2"}],"reason":"NALIRIFOX minus control"}',
        ),
        (
            "3. Hallucinated quote firewall (REJECTED)",
            "FY2018 Consolidated Income Statement (RMB yuan): Revenue 73,638,872,388.03.",
            "What was FY2018 revenue in RMB yuan?",
            '{"op":"VALUE","args":[{"quote":"77,199,384,110.22"}],"reason":"hallucinated number not in doc"}',
        ),
        (
            "4. Missing metric / accounting standard trap (ABSENT)",
            "Consolidated Balance Sheet as of Dec 31, 2017: Property and equipment 23,597; Intangible assets 40,266.",
            "What was the carrying amount of right-of-use assets on Dec 31, 2017?",
            '{"op":"ABSENT","args":[],"reason":"IFRS 16 not yet effective in 2017"}',
        ),
    ]
    for title, doc, q, raw in cases:
        res = verify_raw_output(doc, raw, question=q)
        print(f"=== {title} ===")
        print(f"  status={res['status']} | value={res['value']} | replay_identical={res['symbolic']['replay_identical']}")
        if res["evidence"]:
            spans = [f"{e['quote']}@[{e['start']}:{e['end']}]" for e in res["evidence"]]
            print(f"  evidence={spans}")
        else:
            print(f"  reason={res['reason']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vericompile",
        description="Zero-dependency neuro-symbolic verification compiler & deterministic executor.",
    )
    ap.add_argument("--version", action="version", version=f"vericompile {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demo", help="Run built-in zero-dependency verification demo")

    p_ver = sub.add_parser("verify", help="Verify raw LLM JSON output against a source document")
    p_ver.add_argument("--doc", required=True, help="Source document text or file path")
    p_ver.add_argument("--raw", required=True, help="Raw LLM output string or file path")
    p_ver.add_argument("--question", default=None, help="Optional question for unit-precision & statutory guards")
    p_ver.add_argument("--strict", action="store_true", help="Exit with code 1 if status == REJECTED")

    p_rep = sub.add_parser("replay", help="0-token deterministic replay of a JSON DSL program")
    p_rep.add_argument("--doc", required=True, help="Source document text or file path")
    p_rep.add_argument("--program", required=True, help="JSON DSL program string or file path")
    p_rep.add_argument("--question", default=None, help="Optional question")

    p_prm = sub.add_parser("prompt", help="Print focused compiler prompt for any external LLM")
    p_prm.add_argument("--doc", required=True, help="Source document text or file path")
    p_prm.add_argument("--question", required=True, help="Question to compile")
    p_prm.add_argument("--no-prune", action="store_true", help="Disable long-table row pruning")

    args = ap.parse_args(argv)
    if args.cmd == "demo":
        return _cmd_demo()
    if args.cmd == "verify":
        res = verify_raw_output(_read_text_arg(args.doc), _read_text_arg(args.raw), question=args.question)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.strict and res["status"] == "REJECTED":
            return 1
        return 0
    if args.cmd == "replay":
        prog = json.loads(_read_text_arg(args.program))
        res = execute_program(_read_text_arg(args.doc), prog, question=args.question)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "prompt":
        user_msg, pruned = build_user_prompt(_read_text_arg(args.doc), args.question, prune_rows=not args.no_prune)
        print(
            json.dumps(
                {"system": SYSTEM_PROMPT, "user": user_msg, "row_pruned": pruned},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
