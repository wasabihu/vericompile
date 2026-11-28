#!/usr/bin/env python3
"""Zero-dependency quickstart showing how VeriCompile eliminates LLM numeric hallucination."""
from __future__ import annotations

from vericompile import execute_program, verify_raw_output


def main() -> None:
    doc = (
        "Q3 Unaudited Financial Highlights (RMB millions):\n"
        "Revenue reached 247,762 (prior year: 236,503).\n"
        "Non-GAAP net profit reconciliation: GAAP net profit 43,870, "
        "plus share-based compensation 6,342, and fair-value adjustment (4,120).\n"
    )
    question = "Compute Q3 Non-GAAP net profit in RMB millions (GAAP plus both adjustments)."

    # 1. Valid LLM compiler output -> exact Decimal execution + verbatim character offsets
    raw_ok = (
        '{"op":"ADD","args":[{"quote":"43,870"},{"quote":"6,342"},{"quote":"(4,120)"}],'
        '"reason":"GAAP net profit plus SBC and negative fair-value adjustment"}'
    )
    res_ok = verify_raw_output(doc, raw_ok, question=question)
    print("[PASS] Verified Non-GAAP ADD:")
    print(f"  status={res_ok['status']}  value={res_ok['value']}  replay_identical={res_ok['symbolic']['replay_identical']}")
    for ev in res_ok["evidence"]:
        print(f"  span [{ev['start']}:{ev['end']}] -> {doc[ev['start']:ev['end']]!r}")

    # 2. Hallucinated quote not present in source -> hard REJECTED firewall
    raw_bad = '{"op":"VALUE","args":[{"quote":"46,999"}],"reason":"fabricated total"}'
    res_bad = verify_raw_output(doc, raw_bad, question=question)
    print("\n[BLOCKED] Hallucinated number firewall:")
    print(f"  status={res_bad['status']}  reason={res_bad['reason']}")

    # 3. 0-token deterministic replay directly from saved JSON DSL
    replay = execute_program(doc, res_ok["symbolic"]["program"], question=question)
    assert replay["value"] == "46092"
    print(f"\n[REPLAY] 0-token replay confirmed exact value: {replay['value']}")


if __name__ == "__main__":
    main()
