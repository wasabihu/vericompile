#!/usr/bin/env python3
"""Drop-in example: pair VeriCompile with ANY OpenAI-compatible LLM (OpenAI / Ollama / vLLM / DeepSeek).

Usage:
  OPENAI_API_KEY=... python3 examples/openai_compat_example.py
  # Or local Ollama:
  OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama OPENAI_MODEL=qwen3:4b python3 examples/openai_compat_example.py
"""
from __future__ import annotations

import json
import os
import urllib.request

from vericompile import (
    SYSTEM_PROMPT,
    build_retry_note,
    build_user_prompt,
    verify_raw_output,
)


def chat_complete(messages: list[dict[str, str]]) -> str:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY (or point OPENAI_BASE_URL to local Ollama/vLLM).")

    payload = json.dumps(
        {"model": model, "temperature": 0, "max_tokens": 180, "messages": messages},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def ask_verified(document: str, question: str, *, max_retries: int = 1) -> dict:
    user_msg, _ = build_user_prompt(document, question)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    raw = chat_complete(messages)
    res = verify_raw_output(document, raw, question=question)
    for _ in range(max_retries):
        if res["status"] != "REJECTED":
            break
        messages.extend(
            [
                {"role": "assistant", "content": raw.strip()},
                {"role": "user", "content": build_retry_note(res["reason"])},
            ]
        )
        raw = chat_complete(messages)
        res = verify_raw_output(document, raw, question=question)
    return res


if __name__ == "__main__":
    sample_doc = (
        "| Metric (RMB million) | FY2024 | FY2023 |\n"
        "| --- | --- | --- |\n"
        "| Revenue | 85,430 | 73,639 |\n"
        "| R&D Expense | 4,989 | 3,739 |\n"
    )
    sample_q = "How much did R&D Expense increase in FY2024 vs FY2023 (FY2024 minus FY2023)?"
    print(json.dumps(ask_verified(sample_doc, sample_q), ensure_ascii=False, indent=2))
