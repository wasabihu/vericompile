# VeriCompile

**Zero-dependency neuro-symbolic verification compiler: force any LLM to quote verbatim text spans and compile deterministic JSON arithmetic — zero hallucinated numbers, zero mental math, zero cloud required.**

[简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/core%20deps-0-brightgreen.svg)](pyproject.toml)

---

## Why VeriCompile?

Even strong RAG pipelines fail silently on financial statements, legal statutes, and clinical tables:
- **Subtle figure drift**: copying `营业总收入` (total operating revenue) when asked for `营业收入` (operating revenue), or citing a rounded narrative headline (`~11.5B`) instead of the exact table cell (`11,532,296` thousand).
- **LLM arithmetic bugs**: dropping parenthesized accounting negatives like `(4,120)` or mis-subtracting 10-digit figures.
- **Unwillingness to abstain**: fabricating numbers when an accounting standard (e.g., IFRS 16 Right-of-Use Assets in a 2017 report) did not exist yet, or when a table cell is `-` / `N/A`.

**VeriCompile flips the contract:** an LLM is **never allowed to emit a final numeric answer or do arithmetic**. It only acts as a compiler that emits a tiny single-line JSON DSL (`op` + verbatim `quote` snippets). A pure-Python deterministic executor then verifies every character offset against the unmodified source document and runs exact `Decimal` math:

```text
Source Document + Question
        │
        ▼  [Optional: Lossless Column + Row Table Focusing for Prompt]
   Any LLM (OpenAI / Claude / DeepSeek / Ollama / vLLM / Apple MLX)
        │  emits ONLY: {"op":"ADD","args":[{"quote":"43,870"},{"quote":"(4,120)"}],...}
        ▼
   VeriCompile Deterministic Executor (0 deps, pure Python stdlib)
        ├─ 1. Exact 1-to-1 verbatim span check (`doc[start:end] == quote`)
        ├─ 2. Accounting negative `(4,120) -> -4120` & CJK/EN numeral parsing
        ├─ 3. Currency, unit-precision & statutory-article firewalls
        ├─ 4. Exact `Decimal` execution (`VALUE/ADD/SUB/ABS_DIFF/COMPARE/COUNT/TEXT`)
        └─ 5. Hard `ABSENT` / `CONFLICT` / `REJECTED` gates + 0-token deterministic replay
```

---

## 30-Second Quickstart (Zero Dependencies)

```bash
git clone https://github.com/wasabihu/vericompile.git
cd vericompile
pip install -e .

# Run built-in verification demo (0 LLM, 0 external deps)
vericompile demo
```

Use directly in Python with **any LLM backend** (OpenAI, Claude, DeepSeek, Ollama, vLLM, or local MLX):

```python
from vericompile import SYSTEM_PROMPT, build_user_prompt, verify_raw_output

doc = (
    "Q3 Financial Highlights (RMB millions): "
    "GAAP net profit 43,870; share-based compensation 6,342; "
    "fair-value adjustment (4,120)."
)
question = "Compute Q3 Non-GAAP net profit in RMB millions."

# 1. Send SYSTEM_PROMPT + user_msg to ANY LLM
user_msg, _ = build_user_prompt(doc, question)
raw_llm_output = '{"op":"ADD","args":[{"quote":"43,870"},{"quote":"6,342"},{"quote":"(4,120)"}],"reason":"GAAP + adjustments"}'

# 2. Deterministically verify spans & execute exact Decimal arithmetic
res = verify_raw_output(doc, raw_llm_output, question=question)
print(res["status"], res["value"])         # ANSWER 46092
print(res["evidence"][2])                  # {'quote': '(4,120)', 'start': 101, 'end': 108, ...}
print(res["symbolic"]["replay_identical"]) # True (0-token deterministic replay)
```

See [examples/openai_compat_example.py](examples/openai_compat_example.py) for a drop-in OpenAI / Ollama / vLLM loop with automatic compiler-error retry (`build_retry_note`).

---

## Supported DSL Operations & Safety Firewalls

| `op` | Deterministic Behavior |
|---|---|
| `VALUE` | Extract 1 verified numeric span (supports commas, spaces, `(1,234)` negatives, English & CJK numerals). |
| `ADD` / `SUB` / `ABS_DIFF` | Exact `Decimal` arithmetic strictly over verified spans (no LLM mental math). |
| `COMPARE` | Exact `max` / `min` across `(quote, label)` pairs; both number and label must exist verbatim. |
| `COUNT` | Count distinct verified verbatim items. |
| `TEXT` | Exact verified phrase extraction. |
| `ABSENT` | Explicit honest abstention when the requested metric/year/standard is absent or cell is `-` / `N/A`. |
| `CONFLICT` | Flag contradictory disclosures in the same document with both verified spans. |

Built-in deterministic guardrails:
- **1-to-1 Unicode & Traditional/Simplified CJK Folding**: normalizes full-width spaces, dashes, and Traditional ↔ Simplified CJK *without shifting character indices* (`len(norm) == len(orig)`), so `doc[start:end]` and PDF `bbox` provenance stay exact.
- **Bare-Cell & Placeholder Guard**: blocks quoting `-` / `—` / `N/A` as numbers; cleanly handles tables where currency sits in column headers while cells hold bare digits.
- **Currency & Unit-Precision Firewall**: blocks silent `RMB + USD` mixing and flags coarse rounded `亿元` headlines when exact `元` / `千元` table precision was requested.
- **Statutory Article Anchor Check**: prevents citing Article 42 when the user asked about Article 999.
- **Zero-Token Replay**: every verified JSON program can be re-executed offline at any time with zero model calls (`vericompile replay`).

---

## Optional Apple Silicon MLX Acceleration (`[mlx]`)

For 100% offline local inference on Apple Silicon Macs, pair VeriCompile with our clean-room Apache-2.0 MLX compiler weights **[`wasabihu/VeriCompile-Reader-1.7B-MLX-8bit`](https://huggingface.co/wasabihu/VeriCompile-Reader-1.7B-MLX-8bit)** (`1.83 GB`, trained strictly on `CC-BY-4.0` CUAD/EuropePMC + `SEC` public filings + PRC public statutes + clean synthetic data):

```bash
pip install -e ".[mlx]"
```

```python
from vericompile.compiler_mlx import LocalMLXCompiler

compiler = LocalMLXCompiler("wasabihu/VeriCompile-Reader-1.7B-MLX-8bit")
res = compiler.compile_and_verify(doc, question)
print(res["status"], res["value"], res["evidence"])
```

- **`vericompile.compiler_mlx.LocalMLXCompiler`**:
  - Defaults to [`wasabihu/VeriCompile-Reader-1.7B-MLX-8bit`](https://huggingface.co/wasabihu/VeriCompile-Reader-1.7B-MLX-8bit) (or any MLX-compatible Qwen3 model).
  - Pre-evaluates the immutable `SYSTEM_PROMPT` (~1,072 tokens) into an MLX KV prefix cache once at load time, skipping system prefill on every query.
  - Combines wide-table **column focusing** (`focus_wide_tables_for_prompt`) + long-table **row pruning** (`prune_long_tables_for_prompt`) with an automatic **zero-false-ABSENT unpruned fallback** whenever omitted lines contain a query signal.
  - Calls `mx.clear_cache()` cleanly between calls to avoid unified-memory pressure on 16–24 GB Macs.
- **`vericompile.reranker_mlx.LocalMLXReranker`**:
  - Shared `<Instruct><Query>` KV prefix reuse across candidate passages.
  - Plug-and-play with our published Apache-2.0 clean-room reranker [`wasabihu/VeriCorpus-Reranker-0.6B`](https://huggingface.co/wasabihu/VeriCorpus-Reranker-0.6B) or `Qwen/Qwen3-Reranker-*`.

---

## Architecture Case Study (Private 10-Year CN/HK Financial Benchmark)

> Note: Corporate annual report PDFs and private fine-tuned 4B weights are **not** included in this repository due to data redistribution rules. Below are real measured results applying VeriCompile's architecture + SFT/GRPO + Apple Silicon M5 optimizations to a strictly held-out 24-question 2015–2022 cross-accounting-standard benchmark (IFRS 16 / CAS 21 / CAS 14 / Non-IFRS / parenthesized losses / adversarial abstentions across 408 filings / 103,887 pages):

| Configuration (Apple M5 24 GB, 100% offline) | Held-Out Accuracy | `ABSENT` Traps | PDF `bbox` Grounded | Latency (Moutai / Tencent / Median) |
|---|---:|---:|---:|---|
| Dual-4B v1 baseline | `20/24` (`83.33%`) | `3/4` | `100%` | `~40s` avg (up to `82–123s` under 8-bit swap) |
| Dual-4B v2 (8-bit, full context) | **`23/24` (`95.83%`)** | **`4/4` (`100%`)** | **`19/19` (`100%`)** | `~40.1s` avg |
| Fast-Lane (0.6B + 4B 4-bit + System KV + Row Prune + Scoped Index) | `19–20/24` (`~83%`) | **`4/4` (`100%`)** | **`100%`** | **`3.7s` / `6.2s` / `4.4s` median** (`1ms` cache hit) |

Key engineering takeaway: on a fanless 24 GB Mac, keeping two 8-bit 4B models resident simultaneously triggered heavy swap (`82–123s`). Moving to 4-bit (`2.4 GB`), `rowid`-scoped SQLite retrieval (`2,042ms → 19–54ms`), System Prompt KV prefix reuse, and lossless prompt table focusing cut real interactive latency by **10×–20×**.

---

## CLI & Tests

```bash
# Built-in demo
vericompile demo

# Verify raw LLM JSON output against a file (non-zero exit with --strict on REJECTED)
vericompile verify --doc report.md --raw llm_out.txt --question "FY2024 revenue?" --strict

# 0-token deterministic replay
vericompile replay --doc report.md --program '{"op":"VALUE","args":[{"quote":"85,430"}]}'

# Run full unit test suite (0 deps)
python3 -m unittest discover -s tests -v
```

---

## Composable Local Evidence Ecosystem

VeriCompile fits alongside our other zero-cloud, local-first verification & RAG building blocks:

- **[sessfork](https://github.com/wasabihu/sessfork)** — Fork live Chrome sessions into headless AI agent browsers with zero focus theft.
- **[kbwall](https://github.com/wasabihu/kbwall)** — ~1 MB air-gapped, read-only Rust MCP firewall emitting canonical `xerj://` byte-span URIs.
- **[claimcite](https://github.com/wasabihu/claimcite)** — Zero-dependency citation & local byte-span quote verifier (CLI + MCP).
- **[vericorpus](https://github.com/wasabihu/vericorpus)** — Audit-grade signed public corpora + clean-room Hugging Face 3-stage stack ([`wasabihu/xerj-bilingual-fin-law-384`](https://huggingface.co/wasabihu/xerj-bilingual-fin-law-384) → [`wasabihu/VeriCorpus-Reranker-0.6B`](https://huggingface.co/wasabihu/VeriCorpus-Reranker-0.6B) → [`wasabihu/VeriCompile-Reader-1.7B-MLX-8bit`](https://huggingface.co/wasabihu/VeriCompile-Reader-1.7B-MLX-8bit)).

## License

Apache License 2.0. See [LICENSE](LICENSE).
