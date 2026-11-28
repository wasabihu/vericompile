"""Prompt templates and lossless table-focusing helpers for VeriCompile (zero runtime deps).

Both `focus_wide_tables_for_prompt` and `prune_long_tables_for_prompt` ONLY shape the LLM prompt;
`verifier.execute_program` MUST always run against the unmodified original source document so every
character span `[start:end]` and downstream PDF bbox remains 100% exact.
"""
from __future__ import annotations

import re

_MD_TABLE_SEP_RE = re.compile(r"^\|(?:\s*:?-{2,}:?\s*\|)+$")
_CROSS_COL_QUESTION_CUES = (
    "哪一",
    "哪个",
    "哪几",
    "最高",
    "最低",
    "最大",
    "最小",
    "最多",
    "最少",
    "which ",
    "highest",
    "lowest",
    "largest",
    "smallest",
    "sum of",
    "total of",
    "合计",
    "总计",
    "总和",
    "how many",
    "一共包含多少",
    "共有多少项",
    "共多少项",
)
_COL_STOPWORDS = frozenset({"the", "and", "for", "with", "in", "of", "to", "on", "at", "by", "or", "is", "vs"})
_METRIC_CELL_RE = re.compile(r"^[+-]?\d[\d,.%()\s±–-]*$|^[-–—]+$|^N/?A$", re.IGNORECASE)
_MODEL_SIZE_RE = re.compile(r"^\d+(?:\.\d+)?[BMK]$", re.IGNORECASE)

_TRAD_TO_SIMP_ROW_MAP = str.maketrans(
    "營業淨虧損資產負債股東應佔權益研發開費集團銀險融資租賃譽減關連聯貨幣現億萬稅會計準則報併綜總變動轉讓結餘經調國際財務歸屬銷購長車電訊騰學醫藥礦業遠華數據網絡軟體積單實潤額項類別條註釋說書錄頁號碼價廠設備無貸匯兌補貼獎勵員監審師評預遞攤舊訂約協議擔質訴訟違罰賠償撥風區濟進漲擴張縮組剝離終續繼劃換認贖掛買賣託證與為於對從將後內間時來當該僅處載顯標規範適執廢機構點專環節綠儲圓導鏡頭攝雲遊戲廣傳娛樂寬帶飲飼養豬農氣裝鐵築纖維復療製壽蓋務優先採納",
    "营业净亏损资产负债股东应占权益研发开费集团银险融资租赁誉减关连联货币现亿万税会计准则报并综总变动转让结余经调国际财务归属销购长车电讯腾学医药矿业远华数据网络软件积单实润额项类别条注释说书录页号码价厂设备无贷汇兑补贴奖励员监审师评预递摊旧订约协议担质诉讼违罚赔偿拨风区济进涨扩张缩组剥离终续继划换认赎挂买卖托证与为于对从将后内间时来当该仅处载显标规范适执废机构点专环节绿储圆导镜头摄云游戏广传娱乐宽带饮饲养猪农气装铁筑纤维复疗制寿盖务优先采纳",
)

_ROW_FIN_SYNONYMS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("营业收入", "营收", "营业总收入", "营业额", "revenue"), ("营业收入", "营业总收入", "营业额", "收入", "收益", "revenue")),
    (("归母", "归属于", "母公司", "本行股东", "本公司权益持有人"), ("归属于", "母公司", "股东", "权益持有人", "拥有人")),
    (("净利润", "净利", "溢利", "盈利", "net income"), ("净利润", "溢利", "利润", "盈利", "净亏损", "net income")),
    (("non-ifrs", "non-gaap", "非国际财务报告准则", "经调整", "非公认", "扣非"), ("非国际财务报告准则", "经调整", "non-ifrs", "non-gaap", "扣除非经常性", "非公认")),
    (("研发", "研究开发", "研究及开发", "r&d"), ("研发", "研究", "开发支出", "开发费用", "research")),
    (("使用权资产", "租赁负债", "ifrs16", "ifrs 16", "right-of-use"), ("使用权资产", "租赁", "使用权", "right-of-use", "lease")),
    (("现金流", "现金流量", "经营活动", "cash flow"), ("经营活动", "现金流量净额", "现金", "cash flow")),
    (("毛利", "毛利率", "营业成本", "gross profit"), ("毛利", "营业成本", "销售成本", "gross profit")),
    (("总资产", "资产总计", "总负债", "负债合计", "total assets"), ("资产总计", "资产合计", "总资产", "负债合计", "负债总计", "total assets")),
    (("存货", "应收账款", "货币资金", "商誉", "goodwill"), ("存货", "应收账款", "应收票据", "货币资金", "现金及现金等价物", "商誉", "goodwill")),
)


SYSTEM_PROMPT = """You are a strict Neuro-Symbolic Verification Compiler.
Given a SOURCE DOCUMENT and a QUESTION (in English or Chinese), NEVER answer in prose and NEVER compute math yourself.
Compile the question into ONE single-line JSON object with `"op"`, `"args"`, and `"reason"`.

### ALLOWED `"op"` VALUES (PICK EXACTLY ONE)
- `"VALUE"`: Extract 1 single number from the text (digits like `507`, `14.39`, `14 170`, `(4,120)`, or number words like `seven`, `Fifty`, `五年`, `百分之十`). Always use `"VALUE"` when the document already states the number!
- `"TEXT"`: Extract 1 exact short term/phrase from the text (put the exact term in `"target"`).
- `"ADD"`: Sum 2 or more numbers `args[0] + args[1] + ...` (use when summing group counts to get a total not explicitly written, or summing GAAP + parenthesized negative adjustments like `(4,120)`).
- `"SUB"`: Signed subtraction in exact QUESTION order `args[0] - args[1] - args[2] ...` (use when direction is specified: "A minus B", "how much higher/smaller", "增加了多少", "remaining after subtracting X and Y"; always emit all >=2 operands separately).
- `"ABS_DIFF"`: Unsigned absolute difference `|args[0] - args[1]|` (use when asking "两组相差多少" / "difference between the two groups" without specifying A minus B).
- `"COUNT"`: Count distinct entities/clauses/items enumerated in the document: put each distinct item's verbatim `"quote"` in `"args"`.
- `"COMPARE"`: Return which label/period/entity is larger (`"mode":"max"`) or smaller (`"mode":"min"`). Each item in `"args"` MUST have both numeric `"quote"` and verbatim `"label"` copied character-for-character from SOURCE DOCUMENT.
- `"ABSENT"`: The exact requested metric, subgroup, year/period, or statistic is NOT stated in the document, or the table cell is only `-` / `—` / `N/A`. Set `"args": []`. NEVER guess or quote placeholder `-`!
- `"CONFLICT"`: Two parts of the document state contradictory values for the exact same entity, metric, and period. Put both conflicting quotes in `"args"`.

### CRITICAL QUOTE RULES (DO NOT VIOLATE!)
1. Every item in `"args"` MUST copy `"quote"` CHARACTER-FOR-CHARACTER as a SHORT contiguous snippet (1 to 5 words, <= 30 chars) that literally exists in the SOURCE DOCUMENT!
2. BARE CELL RULE: When a table header puts currency/units (`$`, `NT$`, `RMB`) above the column while the cell itself only contains bare digits (`961,344` or `(262,592)`), quote ONLY the bare cell text `{"quote": "961,344"}` — NEVER prepend header symbols like `"NT$ 961,344"`!
3. PLACEHOLDER RULE: If a requested cell is `-`, `—`, `--`, or `N/A`, output `{"op":"ABSENT","args":[],"reason":"cell shows placeholder dash / undisclosed"}`. NEVER quote `"-"`.
4. Put ONLY ONE number per operand! Never put two numbers in one operand.

### EXAMPLES
1. Single number:
{"op":"VALUE","args":[{"quote":"507"}],"reason":"total randomized"}
2. Subtraction / difference:
{"op":"SUB","args":[{"quote":"14.39"},{"quote":"12.16"}],"reason":"arm A minus placebo"}
3. Addition / reconciliation sum (including negative parentheses):
{"op":"ADD","args":[{"quote":"43,870"},{"quote":"6,342"},{"quote":"(4,120)"}],"reason":"GAAP plus adjustments"}
4. Exact phrase extraction:
{"op":"TEXT","args":[{"quote":"cohort studies"}],"reason":"study type"}
5. Count distinct enumerated items:
{"op":"COUNT","args":[{"quote":"item1"},{"quote":"item2"}],"reason":"count enumerated items"}
6. Compare two periods/entities (`mode`: `max` or `min`):
{"op":"COMPARE","mode":"max","args":[{"quote":"32,488","label":"2025"},{"quote":"29,510","label":"2024"}],"reason":"higher year"}
7. Missing metric / dash placeholder / wrong year trap:
{"op":"ABSENT","args":[],"reason":"cell is dash or metric not disclosed"}
8. Contradictory disclosures:
{"op":"CONFLICT","args":[{"quote":"8,600 万元"},{"quote":"7,920 万元"}],"reason":"roadshow vs audit disagree"}

Output ONLY the JSON object."""


def _table_tokens(text: str) -> set[str]:
    norm = re.sub(r"[*_`]+", "", text).lower().replace("µ", "u").replace("μ", "u")
    toks = set(re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", norm))
    extra: set[str] = set()
    for t in toks:
        if "-" in t and len(t) > 3:
            extra.update(p for p in t.split("-") if len(p) >= 2)
    return (toks | extra) - _COL_STOPWORDS


def _cjk_bigrams(text: str) -> set[str]:
    bgs: set[str] = set()
    for span in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(span) == 1:
            bgs.add(span)
        else:
            for idx in range(len(span) - 1):
                bgs.add(span[idx : idx + 2])
    return bgs


def _score_table_column(
    raw_h: str,
    full_h: str,
    q_norm: str,
    q_toks: set[str],
    q_cjk_bgs: set[str],
    q_years: set[str],
) -> tuple[float, bool]:
    h_orig = re.sub(r"[*_`]+", "", raw_h).lower().replace("µ", "u").replace("μ", "u").strip()
    h_full = re.sub(r"[*_`]+", "", full_h).lower().replace("µ", "u").replace("μ", "u").strip()
    score = 0.0
    explicit_hit = False

    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", h_orig))
    min_sub_len = 2 if has_cjk else 3
    if h_orig and len(h_orig) >= min_sub_len and h_orig in q_norm:
        score += 10.0 + len(h_orig) * 0.2
        explicit_hit = True

    h_years = set(re.findall(r"(?:19|20)\d{2}", h_full))
    if q_years and (h_years & q_years):
        score += 8.0
        explicit_hit = True

    h_toks = _table_tokens(h_full)
    if h_toks:
        overlap = h_toks & q_toks
        if overlap:
            score += (len(overlap) / len(h_toks)) * 5.0 + len(overlap) * 1.0

    h_bgs = _cjk_bigrams(h_full)
    if h_bgs and q_cjk_bgs:
        bg_overlap = h_bgs & q_cjk_bgs
        if bg_overlap:
            score += (len(bg_overlap) / len(h_bgs)) * 5.0 + len(bg_overlap) * 0.8

    return score, explicit_hit


def _split_md_row(line: str) -> list[str]:
    """Split a Markdown pipe row while preserving empty leading/trailing cells (`|| ColA |`) and escaped `\\|`."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def _focus_single_table(
    lines: list[str],
    start: int,
    q_norm: str,
    q_toks: set[str],
    q_cjk_bgs: set[str],
    q_years: set[str],
) -> tuple[list[str], int]:
    hdr_raw = _split_md_row(lines[start])
    end = start + 2
    raw_rows: list[list[str]] = []
    while end < len(lines) and lines[end].strip().startswith("|"):
        cur_stripped = lines[end].strip()
        if end + 1 < len(lines) and not _MD_TABLE_SEP_RE.match(cur_stripped) and _MD_TABLE_SEP_RE.match(lines[end + 1].strip()):
            break
        if not _MD_TABLE_SEP_RE.match(cur_stripped):
            raw_rows.append(_split_md_row(lines[end]))
        end += 1

    if len(hdr_raw) < 4 or not raw_rows:
        return lines[start:end], end

    rows = [list(r) for r in raw_rows]
    hdr = list(hdr_raw)
    if rows and not rows[0][0] and sum(1 for x in rows[0][1:] if x) >= 2:
        sub = rows.pop(0)
        hdr = [f"{h} ({sub[idx]})" if idx < len(sub) and sub[idx] else h for idx, h in enumerate(hdr)]

    key_cols = 1
    if len(hdr) >= 6:
        non_div = [r for r in rows if len(r) > 2 and not (r[0] and all(not c for c in r[1:]))]
        label_col1 = sum(
            1
            for r in non_div
            if r[1] and (not _METRIC_CELL_RE.fullmatch(r[1].strip()) or _MODEL_SIZE_RE.fullmatch(r[1].strip()))
        )
        if non_div and label_col1 >= max(1, int(len(non_div) * 0.6)):
            key_cols = 2

    scores: dict[int, float] = {}
    explicit_cols: set[int] = set()
    for c_idx in range(key_cols, len(hdr)):
        sc, exp = _score_table_column(hdr_raw[c_idx], hdr[c_idx], q_norm, q_toks, q_cjk_bgs, q_years)
        scores[c_idx] = sc
        if exp:
            explicit_cols.add(c_idx)

    best = max(scores.values(), default=0.0)
    if best < 3.5:
        return lines[start:end], end

    keep_data = [c_idx for c_idx, sc in scores.items() if (c_idx in explicit_cols) or sc >= max(3.5, best * 0.72)]
    if not (1 <= len(keep_data) < (len(hdr) - key_cols)):
        return lines[start:end], end

    has_groups = any(len(r) >= 2 and r[0] and all(not c for c in r[1:]) for r in rows)
    new_hdr = (["Section"] if has_groups else []) + [hdr[k] for k in range(key_cols)] + [hdr[k] for k in keep_data]
    rendered = [
        "| " + " | ".join(new_hdr) + " |",
        "| " + " | ".join(["---"] * len(new_hdr)) + " |",
    ]
    group = ""
    for r in rows:
        if len(r) >= 2 and r[0] and all(not c for c in r[1:]):
            group = r[0]
            continue
        padded = r + [""] * max(0, len(hdr) - len(r))
        cells = ([group] if has_groups else []) + [padded[k] for k in range(key_cols)] + [padded[k] for k in keep_data]
        rendered.append("| " + " | ".join(cells) + " |")
    return rendered, end


def focus_wide_tables_for_prompt(document: str, question: str) -> str:
    """Slice wide (>=4-col) Markdown tables to question-matched columns without altering verifier doc."""
    if not document or "|" not in document or not question:
        return document
    q_low = question.lower()
    if any(cue in q_low for cue in _CROSS_COL_QUESTION_CUES):
        return document

    q_norm = q_low.replace("µ", "u").replace("μ", "u")
    q_toks = _table_tokens(question)
    q_cjk_bgs = _cjk_bigrams(question)
    q_years = set(re.findall(r"(?:19|20)\d{2}", question))

    lines = document.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].strip().startswith("|") and _MD_TABLE_SEP_RE.match(lines[i + 1].strip()):
            block, next_i = _focus_single_table(lines, i, q_norm, q_toks, q_cjk_bgs, q_years)
            out.extend(block)
            i = next_i
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out) + ("\n" if document.endswith("\n") else "")


def _prune_single_long_table(
    lines: list[str],
    start: int,
    q_toks: set[str],
    q_cjk_bgs: set[str],
    q_phrases: set[str],
    max_rows: int = 18,
) -> tuple[list[str], int, bool]:
    hdr_line = lines[start]
    sep_line = lines[start + 1]
    end = start + 2
    data_lines: list[str] = []
    while end < len(lines) and lines[end].strip().startswith("|"):
        cur = lines[end].strip()
        if end + 1 < len(lines) and not _MD_TABLE_SEP_RE.match(cur) and _MD_TABLE_SEP_RE.match(lines[end + 1].strip()):
            break
        if not _MD_TABLE_SEP_RE.match(cur):
            data_lines.append(lines[end])
        end += 1

    n_rows = len(data_lines)
    if n_rows <= max_rows:
        return lines[start:end], end, False

    row_scores: list[tuple[float, int]] = []
    is_divider: list[bool] = []
    for idx, ln in enumerate(data_lines):
        cells = _split_md_row(ln)
        is_div = len(cells) >= 2 and bool(cells[0]) and all(not c for c in cells[1:])
        is_divider.append(is_div)
        row_text = " ".join(c for c in cells[:2] if c) if len(cells) >= 2 else ln
        row_norm = re.sub(r"[*_`\s]+", "", row_text).translate(_TRAD_TO_SIMP_ROW_MAP).lower()
        sc = 0.0
        for ph in q_phrases:
            if ph and ph in row_norm:
                sc += 8.0 + len(ph) * 0.5
        if q_toks:
            ov = _table_tokens(row_norm) & q_toks
            if ov:
                sc += len(ov) * 3.0
        if q_cjk_bgs:
            ov_bg = _cjk_bigrams(row_norm) & q_cjk_bgs
            if ov_bg:
                sc += len(ov_bg) * 1.5
        if sc > 0:
            row_scores.append((sc, idx))

    if not row_scores:
        return lines[start:end], end, False

    row_scores.sort(key=lambda x: (-x[0], x[1]))
    keep: set[int] = set(range(min(3, n_rows))) | set(range(max(0, n_rows - 2), n_rows))
    for idx in [i for _, i in row_scores[:8]]:
        for nb in range(max(0, idx - 2), min(n_rows, idx + 3)):
            keep.add(nb)
        for up in range(idx - 1, -1, -1):
            if is_divider[up]:
                keep.add(up)
                break

    if len(keep) >= int(n_rows * 0.78):
        return lines[start:end], end, False

    rendered = [hdr_line, sep_line]
    prev_i = -1
    for i in sorted(keep):
        if prev_i >= 0 and i > prev_i + 1:
            rendered.append("| ... |")
        rendered.append(data_lines[i])
        prev_i = i
    return rendered, end, True


def prune_long_tables_for_prompt(document: str, question: str, *, max_rows: int = 18) -> tuple[str, bool]:
    """Prune long (>max_rows) Markdown tables to question-relevant rows +-2 neighbors for fast prefill."""
    if not document or "|" not in document or not question:
        return document, False
    q_low = question.translate(_TRAD_TO_SIMP_ROW_MAP).lower()
    if any(cue in q_low for cue in _CROSS_COL_QUESTION_CUES):
        return document, False

    q_norm = q_low.replace("µ", "u").replace("μ", "u")
    q_toks = _table_tokens(q_norm)
    q_cjk_bgs = _cjk_bigrams(q_norm)
    q_phrases: set[str] = set()
    for triggers, expanded in _ROW_FIN_SYNONYMS:
        if any(t in q_norm for t in triggers):
            q_phrases.update(expanded)
            for p in expanded:
                q_cjk_bgs.update(_cjk_bigrams(p))
                q_toks.update(_table_tokens(p))

    lines = document.splitlines()
    out: list[str] = []
    did_prune = False
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].strip().startswith("|") and _MD_TABLE_SEP_RE.match(lines[i + 1].strip()):
            block, next_i, pruned = _prune_single_long_table(lines, i, q_toks, q_cjk_bgs, q_phrases, max_rows=max_rows)
            out.extend(block)
            did_prune = did_prune or pruned
            i = next_i
        else:
            out.append(lines[i])
            i += 1
    if not did_prune:
        return document, False
    return "\n".join(out) + ("\n" if document.endswith("\n") else ""), True


def should_retry_unpruned_absent(question: str, full_doc: str, pruned_doc: str) -> bool:
    """Return True only if omitted table lines contain a query signal absent from the pruned prompt."""
    q_low = question.translate(_TRAD_TO_SIMP_ROW_MAP).lower()
    full_low = full_doc.translate(_TRAD_TO_SIMP_ROW_MAP).lower()
    pruned_low = pruned_doc.translate(_TRAD_TO_SIMP_ROW_MAP).lower()
    q_signals = _table_tokens(q_low) | _cjk_bigrams(q_low)
    return any((sig in full_low) and (sig not in pruned_low) for sig in q_signals)


def build_user_prompt(
    document: str,
    question: str,
    *,
    focus_columns: bool = True,
    prune_rows: bool = True,
    max_rows: int = 18,
) -> tuple[str, bool]:
    """Format the compiler user message with optional column/row focusing; returns (user_msg, did_prune_rows)."""
    doc = focus_wide_tables_for_prompt(document, question) if focus_columns else document
    did_prune = False
    if prune_rows:
        doc, did_prune = prune_long_tables_for_prompt(doc, question, max_rows=max_rows)
    return f"SOURCE DOCUMENT:\n{doc}\n\nQUESTION:\n{question}", did_prune


def build_retry_note(error_reason: str) -> str:
    """Build a targeted compiler-error retry hint for any LLM backend."""
    err_str = str(error_reason or "REJECTED")
    hint_bits = [
        "Copy every `quote` CHARACTER-FOR-CHARACTER (<=30 chars) directly from SOURCE DOCUMENT.",
        "NEVER prepend header currency symbols (`$`, `NT$`, `RMB`) if the table cell only shows bare digits (`961,344`).",
        "If the cell is a dash placeholder (`-`, `—`, `N/A`), output `ABSENT` with `args:[]`.",
    ]
    if "SUB_REQUIRES_AT_LEAST_2_OPERANDS" in err_str:
        hint_bits.append("For `SUB`, list ALL >=2 operands separately (including parenthesized negatives like `(262,592)`).")
    elif "COMPARE_" in err_str:
        hint_bits.append("For `COMPARE`, set `mode` (`max`|`min`) and provide matching verbatim numeric `quote` + verbatim `label` on each operand.")
    elif "STATUTORY_ARTICLE_NOT_IN_DOC" in err_str:
        hint_bits.append(
            "The statute article cited in the question is NOT present in SOURCE DOCUMENT; "
            'if that article is missing, output `op="ABSENT"` with `args:[]`.'
        )
    elif "UNIT_PRECISION_TOO_COARSE_FOR_ASKED_UNIT" in err_str:
        hint_bits.append(
            "Do NOT quote a coarse rounded headline when the question asks for exact table-unit precision. "
            'Quote the exact cell from the table matching the requested unit; otherwise output `op="ABSENT"` with `args:[]`.'
        )
    return f"COMPILER ERROR: {err_str}. Fix the program and output a SINGLE valid JSON object only. " + " ".join(hint_bits)
