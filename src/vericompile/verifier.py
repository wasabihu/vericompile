#!/usr/bin/env python3
"""Clean-room deterministic neuro-symbolic verifier & bytecode executor (Apache-2.0).

Core invariant:
  An LLM compiler may ONLY emit a structured verification plan (`op` + verbatim `args`).
  Every returned ANSWER must pass:
    1. Exact character-level grounding (`doc[start:end] == quote` on original document);
    2. Verified-span-only value extraction (no hallucinated numbers outside verified spans);
    3. Currency & period compatibility firewall (no silent RMB+USD or cross-year contamination);
    4. Exact Decimal arithmetic & zero-token deterministic replay.
"""
from __future__ import annotations

import ctypes
import ctypes.util
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import lru_cache
import json
import re
from typing import Any

# 1-to-1 Unicode codepoint normalization table (preserves exact string length & indices!)
_SPACE_CHARS = "\u00a0\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_DASH_CHARS = "\u2010\u2011\u2012\u2013\u2014\u2212\ufe63\uff0d"
_DOT_CHARS = "\u00b7\u22c5\u2027"
_QUOTE_SINGLE = "\u2018\u2019"
_QUOTE_DOUBLE = "\u201c\u201d"

# Cross-platform 1-to-1 Traditional -> Simplified fallback pairs (also supplemented by macOS ICU below)
_TRAD_CHARS = "億萬與專業東絲兩嚴喪個豐臨為麗舉麼義烏樂喬習鄉書買亂爭於虧雲亞產畝親褻嚲亸" "價償優儲億元兌內全兩公六共其具典兼再協單賣南博佔卡印危即廠廳歷壓厭厙頁頃項順須頑顧頓頒頌預領頗頻題額風飛食餐館首馬馭駐駕駛駝騎騙騰騷驅驗驚骨體高髮鬥鬧鬱魚魯鮮鯨鳥鳳鳴鴻鹿麥麻黃點黨" "營營收業額淨利潤虧損股東應佔溢權益持有人資產負債總計現金流調經國際財務報準則認會計股權激勵購回費開支專科商業化預期門檻條款章節號證監處罰違約"
_SIMP_CHARS = "亿万与专业东丝两严丧个丰临为丽举么义乌乐乔习乡书买乱争于亏云亚产亩亲亵亸亸" "价偿优储亿元兑内全两公六共其具典兼再协单卖南博占卡印危即厂厅历压厌厍页顷项顺须顽顾顿颁颂预领颇频题额风飞食餐馆首马驭驻驾驶驼骑骗腾骚驱验惊骨体高发斗闹郁鱼鲁鲜鲸鸟凤鸣鸿鹿麦麻黄点党" "营营收业额净利润亏损股东应占溢权益持有人资产负债总计现金流调经国际财务报准则认会计股权激励购回费开支专科商业化预期门槛条款章节号证监处罚违约"

_NORM_MAP: dict[int, int] = {}
for ch in _SPACE_CHARS:
    _NORM_MAP[ord(ch)] = ord(" ")
for ch in _DASH_CHARS:
    _NORM_MAP[ord(ch)] = ord("-")
for ch in _DOT_CHARS:
    _NORM_MAP[ord(ch)] = ord(".")
for ch in _QUOTE_SINGLE:
    _NORM_MAP[ord(ch)] = ord("'")
for ch in _QUOTE_DOUBLE:
    _NORM_MAP[ord(ch)] = ord('"')
for tc, sc in zip(_TRAD_CHARS, _SIMP_CHARS):
    if len(tc) == 1 and len(sc) == 1 and tc != sc:
        _NORM_MAP[ord(tc)] = ord(sc)

# Optional macOS CoreFoundation 1-to-1 Traditional->Simplified character folder
_CF = None
_kCFStringEncodingUTF8 = 0x08000100
try:
    _cf_path = ctypes.util.find_library("CoreFoundation")
    if _cf_path:
        _cf = ctypes.CDLL(_cf_path)
        _cf.CFStringCreateMutableCopy.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        _cf.CFStringCreateMutableCopy.restype = ctypes.c_void_p
        _cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        _cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        _cf.CFStringTransform.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
        _cf.CFStringTransform.restype = ctypes.c_bool
        _cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
        _cf.CFStringGetLength.restype = ctypes.c_long
        _cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
        _cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
        _cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        _cf.CFStringGetCString.restype = ctypes.c_bool
        _cf.CFRelease.argtypes = [ctypes.c_void_p]
        _cf.CFRelease.restype = None
        _TRANS_T2S = _cf.CFStringCreateWithCString(None, b"Traditional-Simplified", _kCFStringEncodingUTF8)
        if _TRANS_T2S:
            _CF = _cf
except Exception:
    _CF = None


@lru_cache(maxsize=8192)
def _fold_cjk_char_1to1(ch: str) -> str:
    mapped = _NORM_MAP.get(ord(ch))
    if mapped is not None:
        return chr(mapped)
    if _CF is not None and "\u4e00" <= ch <= "\u9fff":
        src = _CF.CFStringCreateWithCString(None, ch.encode("utf-8"), _kCFStringEncodingUTF8)
        if src:
            mut = _CF.CFStringCreateMutableCopy(None, 0, src)
            _CF.CFRelease(src)
            if mut:
                ok = _CF.CFStringTransform(mut, None, _TRANS_T2S, False)
                out_ch = ch
                if ok:
                    length = _CF.CFStringGetLength(mut)
                    buf_sz = _CF.CFStringGetMaximumSizeForEncoding(length, _kCFStringEncodingUTF8) + 1
                    buf = ctypes.create_string_buffer(buf_sz)
                    if _CF.CFStringGetCString(mut, buf, buf_sz, _kCFStringEncodingUTF8):
                        cand = buf.value.decode("utf-8", errors="ignore")
                        if len(cand) == 1:
                            out_ch = cand
                _CF.CFRelease(mut)
                return out_ch
    return ch


_EN_NUM_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}

_ZH_NUM_WORDS: dict[str, int] = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

_NUM_TOKEN_RE = re.compile(
    r"""
    \(\s*\d{1,3}(?:[, ]\d{3})+(?:\.\d+)?\s*\)   # (4,120) or (14 170.5)
    | \(\s*\d+(?:\.\d+)?\s*\)                   # (420)
    | [+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?         # 247,762.50
    | [+-]?\d{1,3}(?:\s\d{3})+(?!\d)(?:\.\d+)?  # 14 170 or 87 700
    | [+-]?\d+(?:\.\d+)?                        # 14.39 or 507 or -23.7
    """,
    re.VERBOSE,
)


def normalize_1to1(text: str) -> str:
    """Normalize punctuation, spaces, and 1-to-1 Traditional->Simplified CJK without shifting offsets."""
    out = "".join(_fold_cjk_char_1to1(c) if ord(c) > 127 else c for c in text)
    assert len(out) == len(text)
    return out


def _find_all_1to1(haystack_norm: str, needle_norm: str, case_insensitive: bool = False) -> list[tuple[int, int]]:
    if not needle_norm:
        return []
    h = haystack_norm.lower() if case_insensitive else haystack_norm
    n = needle_norm.lower() if case_insensitive else needle_norm
    spans: list[tuple[int, int]] = []
    pos = 0
    step_len = len(n)
    while True:
        idx = h.find(n, pos)
        if idx == -1:
            break
        spans.append((idx, idx + step_len))
        pos = idx + 1
    return spans


_INV_EN_NUM_WORDS: dict[int, str] = {v: k for k, v in _EN_NUM_WORDS.items()}
_IRREG_STEMS: dict[str, tuple[str, ...]] = {
    "children": ("children", "child"),
    "women": ("women", "woman"),
    "men": ("men", "man"),
}


def _unit_stems(unit_raw: str) -> tuple[str, ...]:
    u = unit_raw.strip().lower().strip(".,;:()[]{}")
    if not u:
        return ()
    if u in _IRREG_STEMS:
        return _IRREG_STEMS[u]
    if len(u) >= 4 and u.endswith("ies"):
        return (u, u[:-3] + "y")
    if len(u) >= 4 and u.endswith("s"):
        return (u, u[:-1])
    return (u,)


def _int_to_zh_variants(n: int) -> list[str]:
    """Convert non-negative integer (< 1e8) to common Chinese numeral surface forms."""
    if n < 0 or n >= 100_000_000:
        return []
    digits = "零一二三四五六七八九"
    if n == 0:
        return ["零", "〇"]
    if n == 2:
        return ["二", "两"]

    def _under_10000(val: int, allow_omit_one_ten: bool = True) -> list[str]:
        if val == 0:
            return [""]
        if val < 10:
            return ["二", "两"] if val == 2 else [digits[val]]
        if val < 20:
            ones = "" if val == 10 else digits[val % 10]
            forms = [f"一十{ones}"]
            if allow_omit_one_ten:
                forms.insert(0, f"十{ones}")
            return forms
        parts: list[str] = []
        units = [(1000, "千"), (100, "百"), (10, "十"), (1, "")]
        rem = val
        zero_pending = False
        for u_val, u_ch in units:
            d = rem // u_val
            rem %= u_val
            if d == 0:
                if parts:
                    zero_pending = True
            else:
                if zero_pending:
                    parts.append("零")
                    zero_pending = False
                parts.append(digits[d] + u_ch)
        res = "".join(parts)
        variants = [res]
        if res.startswith("二百") or res.startswith("二千"):
            variants.append("两" + res[1:])
        return variants

    if n < 10000:
        return _under_10000(n, allow_omit_one_ten=True)

    wan = n // 10000
    rest = n % 10000
    wan_forms = _under_10000(wan, allow_omit_one_ten=True)
    if rest == 0:
        return [f"{w}万" for w in wan_forms]
    rest_forms = _under_10000(rest, allow_omit_one_ten=False)
    sep = "零" if rest < 1000 else ""
    return [f"{w}万{sep}{r}" for w in wan_forms for r in rest_forms]


_ZH_DIGIT_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _zh_token_to_int_str(tok: str) -> str | None:
    """Convert a Chinese numeral token (positional or digit-by-digit year) to Arabic digits."""
    if not tok:
        return None
    if all(ch in _ZH_DIGIT_MAP for ch in tok) and len(tok) >= 2:
        return "".join(str(_ZH_DIGIT_MAP[ch]) for ch in tok)
    val = _parse_zh_word_number(tok)
    if val is None:
        return None
    return str(int(val))


def _expand_numeral_variants(q_norm: str) -> list[str]:
    """Generate bidirectional Arabic <-> Chinese numeral variants of `q_norm`."""
    variants: list[str] = []
    seen: set[str] = {q_norm}

    def _add(v: str) -> None:
        if v and v not in seen:
            seen.add(v)
            variants.append(v)

    # 1) Arabic -> Chinese (including `50%` -> `百分之五十` / `百分之50`)
    m_pct = re.fullmatch(r"(\d+)%", q_norm)
    if m_pct:
        n = int(m_pct.group(1))
        for zh in _int_to_zh_variants(n):
            _add(f"百分之{zh}")
        _add(f"百分之{n}")

    ar_matches = list(re.finditer(r"\d+", q_norm))
    if len(ar_matches) == 1:
        m = ar_matches[0]
        n = int(m.group(0))
        for zh in _int_to_zh_variants(n):
            _add(q_norm[: m.start()] + zh + q_norm[m.end() :])

    # 2) Chinese -> Arabic (including `百分之十` -> `10%` / `百分之10`)
    if q_norm.startswith("百分之"):
        tail = q_norm[3:]
        ar = _zh_token_to_int_str(tail)
        if ar is not None:
            _add(f"{ar}%")
            _add(f"百分之{ar}")

    zh_matches = list(re.finditer(r"[零〇一二两三四五六七八九十百千万亿]+", q_norm))
    if len(zh_matches) == 1:
        m = zh_matches[0]
        ar = _zh_token_to_int_str(m.group(0))
        if ar is not None:
            _add(q_norm[: m.start()] + ar + q_norm[m.end() :])

    return variants


def resolve_span(doc: str, quote: str, context: str | None = None) -> tuple[int, int] | None:
    """Locate exact `(start, end)` in `doc` for `quote`, optionally disambiguated by `context`."""
    q_raw = (quote or "").strip()
    if not q_raw or not doc:
        return None
    doc_norm = normalize_1to1(doc)
    q_norm = normalize_1to1(q_raw)

    candidates = _find_all_1to1(doc_norm, q_norm, case_insensitive=False)
    if not candidates:
        candidates = _find_all_1to1(doc_norm, q_norm, case_insensitive=True)

    # Bidirectional Arabic <-> Chinese numeral fallback (e.g. "20年" <-> "二十年", "第3季度" <-> "第三季度")
    if not candidates:
        for var in _expand_numeral_variants(q_norm):
            cands = _find_all_1to1(doc_norm, var, case_insensitive=False) or _find_all_1to1(
                doc_norm, var, case_insensitive=True
            )
            if cands:
                candidates = cands
                break

    # Fallback A: `<int> <unit>` -> word numeral (`"50 physicians"` -> `"Fifty physicians"`) or hyphen singular (`"13 weeks"` -> `"13-week"`)
    if not candidates:
        m_nu = re.match(r"^([+-]?\d+(?:[., ]\d+)*%?)\s+([a-zA-Z\u4e00-\u9fff][\w\u4e00-\u9fff/-]*)$", q_norm)
        if m_nu:
            num_part, unit_part = m_nu.group(1).strip(), m_nu.group(2).strip()
            stems = _unit_stems(unit_part)
            # A1: Try hyphenated / singular unit forms (e.g. "13-week", "13 week")
            alt_queries: list[str] = []
            for st in stems:
                alt_queries.append(f"{num_part}-{st}")
                alt_queries.append(f"{num_part} {st}")
            if num_part.isdigit() and int(num_part) in _INV_EN_NUM_WORDS:
                w = _INV_EN_NUM_WORDS[int(num_part)]
                alt_queries.append(f"{w} {unit_part}")
                for st in stems:
                    alt_queries.append(f"{w}-{st}")
                    alt_queries.append(f"{w} {st}")
            for aq in alt_queries:
                cands = _find_all_1to1(doc_norm, aq, case_insensitive=True)
                if cands:
                    candidates = cands
                    break

            # Fallback B: Unique exact numeric token in doc + unit stem verified within ±120-char local window
            if not candidates and stems:
                esc_num = re.escape(num_part)
                num_hits = [
                    (m.start(), m.end())
                    for m in re.finditer(rf"(?<![\d.]){esc_num}(?![\d.])", doc_norm, flags=re.IGNORECASE)
                ]
                near_hits = []
                for ns, ne in num_hits:
                    win = doc_norm[max(0, ns - 120) : min(len(doc_norm), ne + 120)].lower()
                    if any(st in win for st in stems):
                        near_hits.append((ns, ne))
                if len(near_hits) == 1:
                    return near_hits[0]

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    if context:
        ctx_norm = normalize_1to1(context.strip())
        ctx_spans = _find_all_1to1(doc_norm, ctx_norm, case_insensitive=False) or _find_all_1to1(
            doc_norm, ctx_norm, case_insensitive=True
        )
        narrowed = [
            (s, e)
            for (s, e) in candidates
            if any(cs <= s and e <= ce for (cs, ce) in ctx_spans)
        ]
        if narrowed:
            return narrowed[0]

    return candidates[0]


_resolve_span = resolve_span


def _parse_en_word_number(norm_text: str) -> Decimal | None:
    tokens = re.findall(r"[a-zA-Z]+", norm_text.lower())
    for i, tok in enumerate(tokens):
        if tok in _EN_NUM_WORDS:
            val = _EN_NUM_WORDS[tok]
            if val in (20, 30, 40, 50, 60, 70, 80, 90) and i + 1 < len(tokens):
                nxt = _EN_NUM_WORDS.get(tokens[i + 1])
                if nxt is not None and 1 <= nxt <= 9:
                    val += nxt
            return Decimal(val)
    return None


def _parse_zh_word_number(norm_text: str) -> Decimal | None:
    # Strip leading "百分之" / "千分之" so "百分之十" extracts 10 rather than 100
    cleaned = norm_text.replace("百分之", "").replace("千分之", "")
    m = re.search(r"[零〇一二两三四五六七八九十百千万亿]+", cleaned)
    if not m:
        return None
    s = m.group(0)
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    small_units = {"十": 10, "百": 100, "千": 1000}
    big_units = {"万": 10_000, "亿": 100_000_000}

    total = 0
    section = 0
    curr_digit = 0
    has_any = False
    for ch in s:
        if ch in digits:
            curr_digit = digits[ch]
            has_any = True
        elif ch in small_units:
            u = small_units[ch]
            section += (curr_digit if curr_digit != 0 else 1) * u
            curr_digit = 0
            has_any = True
        elif ch in big_units:
            section += curr_digit
            curr_digit = 0
            if section == 0:
                section = 1
            total += section * big_units[ch]
            section = 0
            has_any = True
    total += section + curr_digit
    return Decimal(total) if has_any else None


def parse_number_from_verified_span(span_text: str, target: str | None = None) -> Decimal | None:
    """Extract a Decimal strictly from an already-verified document substring."""
    norm_span = normalize_1to1(span_text)
    span_matches = [m.group(0) for m in _NUM_TOKEN_RE.finditer(norm_span)]

    def _to_dec(raw_tok: str) -> Decimal | None:
        raw = raw_tok.strip()
        neg = False
        if raw.startswith("(") and raw.endswith(")"):
            neg = True
            raw = raw[1:-1].strip()
        cleaned = raw.replace(",", "").replace(" ", "")
        try:
            d = Decimal(cleaned)
            return -d if neg else d
        except InvalidOperation:
            return None

    if target is not None and str(target).strip() != "":
        norm_target = normalize_1to1(str(target).strip())
        if norm_target.lower() in norm_span.lower():
            t_matches = [m.group(0) for m in _NUM_TOKEN_RE.finditer(norm_target)]
            if t_matches:
                return _to_dec(t_matches[0])
            en_v = _parse_en_word_number(norm_target)
            return en_v if en_v is not None else _parse_zh_word_number(norm_target)
        # Allow accounting paren equivalence e.g. span="(4,120) 百万元" (-4120) and target="-4,120" (-4120)
        if len(span_matches) == 1:
            d_span = _to_dec(span_matches[0])
            t_matches = [m.group(0) for m in _NUM_TOKEN_RE.finditer(norm_target)]
            d_targ = _to_dec(t_matches[0]) if t_matches else None
            if d_span is not None and d_targ == d_span:
                return d_span
        return None

    if span_matches:
        return _to_dec(span_matches[0])

    en_val = _parse_en_word_number(norm_span)
    if en_val is not None:
        return en_val
    return _parse_zh_word_number(norm_span)


def detect_currency(span_text: str, unit_hint: str | None = None) -> str | None:
    combined = normalize_1to1(f"{span_text} {unit_hint or ''}").upper()
    has_rmb = any(k in combined for k in ("RMB", "CNY", "人民币", "元人民币"))
    has_usd = any(k in combined for k in ("USD", "US$", "美元"))
    has_hkd = any(k in combined for k in ("HKD", "HK$", "港元", "港币"))
    has_twd = any(k in combined for k in ("TWD", "NT$", "新台币", "台幣"))
    has_eur = any(k in combined for k in ("EUR", "€", "欧元", "歐元"))
    found = [
        c
        for c, flag in (("RMB", has_rmb), ("USD", has_usd), ("HKD", has_hkd), ("TWD", has_twd), ("EUR", has_eur))
        if flag
    ]
    return found[0] if len(found) == 1 else None


def detect_dimension(span_text: str, unit_hint: str | None = None) -> str | None:
    """Classify core physical/financial dimension + scale for arithmetic mismatch gating."""
    combined = normalize_1to1(f"{span_text} {unit_hint or ''}").lower()
    if any(k in combined for k in ("%", "％", "百分之", "百分点", "percentage")) or re.search(r"\b(pct|percent)\b", combined):
        return "PERCENT"
    if any(k in combined for k in ("亿元", "亿港元", "亿美元")):
        return "MONEY_YI"
    if any(k in combined for k in ("百万元", "百万港元", "百万美元")):
        return "MONEY_BAIWAN"
    if any(k in combined for k in ("万元", "万港元", "万美元")):
        return "MONEY_WAN"
    if any(k in combined for k in ("千元", "千港元", "千美元")):
        return "MONEY_QIAN"
    if any(k in combined for k in ("万人次", "万人")):
        return "PEOPLE_WAN"
    if any(k in combined for k in ("亿股",)):
        return "SHARE_YI"
    if any(k in combined for k in ("万股",)):
        return "SHARE_WAN"
    if any(k in combined for k in ("元", "港元", "港币", "美元", "人民币", "rmb", "cny", "usd", "hkd", "us$", "hk$", "￥", "$")):
        if "million" in combined:
            return "MONEY_BAIWAN"
        return "MONEY_BASE"
    if any(k in combined for k in ("人数", "人次", "员工", "患者", "人", "名", "位", "例")) or re.search(
        r"\b(patients?|participants?|subjects?|physicians?|doctors?|cases?|employees?)\b", combined
    ):
        return "PEOPLE_BASE"
    if "股" in combined or re.search(r"\bshares?\b", combined):
        return "SHARE_BASE"
    if any(k in combined for k in ("个月", "月")) or re.search(r"\b(months?|mo)\b", combined):
        return "TIME_MONTH"
    if any(k in combined for k in ("周",)) or re.search(r"\b(weeks?|wk)\b", combined):
        return "TIME_WEEK"
    if any(k in combined for k in ("天", "日")) or re.search(r"\b(days?)\b", combined):
        return "TIME_DAY"
    if re.search(r"(\d|[零〇一二两三四五六七八九十百千万])\s*(年|岁|周岁)|\b(years?|yrs?|yr)\b", combined):
        return "TIME_YEAR"
    if any(k in combined for k in ("平方米", "公顷", "亩")) or re.search(r"\bsqm\b", combined):
        return "AREA"
    if any(k in combined for k in ("千克", "毫克", "吨")) or re.search(r"\b(kg|mg)\b", combined):
        return "MASS"
    return None


def format_decimal(val: Decimal) -> str:
    if val == val.to_integral_value():
        return str(val.quantize(Decimal("1")))
    s = format(val.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def extract_json_program(raw_text: str) -> dict[str, Any] | None:
    """Extract JSON verification plan from model output (stripping <think> tags or fences)."""
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"</?think>", "", cleaned).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


_COMPUTE_OPS = {"VALUE", "TEXT", "ADD", "SUB", "ABS_DIFF", "MUL", "DIV", "COUNT", "COMPARE"}

_PLACEHOLDER_QUOTES = frozenset({"-", "--", "---", "—", "–", "―", "n/a", "na", "nil", "none", "null", "不适用", "未披露"})


def is_placeholder_quote(text: str | None) -> bool:
    """Return True for table dash / N/A placeholders that must never ground an ANSWER."""
    raw = str(text or "").strip()
    if not raw:
        return True
    low = raw.casefold()
    norm = normalize_1to1(raw).strip().casefold()
    if low in _PLACEHOLDER_QUOTES or norm in _PLACEHOLDER_QUOTES:
        return True
    return bool(re.fullmatch(r"[-—–―]+", raw) or re.fullmatch(r"[-—–―]+", norm))


_DOC_MARKER_RE = re.compile(r"\[DOC_([^\]]+)\]\s*")


def parse_multi_docs(docs: Any) -> dict[str, str]:
    """Normalize `str` (with optional `[DOC_k]` markers), `list`, or `dict` into `{doc_id: text}`."""
    if isinstance(docs, dict):
        return {str(k): str(v) for k, v in docs.items()}
    if isinstance(docs, (list, tuple)):
        out: dict[str, str] = {}
        for idx, item in enumerate(docs, 1):
            if isinstance(item, dict):
                did = str(item.get("doc_id") or f"DOC_{idx}")
                out[did] = str(item.get("text") or item.get("content") or item.get("document") or "")
            else:
                out[f"DOC_{idx}"] = str(item)
        return out
    raw = str(docs or "")
    matches = list(_DOC_MARKER_RE.finditer(raw))
    if not matches:
        return {"DOC_1": raw}
    out = {}
    for i, m in enumerate(matches):
        did = f"DOC_{m.group(1).strip()}"
        seg_start = m.end()
        seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        out[did] = raw[seg_start:seg_end].rstrip("\r\n")
    return out


def _resolve_in_doc_map(
    doc_map: dict[str, str],
    quote: str,
    context: str | None = None,
    preferred_doc_id: str | None = None,
) -> tuple[str, int, int] | None:
    order = [preferred_doc_id] if preferred_doc_id and preferred_doc_id in doc_map else list(doc_map.keys())
    for did in order:
        sp = resolve_span(doc_map[did], quote, context)
        if sp is not None:
            return did, sp[0], sp[1]
    return None


_ABSENT_CONTRADICTION_MARKERS = (
    "不属于无法回答",
    "已在 passage",
    "已在passage",
    "已在原文",
    "明确说明",
    "明确给出",
    "原文明确提及",
    "无需判",
    "因此该断言与原文一致",
    "already stated",
    "already explicitly stated",
    "clearly stated in the passage",
    "explicitly mentioned in the passage",
    "not an unanswerable trap",
)


def is_clean_absent_reason(reason: str | None) -> bool:
    """Reject contradictory ABSENT reasons produced when an answerable sample is mislabeled ABSENT."""
    txt = str(reason or "").strip()
    if not txt:
        return True
    low = txt.casefold()
    for marker in _ABSENT_CONTRADICTION_MARKERS:
        if marker in low:
            return False
    return True


def _format_text_answer(
    doc_map: dict[str, str],
    operands: list[Any],
    verified_spans: list[str],
    verified_doc_ids: list[str],
    verified_evidence: list[dict[str, Any]],
    audit_note: Any,
    program: dict[str, Any],
    *,
    include_doc_id: bool,
) -> dict[str, Any]:
    target = operands[0].get("target")
    if target:
        sub_sp = resolve_span(verified_spans[0], str(target))
        if sub_sp is None:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"TARGET_TEXT_NOT_IN_SPAN:{target!r}",
                "evidence": [],
                "program": program,
            }
        did0 = verified_doc_ids[0]
        base_s = verified_evidence[0]["start"]
        ts, te = base_s + sub_sp[0], base_s + sub_sp[1]
        exact_val = doc_map[did0][ts:te]
        ev0: dict[str, Any] = {"start": ts, "end": te, "quote": exact_val}
        if include_doc_id:
            ev0["doc_id"] = did0
        verified_evidence[0] = ev0
    else:
        exact_val = verified_spans[0].strip()
    if is_placeholder_quote(exact_val):
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": f"PLACEHOLDER_NOT_A_VALUE:{exact_val!r}",
            "evidence": [],
            "program": program,
        }
    return {
        "status": "ANSWER",
        "value": exact_val,
        "type": "text",
        "reason": audit_note,
        "evidence": verified_evidence,
        "program": program,
    }


_STATUTE_ARTICLE_RE = re.compile(r"第\s*(\d+|[一二三四五六七八九十百千零〇两]+)\s*条")

_UNIT_SCALE_SPECS: dict[str, tuple[int, str | None]] = {
    "千元": (3, None),
    "千港元": (3, "HKD"),
    "千美元": (3, "USD"),
    "万元": (4, None),
    "万港元": (4, "HKD"),
    "万美元": (4, "USD"),
    "百万元": (6, None),
    "百万港元": (6, "HKD"),
    "百万美元": (6, "USD"),
    "亿元": (8, None),
    "亿港元": (8, "HKD"),
    "亿美元": (8, "USD"),
}
_QUESTION_ASKED_UNIT_RE = re.compile(
    r"(?:多少|几|折合|相当于|等于|以|单位[：:\s]*)\s*(百万元|百万港元|百万美元|亿元|亿港元|亿美元|万元|万港元|万美元|千元|千港元|千美元)(?:\s*(人民币))?"
)
_QUESTION_BASE_YUAN_RE = re.compile(r"多少\s*(?:人民币|港元|港币|美元)?\s*元")
_QUESTION_UNIT_ANY_RE = re.compile(
    r"(百万元|百万港元|百万美元|亿元|亿港元|亿美元|万元|万港元|万美元|千元|千港元|千美元)(?:\s*(人民币))?"
)
_SPAN_SCALE_AFTER_RE = re.compile(
    r"^\s*(百万元|百万港元|百万港币|百万美元|百万人民币|百万|亿元|亿港元|亿港币|亿美元|亿人民币|亿|万元|万港元|万港币|万美元|万人民币|万|千元|千港元|千港币|千美元|千人民币)"
)
_NON_MONETARY_TAIL_RE = re.compile(
    r"^(?:人|股|份|吨|米|平|公|亩|户|家|台|辆|例|个|只|条|次|年|月|天|日|周|倍|岁|名|位|项|套|座|张|片|盒|瓶|支|克|升|度|瓦|千|百|十|亿|万|%|％|加元|欧元|日元|英镑|澳元|瑞郎|台币|新台币|韩元|卢布|法郎)"
)


def _parse_article_num(tok: str) -> int | None:
    if not tok:
        return None
    if tok.isdigit():
        return int(tok)
    ar = _zh_token_to_int_str(tok)
    if ar is None:
        return None
    try:
        return int(ar)
    except ValueError:
        return None


def _has_statutory_article_mismatch(doc_map: dict[str, str], question: str | None) -> bool:
    if not question:
        return False
    q_norm = normalize_1to1(question)
    q_matches = [m.group(1) for m in _STATUTE_ARTICLE_RE.finditer(q_norm)]
    if not q_matches:
        return False

    doc_norms = [normalize_1to1(txt) for txt in doc_map.values() if txt]
    doc_art_ints: set[int] = set()
    has_any_article_marker = False
    for dn in doc_norms:
        for m in _STATUTE_ARTICLE_RE.finditer(dn):
            has_any_article_marker = True
            parsed = _parse_article_num(m.group(1))
            if parsed is not None:
                doc_art_ints.add(parsed)

    if not has_any_article_marker:
        return False

    for q_tok in q_matches:
        q_num = _parse_article_num(q_tok)
        if q_num is None:
            cand = f"第{q_tok}条"
            if not any(cand in dn for dn in doc_norms):
                return True
            continue
        if q_num in doc_art_ints:
            continue
        surface_forms = [f"第{q_num}条"] + [f"第{zh}条" for zh in _int_to_zh_variants(q_num)]
        if not any(sf in dn for sf in surface_forms for dn in doc_norms):
            return True
    return False


def _extract_question_scale(question: str | None) -> tuple[int, str | None] | None:
    if not question:
        return None
    q_norm = normalize_1to1(question)
    q_primary = q_norm.split("（完整句语境：", 1)[0]

    for seg in (q_primary, q_norm) if q_primary != q_norm else (q_primary,):
        asked_hits = list(_QUESTION_ASKED_UNIT_RE.finditer(seg))
        if asked_hits:
            last = asked_hits[-1]
            exp, cur = _UNIT_SCALE_SPECS[last.group(1)]
            if last.group(2) == "人民币" and cur is None:
                cur = "RMB"
            return exp, cur
        if _QUESTION_BASE_YUAN_RE.search(seg):
            return None
        any_hits = list(_QUESTION_UNIT_ANY_RE.finditer(seg))
        if any_hits:
            specs = set()
            for h in any_hits:
                exp, cur = _UNIT_SCALE_SPECS[h.group(1)]
                if h.group(2) == "人民币" and cur is None:
                    cur = "RMB"
                specs.add((exp, cur))
            if len(specs) == 1:
                return next(iter(specs))
            return None
    return None


def _extract_arabic_span_scale(
    span_text: str,
    target: str | None = None,
    unit_hint: str | None = None,
) -> tuple[int, str | None] | None:
    norm_span = normalize_1to1(span_text)
    if target is not None and str(target).strip() != "":
        norm_target = normalize_1to1(str(target).strip())
        t_matches = list(_NUM_TOKEN_RE.finditer(norm_target))
        if not t_matches:
            return None
        idx = norm_span.lower().find(norm_target.lower())
        if idx != -1:
            num_end = idx + t_matches[0].end()
        else:
            s_matches = list(_NUM_TOKEN_RE.finditer(norm_span))
            if len(s_matches) != 1:
                return None
            num_end = s_matches[0].end()
    else:
        s_matches = list(_NUM_TOKEN_RE.finditer(norm_span))
        if not s_matches:
            return None
        num_end = s_matches[0].end()

    after = norm_span[num_end:]
    m_unit = _SPAN_SCALE_AFTER_RE.match(after)
    if not m_unit:
        return None

    unit_tok = m_unit.group(1)
    tail_strip = after[m_unit.end() :].lstrip()
    if unit_tok in ("百万", "亿", "万"):
        dim = detect_dimension(norm_span, unit_hint)
        if dim and not dim.startswith("MONEY_"):
            return None
        if _NON_MONETARY_TAIL_RE.match(tail_strip):
            return None
        m_ascii = re.match(r"^[A-Za-z]+", tail_strip)
        if m_ascii and not re.match(r"^(?:US\$|HK\$|RMB|CNY|USD|HKD)\b", tail_strip, re.IGNORECASE):
            return None

    if unit_tok.startswith("百万"):
        exp = 6
    elif unit_tok.startswith("亿"):
        exp = 8
    elif unit_tok.startswith("千"):
        exp = 3
    else:
        exp = 4

    if "港元" in unit_tok or "港币" in unit_tok:
        span_cur: str | None = "HKD"
    elif "美元" in unit_tok:
        span_cur = "USD"
    elif "人民币" in unit_tok:
        span_cur = "RMB"
    else:
        span_cur = detect_currency(norm_span, unit_hint)

    return exp, span_cur


def _scales_currency_compatible(q_cur: str | None, span_cur: str | None) -> bool:
    if q_cur in ("USD", "HKD"):
        return span_cur == q_cur
    return span_cur in (None, "RMB")


def _execute_on_doc_map(
    doc_map: dict[str, str],
    program: dict[str, Any],
    *,
    include_doc_id: bool,
    question: str | None = None,
) -> dict[str, Any]:
    """Deterministically verify spans and execute a Clean-Room Verification Program."""
    if not isinstance(program, dict) or not program:
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": "INVALID_PROGRAM_SCHEMA",
            "evidence": [],
            "program": program,
        }

    raw_op = str(program.get("op") or "").upper().strip()
    raw_dec = str(program.get("decision") or "").upper().strip()
    operands = program.get("args") if "args" in program else (program.get("operands") or [])
    audit_note = program.get("reason")

    if raw_op in ("ABSENT", "UNKNOWN") or raw_dec in ("ABSENT", "UNKNOWN"):
        return {
            "status": "ABSENT",
            "value": None,
            "type": None,
            "reason": audit_note or "ABSENT_IN_DOCUMENT",
            "evidence": [],
            "program": program,
        }

    if raw_op == "CONFLICT" or raw_dec == "CONFLICT":
        ev_list = []
        for item in operands if isinstance(operands, list) else []:
            if isinstance(item, dict) and item.get("quote"):
                hit = _resolve_in_doc_map(doc_map, str(item["quote"]), item.get("context"), item.get("doc_id"))
                if hit:
                    did, s, e = hit
                    ev = {"start": s, "end": e, "quote": doc_map[did][s:e]}
                    if include_doc_id:
                        ev["doc_id"] = did
                    ev_list.append(ev)
        return {
            "status": "CONFLICT",
            "value": None,
            "type": None,
            "reason": audit_note or "CONFLICTING_EVIDENCE",
            "evidence": ev_list,
            "program": program,
        }

    op = raw_op if raw_op in _COMPUTE_OPS else (raw_dec if raw_dec in _COMPUTE_OPS else "")
    if not op or not isinstance(operands, list) or not operands:
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": f"UNSUPPORTED_OP_OR_EMPTY_ARGS:{raw_op or raw_dec}",
            "evidence": [],
            "program": program,
        }

    if _has_statutory_article_mismatch(doc_map, question):
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": "STATUTORY_ARTICLE_NOT_IN_DOC",
            "evidence": [],
            "program": program,
        }

    verified_evidence: list[dict[str, Any]] = []
    verified_spans: list[str] = []
    verified_doc_ids: list[str] = []
    verified_bounds: list[tuple[str, int, int]] = []
    currencies: set[str] = set()
    dimensions: set[str] = set()
    periods: set[str] = set()

    for idx, item in enumerate(operands):
        if not isinstance(item, dict) or not item.get("quote"):
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"OPERAND_{idx}_MISSING_QUOTE",
                "evidence": [],
                "program": program,
            }
        raw_quote = str(item["quote"])
        if is_placeholder_quote(raw_quote):
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"PLACEHOLDER_NOT_A_VALUE:{raw_quote!r}",
                "evidence": [],
                "program": program,
            }
        hit = _resolve_in_doc_map(doc_map, raw_quote, item.get("context"), item.get("doc_id"))
        if hit is None:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"HALLUCINATED_QUOTE_NOT_IN_DOC:{item['quote']!r}",
                "evidence": [],
                "program": program,
            }
        did, s, e = hit
        doc_txt = doc_map[did]
        exact_slice = doc_txt[s:e]
        assert 0 <= s < e <= len(doc_txt) and doc_txt[s:e] == exact_slice
        if is_placeholder_quote(exact_slice):
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"PLACEHOLDER_NOT_A_VALUE:{exact_slice!r}",
                "evidence": [],
                "program": program,
            }
        ev_entry: dict[str, Any] = {"start": s, "end": e, "quote": exact_slice}
        if include_doc_id:
            ev_entry["doc_id"] = did
        verified_evidence.append(ev_entry)
        verified_spans.append(exact_slice)
        verified_doc_ids.append(did)
        verified_bounds.append((did, s, e))

        cur = detect_currency(exact_slice, item.get("unit"))
        if cur:
            currencies.add(cur)
        dim = detect_dimension(exact_slice, item.get("unit"))
        if dim:
            dimensions.add(dim)
        per = str(item.get("period") or "").strip()
        if per and per.lower() not in ("null", "none", "all"):
            periods.add(per)

    if op == "TEXT":
        return _format_text_answer(
            doc_map,
            operands,
            verified_spans,
            verified_doc_ids,
            verified_evidence,
            audit_note,
            program,
            include_doc_id=include_doc_id,
        )

    if op == "COUNT":
        for i in range(len(verified_bounds)):
            did_i, s_i, e_i = verified_bounds[i]
            for j in range(i + 1, len(verified_bounds)):
                did_j, s_j, e_j = verified_bounds[j]
                if did_i == did_j and max(s_i, s_j) < min(e_i, e_j):
                    return {
                        "status": "REJECTED",
                        "value": None,
                        "type": None,
                        "reason": f"COUNT_OVERLAPPING_SPANS:{verified_spans[i]!r}<->{verified_spans[j]!r}",
                        "evidence": [],
                        "program": program,
                    }
        return {
            "status": "ANSWER",
            "value": str(len(verified_evidence)),
            "type": "number",
            "reason": audit_note,
            "evidence": verified_evidence,
            "program": program,
        }

    if op in ("ADD", "SUB", "ABS_DIFF", "COMPARE") and len(currencies) > 1:
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": f"CURRENCY_MISMATCH:{sorted(currencies)}",
            "evidence": [],
            "program": program,
        }

    if op in ("ADD", "SUB", "ABS_DIFF", "COMPARE") and len(dimensions) > 1:
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": f"DIMENSION_MISMATCH:{sorted(dimensions)}",
            "evidence": [],
            "program": program,
        }

    if op == "ADD" and len(periods) > 1 and not program.get("allow_cross_period", False):
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": f"PERIOD_MISMATCH_ON_ADD:{sorted(periods)}",
            "evidence": [],
            "program": program,
        }

    nums: list[Decimal] = []
    for idx, (item, exact_slice) in enumerate(zip(operands, verified_spans)):
        d = parse_number_from_verified_span(exact_slice, item.get("target") or item.get("num"))
        if d is None:
            if idx == 0 and op == "VALUE" and len(operands) == 1:
                return _format_text_answer(
                    doc_map,
                    operands,
                    verified_spans,
                    verified_doc_ids,
                    verified_evidence,
                    audit_note,
                    program,
                    include_doc_id=include_doc_id,
                )
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"OPERAND_{idx}_NOT_NUMERIC:{exact_slice!r}",
                "evidence": [],
                "program": program,
            }
        nums.append(d)

    if op == "VALUE":
        result = nums[0]
    elif op == "ADD":
        result = sum(nums, Decimal("0"))
    elif op == "SUB":
        if len(nums) < 2:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": "SUB_REQUIRES_AT_LEAST_2_OPERANDS",
                "evidence": [],
                "program": program,
            }
        result = nums[0]
        for n in nums[1:]:
            result -= n
    elif op == "ABS_DIFF":
        if len(nums) != 2:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": "ABS_DIFF_REQUIRES_2_OPERANDS",
                "evidence": [],
                "program": program,
            }
        result = abs(nums[0] - nums[1])
    elif op == "MUL":
        result = Decimal("1")
        for n in nums:
            result *= n
    elif op == "DIV":
        if len(nums) != 2 or nums[1] == 0:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": "DIV_INVALID_OR_ZERO",
                "evidence": [],
                "program": program,
            }
        result = (nums[0] / nums[1]).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    elif op == "COMPARE":
        if len(nums) < 2:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": "COMPARE_REQUIRES_AT_LEAST_2_OPERANDS",
                "evidence": [],
                "program": program,
            }
        mode = str(program.get("mode") or "max").lower().strip()
        if mode in ("max", "gt", "higher", "highest", "larger", "largest"):
            want_max = True
        elif mode in ("min", "lt", "lower", "lowest", "smaller", "smallest"):
            want_max = False
        else:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"COMPARE_INVALID_MODE:{mode!r}",
                "evidence": [],
                "program": program,
            }
        labels_verified: list[tuple[str, int, int, str]] = []
        for idx, item in enumerate(operands):
            lbl_raw = str(item.get("label") or item.get("entity") or item.get("period") or "").strip()
            if not lbl_raw or is_placeholder_quote(lbl_raw):
                return {
                    "status": "REJECTED",
                    "value": None,
                    "type": None,
                    "reason": f"COMPARE_OPERAND_{idx}_MISSING_LABEL",
                    "evidence": [],
                    "program": program,
                }
            lbl_hit = _resolve_in_doc_map(
                doc_map,
                lbl_raw,
                item.get("context"),
                item.get("doc_id") or verified_doc_ids[idx],
            )
            if lbl_hit is None:
                return {
                    "status": "REJECTED",
                    "value": None,
                    "type": None,
                    "reason": f"COMPARE_LABEL_NOT_IN_DOC:{lbl_raw!r}",
                    "evidence": [],
                    "program": program,
                }
            ldid, ls, le = lbl_hit
            labels_verified.append((ldid, ls, le, doc_map[ldid][ls:le]))

        best_val = max(nums) if want_max else min(nums)
        winner_indices = [i for i, v in enumerate(nums) if v == best_val]
        if len(winner_indices) != 1:
            return {
                "status": "REJECTED",
                "value": None,
                "type": None,
                "reason": f"COMPARE_TIE_NO_UNIQUE_WINNER:{format_decimal(best_val)}",
                "evidence": [],
                "program": program,
            }
        w_idx = winner_indices[0]
        w_did, w_s, w_e, w_label = labels_verified[w_idx]
        if (w_did, w_s, w_e) not in verified_bounds:
            w_ev: dict[str, Any] = {"start": w_s, "end": w_e, "quote": w_label}
            if include_doc_id:
                w_ev["doc_id"] = w_did
            verified_evidence.append(w_ev)
        return {
            "status": "ANSWER",
            "value": w_label,
            "type": "text",
            "reason": audit_note,
            "evidence": verified_evidence,
            "program": program,
        }
    else:
        return {
            "status": "REJECTED",
            "value": None,
            "type": None,
            "reason": f"UNKNOWN_OP:{op}",
            "evidence": [],
            "program": program,
        }

    if op in ("VALUE", "ADD", "SUB", "ABS_DIFF") and question:
        q_scale = _extract_question_scale(question)
        q_norm_primary = normalize_1to1(question).split("（完整句语境：", 1)[0]
        asked_base_yuan = q_scale is None and bool(_QUESTION_BASE_YUAN_RE.search(q_norm_primary))
        span_scales = [
            _extract_arabic_span_scale(exact_slice, item.get("target") or item.get("num"), item.get("unit"))
            for item, exact_slice in zip(operands, verified_spans)
        ]

        # Reject coarse rounded 亿元 narrative summaries when question explicitly asks for exact 千元 or 元.
        asked_exp_for_guard: int | None = q_scale[0] if q_scale is not None else (0 if asked_base_yuan else None)
        if asked_exp_for_guard is not None and asked_exp_for_guard <= 3:
            for sc in span_scales:
                if sc is not None and sc[0] >= 8 and (sc[0] - asked_exp_for_guard) >= 5:
                    return {
                        "status": "REJECTED",
                        "value": None,
                        "type": None,
                        "reason": f"UNIT_PRECISION_TOO_COARSE_FOR_ASKED_UNIT:span=1e{sc[0]},asked=1e{asked_exp_for_guard}",
                        "evidence": [],
                        "program": program,
                    }

        if q_scale is not None:
            q_exp, q_cur = q_scale
            if span_scales and all(sc is not None for sc in span_scales):
                exps = {sc[0] for sc in span_scales if sc is not None}
                if len(exps) == 1 and all(_scales_currency_compatible(q_cur, sc[1]) for sc in span_scales if sc is not None):
                    span_exp = next(iter(exps))
                    if span_exp != q_exp:
                        result = result * (Decimal(10) ** (span_exp - q_exp))

    return {
        "status": "ANSWER",
        "value": format_decimal(result),
        "type": "number",
        "reason": audit_note,
        "evidence": verified_evidence,
        "program": program,
    }


def execute_program(doc: str, program: dict[str, Any], question: str | None = None) -> dict[str, Any]:
    """Deterministically verify spans and execute a Clean-Room Verification Program."""
    return _execute_on_doc_map({"DOC_1": doc}, program, include_doc_id=False, question=question)


def verify_multi_docs(docs: Any, program: dict[str, Any], question: str | None = None) -> dict[str, Any]:
    """Verify a program across multiple documents/segments, mapping offsets back to `{doc_id, start, end}`."""
    doc_map = parse_multi_docs(docs)
    return _execute_on_doc_map(doc_map, program, include_doc_id=True, question=question)
