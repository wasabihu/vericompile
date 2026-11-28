"""Optional Apple Silicon MLX shared-prefix KV reranker (Apache-2.0).

Compatible with `wasabihu/VeriCorpus-Reranker-0.6B` and `Qwen/Qwen3-Reranker-*` models.
Requires optional extras: `pip install "vericompile[mlx]"`
"""
from __future__ import annotations

import math
from typing import Any

DEFAULT_RERANK_INSTRUCT = (
    "Given a financial analysis or legal compliance query, judge whether the Document "
    "matches the exact entity, fiscal period, accounting caliber (consolidated vs parent, "
    "GAAP/IFRS vs Non-IFRS/non-recurring adjusted, single-quarter vs cumulative, executive "
    "summary vs footnote detail), or exact statutory law and article requested."
)

RERANKER_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
RERANKER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class LocalMLXReranker:
    """Zero-cloud Apple Silicon MLX reranker with shared `<Instruct><Query>` KV prefix reuse."""

    def __init__(self, model_id: str = "wasabihu/VeriCorpus-Reranker-0.6B") -> None:
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.models.cache import make_prompt_cache

        self.model_id = model_id
        self._mx = mx
        self._make_prompt_cache = make_prompt_cache
        self.model, self.tokenizer = mlx_lm.load(str(model_id))
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.prefix_ids = self.tokenizer.encode(RERANKER_PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(RERANKER_SUFFIX, add_special_tokens=False)

    def score_documents(
        self,
        query: str,
        documents: list[str],
        *,
        instruct: str | None = None,
        max_length: int = 768,
    ) -> list[float]:
        mx = self._mx
        if not documents:
            return []
        eff_inst = (instruct or DEFAULT_RERANK_INSTRUCT).strip()
        shared_txt = f"<Instruct>: {eff_inst}\n<Query>: {query.strip()}\n<Document>: "
        shared_ids = self.prefix_ids + self.tokenizer.encode(shared_txt, add_special_tokens=False)
        plen = len(shared_ids)
        budget = max(32, max_length - plen - len(self.suffix_ids))

        if len(documents) >= 2:
            try:
                base_cache = self._make_prompt_cache(self.model)
                self.model(mx.array([shared_ids], dtype=mx.int32), cache=base_cache)
                mx.eval([c.state for c in base_cache])
                kv_pairs = [(c.keys[..., :plen, :], c.values[..., :plen, :]) for c in base_cache]
                mx.eval([x for pair in kv_pairs for x in pair])
                scores: list[float] = []
                for doc in documents:
                    d_ids = self.tokenizer.encode(doc.strip(), add_special_tokens=False)[:budget] + self.suffix_ids
                    pc = self._make_prompt_cache(self.model)
                    for c, (sk, sv) in zip(pc, kv_pairs):
                        c.keys = sk
                        c.values = sv
                        c.offset = plen
                    logits = self.model(mx.array([d_ids], dtype=mx.int32), cache=pc)[:, -1, :]
                    margin = float((logits[0, self.token_true_id] - logits[0, self.token_false_id]).item())
                    scores.append(round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin)))), 6))
                    del pc
                del kv_pairs, base_cache
                mx.clear_cache()
                return scores
            except Exception:
                mx.clear_cache()

        scores = []
        for doc in documents:
            ids = shared_ids + self.tokenizer.encode(doc.strip(), add_special_tokens=False)[:budget] + self.suffix_ids
            logits = self.model(mx.array([ids], dtype=mx.int32))[:, -1, :]
            margin = float((logits[0, self.token_true_id] - logits[0, self.token_false_id]).item())
            scores.append(round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin)))), 6))
        mx.clear_cache()
        return scores
