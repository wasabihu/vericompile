"""Optional Apple Silicon MLX local compiler runner for VeriCompile (Apache-2.0).

Requires optional extras: `pip install "vericompile[mlx]"`
Features:
  - Zero-copy immutable SYSTEM_PROMPT KV prefix cache (skips ~1,072 system tokens per query)
  - Wide-table column + row focusing with zero-false-ABSENT unpruned fallback
  - Error-guided single compiler retry + automatic `mx.clear_cache()` memory hygiene
"""
from __future__ import annotations

import time
from typing import Any

from . import prompt as prompt_mod
from . import verifier


class LocalMLXCompiler:
    """Run any MLX-compatible Qwen3 / chat model as a local zero-cloud VeriCompile backend."""

    def __init__(
        self,
        model_id: str = "wasabihu/VeriCompile-Reader-1.7B-MLX-8bit",
        adapter_path: str | None = None,
    ) -> None:
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        self.model_id = model_id
        self.adapter_path = adapter_path
        self._mx = mx
        self._mlx_lm = mlx_lm
        self._make_prompt_cache = make_prompt_cache
        self._sampler = make_sampler(temp=0.0)

        t0 = time.monotonic()
        self.model, self.tokenizer = mlx_lm.load(model_id, adapter_path=adapter_path)
        self.load_seconds = round(time.monotonic() - t0, 3)

        self._sys_prefix_ids: list[int] | None = None
        self._sys_kv_pairs: list[tuple[Any, Any]] | None = None
        self._init_sys_prompt_cache()

    def _init_sys_prompt_cache(self) -> None:
        try:
            mx = self._mx
            sys_msgs = [{"role": "system", "content": prompt_mod.SYSTEM_PROMPT}]
            try:
                sys_str = self.tokenizer.apply_chat_template(
                    sys_msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            except TypeError:
                sys_str = self.tokenizer.apply_chat_template(
                    sys_msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            sys_ids = self.tokenizer.encode(sys_str)
            if len(sys_ids) < 32:
                return
            base_cache = self._make_prompt_cache(self.model)
            self.model(mx.array([sys_ids], dtype=mx.int32), cache=base_cache)
            mx.eval([c.state for c in base_cache])
            sys_len = len(sys_ids)
            pairs = [(c.keys[..., :sys_len, :], c.values[..., :sys_len, :]) for c in base_cache]
            mx.eval([x for pair in pairs for x in pair])
            self._sys_prefix_ids = sys_ids
            self._sys_kv_pairs = pairs
            mx.clear_cache()
        except Exception:
            self._sys_prefix_ids = None
            self._sys_kv_pairs = None

    def _generate_fast(self, prompt_text: str, *, max_tokens: int) -> str:
        mx = getattr(self, "_mx", None)
        sys_prefix_ids = getattr(self, "_sys_prefix_ids", None)
        sys_kv_pairs = getattr(self, "_sys_kv_pairs", None)
        if mx is not None and sys_prefix_ids is not None and sys_kv_pairs is not None:
            full_ids = self.tokenizer.encode(prompt_text)
            sys_len = len(sys_prefix_ids)
            if len(full_ids) > sys_len and full_ids[:sys_len] == sys_prefix_ids:
                pc = self._make_prompt_cache(self.model)
                for c, (sk, sv) in zip(pc, sys_kv_pairs):
                    c.keys = sk
                    c.values = sv
                    c.offset = sys_len
                try:
                    return self._mlx_lm.generate(
                        self.model,
                        self.tokenizer,
                        prompt=full_ids[sys_len:],
                        max_tokens=max_tokens,
                        sampler=self._sampler,
                        prompt_cache=pc,
                    )
                finally:
                    del pc
                    mx.clear_cache()
        try:
            return self._mlx_lm.generate(
                self.model,
                self.tokenizer,
                prompt=prompt_text,
                max_tokens=max_tokens,
                sampler=self._sampler,
            )
        finally:
            if mx is not None:
                mx.clear_cache()

    def _build_chat_prompt(self, messages: list[dict[str, str]], enable_thinking: bool) -> str:
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        if not enable_thinking and not text.rstrip().endswith("</think>"):
            text = text + "<think>\n\n</think>\n\n"
        return text

    def compile_and_verify(
        self,
        document: str,
        question: str,
        *,
        enable_thinking: bool = False,
        max_tokens: int = 180,
        max_retries: int = 1,
        prune_rows: bool = True,
    ) -> dict[str, Any]:
        suffix = "" if enable_thinking else " /no_think"
        col_doc = prompt_mod.focus_wide_tables_for_prompt(document, question)
        did_prune = False
        if prune_rows:
            prompt_doc, did_prune = prompt_mod.prune_long_tables_for_prompt(col_doc, question)
        else:
            prompt_doc = col_doc

        messages = [
            {"role": "system", "content": prompt_mod.SYSTEM_PROMPT},
            {"role": "user", "content": f"SOURCE DOCUMENT:\n{prompt_doc}\n\nQUESTION:\n{question}{suffix}"},
        ]
        t0 = time.monotonic()
        raw_out = self._generate_fast(self._build_chat_prompt(messages, enable_thinking), max_tokens=max_tokens)
        compile_ms = (time.monotonic() - t0) * 1000.0

        prog = verifier.extract_json_program(raw_out)
        t1 = time.monotonic()
        exec_res = verifier.execute_program(document, prog if prog is not None else {}, question=question)
        exec_ms = (time.monotonic() - t1) * 1000.0

        unpruned_fallback = False
        need_unpruned = False
        if did_prune and exec_res["status"] == "REJECTED":
            need_unpruned = True
        elif did_prune and exec_res["status"] == "ABSENT":
            need_unpruned = prompt_mod.should_retry_unpruned_absent(question, col_doc, prompt_doc)

        if need_unpruned:
            unpruned_fallback = True
            messages = [
                {"role": "system", "content": prompt_mod.SYSTEM_PROMPT},
                {"role": "user", "content": f"SOURCE DOCUMENT:\n{col_doc}\n\nQUESTION:\n{question}{suffix}"},
            ]
            tf0 = time.monotonic()
            raw_out = self._generate_fast(self._build_chat_prompt(messages, enable_thinking), max_tokens=max_tokens)
            compile_ms += (time.monotonic() - tf0) * 1000.0
            prog = verifier.extract_json_program(raw_out)
            tf1 = time.monotonic()
            exec_res = verifier.execute_program(document, prog if prog is not None else {}, question=question)
            exec_ms += (time.monotonic() - tf1) * 1000.0

        retries_used = 0
        initial_error: str | None = None
        retry_messages = list(messages)
        while exec_res["status"] == "REJECTED" and retries_used < max(0, int(max_retries)):
            if initial_error is None:
                initial_error = str(exec_res.get("reason") or "REJECTED")
            retries_used += 1
            retry_messages = retry_messages + [
                {"role": "assistant", "content": raw_out.strip()},
                {"role": "user", "content": prompt_mod.build_retry_note(str(exec_res.get("reason") or "")) + suffix},
            ]
            tr0 = time.monotonic()
            raw_out = self._generate_fast(self._build_chat_prompt(retry_messages, enable_thinking), max_tokens=max_tokens)
            compile_ms += (time.monotonic() - tr0) * 1000.0
            prog = verifier.extract_json_program(raw_out)
            tr1 = time.monotonic()
            exec_res = verifier.execute_program(document, prog if prog is not None else {}, question=question)
            exec_ms += (time.monotonic() - tr1) * 1000.0

        replay = verifier.execute_program(document, prog if prog is not None else {}, question=question)
        replay_identical = (
            replay["status"] == exec_res["status"]
            and replay["value"] == exec_res["value"]
            and replay["evidence"] == exec_res["evidence"]
        )
        sym: dict[str, Any] = {
            "program": prog,
            "raw_model_output": raw_out,
            "replay_identical": replay_identical,
            "retries_used": retries_used,
            "row_pruned": did_prune,
            "unpruned_fallback": unpruned_fallback,
        }
        if initial_error is not None:
            sym["initial_error"] = initial_error

        compile_ms_r = round(compile_ms, 1)
        exec_ms_r = round(exec_ms, 3)
        return {
            "model": self.model_id,
            "status": exec_res["status"],
            "value": exec_res["value"],
            "type": exec_res["type"],
            "reason": exec_res["reason"],
            "evidence": exec_res["evidence"],
            "symbolic": sym,
            "latency_ms": {
                "compile_ms": compile_ms_r,
                "execute_ms": exec_ms_r,
                "total_ms": round(compile_ms_r + exec_ms_r, 1),
            },
        }
