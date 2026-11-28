# VeriCompile

**零依赖神经符号防幻觉编译执行器：不让大模型自己报数字、做心算，而是强制它输出逐字引文 + JSON 符号程序，由确定性 Python 引擎校验原文坐标与精确运算。**

[English](README.md)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/core%20deps-0-brightgreen.svg)](pyproject.toml)

---

## 为什么做 VeriCompile？

在财报分析、法务合规和医学文献场景里，即便 RAG 检出了正确段落，大模型依然经常静默翻车：
- **口径偷换**：问「营业收入」却顺手抄了「营业总收入」，或拿正文里“约 115 亿元”的粗略约数替代附表里精确到千元的 `11,532,296`。
- **心算与负数出错**：漏看财报里的括号负数 `(4,120)`，或多位数加减算错最后两位。
- **硬编不拒答**：遇到尚未生效的会计准则（如 2017 年报里查 2019 年才生效的 IFRS 16 使用权资产）或空表 `-` / `N/A`，依然硬编一个数字。

**VeriCompile 改变了模型契约**：模型**不允许直接输出最终数值，也不允许自己算加减法**，只负责把问题编译成一行受限 JSON 指令（`op` + 原文逐字 `quote`）；核心执行器（纯 Python 标准库，0 外部依赖）负责：
1. **1-to-1 字符级原文校验**（`doc[start:end] == quote`，兼容繁简体与全半角且绝不破坏原始偏移量与 PDF `bbox` 映射）；
2. **精确 `Decimal` 算术**（支持括号负数 `(4,120) -> -4120`、中英文数词、多期极值比较）；
3. **跨币种 / 单位精度 / 法条条号防火墙**；
4. **无依据强制 `ABSENT` 拒答 + 0 Token 确定性重放**。

---

## 30 秒上手（零外部依赖）

```bash
git clone https://github.com/wasabihu/vericompile.git
cd vericompile
pip install -e .

# 无需模型与任何第三方包，直接跑内置验真演示
vericompile demo
```

可搭配**任意大模型 API**（OpenAI / Claude / DeepSeek / Ollama / vLLM）或 **Apple Silicon 本地 MLX** 使用，详见 [examples/quickstart_zero_dep.py](examples/quickstart_zero_dep.py) 与 [examples/openai_compat_example.py](examples/openai_compat_example.py)。

---

## 可选 Apple Silicon MLX 本地加速（`[mlx]`）

搭配我们同步开源的纯洁净 Apache-2.0 编译权重 **[`wasabihu/VeriCompile-Reader-1.7B-MLX-8bit`](https://huggingface.co/wasabihu/VeriCompile-Reader-1.7B-MLX-8bit)**（`1.83 GB`，仅用 `CC-BY-4.0` CUAD/EuropePMC + `SEC` 公开年报 + 中国公有领域法规 + 纯合成数据训练），可在 Apple Silicon Mac 上零云端开箱实跑：

```bash
pip install -e ".[mlx]"
```

```python
from vericompile.compiler_mlx import LocalMLXCompiler

compiler = LocalMLXCompiler("wasabihu/VeriCompile-Reader-1.7B-MLX-8bit")
res = compiler.compile_and_verify(doc, question)
print(res["status"], res["value"], res["evidence"])
```

- **`LocalMLXCompiler`**：默认对接 [`wasabihu/VeriCompile-Reader-1.7B-MLX-8bit`](https://huggingface.co/wasabihu/VeriCompile-Reader-1.7B-MLX-8bit)；启动时一次性预计算固定 `SYSTEM_PROMPT`（~1,072 tokens）的不可变 KV 前缀缓存，后续每次提问直接跳过系统提示词重算；内置宽表列聚焦 + 长表行裁剪（附零误拒自动回退原表门禁）与 `mx.clear_cache()` 内存回收。
- **`LocalMLXReranker`**：同一问题的多篇候选页共享 `<Instruct><Query>` KV 前缀，开箱兼容已开源的 Apache-2.0 纯洁净重排模型 [`wasabihu/VeriCorpus-Reranker-0.6B`](https://huggingface.co/wasabihu/VeriCorpus-Reranker-0.6B) 及 `Qwen/Qwen3-Reranker-*`。

---

## 实战参考数据（私有 10 年中港财报盲测复盘）

> 说明：因原始公司年报 PDF 与私有训练数据涉及再分发限制，本开源仓库**仅包含纯洁净 Apache-2.0 代码、Prompt 协议、验证执行器与评测示例**，不包含任何企业年报文件或私有 4B 权重。

在一套严格防泄漏的 24 题 2015–2022 跨会计准则（IFRS 16 / CAS 21 / CAS 14 / Non-IFRS / 括号亏损 / 蓄意拒答）测试集上（Apple M5 24 GB 本机完全离线）：
- **双 4B 旗舰精度**：从 v1 `20/24 (83.33%)` 提升至 **`23/24 (95.83%)`**，`ABSENT` 拒答 **`4/4 (100%)`**，全部答对数值 **100% 绑定原始 PDF 页码与 `bbox` 坐标**。
- **Apple M5 消费级推理提速**：通过 4-bit 量化减半显存告别换页、`rowid` 索引直查（`2,042ms → 19–54ms`）、System KV 前缀缓存与无损表裁剪，实测端到端延迟从换页时的 `82–123s` 降至 **`3.7–6.2s`**（中位数 `4.4s`，重复查询 LRU 缓存 `1ms`）。

---

## 本地可信证据开源生态

- **[sessfork](https://github.com/wasabihu/sessfork)** — 无头复用本机 Chrome 登录态，不抢前台窗口焦点。
- **[kbwall](https://github.com/wasabihu/kbwall)** — ~1 MB 纯 Rust 只读本地知识库 MCP 防火墙，输出 `xerj://` 字节偏移 URI。
- **[claimcite](https://github.com/wasabihu/claimcite)** — 零依赖引文与本地字节偏移逐字核验器（CLI + MCP）。
- **[vericorpus](https://github.com/wasabihu/vericorpus)** — 带签名公开语料与纯洁净 Hugging Face 全栈三件套权重（[`xerj-bilingual-fin-law-384`](https://huggingface.co/wasabihu/xerj-bilingual-fin-law-384) → [`VeriCorpus-Reranker-0.6B`](https://huggingface.co/wasabihu/VeriCorpus-Reranker-0.6B) → [`VeriCompile-Reader-1.7B-MLX-8bit`](https://huggingface.co/wasabihu/VeriCompile-Reader-1.7B-MLX-8bit)）。

## 开源协议

Apache License 2.0，详见 [LICENSE](LICENSE)。
