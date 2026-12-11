# [Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning][paper]

Official implementation of **CoPE**.

**Paper:** [![arXiv:2612.14972](https://img.shields.io/badge/arXiv-2612.14972-B31B1B?logo=arxiv&logoColor=white)][paper]

[paper]: https://arxiv.org/abs/2612.14972

CoPE is a post-training pruning method for decoder-only language models. It corrects
the weight target used by a pruning backend to account for activation errors from
earlier pruned layers and the coupling between query and key projections.

**Paper defaults:** `alpha=0.1` for both shifts; only attention projections are shifted.
Q, V, and the attention output projection receive Residual Shift. K receives a
conditional shift computed from the **already pruned Q**, including the activation
residual in its objective. K does not receive a second, independent Residual Shift.
MLP weights are still pruned by the selected backend, with no CoPE shift, including
in **Magnitude+CoPE** and **ADMM+CoPE**. For OPT, this means `fc1` and `fc2` stay unshifted.

## Installation

Use Python 3.11 or newer. Install a CUDA-enabled PyTorch build for large-model
experiments; CPU is suitable for the small tests below. The custom LLaMA/Qwen
adapters target Transformers 4.53.0. Supported model families: OPT, LLaMA,
Qwen2, and Qwen3.

```bash
git clone https://github.com/lhm2002/CoPE.git
cd CoPE
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. Use a local model
checkpoint or a Hugging Face model ID. For a gated checkpoint, accept the
model terms and authenticate separately. The repo does not distribute model
weights, tokenized data, or experiment logs. Calibration uses
[WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) by default;
perplexity is evaluated on WikiText-2 and [C4](https://huggingface.co/datasets/allenai/c4).

## Run one experiment

```bash
# SparseGPT+CoPE (defaults: Q→K, attention-only shifts, alpha=0.1,
# 2:4 sparsity, WikiText-2 calibration, 128 × 2048 tokens, seed 0)
python main.py --llm_path meta-llama/Llama-3.1-8B

# Same backend and calibration, with no CoPE target correction
python main.py --llm_path meta-llama/Llama-3.1-8B --no-cope

# Other pruning backends with CoPE enabled
python main.py --llm_path meta-llama/Llama-3.1-8B --method Magnitude
python main.py --llm_path meta-llama/Llama-3.1-8B --method ADMM
```

`--method` also supports `Wanda` and `OBR` (Optimal Brain Restoration). Pair each
CoPE run with `--no-cope` on the same backend. The ADMM backend is a gradual,
row-separable adaptation, not a full two-sided ADMM reproduction. Standard
Magnitude is weight-only; Magnitude+CoPE uses calibration for the shifted
attention projections but still uses plain weight magnitude on the MLP.

| Ablation | Options (relative to the default) |
| --- | --- |
| SparseGPT baseline | `--no-cope` |
| SparseGPT baseline + head-local cross-row compensation | `--no-cope --cross_row` |
| SparseGPT+CoPE + head-local cross-row compensation | `--cross_row` |
| CoPE K→Q | `--qk_order k_first` |
| Residual Shift without conditional Q/K shift | `--shift_center residual_shift` |
| True-sequential statistics | `--true_sequential` |
| All-linear shift ablation (not the paper default) | `--shift_scope all` |
| 50% unstructured sparsity | `--prunen 0 --prunem 0 --sparsity 0.5` |

`--alpha` sets both shift strengths unless `--qk_shift_alpha` overrides the
conditional one. True-sequential mode refreshes statistics between linear
projection groups; it is separate from the Q/K order, which always ensures the
fixed projection is pruned first. For RoPE models, the conditional solve uses a
global-moment approximation, with grouped-query aggregation where needed.

In N:M mode, **N is the number of retained weights** per group of M. SparseGPT
selects each N:M mask at group entry, after earlier column compensation. In
unstructured mode, SparseGPT sets one score threshold across all rows in each
column block, as in upstream SparseGPT. It masks all scores at or below the
threshold, so the realized sparsity can exceed the requested fraction. The
optional `--cross_row` solver retains its per-row budget on coupled Q/K
projections; other projections use the SparseGPT block threshold.

Use `--log_dir` to select an output directory. `cope_results.csv` contains a
compact comparison, and `cope_results.jsonl` records the full configuration and
metrics. Pruning time and CUDA allocator peaks exclude evaluation; end-to-end
pruning fields additionally include model loading and calibration setup. Peaks
are in GiB on the active device. Use `--skip_eval` for resource-only runs, or
`--lm_eval` for additional zero-shot accuracy. Zero-shot evaluation loads the
whole model on one device; start with `--lm_eval_batch_size 1` for larger models.
Increasing `--stats_batch_size` is a separate speed/memory tradeoff for pruning.
For a fair resource comparison, use separate processes, the same GPU and
checkpoint, and the same calibration cache state.

## Code and checks

- `main.py` — one-run CLI, evaluation, and resource reporting.
- `prune.py` — teacher/student calibration streams, attention shift routing, and conditional Q/K solve.
- `pruners/cope.py` — weight correction and sparse projection; `pruners/iterative.py` implements ADMM.
- `tests/` — CPU tests with synthetic tensors and tiny models. No downloads are required.

```bash
python -m unittest discover -s tests -v
```

See [Third-party notices](THIRD_PARTY_NOTICES.md) for model adapter attribution.
