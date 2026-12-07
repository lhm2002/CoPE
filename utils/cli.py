import argparse
import hashlib
import math
import re
from pathlib import Path

METHODS = ("SparseGPT", "Wanda", "OBR", "Magnitude", "ADMM")
DEFAULT_ALPHA = 0.1


def parse_pruning_args(argv=None):
    parser = argparse.ArgumentParser(description="CoPE for post-training LLM pruning.")
    parser.add_argument("--llm_path", default="facebook/opt-125m")
    parser.add_argument("--tokenizer_path")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--calib_data", choices=("wikitext2", "c4"), default="wikitext2")
    parser.add_argument("--method", choices=METHODS, default="SparseGPT")
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--prunen", type=int, default=2, help="Weights kept per N:M group.")
    parser.add_argument("--prunem", type=int, default=4)
    parser.add_argument("--prune_blocksize", type=int, default=128)

    shifts = parser.add_mutually_exclusive_group()
    shifts.add_argument(
        "--cope",
        dest="shift_center",
        action="store_const",
        const="conditional_qk_shift",
        help="Enable CoPE (default).",
    )
    shifts.add_argument(
        "--no-cope",
        dest="shift_center",
        action="store_const",
        const="none",
        help="Use the unshifted pruning backend.",
    )
    shifts.add_argument(
        "--shift_center",
        type=str.lower,
        choices=("none", "residual_shift", "conditional_qk_shift"),
        help="Explicit shift ablation: none, residual only, or CoPE.",
    )
    parser.set_defaults(shift_center="conditional_qk_shift")
    parser.add_argument(
        "--alpha",
        "--shift_alpha",
        dest="shift_alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Shift strength for CoPE (default: 0.1).",
    )
    parser.add_argument(
        "--qk_shift_alpha", type=float, help="Override the conditional shift strength."
    )
    parser.add_argument("--qk_shift_damp", type=float, default=0.01)
    parser.add_argument("--qk_shift_max_ratio", type=float, default=0.25)
    parser.add_argument("--shift_ridge", type=float, default=0.0)
    parser.add_argument(
        "--shift_samples", type=int, default=0, help="0 uses all calibration sequences."
    )
    parser.add_argument(
        "--shift_scope",
        choices=("attention", "all"),
        default="attention",
        help="Only attention is shifted by default; all includes MLP for ablations.",
    )
    parser.add_argument(
        "--shift_skip_layers", nargs="+", help="Additional exact layer names to leave unshifted."
    )
    parser.add_argument("--target_layers", nargs="+", help="Only prune these exact layer names.")
    parser.add_argument(
        "--target_blocks", nargs="+", type=int, help="Only prune these zero-based block indices."
    )
    parser.add_argument("--qk_order", choices=("q_first", "k_first"), default="q_first")
    parser.add_argument(
        "--cross_row", action="store_true", help="Head-local Q/K compensation with SparseGPT."
    )
    parser.add_argument("--row_compensation_beta", type=float, default=1.0)
    parser.add_argument(
        "--true_sequential", action="store_true", help="Refresh statistics per projection group."
    )
    parser.add_argument("--stats_batch_size", type=int, default=1)
    parser.add_argument(
        "--metrics_score",
        choices=("auto", "wanda", "obs", "sparsegpt"),
        default="auto",
        help="OBR mask score (auto uses Wanda).",
    )
    parser.add_argument(
        "--act_order_col",
        action="store_true",
        help="Column activation ordering for unstructured pruning.",
    )
    parser.add_argument(
        "--act_order_row",
        action="store_true",
        help="Row activation ordering for cross-row compensation.",
    )
    parser.add_argument("--admm_iters", type=int, default=20)
    parser.add_argument("--admm_sparsify_steps", type=int, default=15)
    parser.add_argument("--admm_rho", type=float, default=1.0)
    parser.add_argument("--admm_mask_scope", choices=("row", "layer"), default="row")

    parser.add_argument(
        "--eval_fp", action="store_true", help="Evaluate the dense model without pruning."
    )
    parser.add_argument(
        "--skip_eval", action="store_true", help="Record pruning resources without evaluation."
    )
    lm_eval = parser.add_mutually_exclusive_group()
    lm_eval.add_argument(
        "--lm_eval", action="store_true", help="Enable optional zero-shot evaluation."
    )
    lm_eval.add_argument("--no_lm_eval", "--no-lm-eval", dest="lm_eval", action="store_false")
    parser.set_defaults(lm_eval=False)
    parser.add_argument("--lm_eval_batch_size", type=int, default=1)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "piqa",
            "hellaswag",
            "arc_easy",
            "arc_challenge",
            "winogrande",
            "lambada_openai",
            "lambada_standard",
            "openbookqa",
            "boolq",
        ],
    )
    parser.add_argument("--no_log_results", action="store_true")
    args = parser.parse_args(argv)

    for key in ("seqlen", "nsamples", "stats_batch_size", "prune_blocksize", "lm_eval_batch_size"):
        if getattr(args, key) < (2 if key == "seqlen" else 1):
            parser.error(f"Invalid --{key}.")
    if args.qk_shift_alpha is None:
        args.qk_shift_alpha = args.shift_alpha
    for key in (
        "shift_alpha",
        "qk_shift_alpha",
        "qk_shift_damp",
        "qk_shift_max_ratio",
        "shift_ridge",
        "row_compensation_beta",
        "admm_rho",
    ):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{key} must be finite and nonnegative.")
    if not 0 <= args.sparsity <= 1 or args.shift_samples < 0 or not 0 <= args.seed < 2**32:
        parser.error(
            "Require sparsity in [0, 1], nonnegative shift_samples and seed in [0, 2**32)."
        )
    if not 1 <= args.admm_sparsify_steps <= args.admm_iters or args.admm_rho <= 0:
        parser.error("Require admm_iters >= admm_sparsify_steps >= 1 and admm_rho > 0.")
    if args.prunen:
        if not 0 < args.prunen < args.prunem or args.prune_blocksize % args.prunem:
            parser.error("Invalid N:M pattern or pruning block size not divisible by M.")
        if not math.isclose(args.sparsity, 1 - args.prunen / args.prunem):
            parser.error("--sparsity must match the N:M removal fraction.")
        if args.act_order_col:
            parser.error("Column reordering does not preserve contiguous N:M groups.")
    elif args.prunem != 0:
        parser.error("Use --prunen 0 --prunem 0 for unstructured pruning.")
    if args.cross_row and args.method != "SparseGPT":
        parser.error("--cross_row requires --method SparseGPT.")
    if args.qk_order != "q_first" and args.shift_center != "conditional_qk_shift":
        parser.error("--qk_order k_first requires CoPE.")
    if args.target_blocks and any(index < 0 for index in args.target_blocks):
        parser.error("--target_blocks must be nonnegative.")
    if args.eval_fp and args.skip_eval:
        parser.error("--eval_fp cannot be used with --skip_eval.")

    if args.shift_skip_layers is not None:
        args.shift_skip_layers = list(
            dict.fromkeys(
                name
                for value in args.shift_skip_layers
                for name in re.split(r"[,\s]+", value)
                if name
            )
        )
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    args.tokenizer_path = args.tokenizer_path or args.llm_path
    args.llm_name = Path(args.llm_path).name
    tokenizer_id = hashlib.sha256(args.tokenizer_path.encode()).hexdigest()[:16]
    args.cache_model_id = tokenizer_id
    return args


def build_run_configs(args):
    keys = (
        "method",
        "sparsity",
        "prunen",
        "prunem",
        "shift_center",
        "shift_scope",
        "shift_alpha",
        "qk_shift_alpha",
        "qk_shift_damp",
        "qk_shift_max_ratio",
        "shift_ridge",
        "shift_samples",
        "shift_skip_layers",
        "row_compensation_beta",
        "cross_row",
        "qk_order",
        "true_sequential",
        "stats_batch_size",
        "metrics_score",
        "admm_iters",
        "admm_sparsify_steps",
        "admm_rho",
        "admm_mask_scope",
    )
    return {
        "pruning": {**{key: getattr(args, key) for key in keys}, "blocksize": args.prune_blocksize},
        "solver": {"act_order_col": args.act_order_col, "act_order_row": args.act_order_row},
        "numerical": {"replace": 1.0 / args.seqlen},
    }
