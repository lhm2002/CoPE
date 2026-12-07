import csv
import json
import time
from pathlib import Path

import torch

from prune import prune_model
from utils.cli import build_run_configs, parse_pruning_args
from utils.common import find_layers, seed_everything
from utils.data_utils import get_calib_data
from utils.eval_utils import evaluate
from utils.model_utils import get_model, get_transformer_blocks
from utils.resources import PruningMemoryTracker, synchronize_cuda


def method_label(args):
    if args.eval_fp:
        return "Dense"
    label = args.method
    if args.shift_center == "conditional_qk_shift":
        label += "+CoPE"
    elif args.shift_center == "residual_shift":
        label += "+Residual Shift"
    if args.cross_row:
        label += "+CR"
    return label


def log_results(args, metrics):
    directory = Path(args.log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    record = {"variant": method_label(args), "config": vars(args), "metrics": metrics}
    with (directory / "cope_results.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")

    columns = (
        "wikitext2",
        "c4-new",
        "measured_sparsity",
        "pruning_seconds",
        "pruning_minutes",
        "end_to_end_pruning_seconds",
        "peak_gpu_allocated_gib",
        "peak_gpu_reserved_gib",
        "end_to_end_peak_gpu_allocated_gib",
        "end_to_end_peak_gpu_reserved_gib",
    )
    row = {
        "variant": record["variant"],
        "model": args.llm_path,
        "seed": args.seed,
        "sparsity": args.sparsity,
        "n": args.prunen,
        "m": args.prunem,
        "alpha": args.shift_alpha if args.shift_center != "none" and not args.eval_fp else None,
        "qk_alpha": args.qk_shift_alpha if "+CoPE" in record["variant"] else None,
        "shift_scope": args.shift_scope,
        "qk_order": args.qk_order,
        "true_sequential": args.true_sequential,
        **{key: metrics.get(key) for key in columns},
    }
    path = directory / "cope_results.csv"
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
def check_sparsity(model):
    zeros, total = 0, 0
    for block in get_transformer_blocks(model):
        for module in find_layers(block).values():
            weight = module.weight
            zeros += weight.numel() - weight.count_nonzero().item()
            total += weight.numel()
    return zeros / total if total else 0.0


def main(argv=None):
    args = parse_pruning_args(argv)
    seed_everything(args.seed)
    print(f"{method_label(args)} | {args.llm_path}", flush=True)
    tracker = PruningMemoryTracker()
    tracker.start()
    started = time.perf_counter()
    model = get_model(args.llm_path).eval()
    model.seqlen = args.seqlen
    metrics = {}

    if not args.eval_fp:
        shifts_active = (args.shift_center != "none" and args.shift_alpha != 0) or (
            args.shift_center == "conditional_qk_shift" and args.qk_shift_alpha != 0
        )
        weight_only = args.method == "Magnitude" and not shifts_active
        calibration = None if weight_only else get_calib_data(args)
        seed_everything(args.seed)
        tracker.begin_pruning()
        prune_started = time.perf_counter()
        prune_model(model, calibration, build_run_configs(args), args)
        synchronize_cuda()
        finished = time.perf_counter()
        elapsed = finished - prune_started
        metrics.update(tracker.finish())
        metrics.update(
            pruning_seconds=round(elapsed, 6),
            pruning_minutes=round(elapsed / 60, 6),
            end_to_end_pruning_seconds=round(finished - started, 6),
            measured_sparsity=round(check_sparsity(model), 6),
        )

    if not args.skip_eval:
        evaluation_started = time.perf_counter()
        metrics.update(evaluate(model, args))
        synchronize_cuda()
        metrics["evaluation_seconds"] = round(time.perf_counter() - evaluation_started, 6)
    metrics["evaluation_skipped"] = args.skip_eval
    metrics["torch_version"] = str(torch.__version__)
    if not args.no_log_results:
        log_results(args, metrics)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
