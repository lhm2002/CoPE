import copy
import functools

import torch

from pruners.cope import CoPEPruner
from pruners.sparsity import make_prune_mask
from utils.cli import DEFAULT_ALPHA
from utils.common import cleanup_memory, find_layers
from utils.model_utils import (
    cache_first_transformer_input,
    get_head_info,
    get_rotary_emb,
    get_transformer_blocks,
)

QKV_NAMES = {
    "query": "self_attn.q_proj",
    "key": "self_attn.k_proj",
    "value": "self_attn.v_proj",
}
RESIDUAL_SHIFT_CENTERS = {
    "residual_shift",
    "conditional_qk_shift",
}
QK_SHIFT_CENTERS = {"conditional_qk_shift"}


def _set_module_device(module, dev):
    module.to(dev)
    return module


def _move_tensor_kwargs(kwargs, dev):
    def move(value):
        if torch.is_tensor(value):
            return value.to(dev)
        if isinstance(value, (tuple, list)):
            return type(value)(move(item) for item in value)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        return value

    return {key: move(value) for key, value in kwargs.items()}


def _qk_projection_order(order="q_first"):
    if order == "q_first":
        return QKV_NAMES["query"], QKV_NAMES["key"]
    if order == "k_first":
        return QKV_NAMES["key"], QKV_NAMES["query"]
    raise ValueError(f"Unknown Q/K order: {order}")


def _shared_stat_groups(inputs, statistics):
    """Share statistics only for identical tensor views and prior histories.

    If previously shared inputs diverge on a later batch, split their histories
    before updating either accumulator. This keeps batching numerically faithful.
    """
    groups = {}
    for name, tensors in inputs.items():
        tensors = tensors if isinstance(tensors, tuple) else (tensors,)
        views = tuple(
            (
                t.untyped_storage().data_ptr(),
                t.storage_offset(),
                tuple(t.shape),
                tuple(t.stride()),
                t.dtype,
                t.device,
                t._version,
            )
            for t in tensors
        )
        previous = statistics.get(name)
        key = (id(previous), views)
        if key not in groups:
            groups[key] = [[], tensors, previous]
        groups[key][0].append(name)
    seen = set()
    for group in groups.values():
        previous = group[2]
        if previous is not None:
            if id(previous) in seen:
                group[2] = copy.deepcopy(previous)
            seen.add(id(previous))
    return groups.values()


def _ordered_layer_names(
    layer_names,
    qk_shift_enabled=False,
    qk_order="q_first",
):
    layer_names = list(layer_names)
    if qk_shift_enabled:
        preferred = _qk_projection_order(qk_order)
    else:
        return layer_names
    return [name for name in preferred if name in layer_names] + [
        name for name in layer_names if name not in preferred
    ]


def _true_sequential_groups(
    layer_names,
    qk_shift_enabled=False,
    qk_order="q_first",
):
    """Return SparseGPT-style sub-layer groups inside a Transformer block."""
    remaining = list(layer_names)
    layer_set = set(remaining)
    groups = []
    if qk_shift_enabled:
        qkv_group = [*_qk_projection_order(qk_order), QKV_NAMES["value"]]
    else:
        qkv_group = [
            QKV_NAMES["key"],
            QKV_NAMES["value"],
            QKV_NAMES["query"],
        ]
    candidates = [
        qkv_group,
        ["self_attn.o_proj", "self_attn.out_proj"],
        ["mlp.up_proj", "mlp.gate_proj", "fc1"],
        ["mlp.down_proj", "fc2"],
    ]

    seen = set()
    for candidate in candidates:
        group = [name for name in candidate if name in layer_set and name not in seen]
        if group:
            groups.append(group)
            seen.update(group)

    tail = [name for name in remaining if name not in seen]
    if tail:
        groups.append(tail)
    return groups


def resolve_layer_pruning_method(method, layer_name, cross_row=False):
    """Apply head-local cross-row compensation to Q and K only."""
    if method == "SparseGPT" and cross_row:
        return "CoupledOBS" if layer_name in {QKV_NAMES["query"], QKV_NAMES["key"]} else "SparseGPT"
    return method


def resolve_layer_shift_center(
    shift_center,
    layer_name,
    shift_alpha,
    qk_shift_alpha,
    qk_order="q_first",
    shift_scope="attention",
):
    """Resolve the effective center shift for one layer."""
    if shift_scope not in {"attention", "all"}:
        raise ValueError(f"Unknown shift scope: {shift_scope}")
    if shift_scope == "attention" and not layer_name.startswith("self_attn."):
        return "none"
    shift_center = (shift_center or "none").lower()
    if shift_center == "conditional_qk_shift":
        if layer_name == _qk_projection_order(qk_order)[1]:
            return "conditional_qk_shift" if qk_shift_alpha != 0.0 else "none"
        return "residual_shift" if shift_alpha != 0.0 else "none"
    if shift_center == "residual_shift" and shift_alpha != 0.0:
        return "residual_shift"
    return "none"


@torch.no_grad()
def cache_residual_shift_block_stats(
    teacher_block,
    student_block,
    teacher_layers,
    student_layers,
    teacher_inps,
    student_inps,
    block_kwargs,
    layer_names,
    max_samples=0,
    batch_size=1,
    return_outputs=True,
):
    from utils.hessian_utils import preprocess

    dev = next(student_block.parameters()).device
    block_kwargs = _move_tensor_kwargs(block_kwargs, dev)
    max_samples = int(max_samples)
    batch_size = max(1, int(batch_size))
    total_samples = student_inps.shape[0]
    stat_samples = total_samples if max_samples <= 0 else min(max_samples, total_samples)
    layer_names = [
        name for name in layer_names if name in teacher_layers and name in student_layers
    ]

    state = {"collect": False, "ref": {}, "cur": {}}
    stats = {}

    def make_ref_hook(name):
        def save_ref(_, inp):
            if state["collect"]:
                state["ref"][name] = preprocess(inp[0].detach()).squeeze(0)

        return save_ref

    def make_cur_hook(name):
        def save_cur(_, inp):
            if state["collect"]:
                state["cur"][name] = preprocess(inp[0].detach()).squeeze(0)

        return save_cur

    handles = []
    for name in layer_names:
        handles.append(teacher_layers[name].register_forward_pre_hook(make_ref_hook(name)))
        handles.append(student_layers[name].register_forward_pre_hook(make_cur_hook(name)))

    outputs = torch.empty_like(teacher_inps, device="cpu") if return_outputs else None
    samples_to_process = total_samples if return_outputs else stat_samples
    try:
        idx = 0
        while idx < samples_to_process:
            # Keep the statistics boundary aligned so a batch never mixes
            # collected and output-only samples.
            boundary = stat_samples if idx < stat_samples else samples_to_process
            end = min(idx + batch_size, boundary)
            state["collect"] = idx < stat_samples
            state["ref"].clear()
            state["cur"].clear()

            teacher_inp = teacher_inps[idx:end].detach().to(dev)
            teacher_out = teacher_block(teacher_inp, **block_kwargs)[0].detach()
            if outputs is not None:
                outputs[idx:end].copy_(teacher_out.to(device="cpu", dtype=outputs.dtype))

            if not state["collect"]:
                idx = end
                continue

            student_inp = student_inps[idx:end].detach().to(dev)
            student_block(student_inp, **block_kwargs)

            for name in layer_names:
                x_ref = state["ref"].get(name)
                x_cur = state["cur"].get(name)
                if x_ref is None or x_cur is None:
                    raise RuntimeError(f"Failed to capture Residual_Shift inputs for {name}.")
                if x_ref.shape != x_cur.shape:
                    raise RuntimeError(
                        f"Residual_Shift input mismatch for {name}: "
                        f"{tuple(x_ref.shape)} vs {tuple(x_cur.shape)}"
                    )

            paired = {name: (state["ref"][name], state["cur"][name]) for name in layer_names}
            for names, (x_ref, x_cur), item in _shared_stat_groups(paired, stats):
                x_ref_f = x_ref.float()
                x_cur_f = x_cur.float()
                if item is None:
                    item = {
                        "C": torch.zeros((x_cur.shape[0], x_cur.shape[0]), device=dev),
                        "tokens": 0,
                    }
                item["C"].add_((x_ref_f - x_cur_f) @ x_cur_f.transpose(-1, -2))
                item["tokens"] += x_cur.shape[-1]
                for name in names:
                    stats[name] = item
            idx = end
    finally:
        state["collect"] = False
        for handle in handles:
            handle.remove()

    out_stats = {}
    normalized = {}
    for name, item in stats.items():
        tokens = int(item["tokens"])
        if item["C"] is None or tokens == 0:
            continue
        if id(item) in normalized:
            out_stats[name] = normalized[id(item)]
            continue
        out_stats[name] = {"C": ((2.0 / tokens) * item["C"]).cpu()}
        normalized[id(item)] = out_stats[name]

    return out_stats, outputs


def _damped_cholesky(mat, damp_ratio=0.01):
    mat = 0.5 * (mat.float() + mat.float().transpose(-1, -2))
    eye = torch.eye(mat.shape[-1], device=mat.device, dtype=mat.dtype)
    damp = damp_ratio * mat.diagonal().abs().mean().clamp(min=1e-12)
    for _ in range(6):
        try:
            return torch.linalg.cholesky(mat + damp * eye)
        except RuntimeError:
            damp = damp * 10.0
    return None


def _solve_two_sided(
    left,
    rhs,
    right,
    damp_ratio=0.01,
    chol_right=None,
    pinv_right=None,
):
    chol_left = _damped_cholesky(left, damp_ratio)
    if chol_right is None and pinv_right is None:
        chol_right = _damped_cholesky(right, damp_ratio)
        if chol_right is None:
            pinv_right = torch.linalg.pinv(right.float())
    if chol_left is not None:
        mid = torch.cholesky_solve(rhs.float(), chol_left)
    else:
        mid = torch.linalg.pinv(left.float()) @ rhs.float()
    if chol_right is not None:
        return torch.cholesky_solve(mid.transpose(-1, -2), chol_right).transpose(-1, -2)
    return mid @ pinv_right


def _apply_rotary_to_head_moment(moment, rotary_matrix, chunk_size=32):
    """Average R^T moment R without allocating [all positions, heads, d, d]."""
    if rotary_matrix is None:
        return moment
    rotary = rotary_matrix
    if rotary.dim() == 4:
        rotary = rotary.squeeze(1)
    if not len(rotary) or chunk_size < 1:
        raise ValueError("RoPE averaging requires positions and a positive chunk size.")
    total = torch.zeros_like(moment)
    for start in range(0, len(rotary), chunk_size):
        chunk = rotary[start : start + chunk_size].to(device=moment.device, dtype=moment.dtype)
        total.add_(
            (chunk.transpose(-1, -2).unsqueeze(1) @ moment.unsqueeze(0) @ chunk.unsqueeze(1)).sum(0)
        )
    return total / len(rotary)


@torch.no_grad()
def compute_conditional_qk_shift(
    teacher_layers,
    student_layers,
    h_col,
    residual_cross,
    n_heads,
    n_kv_heads,
    head_dim,
    alpha,
    damp_ratio=0.01,
    max_shift_ratio=0.25,
    rotary_matrix=None,
    qk_order="q_first",
):
    """CoPE global-moment approximation, with the first projection held fixed.

    Q-first averages query moments within each GQA KV group. K-first repeats
    the fixed KV moment while retaining each query head's distinct RHS.
    RoPE retains CoPE's legacy global-moment approximation, not exact B.
    """
    fixed_name, target_name = _qk_projection_order(qk_order)
    if fixed_name not in teacher_layers or target_name not in teacher_layers:
        return None
    if fixed_name not in student_layers or target_name not in student_layers:
        return None

    alpha = float(alpha)
    if alpha == 0.0:
        return None

    dev = student_layers[target_name].weight.device

    fixed_current = student_layers[fixed_name].weight.data.detach().to(dev, dtype=torch.float32)
    fixed_reference = teacher_layers[fixed_name].weight.data.detach().to(dev, dtype=torch.float32)
    target_reference = teacher_layers[target_name].weight.data.detach().to(dev, dtype=torch.float32)
    target_current = student_layers[target_name].weight.data.detach().to(dev, dtype=torch.float32)

    hidden_size = fixed_current.shape[-1]
    fixed_heads, target_heads = (
        (n_heads, n_kv_heads) if qk_order == "q_first" else (n_kv_heads, n_heads)
    )
    fixed_current = fixed_current.view(fixed_heads, head_dim, hidden_size)
    fixed_reference = fixed_reference.view(fixed_heads, head_dim, hidden_size)
    target_reference = target_reference.view(target_heads, head_dim, hidden_size)
    target_current = target_current.view(target_heads, head_dim, hidden_size)

    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}.")
    n_shared = n_heads // n_kv_heads

    # Both tensors use CovarianceCollector's 2/N normalization. residual_cross
    # is (2/N) (X_teacher - X_student) X_student^T at the actual Q/K input.
    h_col = h_col.squeeze(0).to(device=dev, dtype=torch.float32)
    h_col = 0.5 * (h_col + h_col.transpose(-1, -2))
    residual_cross = residual_cross.to(device=dev, dtype=torch.float32)
    cross_teacher_student = h_col + residual_cross
    cross_student_teacher = cross_teacher_student.transpose(-1, -2)

    fixed_metric = fixed_current @ h_col @ fixed_current.transpose(-1, -2)
    fixed_cross = fixed_current @ cross_student_teacher @ fixed_reference.transpose(-1, -2)
    fixed_metric = _apply_rotary_to_head_moment(fixed_metric, rotary_matrix)
    fixed_cross = _apply_rotary_to_head_moment(fixed_cross, rotary_matrix)
    target_rhs = target_reference @ cross_teacher_student

    if qk_order == "q_first":
        h_row = fixed_metric.reshape(n_kv_heads, n_shared, head_dim, head_dim).mean(1)
        mixed_metric = fixed_cross.reshape(n_kv_heads, n_shared, head_dim, head_dim).mean(1)
    else:
        h_row = fixed_metric.repeat_interleave(n_shared, dim=0)
        mixed_metric = fixed_cross.repeat_interleave(n_shared, dim=0)
    h_row = 0.5 * (h_row + h_row.transpose(-1, -2))

    shift = torch.zeros_like(target_current)
    chol_h_col = _damped_cholesky(h_col, float(damp_ratio))
    pinv_h_col = None if chol_h_col is not None else torch.linalg.pinv(h_col.float())
    for head in range(target_heads):
        b_mat = mixed_metric[head] @ target_rhs[head] - h_row[head] @ target_current[head] @ h_col
        head_shift = alpha * _solve_two_sided(
            h_row[head],
            b_mat,
            h_col,
            damp_ratio=float(damp_ratio),
            chol_right=chol_h_col,
            pinv_right=pinv_h_col,
        )
        if max_shift_ratio is not None and float(max_shift_ratio) > 0.0:
            weight_norm = target_current[head].norm().clamp(min=1e-12)
            raw_ratio = head_shift.norm() / weight_norm
            limit = torch.as_tensor(
                float(max_shift_ratio),
                device=dev,
                dtype=raw_ratio.dtype,
            )
            head_shift.mul_(torch.clamp(limit / raw_ratio.clamp(min=1e-12), max=1.0))
        shift[head] = head_shift
    return (
        shift.reshape_as(student_layers[target_name].weight.data).cpu(),
        h_row,
    )


@torch.no_grad()
def prune_model(llm, calib_data, run_configs, args):
    """Always restore model cache policy, including failed/OOM runs."""
    use_cache = llm.config.use_cache
    llm.config.use_cache = False
    try:
        return _prune_model(llm, calib_data, run_configs, args)
    finally:
        llm.config.use_cache = use_cache


def _prune_model(
    llm,
    calib_data,
    run_configs: dict,
    args,
):
    pruning_config = run_configs["pruning"]
    solver_options = run_configs["solver"]
    numerical_options = run_configs["numerical"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transformer_blocks = get_transformer_blocks(llm)
    if args.target_blocks is not None:
        bad = [index for index in args.target_blocks if not 0 <= index < len(transformer_blocks)]
        if bad:
            raise ValueError(f"target_blocks out of range: {bad}")
    if args.target_layers:
        for block in transformer_blocks:
            bad = set(args.target_layers) - set(find_layers(block))
            if bad:
                raise ValueError(f"Unknown target layer names: {sorted(bad)}")
    explicit_skip = set(pruning_config.get("shift_skip_layers") or [])
    if explicit_skip:
        available = {name for block in transformer_blocks for name in find_layers(block)}
        unknown = explicit_skip - available
        if unknown:
            raise ValueError(f"Unknown shift_skip_layers: {sorted(unknown)}")
    shift_center = str(pruning_config.get("shift_center", "conditional_qk_shift")).lower()
    shift_scope = pruning_config.get("shift_scope", "attention")
    shift_alpha = float(pruning_config.get("shift_alpha", DEFAULT_ALPHA))
    qk_shift_alpha = float(pruning_config.get("qk_shift_alpha", shift_alpha))
    qk_order = pruning_config.get("qk_order", "q_first")
    first_projection, conditional_projection = _qk_projection_order(qk_order)
    qk_shift_enabled = (
        shift_center in QK_SHIFT_CENTERS
        and qk_shift_alpha != 0.0
        and conditional_projection not in explicit_skip
        and (not args.target_layers or conditional_projection in args.target_layers)
    )
    if qk_shift_enabled and args.target_layers and first_projection not in args.target_layers:
        raise ValueError(
            "Conditional CoPE requires pruning its first Q/K projection before its partner."
        )
    needs_teacher_stream = qk_shift_enabled or (
        shift_center in RESIDUAL_SHIFT_CENTERS and shift_alpha != 0.0
    )
    if pruning_config["method"] == "Magnitude" and not needs_teacher_stream:
        # Genuine weight-only baseline: no calibration, Hessian, or teacher.
        for index, block in enumerate(transformer_blocks):
            if args.target_blocks is not None and index not in args.target_blocks:
                continue
            for name, layer in find_layers(block, layers=[torch.nn.Linear]).items():
                if args.target_layers is not None and name not in args.target_layers:
                    continue
                weight = layer.weight.data.to(dev)
                mask = make_prune_mask(
                    weight.abs(),
                    pruning_config["sparsity"],
                    pruning_config["prunen"],
                    pruning_config["prunem"],
                )
                layer.weight.data.copy_(weight.masked_fill(mask, 0).to(layer.weight.device))
                del weight, mask
        return

    student_inps, block_kwargs = cache_first_transformer_input(llm, calib_data, cache_device="cpu")
    true_sequential = bool(pruning_config.get("true_sequential", False))
    needs_row_metrics = pruning_config.get("cross_row", False)
    stats_batch_size = max(1, int(pruning_config.get("stats_batch_size", 1)))
    teacher_inps = student_inps.detach().cpu().clone() if needs_teacher_stream else None

    target_blocks = set(args.target_blocks) if args.target_blocks else None
    if target_blocks is not None:
        last_target_block = max(target_blocks)
        print(f"[target_blocks] pruning 0-based blocks: {sorted(target_blocks)}")
    else:
        last_target_block = len(transformer_blocks) - 1

    n_heads, n_kv_heads, head_dim = get_head_info(llm)
    rotary_emb = get_rotary_emb(llm)
    rotary_matrix = (
        get_rotary_matrix(rotary_emb, llm.config, block_kwargs["position_ids"].cpu())
        if rotary_emb is not None and (qk_shift_enabled or needs_row_metrics)
        else None
    )

    def forward_cached_inputs(block, inps):
        kwargs = _move_tensor_kwargs(block_kwargs, dev)
        outs = torch.empty_like(inps, device="cpu")
        for start in range(0, len(inps), stats_batch_size):
            end = min(start + stats_batch_size, len(inps))
            out = block(inps[start:end].to(dev), **kwargs)[0]
            outs[start:end].copy_(out.detach().to(device="cpu", dtype=outs.dtype))
        return outs

    for idx_block in range(len(transformer_blocks)):
        if idx_block > last_target_block:
            break

        should_prune_block = target_blocks is None or idx_block in target_blocks
        # Copy the dense teacher while still on CPU, before moving the student.
        teacher_block = (
            copy.deepcopy(transformer_blocks[idx_block].cpu())
            if should_prune_block and needs_teacher_stream
            else None
        )
        transformer_block = transformer_blocks[idx_block].to(dev)

        if not should_prune_block:
            print(
                f">>>> Skipping {idx_block + 1}-th Transformer Block.... "
                f"({idx_block + 1}/{len(transformer_blocks)})"
            )
            student_inps = forward_cached_inputs(transformer_block, student_inps)
            if needs_teacher_stream:
                teacher_inps = forward_cached_inputs(transformer_block, teacher_inps)
            transformer_blocks[idx_block] = transformer_block.cpu()
            del transformer_block
            cleanup_memory()
            continue

        print(
            f">>>> Pruning {idx_block + 1}-th Transformer Block.... "
            f"({idx_block + 1}/{len(transformer_blocks)})"
        )

        student_layers = find_layers(transformer_block)
        teacher_layers = find_layers(teacher_block) if teacher_block is not None else None
        target_layers = set(args.target_layers) if args.target_layers else None

        def should_prune(layer_name):
            return target_layers is None or layer_name in target_layers

        def layer_center(name):
            if name in explicit_skip:
                return "none"
            return resolve_layer_shift_center(
                shift_center, name, shift_alpha, qk_shift_alpha, qk_order, shift_scope
            )

        prunable_layer_names = [name for name in student_layers if should_prune(name)]
        hessian_names = {
            name
            for name in prunable_layer_names
            if pruning_config["method"] != "Magnitude" or layer_center(name) != "none"
        }
        teacher_outputs = None
        layer_pruners = {
            name: CoPEPruner(layer, solver_options, numerical_options)
            for name, layer in student_layers.items()
        }

        if true_sequential:
            layer_groups = _true_sequential_groups(
                prunable_layer_names,
                qk_shift_enabled,
                qk_order,
            )
            print(f"[true_sequential] groups={layer_groups}")
        else:
            layer_groups = [prunable_layer_names]
            prunable_pruners = {
                name: layer_pruners[name] for name in prunable_layer_names if name in hessian_names
            }
            compute_hessian_statistics(
                transformer_block,
                n_heads,
                n_kv_heads,
                head_dim,
                prunable_pruners,
                student_inps,
                block_kwargs,
                rotary_matrix,
                list(prunable_pruners),
                stats_batch_size,
                compute_row_metrics=needs_row_metrics,
            )

        for group_names in layer_groups:
            if not group_names:
                continue

            group_pruners = {
                name: layer_pruners[name] for name in group_names if name in hessian_names
            }
            if true_sequential:
                compute_hessian_statistics(
                    transformer_block,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    group_pruners,
                    student_inps,
                    block_kwargs,
                    rotary_matrix,
                    list(group_pruners),
                    stats_batch_size,
                    compute_row_metrics=needs_row_metrics,
                )

            residual_shift_stats = {}
            if needs_teacher_stream:
                candidate_layer_names = group_names if true_sequential else prunable_layer_names
                stats_layer_names = [
                    name for name in candidate_layer_names if layer_center(name) != "none"
                ]

                if stats_layer_names:
                    teacher_block = _set_module_device(teacher_block, dev)
                    group_stats, group_teacher_outputs = cache_residual_shift_block_stats(
                        teacher_block,
                        transformer_block,
                        teacher_layers,
                        student_layers,
                        teacher_inps,
                        student_inps,
                        block_kwargs,
                        stats_layer_names,
                        pruning_config.get("shift_samples", 0),
                        stats_batch_size,
                        return_outputs=teacher_outputs is None,
                    )
                    residual_shift_stats.update(group_stats)
                    if group_teacher_outputs is not None:
                        teacher_outputs = group_teacher_outputs
                    teacher_block = _set_module_device(teacher_block, "cpu")

            for layer_name in _ordered_layer_names(
                group_names,
                qk_shift_enabled,
                qk_order,
            ):
                print("-" * 50)
                print(f">>> Layer: {layer_name}")

                layer_shift_center = layer_center(layer_name)

                if layer_shift_center == "residual_shift":
                    layer = student_layers[layer_name]
                    if layer_name not in residual_shift_stats:
                        raise RuntimeError(f"Missing Residual_Shift stats for layer {layer_name}.")
                    stat = residual_shift_stats[layer_name]
                    layer._residual_shift_cross_covariance = stat["C"]

                prune_method = resolve_layer_pruning_method(
                    pruning_config["method"],
                    layer_name,
                    pruning_config.get("cross_row", False),
                )
                layer_pruners[layer_name].prune(
                    pruning_config["sparsity"],
                    pruning_config["prunen"],
                    pruning_config["prunem"],
                    prune_method,
                    pruning_config["blocksize"],
                    pruning_config.get("row_compensation_beta", 1.0),
                    shift_alpha,
                    pruning_config.get("metrics_score", "auto"),
                    layer_shift_center,
                    pruning_config.get("shift_ridge", 0.0),
                    admm_iters=pruning_config.get("admm_iters", 20),
                    admm_sparsify_steps=pruning_config.get("admm_sparsify_steps", 15),
                    admm_rho=pruning_config.get("admm_rho", 1.0),
                    admm_mask_scope=pruning_config.get("admm_mask_scope", "row"),
                )

                if (
                    qk_shift_enabled
                    and layer_name == first_projection
                    and should_prune(conditional_projection)
                    and conditional_projection in layer_pruners
                    and teacher_layers is not None
                ):
                    key_name = conditional_projection
                    if residual_shift_stats is None or key_name not in residual_shift_stats:
                        raise RuntimeError(
                            f"Missing Conditional_QK_Shift statistics for layer {key_name}."
                        )
                    qk_stats = compute_conditional_qk_shift(
                        teacher_layers,
                        student_layers,
                        layer_pruners[key_name].H_col,
                        residual_shift_stats[key_name]["C"],
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        qk_shift_alpha,
                        pruning_config.get("qk_shift_damp", 0.01),
                        pruning_config.get("qk_shift_max_ratio", 0.25),
                        rotary_matrix,
                        qk_order=qk_order,
                    )
                    if qk_stats is not None:
                        qk_shift, conditional_h_row = qk_stats
                        student_layers[key_name]._conditional_qk_shift = qk_shift
                        layer_pruners[key_name].H_row = conditional_h_row.to(dev)

                layer_pruners[layer_name].clear_statistics()
            cleanup_memory()

        student_inps = forward_cached_inputs(transformer_block, student_inps)
        if needs_teacher_stream:
            if teacher_outputs is None:
                teacher_block = _set_module_device(teacher_block, dev)
                teacher_outputs = forward_cached_inputs(teacher_block, teacher_inps)
            teacher_inps = teacher_outputs

        transformer_blocks[idx_block] = transformer_block.cpu()
        del transformer_block
        if teacher_block is not None:
            teacher_block.cpu()
            del teacher_block
        del layer_pruners
        cleanup_memory()


def get_rotary_matrix(rotary_emb, config, position_ids):
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    half_head_dim = head_dim // 2
    seqlen = position_ids.shape[-1]

    cos, sin = rotary_emb(torch.zeros([1], dtype=torch.float32), position_ids=position_ids)
    cos, sin = cos.squeeze(0), sin.squeeze(0)

    rotary_matrix = torch.zeros(seqlen, head_dim, head_dim, dtype=cos.dtype, device=cos.device)
    rotary_matrix[:, :half_head_dim, :half_head_dim] = torch.diag_embed(cos[:, :half_head_dim])
    rotary_matrix[:, :half_head_dim, half_head_dim:] = -torch.diag_embed(sin[:, :half_head_dim])
    rotary_matrix[:, half_head_dim:, :half_head_dim] = torch.diag_embed(sin[:, :half_head_dim])
    rotary_matrix[:, half_head_dim:, half_head_dim:] = torch.diag_embed(cos[:, :half_head_dim])
    return rotary_matrix.unsqueeze(dim=1)


@torch.no_grad()
def compute_hessian_statistics(
    transformer_block,
    n_heads,
    n_kv_heads,
    head_dim,
    layer_pruners,
    student_inps,
    block_kwargs,
    rotary_matrix,
    layer_names=None,
    batch_size=1,
    compute_row_metrics=True,
):
    if not layer_pruners:
        return
    from utils.hessian_utils import CovarianceCollector

    dev = next(transformer_block.parameters()).device
    block_kwargs = _move_tensor_kwargs(block_kwargs, dev)

    layers = find_layers(transformer_block)
    target_names = set(layer_names or layer_pruners.keys())
    query_name = QKV_NAMES["query"]
    key_name = QKV_NAMES["key"]
    needs_qk_metric = compute_row_metrics and (
        query_name in target_names or key_name in target_names
    )
    batch_size = max(1, int(batch_size))

    input_collector_names = set(target_names)
    collector_names = input_collector_names | ({query_name, key_name} if needs_qk_metric else set())
    cov_collectors = {name: CovarianceCollector() for name in collector_names if name in layers}

    if rotary_matrix is not None and needs_qk_metric:
        cov_collectors["rot_out_Q"] = CovarianceCollector()
        cov_collectors["rot_out_K"] = CovarianceCollector()

    handles = []
    input_captures, input_collectors = {}, {}

    def capture_input(name):
        def capture(_module, inp, _out):
            input_captures[name] = inp[0].detach()

        return capture

    for name in input_collector_names:
        if name not in layers:
            continue
        handles.append(layers[name].register_forward_hook(capture_input(name)))

    if needs_qk_metric:
        if rotary_matrix is None:
            handles.append(
                layers[query_name].register_forward_hook(
                    functools.partial(
                        cov_collectors[query_name].compute_cov_out_batch,
                        n_heads=n_heads,
                    )
                )
            )
            handles.append(
                layers[key_name].register_forward_hook(
                    functools.partial(
                        cov_collectors[key_name].compute_cov_out_batch,
                        n_heads=n_kv_heads,
                    )
                )
            )
        else:
            handles.append(
                transformer_block.self_attn.rot_out_Q.register_forward_hook(
                    functools.partial(
                        cov_collectors["rot_out_Q"].compute_cov_out_batch,
                        n_heads=n_heads,
                    )
                )
            )
            handles.append(
                transformer_block.self_attn.rot_out_K.register_forward_hook(
                    functools.partial(
                        cov_collectors["rot_out_K"].compute_cov_out_batch,
                        n_heads=n_kv_heads,
                    )
                )
            )

    try:
        for start in range(0, len(student_inps), batch_size):
            end = min(start + batch_size, len(student_inps))
            input_captures.clear()
            transformer_block(student_inps[start:end].to(dev), **block_kwargs)
            for names, (inp,), collector in _shared_stat_groups(input_captures, input_collectors):
                collector = CovarianceCollector() if collector is None else collector
                collector.compute_cov_in_batch(None, (inp,), None)
                for name in names:
                    input_collectors[name] = collector
    finally:
        for handle in handles:
            handle.remove()

    for name, pruner in layer_pruners.items():
        pruner.H_col = input_collectors[name].XXT

    if needs_qk_metric and rotary_matrix is None:
        if query_name in layer_pruners:
            layer_pruners[query_name].H_row = cov_collectors[key_name].YYT
        if key_name in layer_pruners:
            layer_pruners[key_name].H_row = cov_collectors[query_name].YYT
    elif needs_qk_metric:
        if n_kv_heads != n_heads:
            n_shared = n_heads // n_kv_heads
            cov_collectors["rot_out_Q"].YYT = (
                cov_collectors["rot_out_Q"]
                .YYT.reshape(n_kv_heads, n_shared, head_dim, head_dim)
                .mean(dim=1)
            )
            cov_collectors["rot_out_K"].YYT = (
                cov_collectors["rot_out_K"]
                .YYT[:, None, :, :]
                .expand(-1, n_shared, -1, -1)
                .reshape(n_heads, head_dim, head_dim)
            )

        if query_name in layer_pruners:
            layer_pruners[query_name].H_row = _apply_rotary_to_head_moment(
                cov_collectors["rot_out_K"].YYT, rotary_matrix
            )
        if key_name in layer_pruners:
            layer_pruners[key_name].H_row = _apply_rotary_to_head_moment(
                cov_collectors["rot_out_Q"].YYT, rotary_matrix
            )

    del cov_collectors
