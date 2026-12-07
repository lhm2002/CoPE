"""Synchronized wall time and allocator peaks, stopped before model evaluation."""

import torch


def synchronize_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_peaks():
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return {
        "allocated": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.max_memory_reserved(),
    }


class PruningMemoryTracker:
    """Absolute peaks on the current CUDA device (the layer-wise execution device).

    PyTorch allocator peaks include live weights/activations, not all driver or
    other-process memory. End-to-end peaks are maxima, never sums of phase peaks.
    CPU runs report None, not a measured GPU peak of zero.
    """

    def __init__(self):
        self.before_pruning = None

    def start(self):
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            synchronize_cuda()
            torch.cuda.reset_peak_memory_stats()

    def begin_pruning(self):
        synchronize_cuda()
        self.before_pruning = cuda_peaks()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def finish(self):
        synchronize_cuda()
        phase = cuda_peaks()
        result = {}
        for kind in ("allocated", "reserved"):
            peak = phase[kind] if phase else None
            before = self.before_pruning[kind] if self.before_pruning else peak
            result[f"peak_gpu_{kind}_gib"] = round(peak / 1024**3, 4) if peak is not None else None
            result[f"end_to_end_peak_gpu_{kind}_gib"] = (
                round(max(peak, before) / 1024**3, 4) if peak is not None else None
            )
        result["gpu_device"] = torch.cuda.get_device_name() if phase else None
        result["gpu_memory_scope"] = "current CUDA device; prune_model only; excludes evaluation"
        result["end_to_end_memory_scope"] = "model load through pruning; excludes evaluation"
        return result
