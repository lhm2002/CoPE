"""Offline tiny OPT and RoPE/GQA LLaMA integration, forced to CPU."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlamaConfig, OPTConfig, OPTForCausalLM

from custom_modelings.modeling_llama import LlamaForCausalLM
from prune import prune_model
from pruners.cope import CoPEPruner
from utils.cli import build_run_configs, parse_pruning_args
from utils.common import find_layers
from utils.model_utils import get_transformer_blocks


class ModelIntegrationTests(unittest.TestCase):
    def test_opt_and_rope_gqa_llama_with_both_refresh_modes(self):
        original_prune = CoPEPruner.prune

        def verify_mlp(item, *args, **kwargs):
            if 32 in item.layer.weight.shape:
                self.assertEqual(args[8], "none")
                self.assertFalse(hasattr(item.layer, "_residual_shift_cross_covariance"))
            return original_prune(item, *args, **kwargs)

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cache_root = Path(__file__).resolve().parents[1] / "cache"
            cache_root.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(
                dir=cache_root, prefix="integration-test-"
            ) as cache_dir:
                for architecture in ["opt", "llama"]:
                    for method in ["Magnitude", "ADMM"]:
                        for center in ["none", "Conditional_QK_Shift"]:
                            for sequential in [False, True]:
                                with self.subTest(
                                    architecture=architecture,
                                    method=method,
                                    center=center,
                                    sequential=sequential,
                                ):
                                    torch.manual_seed(11)
                                    if architecture == "opt":
                                        config = OPTConfig(
                                            vocab_size=32,
                                            hidden_size=16,
                                            ffn_dim=32,
                                            word_embed_proj_dim=16,
                                            num_hidden_layers=2,
                                            num_attention_heads=4,
                                            max_position_embeddings=32,
                                            dropout=0.0,
                                            attention_dropout=0.0,
                                        )
                                        config._attn_implementation = "eager"
                                        model = OPTForCausalLM(config)
                                    else:
                                        config = LlamaConfig(
                                            vocab_size=32,
                                            hidden_size=16,
                                            intermediate_size=32,
                                            num_hidden_layers=2,
                                            num_attention_heads=4,
                                            num_key_value_heads=2,
                                            head_dim=4,
                                            max_position_embeddings=32,
                                        )
                                        config._attn_implementation = "eager"
                                        model = LlamaForCausalLM(config)
                                    # model_utils intentionally disables HF initialization;
                                    # explicitly populate every tiny test parameter.
                                    for name, parameter in model.named_parameters():
                                        if parameter.ndim > 1:
                                            parameter.data.copy_(torch.randn_like(parameter) * 0.05)
                                        elif "norm" in name and "weight" in name:
                                            parameter.data.fill_(1.0)
                                        else:
                                            parameter.data.zero_()
                                    model.eval()
                                    model.seqlen = 8
                                    data = [(torch.randint(0, 32, (1, 8)),) for _ in range(2)]
                                    command = [
                                        "--llm_path",
                                        "tiny-" + architecture,
                                        "--method",
                                        method,
                                        "--shift_center",
                                        center,
                                        "--stats_batch_size",
                                        "2",
                                        "--nsamples",
                                        "2",
                                        "--seqlen",
                                        "8",
                                        "--admm_iters",
                                        "3",
                                        "--admm_sparsify_steps",
                                        "2",
                                        "--cache_dir",
                                        cache_dir,
                                        "--no_lm_eval",
                                    ]
                                    if sequential:
                                        command.append("--true_sequential")
                                    args = parse_pruning_args(command)
                                    with (
                                        patch("torch.cuda.is_available", return_value=False),
                                        patch.object(CoPEPruner, "prune", verify_mlp),
                                        redirect_stdout(io.StringIO()),
                                    ):
                                        prune_model(model, data, build_run_configs(args), args)
                                    for block in get_transformer_blocks(model):
                                        for layer in find_layers(block).values():
                                            weights = layer.weight.data
                                            self.assertTrue(torch.isfinite(weights).all())
                                            kept = (weights.reshape(-1, 4) != 0).sum(-1)
                                            self.assertTrue(torch.all(kept <= 2))
                                    self.assertTrue(torch.isfinite(model(data[0][0]).logits).all())
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
