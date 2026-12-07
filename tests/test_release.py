import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import OPTConfig, OPTForCausalLM, Qwen2Config, Qwen3Config

import main
from custom_modelings.modeling_qwen2 import Qwen2ForCausalLM
from custom_modelings.modeling_qwen3 import Qwen3ForCausalLM
from utils.cli import build_run_configs, parse_pruning_args
from utils.data_utils import get_calib_data, get_testdata
from utils.eval_utils import eval_ppl


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tokens = [(torch.arange(8).reshape(1, -1),), (torch.arange(8, 16).reshape(1, -1),)]

    def args(self, *extra):
        return [
            "--cache_dir",
            str(self.root),
            "--log_dir",
            str(self.root),
            "--seqlen",
            "8",
            "--nsamples",
            "2",
            *extra,
        ]

    def test_paper_defaults_and_alpha_override(self):
        for method in ("SparseGPT", "Wanda", "OBR", "Magnitude", "ADMM"):
            args = parse_pruning_args(self.args("--method", method))
            config = build_run_configs(args)["pruning"]
            self.assertEqual(config["shift_center"], "conditional_qk_shift")
            self.assertEqual(config["shift_scope"], "attention")
            self.assertEqual(config["qk_order"], "q_first")
            self.assertEqual((config["shift_alpha"], config["qk_shift_alpha"]), (0.1, 0.1))
            self.assertEqual(main.method_label(args), f"{method}+CoPE")
        args = parse_pruning_args(self.args("--alpha", "0.2", "--qk_shift_alpha", "0.3"))
        self.assertEqual((args.shift_alpha, args.qk_shift_alpha), (0.2, 0.3))

    def test_local_checkpoint_cli_records_resources_before_eval(self):
        model = OPTForCausalLM(
            OPTConfig(
                vocab_size=32,
                hidden_size=16,
                ffn_dim=32,
                num_attention_heads=4,
                num_hidden_layers=2,
            )
        )
        checkpoint = self.root / "tiny-opt"
        model.save_pretrained(checkpoint)
        args = self.args("--llm_path", str(checkpoint), "--method", "Magnitude")
        with patch.object(main, "get_calib_data", return_value=self.tokens) as calibration:
            with patch.object(
                main, "evaluate", side_effect=lambda m, _: {"wikitext2": eval_ppl(m, self.tokens)}
            ):
                self.assertEqual(main.main(args), 0)
            calibration.assert_called_once()
        with patch.object(main, "get_calib_data", side_effect=AssertionError("Magnitude baseline")):
            self.assertEqual(main.main([*args, "--no-cope", "--skip_eval"]), 0)
        rows = [
            json.loads(line) for line in (self.root / "cope_results.jsonl").read_text().splitlines()
        ]
        self.assertEqual([row["variant"] for row in rows], ["Magnitude+CoPE", "Magnitude"])
        self.assertEqual(rows[0]["metrics"]["measured_sparsity"], 0.5)
        self.assertGreater(rows[0]["metrics"]["wikitext2"], 0)
        self.assertGreater(rows[0]["metrics"]["pruning_seconds"], 0)
        self.assertIsNone(rows[0]["metrics"]["peak_gpu_allocated_gib"])
        self.assertTrue(rows[1]["metrics"]["evaluation_skipped"])

    def test_qwen_adapters_support_cope_and_cross_row(self):
        for config_type, model_type in (
            (Qwen2Config, Qwen2ForCausalLM),
            (Qwen3Config, Qwen3ForCausalLM),
        ):
            config = config_type(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                head_dim=4,
                max_position_embeddings=32,
            )
            config._attn_implementation = "eager"
            model = model_type(config).eval()
            model.seqlen = 8
            args = parse_pruning_args(
                self.args("--cross_row", "--true_sequential", "--stats_batch_size", "2")
            )
            with self.subTest(model=model_type.__name__):
                main.prune_model(model, self.tokens, build_run_configs(args), args)
                self.assertAlmostEqual(main.check_sparsity(model), 0.5)
                self.assertTrue(torch.isfinite(model(self.tokens[0][0]).logits).all())

    def test_cache_roundtrip_contains_only_complete_sequences(self):
        args = parse_pruning_args(self.args())
        with (
            patch("utils.data_utils.load_dataset", return_value={"text": ["example"]}) as dataset,
            patch("utils.data_utils.AutoTokenizer.from_pretrained") as tokenizer,
        ):
            tokenizer.return_value.return_value.input_ids = torch.arange(21).reshape(1, -1)
            train = get_calib_data(args)
            test = get_testdata("wikitext2", args)
            self.assertEqual(len(train), 2)
            self.assertEqual(len(test), 2)
            torch.testing.assert_close(train[0][0], get_calib_data(args)[0][0])
            torch.testing.assert_close(test[1][0], get_testdata("wikitext2", args)[1][0])
            self.assertEqual(dataset.call_count, 2)
