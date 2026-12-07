import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def _cached_tokens(args, dataset, training):
    if training:
        suffix = f"train_{args.nsamples}_{args.seqlen}_{args.seed}"
    else:
        suffix = f"test_{args.seqlen}"
    path = Path(args.cache_dir) / f"cope_v1_{args.cache_model_id}_{dataset}_{suffix}.cache"
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    length = args.seqlen
    if dataset == "wikitext2":
        split = "train" if training else "test"
        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        separator = " " if training else "\n\n"
        tokens = tokenizer(separator.join(rows["text"]), return_tensors="pt").input_ids
        if training:
            rng = random.Random(args.seed)
            max_start = tokens.shape[1] - length - 1
            if max_start < 0:
                raise ValueError("WikiText-2 training data is too short for --seqlen.")
            starts = [rng.randint(0, max_start) for _ in range(args.nsamples)]
            rows = [tokens[:, start : start + length] for start in starts]
        else:
            rows = list(tokens.split(length, dim=1))
    elif dataset == "c4" and training:
        source = load_dataset(
            "allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train"
        )
        rng = random.Random(args.seed)
        rows = []
        for _ in range(args.nsamples):
            for _ in range(10000):
                index = rng.randint(0, len(source) - 1)
                tokens = tokenizer(source[index]["text"], return_tensors="pt").input_ids
                max_start = tokens.shape[1] - length - 1
                if max_start >= 0:
                    start = rng.randint(0, max_start)
                    rows.append(tokens[:, start : start + length])
                    break
            else:
                raise ValueError("Could not sample a C4 document long enough for --seqlen.")
    elif dataset == "c4-new" and not training:
        source = load_dataset(
            "allenai/c4",
            data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
            split="validation",
        )
        tokens = tokenizer(" ".join(source[:1100]["text"]), return_tensors="pt").input_ids
        rows = list(tokens[:, : 256 * length].split(length, dim=1))
    else:
        raise ValueError(f"Unsupported dataset/split: {dataset}, training={training}.")

    # Clone views so the cache contains only sampled tokens, not the full tokenizer output.
    data = [(row.clone(),) for row in rows if row.shape[1] == length]
    if not data:
        raise ValueError(f"No complete sequences for {dataset} at length {length}.")
    torch.save(data, path)
    return data


def get_calib_data(args):
    return _cached_tokens(args, args.calib_data, training=True)


def get_testdata(dataset, args):
    return _cached_tokens(args, dataset, training=False)
