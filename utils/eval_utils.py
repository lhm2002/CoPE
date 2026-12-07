import torch
from torch import nn
from transformers import AutoTokenizer

from .common import cleanup_memory
from .data_utils import get_testdata
from .model_utils import (
    cache_first_transformer_input,
    get_logits_from_last_hidden_states,
    get_transformer_blocks,
    set_device_after_last_transformer_block,
)


@torch.no_grad()
def evaluate(llm, args):
    results = {
        dataset: round(eval_ppl(llm, get_testdata(dataset, args)), 3)
        for dataset in ("wikitext2", "c4-new")
    }
    if args.lm_eval:
        results.update(eval_zero_shot(llm, args))
    return results


def eval_ppl(llm, testloader):
    use_cache = llm.config.use_cache
    llm.config.use_cache = False
    try:
        return _eval_ppl(llm, testloader)
    finally:
        llm.config.use_cache = use_cache


def _eval_ppl(llm, testloader):
    if not testloader:
        raise ValueError("Perplexity evaluation requires at least one sequence.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqlen = llm.seqlen

    transformer_blocks = get_transformer_blocks(llm)
    inps, block_kwargs = cache_first_transformer_input(llm, testloader)

    for i in range(len(transformer_blocks)):
        transformer_block = transformer_blocks[i].to(dev)
        for j in range(len(testloader)):
            inps[j] = transformer_block(inps[j].unsqueeze(0), **block_kwargs)[0]
        transformer_blocks[i] = transformer_block.cpu()

        del transformer_block
        cleanup_memory()

    set_device_after_last_transformer_block(llm, dev)

    nlls = []
    for i in range(len(testloader)):
        lm_logits = get_logits_from_last_hidden_states(llm, inps[i].unsqueeze(0))
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testloader[i][0][:, 1:].to(dev)
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * seqlen
        nlls.append(neg_log_likelihood)

    ppl = torch.exp(torch.stack(nlls).sum() / (len(testloader) * seqlen))
    set_device_after_last_transformer_block(llm, "cpu")
    return ppl.item()


@torch.no_grad()
def eval_zero_shot(llm, args):
    import logging

    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    llm.to(dev)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)

    print("Loading HFLM...")
    logging.getLogger("lm_eval.models.huggingface").setLevel(logging.ERROR)
    hflm = HFLM(
        pretrained=llm,
        tokenizer=tokenizer,
        batch_size=args.lm_eval_batch_size,
        device=str(dev),
    )

    zero_shot_results = {}

    for task in args.tasks:
        print(f"Running task: {task}")

        result = simple_evaluate(
            hflm, tasks=[task], num_fewshot=0, batch_size=args.lm_eval_batch_size, verbosity="INFO"
        )

        task_metrics = result["results"][task]
        acc = task_metrics.get("acc_norm,none", task_metrics.get("acc,none"))
        if acc is None:
            raise ValueError(f"No accuracy metric returned for {task}.")

        zero_shot_results[task] = round(100 * acc, 2)

    print(zero_shot_results)

    llm.cpu()

    return zero_shot_results
