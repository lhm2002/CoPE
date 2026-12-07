# Third-party notices

The adapter files in `custom_modelings/` are modified from the
[Transformers v4.53.0 model implementations](https://github.com/huggingface/transformers/tree/v4.53.0/src/transformers/models)
for LLaMA, Qwen2, and Qwen3. Changes include exposing Q/K tensors for
head-wise calibration. The adapters retain their upstream copyright
notices and are covered by the [Apache License, Version 2.0](LICENSE-Transformers).
This notice does not grant a license to CoPE's original code, model weights,
or datasets.

CoPE includes pruning backends based on the SparseGPT, Wanda, OBR, magnitude,
and ADMM algorithms. The release does not vendor their upstream repositories.
