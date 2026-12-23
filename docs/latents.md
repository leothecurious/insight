# Latent caches

Measurement caches retain extraction settings, input content hashes and sampled window starts. Pass
`latents_path=<file>` to reuse one with the same weights, data, extraction settings, software versions
and extraction source code. Verification assumes the cache itself has not been tampered with.

Reuse reads the source files to verify their hashes but does not build the dataset or model when the
live diagnostics (`pred_copy`, `pairs`, `colour`, `reversals`) are all null. Only load trusted cache
files: PyTorch deserialization can execute code. Older caches lack the identity needed for
verification; leave `latents_path` unset to extract a new one. Existing caches are never overwritten;
subsequent extractions use numbered names recorded in `measure_results.jsonl`.
