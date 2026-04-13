# Text Watermarking with Clustered PRC Encoding

This repository now targets **text watermarking**, not diffusion-image watermarking.

The active construction is a practical semantic watermark:

1. Extract 3 to 8 word candidate phrases from a corpus.
2. Group related phrases into synonym-style clusters.
3. Build a Huffman code over cluster IDs.
4. Watermark only the bits used to choose the cluster.
5. Once a cluster is chosen, sample the surface phrase inside that cluster without extra watermark bias.
6. Detect by re-segmenting text into cluster members, rebuilding the bitstream, and scoring a practical PRC backend on sliding windows.

## Current PRC status

`src/latest_prc.py` contains two backends:

- `substitution`:
  the default practical backend. It uses repeated test bits, permutation, one-time pad masking, and majority decoding. This is the path used by the benchmark, tuner, and comparison harness.
- `frs_approx`:
  the earlier folded-RS-style approximation kept for comparison with the section-5 style construction.

This is still an **evaluation harness**, not a theorem-tight cryptographic implementation of section-5 folded Reed-Solomon list recovery.

## What changed for evaluation

The repo now has a real benchmarking path rather than a single smoke script:

- `benchmark.py`
  Runs our watermark end to end, calibrates the detector to a target FPR, applies one or more attacks, and writes per-attack summaries.
- `compare_methods.py`
  Benchmarks this repo against **SemaMark** using a shared attack layer and a shared target FPR.
- `tune_prc.py`
  Grid-searches practical PRC parameters against a chosen attack.
- `src/attacks.py`
  Shared attack implementations for `synonym`, `random_edit`, `token_edit`, `scramble`, and `copy_paste`.
- `src/evaluation_suite.py`
  Shared generation, calibration, and evaluation helpers.
- `src/semamark_adapter.py`
  Adapter for running SemaMark generation and detection scripts or evaluating precomputed SemaMark outputs.

## Tuned default profile

The default benchmark/CLI profile is now the practical setting that performed best in a lightweight synonym-attack grid search on the bundled sample corpus:

- `security_parameter=6`
- `false_positive_bits=10`
- `repetition_factor=5`
- `allowed_test_mismatches=1`
- `max_synonym_clusters=32`
- `max_new_tokens=128`
- detector calibrated to `target_fpr=0.01`

These are practical defaults, not theorem parameters.

## Quick start

Install the repo dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the unit tests:

```bash
python3 -m unittest discover -s tests -v
```

Generate plain and watermarked samples:

```bash
python3 encode.py
```

Detect from a saved file:

```bash
python3 decode.py --input_path results/generated.jsonl --field watermarked_text
```

Run the tuned local benchmark:

```bash
python3 benchmark.py --model_backend ngram --cluster_backend surface
```

This writes:

- `results/benchmark/generated.jsonl`
- `results/benchmark/summary.json`
- one `*_details.jsonl` file per attack

Run the PRC tuner:

```bash
python3 tune_prc.py --model_backend ngram --cluster_backend surface --attack_method synonym
```

Run the cross-method comparison without SemaMark, to sanity-check the harness:

```bash
python3 compare_methods.py --skip_semamark --model_backend ngram --cluster_backend surface
```

## Comparing against SemaMark

The comparison harness supports two modes:

1. Point at an existing SemaMark generation directory:

```bash
python3 compare_methods.py \
  --semamark_dir /path/to/Semantic-Watermarking \
  --semamark_input_dir /path/to/semamark/results/run_dir
```

2. Let this repo call SemaMark’s scripts directly:

```bash
python3 compare_methods.py \
  --semamark_dir /path/to/Semantic-Watermarking \
  --semamark_cl_mlp_model_path /path/to/cl_model.pt \
  --semamark_model_name_or_path facebook/opt-125m
```

The adapter will:

1. Run or load SemaMark generations.
2. Apply the same local attack family used for our method.
3. Run SemaMark detection on clean and attacked outputs.
4. Recalibrate both detectors to the same target FPR.
5. Write `results/comparison/comparison_summary.json`.

## Supported attacks

The local benchmark and comparison harness currently support:

- `synonym`
  phrase-level substitutions using the current synonym-cluster inventory.
- `random_edit`
  random token delete/replace edits.
- `token_edit`
  token substitution, deletion, and insertion.
- `scramble`
  sentence shuffle, falling back to token shuffle when needed.
- `copy_paste`
  replace spans in the watermarked text with spans from the plain/baseline completion.

The harness is designed so stronger paraphrase attacks can be added later without changing the summary format.

## Metrics

The benchmark now reports:

- `clean_tpr`
- `attacked_tpr`
- `observed_fpr`
- calibrated threshold at the requested `target_fpr`
- average edit distance
- average bits per token
- average PRC blocks used
- optional perplexity if `--compute_perplexity` is enabled

The default evaluation target is **TPR at 1% FPR**, which matches the direction of the planned results section.

## Example smoke results

On a small local n-gram smoke run after the benchmark rewrite:

- synonym attack:
  `clean_tpr=0.5`, `attacked_tpr=0.5`, `observed_fpr=0.0`
- random edit attack:
  `clean_tpr=0.5`, `attacked_tpr=0.0`, `observed_fpr=0.0`

These are only sanity-check numbers on the bundled toy corpus, not headline results.

## Important caveats

- The default `cluster_backend=embedding` uses `sentence-transformers`; use `--cluster_backend surface` for a fully local fallback.
- The SemaMark adapter expects their repo and semantic CL checkpoint to already exist.
- I verified the local benchmark, comparison harness with `--skip_semamark`, and PRC tuning path in this repo.
- I did **not** fully verify a live SemaMark run here because that requires the external checkpoint and model assets.

## File map

- `encode.py`
- `decode.py`
- `evaluate.py`
- `benchmark.py`
- `compare_methods.py`
- `tune_prc.py`
- `src/latest_prc.py`
- `src/watermark.py`
- `src/evaluation_suite.py`
- `src/semamark_adapter.py`
- `src/attacks.py`
- `src/text_model.py`

## Legacy note

The older image watermark files are still present in the repo, but the active top-level workflow is now the text watermark pipeline described above.
