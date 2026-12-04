# sessioncontrol-topk

Key-scored **top-k routing** for independent session memories of the kind used in
[SessionControl](https://github.com/juliemasters/SessionControl).

Each conversation session is stored as its own low-rank weight patch (ΔW, fitted with
a null-space constraint as in AlphaEdit) plus one activation key. At query time the
router compares keys first and evaluates the ΔW response score only for the top-k
candidates. Memory capacity therefore grows with storage, while routing cost stays
near-flat in the number of stored sessions.

## Results

512-session bank, 64 questions, 5 runs, mean of per-run medians.

| Model | Full ΔW | Top-k (k = 8) | RAG\* | Speedup |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 943 ms | 270 ms | 1092 ms | 3.49× |
| Qwen2.5-7B-Instruct | 1032 ms | 290 ms | 945 ms | 3.56× |
| Mistral-7B-Instruct-v0.3 | 964 ms | 291 ms | 1170 ms | 3.31× |
| GPT-J-6B | 936 ms | 268 ms | 510 ms | 3.49× |

Scaling, N = 8, 16, 32, 64, 128, 256, 512 (5 runs each, RAG\* measured at every N):

- Full ΔW: 200–330 ms up to N = 64 → 936–1032 ms at N = 512 (2.9–3.2×)
- Top-k (k = 8): 214–291 ms
- RAG\*: 510–1170 ms (±4%)

Accuracy (identical across runs): exact 57/51/44/52; routing 64/64/63/55 (Full ΔW),
64/64/63/56 (Top-k); RAG\* routing 64/64/64/64, exact 61/64/52/62.

Paraphrase indexing — 4 sets × 10-fold leave-one-out, 10 paraphrases per session,
recall@1 (%):

| Model | Original | Average | Multi-Key |
|---|---|---|---|
| Llama-3.1-8B-Instruct | 91.6 | 98.8 | 99.2 |
| Qwen2.5-7B-Instruct | 89.7 | 98.2 | 99.1 |
| Mistral-7B-Instruct-v0.3 | 88.7 | 96.1 | 99.5 |
| GPT-J-6B | 93.8 | 99.0 | 99.6 |

Average Key stores one centroid per session (1× key storage); Multi-Key stores all ten
(10× key storage). Measured end to end on the same 2,560 queries per model, this gain
stays in retrieval: the final routing accuracy after ΔW re-ranking (90.2 / 88.9 / 84.0 /
67.0%) and answer exact match (58.1 / 32.7 / 40.0 / 55.2%) are identical across key
modes, because the correct session already lies in the top-8 candidates for 92.3–99.9%
of queries. Median E2E varies by at most 7 ms across modes.

## What is in this repository

```
paper/      final code and results behind the poster and thesis
exp/        reproduction of the 512-session bank (writes, factors, keys)
results/    bank artifacts (local-512) and key/KV overhead measurements
legacy/     earlier analysis excluded from the paper (k-sweep, 8-question panel,
            TTFT and route-only microbenchmarks, old top-k variants)
```

`paper/README.md` maps every figure and table to its script and result file.

## Setup

The upstream repository is not vendored here; clone it next to `exp/`:

```bash
git clone https://github.com/juliemasters/SessionControl.git code
git -C code checkout e377e42
```

Build the 512-session bank once (`exp/`), then run the evaluation scripts from
`paper/scripts/` against `<model>/exp/runs/local-512/`. Model checkpoints are not
shipped; `run_eval64.py` sets the per-model environment variables.

## Scope and caveats

- Measurements are local: **bf16**, **2×16 GB layer-sharded**, not the original
  single-GPU fp32 setup.
- RAG\* uses a short-answer generation prompt; query embedding and retrieval are
  outside the latency timer (2.1 ms, < 0.4%).
- GPT-J-6B has no chat template, so its RAG\* baseline uses a 2,048-token truncated
  plain-text prompt.
- Paraphrase numbers are 10-fold leave-one-out: the queried paraphrase is never part
  of the index that answers it.
- The experiments excluded from the paper are kept under `legacy/` for provenance and
  are not referenced above.
