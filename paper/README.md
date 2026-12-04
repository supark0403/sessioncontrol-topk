# Paper scope — poster & thesis

This folder contains exactly the code and result files behind
`report/포스터/세션라우팅_포스터_HPIC.pdf` and `report/포스터/졸업논문_박성수.pdf`.

Everything outside this scope (k-sweep, key-layer separation, non-oracle write,
other edit layers, the reconstructed 8-question panel, TTFT microbenchmarks) lives
in `../legacy/` and is **not** part of the paper.

## What is measured

| Block | Setup |
|---|---|
| 3-way comparison | N = 512 bank, 64 questions, 5 runs, Full ΔW / Top-k (k = 8) / RAG* |
| N-scaling | N = 8, 16, 32, 64, 128, 256, 512, 5 runs each, RAG* measured at every N |
| Paraphrase indexing | 4 sets × 10-fold leave-one-out × 64 questions, 10 paraphrases, modes Original / Average / Multi-Key |
| Paraphrase answers | same queries, route + exact + end-to-end latency |

Models: Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, GPT-J-6B
(bf16, 2×16 GB layer-sharded).

## Protocol

- **route** = query-key extraction (`capture_keys`) + key search over the bank + ΔW scoring of the k=8 candidates.
- **answer** = generation with the selected session's ΔW, then restore.
- **e2e** = route + answer.
- **RAG\*** = prompt prefill + decoding of one retrieved record (query embedding and retrieval add 2.1 ms, < 0.4%, outside the timer).
- Reported latency = mean of per-run medians (`rep_median_mean_ms`).
- Paraphrase evaluation is 10-fold leave-one-out: the queried paraphrase is held out and the index is built from the remaining nine.

## Headline results (N = 512, 5 runs)

| Model | Full ΔW | Top-k (k=8) | RAG\* | Speedup |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 943 ms | 270 ms | 1092 ms | 3.49× |
| Qwen2.5-7B-Instruct | 1032 ms | 290 ms | 945 ms | 3.56× |
| Mistral-7B-Instruct-v0.3 | 964 ms | 291 ms | 1170 ms | 3.31× |
| GPT-J-6B | 936 ms | 268 ms | 510 ms | 3.49× |

N-scaling (5 runs): Full ΔW 200–330 ms up to N=64 → 936–1032 ms at N=512 (2.9–3.2×);
Top-k 214–291 ms; RAG\* 510–1170 ms (±4%).

Accuracy (identical across runs): exact 57/51/44/52; route 64/64/63/55 (ΔW) and
64/64/63/56 (Top-k); RAG\* route 64/64/64/64, exact 61/64/52/62.

Paraphrase indexing (2,560 queries/model, 10-fold leave-one-out): key recall@1 goes
91.6→98.8→99.2 (Llama), 89.7→98.2→99.1 (Qwen), 88.7→96.1→99.5 (Mistral),
93.8→99.0→99.6% (GPT-J) for Original/Average/Multi-Key. End to end, final routing
(90.2/88.9/84.0/67.0%) and exact (58.1/32.7/40.0/55.2%) are flat across modes because
the target is already in the top-8 for 92.3–99.9% of queries.

## Files

```
scripts/eval64.py         3-way accuracy + latency (5 runs)
scripts/run_eval64.py     per-model env runner
scripts/bench_scaling7.py N-scaling, all arms, every N
scripts/run_scaling7.py   per-model env runner
scripts/bench_para_full.py paraphrase route/exact/e2e (10-fold leave-one-out)
scripts/run_para_full.py  per-model env runner
scripts/bench_keymodes.py key-mode latency (Original/Average/Multi-Key)
scripts/run_keymodes.py   per-model env runner
scripts/para_eval64.py    paraphrase recall@1/@8 (ranking only)

results/results64.json                3-way accuracy + E2E per model (5 runs)
results/scaling7/<model>.json         per-N summary (delta, topk, rag)
results/keymodes/<model>.json         key-mode summary
results/para_eval10/<model>_<set>.json  paraphrase recall, per set
results/para_full/<model>.json        paraphrase route/exact/e2e per mode
```

The scripts expect the workspace layout used for the paper:

```
<workspace>/
  code/                  upstream SessionControl (commit e377e42)
  llama/exp/             these scripts (for the llama run)
  llama/models/...       checkpoints + all-MiniLM-L6-v2
  llama/exp/runs/local-512/   bank produced by experiment_local.py
```

`run_eval64.py` sets `EXP_MODEL`/`EXP_LAYERS`/`EXP_*` per model; the evaluation
scripts read the 512-session bank from `<model>/exp/runs/local-512/`.

## Not in this folder

- k-sweep (k = 1, 4, 8, 16) — earlier analysis, excluded from the paper.
- Key-layer separation and non-oracle write — excluded.
- 8-question panel reconstruction — only used for the upstream aggregate check.
- TTFT and route-only microbenchmarks.
