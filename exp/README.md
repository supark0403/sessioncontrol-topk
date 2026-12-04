# 512-session bank reproduction

Builds `runs/local-512/` — the bank used by every script in `../paper/scripts/`.
The upstream repository (`code/`) is never modified; these files are copies/adaptations.

## Files

| File | Role |
|---|---|
| `prepare_local.py` | copy of the upstream `scripts/prepare_experiment.py`; restores the 64-session cohort from LongMemEval + `config/session_manifest.json` |
| `build_extractive.py` | ports the upstream rule that generates the 448 extractive distractor sessions |
| `build_projection.py` | upstream `prepare_deep_projection_gpu1.py` formula, adapted for bf16 on 2 GPUs |
| `experiment_local.py` | copy of the upstream `experiment_real512_compact.py`; write stage (ΔW + factors + keys) |
| `common.py` / `patches.py` | model loading (layer sharding), hyperparameters, bf16 factor dtype wrapper |
| `key_overhead.py` | key capture/save cost and break-even (0.33 % write overhead) |
| `kv_bench.py` | full-prefix KV comparison (2/8 at N=8, 0/8 at N=16, OOM at N=32) |
| `run_original.py` / `show_results.py` | helpers for the upstream-protocol baseline |

## Run order

```powershell
.\.venv\Scripts\python.exe prepare_local.py --data models/longmemeval/longmemeval_s `
  --manifest ..\code\config\session_manifest.json --out data/prepared
.\.venv\Scripts\python.exe build_extractive.py
.\.venv\Scripts\python.exe build_projection.py --corpus data/prepared/distractors.jsonl `
  --out projection/alphaedit-13-15.pt --layers 13,14,15 --threshold 0.02

$env:EXP_MODEL='...\models\Llama-3.1-8B-Instruct'
$env:EXP_LAYERS='13,14,15'; $env:EXP_DTYPE='bf16'
$env:EXP_CUDA_ORDER='1,0'; $env:EXP_SHARD='1'

.\.venv\Scripts\python.exe experiment_local.py --out runs/local-512 --stage writes
```

`experiment_local.py --stage writes` produces `items.json`, `factors/` and `keys/`,
which is exactly what `../paper/scripts/` reads.

## What matches the upstream

- 64 session bodies / questions / answers: corpus sha256 match (`e23dff57...`).
- 448 extractive sessions: same rule (9–18 words, starts with I/My/We, unique first six words).
- 512 sessions total, no duplicate session or question.
- Model: Llama-3.1-8B-Instruct layers 13/14/15 in the paper; the other three models use
  their own layer triples (see `paper/scripts/run_eval64.py`).
- Write: grounded 50 steps, L2 = 0.1, clamp 0.75, kl 0.0625, v_loss_layer = 31.
- Generation: greedy, 64-token cap, stop on EOS or next turn.

## Differences from the upstream

| Item | Upstream | Here | Reason |
|---|---|---|---|
| dtype | float32 | bf16 | float32 weights need 32.1 GB |
| GPU | single | 2×16 GB layer-sharded | does not fit one 16 GB card |
| legacy dense deltas | provided | absent | not distributed upstream |

## Scope

k-sweep, the reconstructed 8-question panel, TTFT and route-only microbenchmarks are
**not part of the paper** and live in `../legacy/`. Evaluation (3-way, N-scaling,
paraphrase indexing) is in `../paper/`.
