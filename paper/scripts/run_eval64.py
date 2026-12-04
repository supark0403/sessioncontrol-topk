"""Run eval64.py for one or more model folders with the right env."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

MODELS = {
    "llama": dict(
        EXP_MODEL=str(ROOT / "llama" / "models" / "Llama-3.1-8B-Instruct"),
        EXP_LAYERS="13,14,15", EXP_DTYPE="bf16", EXP_SHARD="1",
        EXP_CUDA_ORDER="1,0",
    ),
    "qwen": dict(
        EXP_MODEL=str(ROOT / "qwen" / "models" / "Qwen2.5-7B-Instruct"),
        EXP_LAYERS="11,12,13", EXP_DTYPE="bf16", EXP_SHARD="1",
        EXP_CUDA_ORDER="1,0", EXP_SPLIT="14",
    ),
    "mistral": dict(
        EXP_MODEL=str(ROOT / "mistral" / "models" / "Mistral-7B-Instruct-v0.3"),
        EXP_LAYERS="5,6,7", EXP_DTYPE="bf16", EXP_SHARD="1",
        EXP_CUDA_ORDER="1,0", EXP_SPLIT="16", EXP_ALIGN_IDS="1",
    ),
    "gptj": dict(
        EXP_MODEL=str(ROOT / "gptj" / "models" / "gpt-j-6B"),
        EXP_LAYERS="5,6,7", EXP_DTYPE="bf16", EXP_SHARD="1",
        EXP_CUDA_ORDER="1,0", EXP_SPLIT="14",
        EXP_HPARAMS=str(ROOT / "gptj" / "config" / "alphaedit-hparams-gptj.json"),
        EXP_ALIGN_IDS="1", EXP_ATTN="eager", EXP_TRUNCATE="1",
        EXP_NAMES_TMPL="transformer.h.{}.mlp.fc_out.weight",
        EXP_PROJ_MODULE_TMPL="transformer.h.{}.mlp.fc_out",
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llama,qwen,mistral,gptj")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--arms", default="delta,topk,rag")
    ap.add_argument("--tag", default="eval64", help="output folder under exp/runs")
    ap.add_argument("--suffix", default="", help="generation-only answer-format instruction")
    args = ap.parse_args()

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        env = os.environ.copy()
        env.update(MODELS[name])
        out = ROOT / name / "exp" / "runs" / args.tag
        cmd = [sys.executable, str(HERE / "eval64.py"), "--out", str(out),
               "--k", str(args.k), "--repeats", str(args.repeats), "--arms", args.arms]
        if args.suffix:
            cmd += ["--suffix", args.suffix]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print("RUN", name, " ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
