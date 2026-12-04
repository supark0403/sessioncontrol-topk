"""bench_scaling7.py를 모델별 env로 순차 실행한다."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from run_eval64 import MODELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llama,qwen,mistral,gptj")
    ap.add_argument("--sizes", default="8,16,32,64,128,256,512")
    ap.add_argument("--sweep-repeats", type=int, default=2)
    ap.add_argument("--rag-repeats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="scaling7")
    args = ap.parse_args()

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        env = os.environ.copy()
        env.update(MODELS[name])
        cmd = [sys.executable, str(HERE / "bench_scaling7.py"), "--model", name,
               "--sizes", args.sizes, "--sweep-repeats", str(args.sweep_repeats),
               "--rag-repeats", str(args.rag_repeats), "--tag", args.tag]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print("RUN", name, flush=True)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
