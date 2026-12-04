"""bench_keymodes.py를 모델별 env로 순차 실행한다."""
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
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--rep-offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="keymodes_ctx")
    args = ap.parse_args()

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        env = os.environ.copy()
        env.update(MODELS[name])
        cmd = [sys.executable, str(HERE / "bench_keymodes.py"), "--model", name,
               "--repeats", str(args.repeats), "--rep-offset", str(args.rep_offset),
               "--tag", args.tag]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print("RUN", name, flush=True)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
