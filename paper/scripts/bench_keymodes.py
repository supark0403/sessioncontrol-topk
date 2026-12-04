"""키 모드별 E2E를 Fig 1(top-k)과 같은 조건으로 재측정한다.

기존 keymode 구간은 (a) 512세션 스캔이 없는 가벼운 루프에서, (b) 사전 저장된
qk와 gather 없는 `bank @ qk`로 재서 Fig 1보다 8~17% 빠르게 나왔다.
이 스크립트는 두 가지를 맞춘다.

  1) 문항마다 512세션 Full ΔW 스캔을 먼저 수행해 Fig 1과 같은 측정 맥락을 만든다.
  2) 라우팅 경로를 Fig 1과 동일하게: 라이브 capture_keys -> qk 조립 ->
     key_mat[pick_idx] gather -> (대상 키만 모드별로 치환) -> top-8 -> 8개 스코어링.

패러프레이즈는 세션당 10개다(keys10_*: row 0 = 원문, row 1..10 = 패러프레이즈).
Average Key = 10개의 평균, Multi-Key = 10개 전부.

    python run_keymodes.py --models llama,qwen,mistral,gptj --repeats 5
결과: <model>/exp/runs/keymodes_ctx/{trials.json,summary.json}
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = ROOT / "code"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CODE))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="llama")
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--rep-offset", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tag", default="keymodes_ctx")
args = ap.parse_args()

from run_eval64 import MODELS  # noqa: E402

os.environ.update(MODELS[args.model])

import torch  # noqa: E402
import common  # noqa: E402
import patches  # noqa: E402

os.chdir(common.CODE)
patches.install()
if os.environ.get("EXP_ALIGN_IDS") == "1":
    import patches_align  # noqa: E402

    patches_align.install()

from answer_only_generation import generate_answer_batch  # noqa: E402
from compact_session_memory import (CompactSessionMemory, capture_keys,  # noqa: E402
                                    factor_scores)
from experiment_utils import evaluated  # noqa: E402

F = torch.nn.functional.normalize


def stats_for(rows):
    by = {}
    for r in rows:
        by.setdefault(r["repeat"], []).append(r["query_seconds"] * 1000)
    rep_med = [statistics.median(v) for v in by.values()]
    pooled = [r["query_seconds"] * 1000 for r in rows]
    return dict(
        n_trials=len(rows), repeats=len(by),
        e2e_median_ms=round(statistics.median(pooled), 1),
        e2e_mean_ms=round(statistics.mean(pooled), 1),
        rep_medians_ms=[round(x, 1) for x in rep_med],
        rep_median_mean_ms=round(statistics.mean(rep_med), 1),
        rep_median_std_ms=round(statistics.stdev(rep_med), 1) if len(rep_med) > 1 else 0.0,
        route_median_ms=round(statistics.median(r["route_seconds"] * 1000 for r in rows), 1),
        answer_median_ms=round(statistics.median(r["answer_seconds"] * 1000 for r in rows), 1),
        exact=sum(r["returned_exact"] for r in rows),
        route=sum(bool(r["retrieval_at1"]) for r in rows),
    )


def main():
    model_dir = Path(common.MODEL).resolve().parent.parent
    run = model_dir / "exp" / "runs" / "local-512"
    items = json.loads((run / "items.json").read_text(encoding="utf-8"))
    targets = [it for it in items if it["sid"].startswith("qa-")]
    if args.limit:
        targets = targets[: args.limit]
    sid_list = [it["sid"] for it in items]
    index = {sid: i for i, sid in enumerate(sid_list)}

    tok, model = common.load_model()
    names = common.NAMES
    compact = CompactSessionMemory(model, names, run / "factors")
    key_mat = torch.stack([
        F(torch.load(run / "keys" / (sid + ".pt"), map_location="cpu",
                     weights_only=True).float().reshape(-1), dim=-1)
        for sid in sid_list])

    keydir = model_dir / "exp2" / "runs" / "keys10_A"
    k10 = {it["sid"]: F(torch.load(keydir / (it["sid"] + ".pt"), map_location="cpu",
                                   weights_only=True).float(), dim=-1) for it in targets}

    n = 512
    for it in targets[:2]:
        rng = random.Random(f"{it['qid']}:{n}")
        ti = index[it["sid"]]
        pick_idx = [ti] + rng.sample([i for i in range(len(items)) if i != ti], n - 1)
        keys = capture_keys(model, tok, names, [it["question"]])
        for i in pick_idx:
            factor_scores(compact.load(sid_list[i]), keys)
        compact.restore()
        generate_answer_batch(model, tok, [it["question"]])
    print("warmup done", flush=True)

    out = model_dir / "exp" / "runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    begin = time.monotonic()
    ORDERS = [("single", "avg", "multi"), ("avg", "multi", "single"), ("multi", "single", "avg")]
    for rep in range(args.rep_offset, args.rep_offset + args.repeats):
        for qi, it in enumerate(targets):
            sid, q = it["sid"], it["question"]
            ti = index[sid]
            rng = random.Random(f"{it['qid']}:{n}")
            pick_idx = [ti] + rng.sample([i for i in range(len(items)) if i != ti], n - 1)
            pos = pick_idx.index(ti)

            # --- context: Fig 1과 같은 512세션 스캔 (측정 제외) ---
            ctx_keys = capture_keys(model, tok, names, [q])
            for i in pick_idx:
                factor_scores(compact.load(sid_list[i]), ctx_keys)
            compact.restore()

            ks = k10[sid]
            avg = F(ks[1:].mean(dim=0), dim=-1)
            for mode in ORDERS[qi % 3]:
                t0 = time.monotonic()
                keys = capture_keys(model, tok, names, [q])
                qk = F(torch.cat([keys[x][0].float().cpu() for x in names]), dim=-1)
                cos = key_mat[pick_idx] @ qk
                if mode == "single":
                    cos[pos] = qk @ qk
                elif mode == "avg":
                    cos[pos] = avg @ qk
                else:
                    cos[pos] = (ks[1:] @ qk).max()
                top = torch.topk(cos, 8).indices.tolist()
                cand = [sid_list[pick_idx[i]] for i in top]
                sc = {s: factor_scores(compact.load(s), keys)[0] for s in cand}
                pick = max(sc, key=lambda s: (sc[s], s))
                route_s = time.monotonic() - t0
                t1 = time.monotonic()
                final = compact.run(pick, lambda m: generate_answer_batch(m, tok, [q]))[0]
                ans_s = time.monotonic() - t1
                compact.restore()
                tr = evaluated(it, final, route_s + ans_s, selected_sid=pick)
                tr.update(section="keymodes", n=n, arm="keymode", mode=mode, repeat=rep,
                          n_paraphrases=int(ks.shape[0] - 1),
                          route_seconds=route_s, answer_seconds=ans_s)
                rows.append(tr)
        print(f"rep {rep} done ({time.monotonic() - begin:.0f}s)", flush=True)

    (out / "trials.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    summary = {m: stats_for([r for r in rows if r["mode"] == m])
               for m in ("single", "avg", "multi")}
    summary["n_paraphrases"] = int(next(iter(k10.values())).shape[0] - 1)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("saved", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
