"""말바꿈 강건성 전체 측정 — route / exact / e2e를 한 세션에서.

4세트(A-D) × 10-fold leave-one-out × 64문항 × 3모드(single/avg/multi).
fold f의 질의 = f번째 말바꿈 문장, 인덱스 = 나머지 9개(평균/다중) 또는 원문 키(single).
답변은 말바꿈 질의로 생성해 세션의 저장 정답과 비교한다(exact).

    python run_para_full.py --models llama,qwen,mistral,gptj
결과: <model>/exp2/runs/para_full/{trials_<set>.json,summary.json}
"""
import argparse
import json
import os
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
ap.add_argument("--sets", default="ABCD")
ap.add_argument("--folds", type=int, default=10)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--tag", default="para_full")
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


def summarize(rows):
    out = {}
    for mode in ("single", "avg", "multi"):
        t = [r for r in rows if r["mode"] == mode]
        if not t:
            continue
        e2e = [r["query_seconds"] * 1000 for r in t]
        out[mode] = dict(
            n=len(t),
            recall_at1=round(sum(bool(r["retrieval_at1"]) for r in t) / len(t) * 100, 1),
            exact=round(sum(bool(r["returned_exact"]) for r in t) / len(t) * 100, 1),
            e2e_median_ms=round(statistics.median(e2e), 1),
            e2e_mean_ms=round(statistics.mean(e2e), 1),
            route_median_ms=round(statistics.median(r["route_seconds"] * 1000 for r in t), 1),
            answer_median_ms=round(statistics.median(r["answer_seconds"] * 1000 for r in t), 1),
        )
    return out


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

    for it in targets[:2]:
        ks = capture_keys(model, tok, names, [it["question"]])
        factor_scores(compact.load(it["sid"]), ks)
        compact.restore()
        generate_answer_batch(model, tok, [it["question"]])
    print("warmup done", flush=True)

    out = model_dir / "exp2" / "runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for set_name in args.sets:
        dest = out / f"trials_{set_name}.json"
        if args.resume and dest.exists():
            rows = json.loads(dest.read_text(encoding="utf-8"))
            all_rows.extend(rows)
            print(f"set {set_name} resumed ({len(rows)})", flush=True)
            continue

        para = json.loads((model_dir / "exp2" / "runs" / f"para10_{set_name}.json")
                          .read_text(encoding="utf-8"))
        keydir = model_dir / "exp2" / "runs" / f"keys10_{set_name}"
        rows = []
        begin = time.monotonic()
        for qi, it in enumerate(targets):
            sid, ref_answer = it["sid"], it["answer"]
            ks = F(torch.load(keydir / (sid + ".pt"), map_location="cpu",
                              weights_only=True).float(), dim=-1)
            paras = para[it["qid"]]["paraphrases"][: args.folds]
            ti = index[sid]
            for fold in range(min(args.folds, len(paras))):
                qtext = paras[fold]
                keep = [i for i in range(1, args.folds + 1) if i != fold + 1]
                avg = F(ks[keep].mean(dim=0), dim=-1)
                for j in range(3):
                    mode = ("single", "avg", "multi")[(qi + fold + j) % 3]
                    t0 = time.monotonic()
                    keys = capture_keys(model, tok, names, [qtext])
                    qk = F(torch.cat([keys[x][0].float().cpu() for x in names]), dim=-1)
                    cos = key_mat @ qk
                    if mode == "single":
                        cos[ti] = qk @ ks[0]
                    elif mode == "avg":
                        cos[ti] = qk @ avg
                    else:
                        cos[ti] = (ks[keep] @ qk).max()
                    top = torch.topk(cos, 8).indices.tolist()
                    cand = [sid_list[i] for i in top]
                    sc = {s: factor_scores(compact.load(s), keys)[0] for s in cand}
                    pick = max(sc, key=lambda s: (sc[s], s))
                    route_s = time.monotonic() - t0
                    t1 = time.monotonic()
                    final = compact.run(pick, lambda m: generate_answer_batch(m, tok, [qtext]))[0]
                    ans_s = time.monotonic() - t1
                    compact.restore()
                    tr = evaluated(it, final, route_s + ans_s, selected_sid=pick)
                    tr.update(set=set_name, fold=fold, mode=mode,
                              route_seconds=route_s, answer_seconds=ans_s)
                    rows.append(tr)

        dest.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        all_rows.extend(rows)
        print(f"set {set_name} done {summarize(rows)} ({time.monotonic() - begin:.0f}s)", flush=True)

    summary = summarize(all_rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("saved", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
