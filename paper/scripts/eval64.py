"""64-question, 3-arm comparison on the full 512-session bank.

Arms
  delta : query key -> full energy over 512 factors -> generate
  topk  : query key -> cosine top-k -> energy over k -> generate
  rag   : MiniLM retrieval over 512 stored questions -> prefix prefill -> generate

The script is shared by llama/qwen/mistral/gptj. The model-specific env is set by
run_eval64.py before this process imports common/torch.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import common  # noqa: E402
import patches  # noqa: E402
import compact_session_memory as csm  # noqa: E402
from compact_session_memory import CompactSessionMemory, capture_keys  # noqa: E402
from experiment_utils import document, evaluated, metrics  # noqa: E402
from memory_comparison_core import (bank_prefix, query_suffix, prefill,  # noqa: E402
                                    decode_cached, embed, rank_vectors)
from answer_only_generation import generate_answer_batch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def load_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def median(values):
    return float(statistics.median(values)) if values else 0.0


def records(items):
    return [dict(record_id="record-" + str(i), sid=r["sid"], stored_question=r["question"],
                 stored_answer=r["answer"],
                 conversation="\n".join(t["role"] + ": " + t["content"] for t in r["context"]))
            for i, r in enumerate(items)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--arms", default="delta,topk,rag")
    ap.add_argument("--suffix", default="",
                    help="extra generation-only instruction; routing/retrieval keeps the original question")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    model_dir = Path(common.MODEL).resolve().parent.parent
    run = model_dir / "exp" / "runs" / "local-512"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    items = load_json(run / "items.json")
    targets = [it for it in items if it["sid"].startswith("qa-")]
    if args.limit:
        targets = targets[: args.limit]
    bank = records(items)
    print(f"model={model_dir.name} bank={len(items)} targets={len(targets)} k={args.k}", flush=True)

    os.chdir(common.CODE)
    patches.install()
    if os.environ.get("EXP_ALIGN_IDS") == "1":
        import patches_align
        patches_align.install()

    tok, model = common.load_model()
    names = common.NAMES
    compact = CompactSessionMemory(model, names, run / "factors")
    sid_list = [it["sid"] for it in items]

    # ---- stored keys: one normalized vector per session (concat over edit layers) ----
    key_mat = None
    if "topk" in arms:
        rows = []
        for it in items:
            p = run / "keys" / (it["sid"] + ".pt")
            k = torch.load(p, map_location="cpu", weights_only=True).float().reshape(-1)
            rows.append(torch.nn.functional.normalize(k, dim=-1))
        key_mat = torch.stack(rows)
        print(f"keys={tuple(key_mat.shape)}", flush=True)

    # ---- RAG index ----
    encoder = etok = vectors = None
    rag_ok = "rag" in arms and getattr(tok, "chat_template", None) is not None
    if "rag" in arms and not rag_ok:
        print("RAG skipped: tokenizer has no chat template", flush=True)
    if rag_ok:
        emb_path = str(Path(common.MODEL).parent / "all-MiniLM-L6-v2")
        etok = AutoTokenizer.from_pretrained(emb_path, local_files_only=True)
        encoder = AutoModel.from_pretrained(emb_path, local_files_only=True).to("cuda:0").float().eval()
        vectors = embed(encoder, etok, [it["question"] for it in items])
        print(f"rag index={tuple(vectors.shape)}", flush=True)

    # ---- resume ----
    trials = {}
    for arm in arms:
        p = out / f"trials_{arm}.json"
        trials[arm] = load_json(p, [])
    seen = {arm: {(t["qid"], t.get("repeat", 0)) for t in rows}
            for arm, rows in trials.items()}
    started = time.monotonic()

    def flush(arm):
        save_json(out / f"trials_{arm}.json", trials[arm])

    for it in targets:
        for repeat in range(args.repeats):
            q = it["question"]
            gen_q = q + args.suffix

            if "delta" in arms and (it["qid"], repeat) not in seen["delta"]:
                t0 = time.monotonic()
                keys = capture_keys(model, tok, names, [q])
                scores = {r["sid"]: csm.factor_scores(compact.load(r["sid"]), keys)[0]
                          for r in items}
                pick = max(scores, key=lambda s: (scores[s], s))
                route_s = time.monotonic() - t0
                t1 = time.monotonic()
                final = compact.run(pick, lambda m: generate_answer_batch(m, tok, [gen_q]))[0]
                ans_s = time.monotonic() - t1
                compact.restore()
                tr = evaluated(it, final, route_s + ans_s, selected_sid=pick)
                tr.update(repeat=repeat, arm="delta", route_seconds=route_s,
                          answer_seconds=ans_s)
                trials["delta"].append(tr)
                flush("delta")
                print(f"delta {it['qid']} hit={tr['retrieval_at1']} exact={tr['returned_exact']} "
                      f"f1={tr['token_f1']:.3f} {route_s + ans_s:.1f}s", flush=True)

            if "topk" in arms and (it["qid"], repeat) not in seen["topk"]:
                t0 = time.monotonic()
                keys = capture_keys(model, tok, names, [q])
                qk = torch.nn.functional.normalize(
                    torch.cat([keys[x][0].float().cpu() for x in names]), dim=-1)
                cos = key_mat @ qk
                top = torch.topk(cos, args.k).indices.tolist()
                cand = [sid_list[i] for i in top]
                route_s = time.monotonic() - t0
                t1 = time.monotonic()
                sc = {s: csm.factor_scores(compact.load(s), keys)[0] for s in cand}
                pick = max(sc, key=lambda s: (sc[s], s))
                energy_s = time.monotonic() - t1
                t2 = time.monotonic()
                final = compact.run(pick, lambda m: generate_answer_batch(m, tok, [gen_q]))[0]
                ans_s = time.monotonic() - t2
                compact.restore()
                key_rank = (top.index(sid_list.index(it["sid"])) + 1
                            if it["sid"] in cand else 0)
                tr = evaluated(it, final, route_s + energy_s + ans_s, selected_sid=pick)
                tr.update(repeat=repeat, arm="topk", k=args.k,
                          key_hit=(it["sid"] in cand), key_rank=key_rank,
                          route_seconds=route_s + energy_s, answer_seconds=ans_s)
                trials["topk"].append(tr)
                flush("topk")
                print(f"topk  {it['qid']} hit={tr['retrieval_at1']} exact={tr['returned_exact']} "
                      f"f1={tr['token_f1']:.3f} {route_s + energy_s + ans_s:.1f}s", flush=True)

            if rag_ok and (it["qid"], repeat) not in seen["rag"]:
                t0 = time.monotonic()
                qv = embed(encoder, etok, [q])[0]
                ranked = rank_vectors(qv, vectors, 1)
                sel = bank[ranked[0][0]]
                pids = tok.encode(bank_prefix(tok, [document(sel)]), add_special_tokens=False)
                suffix = tok.encode(query_suffix(tok, gen_q), add_special_tokens=False)
                if len(pids) + len(suffix) + 64 > model.config.max_position_embeddings:
                    print(f"rag {it['qid']} skipped: context_limit", flush=True)
                    continue
                cache = prefill(model, pids, chunk_size=256)
                final, cache = decode_cached(model, tok, cache, suffix)
                ans_s = time.monotonic() - t0
                cache = None
                tr = evaluated(it, final, ans_s, sources=[sel["sid"]])
                tr.update(repeat=repeat, arm="rag", answer_seconds=ans_s,
                          context_tokens=len(pids))
                trials["rag"].append(tr)
                flush("rag")
                print(f"rag   {it['qid']} hit={tr['retrieval_at1']} exact={tr['returned_exact']} "
                      f"f1={tr['token_f1']:.3f} {ans_s:.1f}s", flush=True)
                if len(trials["rag"]) % 16 == 0:
                    gc.collect(); torch.cuda.empty_cache()

    # ---- summary: one block per repeat, then mean/std across repeats ----
    summary = {}
    for arm, rows in trials.items():
        by_repeat = {}
        for r in rows:
            by_repeat.setdefault(r.get("repeat", 0), []).append(r)
        if not by_repeat:
            continue
        per = []
        for rep in sorted(by_repeat):
            rs = by_repeat[rep]
            s = metrics(rs)
            per.append(dict(
                repeat=rep, n=s["n"],
                exact=s["returned_exact"]["count"],
                exact_rate=s["returned_exact"]["rate"],
                contains=s["contains_reference"]["count"],
                contains_rate=s["contains_reference"]["rate"],
                f1=s["mean_token_f1"],
                retrieval1=(None if s["retrieval_at1"] is None else s["retrieval_at1"]["count"]),
                route_ms=round(median([r.get("route_seconds", 0.0) for r in rs]) * 1000, 1),
                answer_ms=round(median([r.get("answer_seconds", 0.0) for r in rs]) * 1000, 1),
                e2e_ms=round(median([r["query_seconds"] for r in rs]) * 1000, 1),
            ))

        def avg(key):
            return round(statistics.mean(p[key] for p in per), 4)

        def sd(key):
            return round(statistics.stdev(p[key] for p in per), 4) if len(per) > 1 else 0.0

        first = per[0]
        summary[arm] = dict(
            runs=len(per), n=first["n"],
            exact=first["exact"], exact_mean=avg("exact"), exact_std=sd("exact"),
            exact_rate=first["exact_rate"],
            contains=first["contains"], contains_mean=avg("contains"), contains_std=sd("contains"),
            f1=first["f1"], f1_mean=avg("f1"), f1_std=sd("f1"),
            retrieval1=first["retrieval1"], retrieval1_mean=avg("retrieval1"),
            route_ms=first["route_ms"], route_mean=avg("route_ms"), route_std=sd("route_ms"),
            answer_ms=first["answer_ms"], answer_mean=avg("answer_ms"), answer_std=sd("answer_ms"),
            e2e_ms=first["e2e_ms"], e2e_mean=avg("e2e_ms"), e2e_std=sd("e2e_ms"),
            per_repeat=per,
        )
    meta = dict(model=model_dir.name, bank=len(items), targets=len(targets), k=args.k,
                arms=arms, repeats=args.repeats,
                elapsed_seconds=round(time.monotonic() - started, 1),
                items=[it["qid"] for it in targets])
    save_json(out / "summary.json", dict(summary=summary, meta=meta))
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
