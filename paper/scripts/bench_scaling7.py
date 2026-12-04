"""3-way E2E vs N = 8,16,32,64,128,256,512 — 한 세션에서 전부 재측정.

Full ΔW / Top-k / RAG* 를 모든 N에서 잰다. RAG*는 레코드 1개라 N에 따라
프롬프트가 변하지 않지만, 평평함을 가정하지 않고 N마다 실측한다.

    python run_scaling7.py --models llama,qwen,mistral,gptj
결과: <model>/exp/runs/scaling7/{trials_<n>.json,summary.json}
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
ap.add_argument("--sizes", default="8,16,32,64,128,256,512")
ap.add_argument("--sweep-repeats", type=int, default=2)
ap.add_argument("--rag-repeats", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tag", default="scaling7")
args = ap.parse_args()
sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
SUFFIX = " Answer with only the shortest answer, exactly as stored. Do not write a sentence."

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
from experiment_utils import document, evaluated  # noqa: E402
from memory_comparison_core import (SYSTEM, answer_boundary,  # noqa: E402
                                    assert_prefix_unchanged, bank_prefix,
                                    cache_payload_bytes, decode_cached, embed,
                                    prefix_fingerprint, prefill, query_suffix,
                                    rank_vectors)
from transformers import AutoModel, AutoTokenizer  # noqa: E402

F = torch.nn.functional.normalize


def decode_short(model, tokenizer, cache, suffix_ids, *, cap=64):
    start = cache.get_seq_length()
    fingerprint = prefix_fingerprint(cache)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    generated = []
    reason = "cap"
    maximum = cache_payload_bytes(cache)
    next_ids = suffix_ids
    with torch.inference_mode():
        for _ in range(cap):
            position = cache.get_seq_length()
            x = torch.tensor([next_ids], device=model.device)
            result = model.model(input_ids=x, past_key_values=cache, use_cache=True,
                                 cache_position=torch.arange(position, position + len(next_ids),
                                                             device=model.device))
            cache = result.past_key_values
            logits = model.lm_head(result.last_hidden_state[:, -1, :]).float()
            token = int(logits.argmax(-1).item())
            generated.append(token)
            maximum = max(maximum, cache_payload_bytes(cache))
            del result, logits, x
            if token in eos:
                reason = "eos"
                break
            emitted = tokenizer.decode(generated, skip_special_tokens=True)
            if "\n" in emitted and emitted.strip():
                reason = "newline"
                break
            next_ids = [token]
    torch.cuda.synchronize() if model.device.type == "cuda" else None
    emitted = tokenizer.decode(generated, skip_special_tokens=True).strip()
    returned, boundary = answer_boundary(emitted)
    cache.crop(start)
    assert_prefix_unchanged(cache, fingerprint)
    return dict(text=returned or emitted, emitted_text=emitted, tokens=len(generated),
                token_ids=generated, finish_reason=reason, hit_cap=reason == "cap",
                boundary_removed=boundary is not None), cache


def plain_prefix(record, question, tok, limit):
    head = (SYSTEM + "\n\nStored memory record:\n\n" + record["record_id"]
            + "\nConversation:\n")
    tail = (f"\nStored question: {record['stored_question']}"
            f"\nStored answer: {record['stored_answer']}\n\nQuestion: ")
    suffix_len = len(tok.encode(plain_suffix(question), add_special_tokens=False))
    fixed = (len(tok.encode(head, add_special_tokens=False))
             + len(tok.encode(tail, add_special_tokens=False)))
    budget = limit - 64 - suffix_len - fixed - 16
    conv_ids = tok.encode(record["conversation"], add_special_tokens=False)
    conv = tok.decode(conv_ids[-budget:]) if len(conv_ids) > budget else record["conversation"]
    return head + conv + tail


def plain_suffix(question):
    return question + SUFFIX + "\nAnswer:"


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
    is_gptj = model.config.model_type == "gptj"
    names = common.NAMES
    compact = CompactSessionMemory(model, names, run / "factors")
    limit = (getattr(model.config, "max_position_embeddings", None)
             or model.config.n_positions)

    key_mat = torch.stack([
        F(torch.load(run / "keys" / (sid + ".pt"), map_location="cpu",
                     weights_only=True).float().reshape(-1), dim=-1)
        for sid in sid_list])

    emb_path = str(Path(common.MODEL).parent / "all-MiniLM-L6-v2")
    etok = AutoTokenizer.from_pretrained(emb_path, local_files_only=True)
    encoder = AutoModel.from_pretrained(emb_path, local_files_only=True).to("cuda:0").float().eval()
    vectors = embed(encoder, etok, [it["question"] for it in items])

    warm_n = 512 if 512 in sizes else sizes[-1]
    for it in targets[:4]:
        rng = random.Random(f"{it['qid']}:{warm_n}")
        ti = index[it["sid"]]
        pick_idx = [ti] + rng.sample([i for i in range(len(items)) if i != ti], warm_n - 1)
        q = it["question"]
        keys = capture_keys(model, tok, names, [q])
        scores = {sid_list[i]: factor_scores(compact.load(sid_list[i]), keys)[0] for i in pick_idx}
        pick = max(scores, key=lambda s: (scores[s], s))
        compact.run(pick, lambda m: generate_answer_batch(m, tok, [q]))
        compact.restore()
    print("warmup done", flush=True)

    out = model_dir / "exp" / "runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for n in sizes:
        rows = []
        begin = time.monotonic()
        for rep in range(args.sweep_repeats):
            for it in targets:
                ti = index[it["sid"]]
                rng = random.Random(f"{it['qid']}:{n}")
                pick_idx = [ti] + rng.sample([i for i in range(len(items)) if i != ti], n - 1)
                q = it["question"]

                t0 = time.monotonic()
                keys = capture_keys(model, tok, names, [q])
                scores = {sid_list[i]: factor_scores(compact.load(sid_list[i]), keys)[0]
                          for i in pick_idx}
                pick = max(scores, key=lambda s: (scores[s], s))
                route_s = time.monotonic() - t0
                t1 = time.monotonic()
                final = compact.run(pick, lambda m: generate_answer_batch(m, tok, [q]))[0]
                ans_s = time.monotonic() - t1
                compact.restore()
                tr = evaluated(it, final, route_s + ans_s, selected_sid=pick)
                tr.update(n=n, arm="delta", repeat=rep, route_seconds=route_s,
                          answer_seconds=ans_s)
                rows.append(tr)

                t0 = time.monotonic()
                keys = capture_keys(model, tok, names, [q])
                qk = F(torch.cat([keys[x][0].float().cpu() for x in names]), dim=-1)
                cos = key_mat[pick_idx] @ qk
                top = torch.topk(cos, min(8, n)).indices.tolist()
                cand = [sid_list[pick_idx[i]] for i in top]
                sc = {s: factor_scores(compact.load(s), keys)[0] for s in cand}
                p2 = max(sc, key=lambda s: (sc[s], s))
                route2 = time.monotonic() - t0
                t1 = time.monotonic()
                f2 = compact.run(p2, lambda m: generate_answer_batch(m, tok, [q]))[0]
                topk_s = time.monotonic() - t1
                compact.restore()
                tr2 = evaluated(it, f2, route2 + topk_s, selected_sid=p2)
                tr2.update(n=n, arm="topk", repeat=rep, route_seconds=route2,
                           answer_seconds=topk_s)
                rows.append(tr2)

        for rep in range(args.rag_repeats):
            for it in targets:
                ti = index[it["sid"]]
                rng = random.Random(f"{it['qid']}:{n}")
                pick_idx = [ti] + rng.sample([i for i in range(len(items)) if i != ti], n - 1)
                q = it["question"]
                qv = embed(encoder, etok, [q])[0]
                ranked = rank_vectors(qv, vectors[pick_idx], 1)
                sel = items[pick_idx[ranked[0][0]]]
                rec = dict(record_id="record", sid=sel["sid"], stored_question=sel["question"],
                           stored_answer=sel["answer"],
                           conversation="\n".join(t["role"] + ": " + t["content"]
                                                  for t in sel["context"]))
                if is_gptj:
                    ptext, stext = plain_prefix(rec, q, tok, limit), plain_suffix(q)
                else:
                    ptext = bank_prefix(tok, [document(rec)])
                    stext = query_suffix(tok, q + SUFFIX)
                pids = tok.encode(ptext, add_special_tokens=False)
                sids = tok.encode(stext, add_special_tokens=False)
                if len(pids) + len(sids) + 64 > limit:
                    continue
                t0 = time.monotonic()
                cache = prefill(model, pids, chunk_size=256)
                f3, cache = (decode_short(model, tok, cache, sids) if is_gptj
                             else decode_cached(model, tok, cache, sids))
                rag_s = time.monotonic() - t0
                cache = None
                if is_gptj:
                    f3 = dict(f3)
                    f3["text"] = f3["emitted_text"].split("\n", 1)[0].strip()
                tr3 = evaluated(it, f3, rag_s, sources=[sel["sid"]])
                tr3.update(n=n, arm="rag", repeat=rep, route_seconds=0.0,
                           answer_seconds=rag_s, context_tokens=len(pids))
                rows.append(tr3)

        (out / f"trials_{n}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        summary[str(n)] = {arm: stats_for([r for r in rows if r["arm"] == arm])
                           for arm in ("delta", "topk", "rag")}
        print(f"N={n} {json.dumps(summary[str(n)], ensure_ascii=False)} "
              f"({time.monotonic() - begin:.0f}s)", flush=True)

    summary["sweep_repeats"] = args.sweep_repeats
    summary["rag_repeats"] = args.rag_repeats
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print("saved", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
