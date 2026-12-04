"""64-question, 10-paraphrase mean-key experiment.

Stored key variants
  single : original question key
  avg    : mean of the other 9 paraphrase keys (10-fold)
  multi  : max cosine over the other 9 paraphrase keys

Only the 64 target sessions carry paraphrase keys; the 448 distractors keep
their original keys. This is the "matched control" used in exp2, so the
single/avg/multi comparison changes only the target key.
"""
import argparse
import json
import statistics
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
F = torch.nn.functional.normalize


def load_keys(path):
    return torch.load(path, map_location="cpu", weights_only=True).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="A")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    items = json.loads((ROOT / "llama" / "exp" / "data" / "prepared" / "items_512.json")
                       .read_text(encoding="utf-8"))
    targets = [it for it in items if it["sid"].startswith("qa-")]
    target_index = {it["sid"]: i for i, it in enumerate(items)}
    keydir = ROOT / args.model / "exp2" / "runs" / f"keys10_{args.set}"
    bankdir = ROOT / args.model / "exp" / "runs" / "local-512" / "keys"

    # 512 original keys (target row 0 comes from the new capture for consistency)
    orig = []
    rows = {}
    for it in items:
        sid = it["sid"]
        if sid.startswith("qa-"):
            k = F(load_keys(keydir / (sid + ".pt")), dim=-1)
            rows[sid] = k
            orig.append(k[0])
        else:
            orig.append(F(load_keys(bankdir / (sid + ".pt")).reshape(-1), dim=-1))
    single = torch.stack(orig)  # [512, dim]

    n = len(targets)
    print(f"model={args.model} set={args.set} targets={n} bank={len(items)}", flush=True)

    # ---- gate ----
    qrows = torch.cat([rows[it["sid"]][1:1 + args.folds] for it in targets])  # [640, dim]
    all_keys = []
    owner = []
    for ti, it in enumerate(items):
        sid = it["sid"]
        if sid.startswith("qa-"):
            all_keys.append(rows[sid])
            owner += [ti] * rows[sid].shape[0]
        else:
            all_keys.append(orig[ti].unsqueeze(0))
            owner += [ti]
    all_keys = torch.cat(all_keys)
    owner = torch.tensor(owner)
    sim = qrows @ all_keys.T
    same = owner.unsqueeze(0) == torch.arange(n).repeat_interleave(args.folds).unsqueeze(1)
    sim = sim.masked_fill(same, -2.0)
    between = sim.max(dim=1).values
    within = []
    for it in targets:
        p = rows[it["sid"]][1:1 + args.folds]
        s = p @ p.T
        m = p.shape[0]
        within.append(((s.sum() - s.diag().sum()) / (m * (m - 1))).item())
    gate = dict(
        within_mean=round(statistics.mean(within), 4),
        within_min=round(min(within), 4),
        within_max=round(max(within), 4),
        between_mean=round(between.mean().item(), 4),
        between_max=round(between.max().item(), 4),
        margin_mean=round(statistics.mean(within) - between.mean().item(), 4),
        n_targets=n,
    )

    # ---- routing ----
    results = {}
    per_question = {}
    for fold in range(args.folds):
        ranks = {v: [] for v in ("single", "avg", "multi")}
        avg = single.clone()
        for ti, it in enumerate(targets):
            sid = it["sid"]
            p = rows[sid][1:1 + args.folds]
            keep = [i for i in range(args.folds) if i != fold]
            avg[target_index[sid]] = F(p[keep].mean(dim=0), dim=-1)
        for ti, it in enumerate(targets):
            sid = it["sid"]
            p = rows[sid][1:1 + args.folds]
            keep = [i for i in range(args.folds) if i != fold]
            q = p[fold]
            idx = target_index[sid]
            s_single = single @ q
            s_avg = avg @ q
            s_multi = s_single.clone()
            s_multi[idx] = (p[keep] @ q).max()
            for name, s in (("single", s_single), ("avg", s_avg), ("multi", s_multi)):
                order = torch.argsort(s, descending=True)
                ranks[name].append(int((order == idx).nonzero()[0]) + 1)

        results[str(fold)] = {}
        for v, r in ranks.items():
            m = len(r)
            results[str(fold)][v] = dict(
                n=m,
                recall_at1=round(sum(x == 1 for x in r) / m, 4),
                recall_at8=round(sum(x <= 8 for x in r) / m, 4),
                mrr=round(sum(1.0 / x for x in r) / m, 4),
                mean_rank=round(statistics.mean(r), 2),
                ranks=r,
            )
            per_question.setdefault(v, []).extend(
                dict(qid=targets[i]["qid"], fold=fold, rank=r[i]) for i in range(n))
        print(fold, {v: results[str(fold)][v]["recall_at1"] for v in results[str(fold)]}, flush=True)

    # ---- per-question pass counts ----
    pq = {}
    for v, r in per_question.items():
        by = {}
        for row in r:
            by.setdefault(row["qid"], []).append(row["rank"])
        pq[v] = {q: dict(pass1=sum(x == 1 for x in rs), n=len(rs),
                         mean_rank=round(statistics.mean(rs), 2))
                 for q, rs in by.items()}

    # ---- negative control: shuffle paraphrase owners ----
    perm = [(i + 1) % n for i in range(n)]  # derangement: no fixed point
    neg = []
    for fold in range(args.folds):
        avg = single.clone()
        for ti, it in enumerate(targets):
            donor = targets[perm[ti]]["sid"]
            p = rows[donor][1:1 + args.folds]
            keep = [i for i in range(args.folds) if i != fold]
            avg[target_index[it["sid"]]] = F(p[keep].mean(dim=0), dim=-1)
        for ti, it in enumerate(targets):
            q = rows[it["sid"]][1 + fold]
            s = avg @ q
            order = torch.argsort(s, descending=True)
            neg.append(int((order == target_index[it["sid"]]).nonzero()[0]) + 1)

    overall = {}
    for v in ("single", "avg", "multi"):
        vals = [results[str(f)][v] for f in range(args.folds)]
        overall[v] = dict(
            recall_at1=round(statistics.mean(x["recall_at1"] for x in vals), 4),
            recall_at8=round(statistics.mean(x["recall_at8"] for x in vals), 4),
            mrr=round(statistics.mean(x["mrr"] for x in vals), 4),
            mean_rank=round(statistics.mean(x["mean_rank"] for x in vals), 2),
            queries=sum(x["n"] for x in vals))
        always = sum(1 for q in pq[v].values() if q["pass1"] == q["n"])
        never = sum(1 for q in pq[v].values() if q["pass1"] == 0)
        overall[v].update(questions_always=always, questions_never=never,
                          questions=len(pq[v]))

    payload = dict(gate=gate, folds=results, overall=overall, per_question=pq,
                   negative_control=dict(
                       n=len(neg),
                       recall_at1=round(sum(x == 1 for x in neg) / len(neg), 4),
                       recall_at8=round(sum(x <= 8 for x in neg) / len(neg), 4),
                       mrr=round(sum(1.0 / x for x in neg) / len(neg), 4)))
    out = Path(args.out) if args.out else (
        ROOT / args.model / "exp2" / "runs" / f"para_eval10_{args.set}.json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dict(gate=gate, negative=payload["negative_control"]), indent=1), flush=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
