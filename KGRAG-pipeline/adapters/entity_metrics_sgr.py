"""Supplementary entity-level metrics for the ORIGINAL SubgraphRAG retrieval output.

SubgraphRAG returns scored triples (that is what its LLM stage consumes).  To compare with the
other baselines (Hit@1/5, Recall@10/20, MRR) entities are ranked by the best score of any
retrieved triple that contains them (topic entity excluded).  Questions whose answers are not
in the candidate graph, or that retrieve nothing, count as misses.

    python adapters/entity_metrics_sgr.py --result <ckpt_dir>/retrieval_result.pth --out metrics.json
"""
import argparse
import json

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default=None, help="entity_names.json (index == KG node id) for id lookup")
    ap.add_argument("--trace", default=None, help="write a per-question trace jsonl (ranked nodes, triples, gold)")
    a = ap.parse_args()
    res = torch.load(a.result, weights_only=False)
    nid = {}
    if a.names:
        nid = {n: i for i, n in enumerate(json.load(open(a.names, encoding="utf-8")))}
    tf = open(a.trace, "w", encoding="utf-8") if a.trace else None
    rows = []
    for qid, s in res.items():
        gold = set(s["a_entity"])
        topic = set(s["q_entity"])
        best = {}
        for h, _, t, sc in s["scored_triples"]:
            for e in (h, t):
                if e not in topic and sc > best.get(e, -1):
                    best[e] = sc
        ranked = sorted(best, key=best.get, reverse=True)
        pos = [i + 1 for i, e in enumerate(ranked) if e in gold]
        if tf:
            target = set(s["target_relevant_triples"])
            trip = [(h, r, t, sc) for h, r, t, sc in s["scored_triples"]]
            tf.write(json.dumps(dict(
                id=qid, question=s["question"],
                topic=[dict(id=nid.get(e), name=e) for e in s["q_entity"]],
                gold=[dict(id=nid.get(e), name=e, in_graph=e in set(s["a_entity_in_graph"]),
                           rank=(ranked.index(e) + 1) if e in best else None) for e in s["a_entity"]],
                max_path_length=s["max_path_length"], n_target_triples=len(target),
                n_scored_triples=len(trip),
                ranked=[dict(id=nid.get(e), name=e, score=float(best[e])) for e in ranked],  # entity = max triple score
                triples=[dict(h=dict(id=nid.get(h), name=h), r=r, t=dict(id=nid.get(t), name=t),
                              score=float(sc), on_shortest_path=(h, r, t) in target)
                         for h, r, t, sc in trip]), ensure_ascii=False) + chr(10))
        rows.append(dict(
            Hit1=float(bool(pos) and pos[0] == 1), Hit5=float(bool(pos) and pos[0] <= 5),
            Recall10=sum(r <= 10 for r in pos) / max(len(gold), 1),
            Recall20=sum(r <= 20 for r in pos) / max(len(gold), 1),
            MRR=1.0 / pos[0] if pos else 0.0,
            ans_in_graph=float(len(s["a_entity_in_graph"]) > 0)))
    if tf:
        tf.close()
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["n"] = len(rows)
    json.dump(out, open(a.out, "w"), indent=1)
    print("ENTITY_METRICS", json.dumps(out))


if __name__ == "__main__":
    main()
