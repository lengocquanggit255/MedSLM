"""Converts ADInt / PharmKG into the input formats expected by the ORIGINAL repos:

  * SubgraphRAG  (repos/SubgraphRAG/retrieve/data_files/<ds>/raw/{train,validation,test}.jsonl)
        fields: id, question, q_entity, a_entity, answer, graph=[[h,r,t],...]  (all strings)
  * GNN-RAG      (repos/GNN-RAG/gnn/data/<ds>/{train,dev,test}.json (+ entities/relations/vocab .txt))
        fields: id, question, entities, answers_cid, subgraph={entities, tuples}  (ints)

Per-question candidate graph = PPR subgraph of the topic entity (top-N nodes + induced
triples), the same sampling GNN-RAG/GraftNet use.  Dev: PharmKG uses its official dev file; ADInt's dev has no
topic/answer ids, so a stratified `val_ratio` (default 10%) of train is held out (same split for both methods).

    python adapters/prepare_data.py --dataset adint
"""
import argparse
import json
import numpy as np
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kgrag_common import (DATASETS, KG, REPO_ROOT, Sampler, build_samples, load_qa, log,  # noqa: E402
                          seed_all, split_train_val)

SGR = os.path.join(ROOT, "repos", "SubgraphRAG", "retrieve")
GNN = os.path.join(ROOT, "repos", "GNN-RAG", "gnn")


def unique_entity_strings(kg):
    """Triples in SubgraphRAG are strings, so node text must identify the node.  Duplicated
    names get ' [<id>]' appended (only those; everything else is the plain name)."""
    cnt = Counter(kg.node_name)
    names = [n if cnt[n] == 1 else f"{n} [{i}]" for i, n in enumerate(kg.node_name)]
    log(f"{sum(1 for c in cnt.values() if c > 1)} duplicated names disambiguated")
    return names


def gnn_relation_string(name):
    # GNN-RAG parses relation words from 'domain.type.relation' (last two '.' fields)
    return "kg." + re.sub(r"\s+", "_", name.replace(".", " ").strip())


def dump_jsonl(path, rows):
    """Streams rows (any iterable) to disk one by one - a split with 8k questions x 10k triples
    must never be materialised in memory."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--val_ratio", type=float, default=0.1, help="dev share of train (stratified by answer type)")
    ap.add_argument("--ppr_nodes", type=int, default=None)
    ap.add_argument("--max_edges", type=int, default=None)
    ap.add_argument("--limit_train", type=int, default=0, help="smoke tests only")
    ap.add_argument("--limit_test", type=int, default=0)
    ap.add_argument("--sgr_dir", default=SGR)
    ap.add_argument("--gnn_dir", default=GNN)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ds, cfg = a.dataset, DATASETS[a.dataset]
    seed_all(a.seed)
    data_dir = a.data_dir or os.path.join(REPO_ROOT, "Dataset", cfg["dir"])
    kg = KG(data_dir, cfg)
    sampler = Sampler(kg, a.ppr_nodes or cfg["ppr_nodes"], a.max_edges or cfg["max_edges"])
    names = unique_entity_strings(kg)
    rels = [r.replace("_", " ") for r in kg.rel_name]

    qa = load_qa(data_dir, cfg, "train")
    if cfg.get("dev"):            # PharmKG: official dev has topic ids + answer ids
        tr, val = qa, load_qa(data_dir, cfg, "dev")
        log(f"using the official dev ({len(val)} questions)")
    else:                          # ADInt: official dev is text only -> stratified split of train
        tr, val = split_train_val(qa, kg, a.val_ratio, a.seed)
    te = load_qa(data_dir, cfg, "test")
    if a.limit_train:
        tr, val = tr[:a.limit_train], val[:max(20, a.limit_train // 5)]
    if a.limit_test:
        te = te[:a.limit_test]
    splits = {}
    for name, q in (("train", tr), ("val", val), ("test", te)):
        log(f"subgraphs for {name} ({len(q)})")
        splits[name] = build_samples(kg, q, sampler)

    # ------------------------------------------------------------ SubgraphRAG
    sgr_root = os.path.join(a.sgr_dir, "data_files", ds)
    def sgr_rows(split):
        for s in splits[split]:
            sub, nodes = s["sub"], s["sub"]["nodes"]
            graph = [[names[nodes[h]], rels[r], names[nodes[t]]]
                     for h, r, t in zip(sub["h"], sub["r"], sub["t"])]
            ans = [names[int(x)] for x in s["answers"]]
            yield dict(id=f"{ds}_{split}_{s['qid']}", question=s["question"],
                       q_entity=[names[s["topic"]]], a_entity=ans, answer=ans, graph=graph)

    for split, out in (("train", "train"), ("val", "validation"), ("test", "test")):
        dump_jsonl(os.path.join(sgr_root, "raw", f"{out}.jsonl"), sgr_rows(split))
    open(os.path.join(sgr_root, "entity_identifiers.txt"), "w").close()  # all entities have text
    json.dump(names, open(os.path.join(sgr_root, "entity_names.json"), "w", encoding="utf-8"))
    log(f"SubgraphRAG data -> {sgr_root}")

    # ---------------------------------------------------------------- GNN-RAG
    gnn_root = os.path.join(a.gnn_dir, "data", ds)
    os.makedirs(gnn_root, exist_ok=True)
    def gnn_rows(split):
        for s in splits[split]:
            if split == "train" and len(s["ans_local"]) == 0:
                continue  # no supervision signal when no answer is inside the subgraph
            sub, nodes = s["sub"], s["sub"]["nodes"]
            yield dict(
                id=f"{ds}_{split}_{s['qid']}", question=s["question"],
                entities=[int(s["topic"])],
                answers=[dict(kb_id=int(x), text=names[int(x)]) for x in s["answers"]],
                answers_cid=[int(x) for x in s["answers"]],
                subgraph=dict(entities=[int(n) for n in nodes],
                              tuples=np.stack([nodes[sub["h"]], sub["r"].astype(np.int64), nodes[sub["t"]]], 1).tolist()))

    for split, out in (("train", "train"), ("val", "dev"), ("test", "test")):
        n = dump_jsonl(os.path.join(gnn_root, f"{out}.json"), gnn_rows(split))
        log(f"GNN-RAG {out}: {n} questions")
    # entities are addressed by their integer id; line i of entities.txt == entity i
    with open(os.path.join(gnn_root, "entities.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(str(i) for i in range(kg.n_nodes)) + "\n")
    with open(os.path.join(gnn_root, "relations.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(gnn_relation_string(r) for r in rels) + "\n")
    words = sorted({w for s in splits["train"] for w in s["question"].lower().split()})
    with open(os.path.join(gnn_root, "vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")  # only used by the LSTM option; sbert ignores it
    json.dump(names, open(os.path.join(gnn_root, "entity_names.json"), "w", encoding="utf-8"))
    log(f"GNN-RAG data -> {gnn_root}")


if __name__ == "__main__":
    main()
