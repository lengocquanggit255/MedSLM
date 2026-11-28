"""Whole-KG data for the ORIGINAL SubgraphRAG / GNN-RAG code (no PPR subgraph, no question dropped).

Each question is just (id, question, topic id, answer ids); the graph is the full KG, stored once.

  * SubgraphRAG : <sgr_dir>/kg_data/<ds>/{kg.npz, names.json, rels.json, train.jsonl, dev.jsonl, test.jsonl}
  * GNN-RAG     : <gnn_dir>/data/<ds>_kg/{train,dev,test}.json, kg.npy, entities.txt, relations.txt, vocab.txt

Dev set: PharmKG -> its official dev file; ADInt (official dev is text only) -> stratified 10% of train
(by answer-node type and #answers), see kgrag_common.split_train_val.

    python adapters/prepare_kg.py --dataset pharmkg
"""
import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kgrag_common import DATASETS, KG, REPO_ROOT, load_qa, log, seed_all, split_train_val  # noqa: E402

SGR = os.path.join(ROOT, "repos", "SubgraphRAG", "retrieve")
GNN = os.path.join(ROOT, "repos", "GNN-RAG", "gnn")


def gnn_relation_string(name):
    # GNN-RAG parses relation words from 'domain.type.relation' (last two '.' fields)
    return "kg." + re.sub(r"\s+", "_", name.replace(".", " ").strip())


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--val_ratio", type=float, default=0.1, help="only used when the dataset has no usable dev file")
    ap.add_argument("--sgr_dir", default=SGR)
    ap.add_argument("--gnn_dir", default=GNN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke tests only: first N questions per split")
    a = ap.parse_args()
    ds, cfg = a.dataset, DATASETS[a.dataset]
    seed_all(a.seed)
    data_dir = a.data_dir or os.path.join(REPO_ROOT, "Dataset", cfg["dir"])
    kg = KG(data_dir, cfg)
    rels = [r.replace("_", " ") for r in kg.rel_name]

    train = load_qa(data_dir, cfg, "train")
    test = load_qa(data_dir, cfg, "test")
    if cfg.get("dev"):
        dev = load_qa(data_dir, cfg, "dev")
        log(f"using the official dev ({len(dev)} questions)")
    else:
        train, dev = split_train_val(train, kg, a.val_ratio, a.seed)
    if a.limit:
        train, dev, test = train[:a.limit], dev[:a.limit], test[:a.limit]
    splits = {"train": train, "dev": dev, "test": test}

    def row(split, q):
        return dict(id=f"{ds}_{split}_{q['qid']}", question=q["question"], topic=int(q["topic"]),
                    topic_name=kg.node_name[q["topic"]], answers=[int(x) for x in q["answers"]],
                    answer_names=[kg.node_name[int(x)] for x in q["answers"]])

    # ---------------- SubgraphRAG
    d = os.path.join(a.sgr_dir, "kg_data", ds)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "kg.npz"), h=kg.H.astype(np.int32), r=kg.R.astype(np.int32), t=kg.T.astype(np.int32))
    json.dump(kg.node_name, open(os.path.join(d, "names.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(rels, open(os.path.join(d, "rels.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for s, qs in splits.items():
        write_jsonl(os.path.join(d, f"{s}.jsonl"), (row(s, q) for q in qs))
    log(f"SubgraphRAG data -> {d}")

    # ---------------- GNN-RAG
    g = os.path.join(a.gnn_dir, "data", ds + "_kg")
    os.makedirs(g, exist_ok=True)
    np.save(os.path.join(g, "kg.npy"), np.stack([kg.H, kg.R, kg.T], 1).astype(np.int32))
    for s, qs in splits.items():
        write_jsonl(os.path.join(g, f"{s}.json"), (dict(
            id=r["id"], question=r["question"], entities=[r["topic"]], answers_cid=r["answers"],
            answers=[dict(kb_id=i, text=n) for i, n in zip(r["answers"], r["answer_names"])])
            for r in (row(s, q) for q in qs)))
    with open(os.path.join(g, "entities.txt"), "w", encoding="utf-8") as f:
        f.write(chr(10).join(str(i) for i in range(kg.n_nodes)) + chr(10))   # line i == entity i
    with open(os.path.join(g, "relations.txt"), "w", encoding="utf-8") as f:
        f.write(chr(10).join(gnn_relation_string(r) for r in rels) + chr(10))
    words = sorted({w for q in train for w in q["question"].lower().split()})
    with open(os.path.join(g, "vocab.txt"), "w", encoding="utf-8") as f:
        f.write(chr(10).join(words) + chr(10))
    json.dump(kg.node_name, open(os.path.join(g, "entity_names.json"), "w", encoding="utf-8"), ensure_ascii=False)
    log(f"GNN-RAG data -> {g}  (train {len(train)}, dev {len(dev)}, test {len(test)}; {kg.n_nodes} nodes, {len(kg.H)} triples)")


if __name__ == "__main__":
    main()
