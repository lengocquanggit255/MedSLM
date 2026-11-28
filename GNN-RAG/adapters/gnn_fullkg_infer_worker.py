#@@HELPERS@@
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def retrieved_cutoff(probs, keep, eps):
    """Ids returned by the repo's f1_and_hits: candidates by descending prob until the cumulative prob exceeds eps."""
    idx = np.flatnonzero(keep)
    order = idx[np.argsort(-probs[idx], kind="stable")]
    if not order.size:
        return order
    over = np.flatnonzero(np.cumsum(probs[order]) > eps)
    return order[: over[0] + 1] if over.size else order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    bundle_path = parser.parse_args().bundle
    rank, world, local = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    dev = torch.device(f"cuda:{local}" if cuda else "cpu")
    if world > 1:
        dist.init_process_group(backend="nccl" if cuda else "gloo")
    b = torch.load(bundle_path, map_location="cpu", weights_only=False)
    torch.set_num_threads(b["cpu_threads"])
    out = Path(b["out"])
    sys.path.insert(0, b["gnn_dir"])
    from models.ReaRev.rearev import ReaRev
    n, e, edges, records, names = b["N"], b["E"], b["full_edges"], b["records"], b["names"]
    args = dict(b["args"])
    args["use_cuda"] = cuda
    # Original ReaRev (+ original AutoModel MiniLM backbone); weights come from the training checkpoint.
    model = ReaRev(args, num_entity=n, num_relation=b["R"], num_word=b["pad_id"]).to(dev)
    set_rearev_device(model, dev)
    ck = torch.load(b["checkpoint"], map_location="cpu", weights_only=False)
    state = ck["model_state_dict"] if "model_state_dict" in ck else ck["model"]
    model.load_state_dict(state, strict=True)
    model.eval()
    # Relation features with the CHECKPOINT's weights through the original API (eval + no_grad).
    model.encode_rel_texts(b["rel_tokens"], b["rel_tokens_inv"])
    assert model.rel_features.shape[-1] == 384 and model.rel_features_inv.shape[-1] == 384
    runtime = dict(amp=False, activation_checkpoint=False)
    install_fast_adapters(model, edges, n, e, runtime)
    local_entities = np.arange(n, dtype=np.int64)[None, :]

    def full_batch(i):
        row = records[i]
        q = np.zeros((1, n), dtype=np.float32)
        seed, ans = np.zeros_like(q), np.zeros_like(q)
        q[0, row["seeds"]] = 1
        seed[0, row["seeds"]] = 1 / len(row["seeds"])
        ans[0, row["answers"]] = 1
        return np.broadcast_to(local_entities, (1, n)).copy(), q, edges, np.stack([b["q_tokens"][i]]), seed, None, ans

    def release_query_state():
        fields = [(model, ["local_entity_emb", "init_entity_emb", "curr_dist", "dist_history", "action_probs", "instruction_list", "attn_list"]),
                  (model.reasoning, ["local_entity_emb", "rel_features", "rel_features_inv", "possible_cand", "query_entities"]),
                  (model.instruction, ["query_hidden_emb", "query_node_emb", "query_mask", "instructions", "relational_ins", "attn_list"])]
        for module, attrs in fields:
            for name in attrs:
                if hasattr(module, name):
                    setattr(module, name, None)

    top_k = b["top_k"]
    for split, indices in b["splits"].items():
        if not indices:
            continue
        rows, t0 = [], time.monotonic()
        mine = indices[rank::world]
        with torch.no_grad():
            for step, i in enumerate(mine):
                rec = records[i]
                loss, _, prob, _ = model(full_batch(i), training=False)
                probs = prob[0].double().cpu().numpy()
                release_query_state()
                gold = rec["answers"]
                seeds = rec["seeds"]
                # repo-style metrics: candidates = non-seed nodes with prob >= (1 - eps) / n, f1/hit/em of f1_and_hits
                keep = np.ones(n, dtype=bool)
                keep[seeds] = False
                keep &= probs >= (1 - model.eps) / n
                _, _, f1, h1_repo, em = _f1_hits_vec(probs, keep, set(gold), model.eps)
                cutoff = retrieved_cutoff(probs, keep, model.eps)
                # full ranking over every non-seed node (comparable with the other baselines)
                score = probs.copy()
                score[seeds] = -np.inf
                order = np.argsort(-score, kind="stable")
                rank_of = np.empty(n, dtype=np.int64)
                rank_of[order] = np.arange(n)
                ranks = sorted(int(rank_of[g]) + 1 for g in gold)
                metrics = dict(Hit1=float(ranks[0] <= 1), Hit5=float(ranks[0] <= 5), Recall10=sum(r <= 10 for r in ranks) / len(gold),
                               Recall20=sum(r <= 20 for r in ranks) / len(gold), MRR=1.0 / ranks[0], F1=float(f1), EM=float(em),
                               Hit1_repo=float(h1_repo), loss=float(loss.item()))
                trace = dict(id=rec["qid"], question=rec["question"], topic=[dict(id=s, name=names[s]) for s in seeds],
                             gold=[dict(id=g, name=names[g], rank=int(rank_of[g]) + 1, prob=float(probs[g])) for g in gold],
                             n_candidates=int(keep.sum()), retrieved_cutoff=[int(x) for x in cutoff],
                             ranked=[dict(id=int(j), name=names[j], prob=float(probs[j])) for j in order[:top_k]], **metrics)
                rows.append((i, metrics, trace))
                del loss, prob
                if rank == 0 and (step + 1) % 50 == 0:
                    print(f"[{split}] rank0 {step + 1}/{len(mine)} ({(time.monotonic() - t0) / (step + 1):.3f}s/query)", flush=True)
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, rows)
        else:
            gathered = [rows]
        if rank == 0:
            allrows = sorted([x for g in gathered for x in g], key=lambda x: x[0])
            agg = {k: float(np.mean([r[1][k] for r in allrows])) for k in allrows[0][1]}
            agg["n"] = len(allrows)
            (out / f"{split}_metrics.json").write_text(json.dumps(agg, indent=2))
            with open(out / f"trace_{split}.jsonl", "w", encoding="utf-8") as f:
                for _, _, tr in allrows:
                    f.write(json.dumps(tr, ensure_ascii=False) + chr(10))
            print(f"[{split}]", json.dumps({k: round(v, 4) for k, v in agg.items()}), flush=True)
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
