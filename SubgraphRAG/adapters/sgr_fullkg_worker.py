"""SubgraphRAG on the WHOLE knowledge graph - train / validate / infer worker (run with torchrun, 1 process per GPU).

The model is the ORIGINAL `Retriever` of the official repo (pinned commit): its parameters, its DDE (2 + 2 PEConv
rounds), topic positional encoding and its triple MLP `Linear(4*1024+..., 1024) -> ReLU -> Linear(1024, 1)`.
Only the *evaluation order* of the first MLP layer is regrouped (algebraically identical):

    W [q ; h_e[h] ; r ; h_e[t]] + b  =  Wq q + b  +  Wh h_e[h]  +  Wr r  +  Wt h_e[t]

so one [N,1034] x [1034,1024] product per question replaces an [E,4116] concatenation per question, which makes
scoring every triple of a 0.5M-1.1M triple KG cheap.  A parity test against the original `Retriever.forward` runs
at start-up.  Supervision is the repo's: triples on all shortest directed paths topic <-> answer (BCE).  Because a
question now has E ~ 10^6 triples, training uses every positive triple plus sampled negatives (half uniformly
random, half incident to the topic entity); inference scores ALL triples.

Distributed: gradients of a global batch are split over ranks and summed with all_reduce (global batch 1 = repo
default; >= 2 uses both GPUs for training).  Validation / inference shard the questions over ranks.
"""
import argparse
import contextlib
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

SAFE = bool(os.environ.get("POLO_SAFE"))      # set by the notebook's retry logic after a failed attempt
EMB = 1024


def log(rank, *a):
    if rank == 0:
        print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------------ the whole KG on one device
class FullKG:
    def __init__(self, model, b, device, amp=False):
        self.model, self.dev, self.amp = model, device, amp
        self.N, self.E, self.R = b["N"], len(b["h"]), b["R"]
        self.h = torch.as_tensor(b["h"], device=device, dtype=torch.long)
        self.r = torch.as_tensor(b["r"], device=device, dtype=torch.long)
        self.t = torch.as_tensor(b["t"], device=device, dtype=torch.long)
        self.edge_index = torch.stack([self.h, self.t])
        self.rev_edge_index = torch.stack([self.t, self.h])
        self.ent = torch.as_tensor(b["ent_emb"], device=device)          # fp16 table [N,1024]
        self.rel = torch.as_tensor(b["rel_emb"], device=device)
        self.q = torch.as_tensor(b["q_emb"], device=device)

    def node_feats(self, seeds):
        """[entity emb ; topic PE (2) ; DDE channels (2 per round)] exactly as Retriever.forward builds h_e."""
        mask = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        mask[torch.as_tensor(seeds, device=self.dev, dtype=torch.long)] = 1
        one_hot = F.one_hot(mask, num_classes=2).float()
        with torch.no_grad():
            dde = self.model.dde(one_hot, self.edge_index, self.rev_edge_index)
        return torch.cat([self.ent.float(), one_hot] + [d.float() for d in dde], dim=1)

    def project(self, h_e, q_row):
        W, bias = self.model.pred[0].weight, self.model.pred[0].bias
        e, n = EMB, h_e.shape[1]
        Wq, Wh, Wr, Wt = W[:, :e], W[:, e:e + n], W[:, e + n:2 * e + n], W[:, 2 * e + n:]
        return h_e @ Wh.T, h_e @ Wt.T, self.rel.float() @ Wr.T, q_row.float() @ Wq.T + bias

    def head(self, pre):
        return self.model.pred[2](F.relu(pre)).squeeze(-1)

    @torch.no_grad()
    def score_all(self, seeds, q_row, chunk=None):
        """Logits of every triple (chunk halves itself on CUDA OOM)."""
        chunk = chunk or (65536 if SAFE else 262144)
        while True:
            try:
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp and self.dev.type == "cuda"):
                    h_e = self.node_feats(seeds)
                    Ph, Pt, Pr, Pq = self.project(h_e, q_row)
                    out = torch.empty(self.E, device=self.dev, dtype=torch.float32)
                    for s in range(0, self.E, chunk):
                        e = min(s + chunk, self.E)
                        out[s:e] = self.head(Pq + Ph[self.h[s:e]] + Pr[self.r[s:e]] + Pt[self.t[s:e]]).float()
                return out
            except torch.cuda.OutOfMemoryError:
                if chunk <= 4096:
                    raise
                torch.cuda.empty_cache()
                chunk //= 2


def parity_test(Retriever, rank, device):
    """Part-wise scoring must equal the original Retriever.forward on a small random graph."""
    g = torch.Generator().manual_seed(0)
    n, e, R = 300, 2500, 12
    ent, rel, q = torch.randn(n, EMB, generator=g), torch.randn(R, EMB, generator=g), torch.randn(1, EMB, generator=g)
    h, r, t = torch.randint(0, n, (e,), generator=g), torch.randint(0, R, (e,), generator=g), torch.randint(0, n, (e,), generator=g)
    model = Retriever(EMB, True, dict(num_rounds=2, num_reverse_rounds=2)).to(device).eval()
    b = dict(N=n, R=R, h=h.numpy(), r=r.numpy(), t=t.numpy(), ent_emb=ent.half().numpy(), rel_emb=rel.half().numpy(),
             q_emb=q.half().numpy())
    kg = FullKG(model, b, device)
    seeds = [3, 17]
    with torch.no_grad():
        mine = kg.score_all(seeds, kg.q[0])
        mask = torch.zeros(n, dtype=torch.long)
        mask[seeds] = 1
        ref = model(h.to(device), r.to(device), t.to(device), q.half().float().to(device), ent.half().float().to(device),
                    0, rel.half().float().to(device), F.one_hot(mask, 2).float().to(device)).reshape(-1)
    err = (mine - ref).abs().max().item()
    log(rank, f"parity vs original Retriever.forward: max |diff| = {err:.2e}")
    if err > 1e-3:
        raise AssertionError(f"part-wise scoring differs from the original Retriever ({err})")


# ------------------------------------------------------------------ negatives
class NegSampler:
    def __init__(self, b, seed):
        self.E, self.rng = len(b["h"]), np.random.default_rng(seed)
        ends = np.concatenate([b["h"], b["t"]])
        tid = np.concatenate([np.arange(self.E), np.arange(self.E)])
        self.inc = tid[np.argsort(ends, kind="stable")]
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(ends, minlength=b["N"]))])

    def sample(self, seeds, pos, k):
        parts = []
        for s in seeds:
            inc = self.inc[self.ptr[s]:self.ptr[s + 1]]
            if len(inc):
                parts.append(self.rng.choice(inc, min(len(inc), max(1, k // (2 * len(seeds)))), replace=False))
        hard = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        neg = np.unique(np.concatenate([hard, self.rng.integers(0, self.E, max(k - len(hard), 1))]))
        return neg[~np.isin(neg, pos)]


# ------------------------------------------------------------------ metrics for one question
def question_metrics(kg, rec, lab, logits, names, topk_entities=500, topk_triples=500, with_trace=False):
    pos = lab[0]
    sc = torch.sigmoid(logits)
    es = torch.full((kg.N,), -1.0, device=kg.dev)                      # entity score = best score of any triple
    es.scatter_reduce_(0, kg.h, sc, "amax")                           # containing it, topic entities excluded
    es.scatter_reduce_(0, kg.t, sc, "amax")
    es[torch.as_tensor(rec["seeds"], device=kg.dev)] = -2.0
    order = torch.argsort(es, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(kg.N, device=kg.dev)
    gold = rec["answers"]
    ranks = sorted(int(rank[x]) + 1 for x in gold)
    top = torch.topk(sc, min(500, kg.E))
    ti = top.indices
    posset = set(pos.tolist())
    out = dict(Hit1=float(ranks[0] <= 1), Hit5=float(ranks[0] <= 5),
               Recall10=sum(x <= 10 for x in ranks) / len(gold), Recall20=sum(x <= 20 for x in ranks) / len(gold),
               MRR=1.0 / ranks[0])
    ti_np = ti.cpu().numpy()
    for k in (50, 100, 200, 400):
        sel = ti_np[:k]
        ends = set(kg.h[ti[:k]].tolist()) | set(kg.t[ti[:k]].tolist())
        out[f"ans_recall@{k}"] = float(np.mean([x in ends for x in gold]))
        out[f"shortest_path_triple_recall@{k}"] = (len(posset & set(sel.tolist())) / len(posset)) if posset else None
    if not with_trace:
        return out, None
    te = order[:topk_entities].cpu().numpy()
    tv = top.values.cpu().numpy()
    hh, tt, rr = kg.h[ti].cpu().numpy(), kg.t[ti].cpu().numpy(), kg.r[ti].cpu().numpy()
    trace = dict(
        id=rec["qid"], question=rec["question"], topic=[dict(id=s, name=names["node"][s]) for s in rec["seeds"]],
        gold=[dict(id=x, name=names["node"][x], rank=int(rank[x]) + 1, score=float(es[x])) for x in gold],
        n_target_triples=len(posset), max_path_length=lab[1],
        ranked=[dict(id=int(e), name=names["node"][e], score=float(es[e])) for e in te],
        triples=[dict(id=int(j), h=dict(id=int(a), name=names["node"][a]), r=names["rel"][c],
                      t=dict(id=int(d), name=names["node"][d]), score=float(s), on_shortest_path=int(j) in posset)
                 for j, a, c, d, s in zip(ti_np, hh, rr, tt, tv)])
    return out, trace


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--mode", choices=["train", "infer"], default="train")
    ap.add_argument("--fresh", action="store_true", help="ignore last.pt")
    a = ap.parse_args()
    rank, world, local = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    dev = torch.device(f"cuda:{local}" if cuda else "cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    b = torch.load(a.bundle, map_location="cpu", weights_only=False)
    cfg, out = b["cfg"], Path(b["out"])
    sys.path.insert(0, b["retrieve_dir"])
    from src.model.retriever import Retriever            # ORIGINAL class of the pinned official repo
    torch.set_num_threads(cfg.get("cpu_threads", 2))
    seed = cfg["seed"]
    random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed)    # same init on every rank
    if cuda:
        torch.cuda.manual_seed(seed + rank)
    model = Retriever(EMB, True, dict(num_rounds=2, num_reverse_rounds=2)).to(dev)
    amp = bool(cfg["amp"] and cuda)
    kg = FullKG(model, b, dev, amp)
    records, labels, names = b["records"], b["labels"], b["names"]
    if rank == 0:
        parity_test(Retriever, rank, dev)
    if world > 1:
        dist.barrier()

    def bcast(v):
        if world == 1:
            return v
        box = [v if rank == 0 else None]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def allsum(x):
        if world > 1:
            dist.all_reduce(x)
        return x

    def atomic_save(path, payload):
        tmp = Path(str(path) + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    # ------------------------------------------------------------ evaluation / inference
    @torch.no_grad()
    def evaluate(indices, with_trace=False, train_metric=False):
        model.eval()
        sums, n, n_pos, results = {}, 0, 0, []
        for i in indices[rank::world]:
            rec = records[i]
            lg = kg.score_all(rec["seeds"], kg.q[i])
            m, tr = question_metrics(kg, rec, labels[i], lg, names, with_trace=with_trace)
            if with_trace:
                results.append((i, m, tr))
            for k, v in m.items():
                if v is not None:
                    sums.setdefault(k, [0.0, 0])
                    sums[k][0] += v; sums[k][1] += 1
            n += 1
        model.train()
        keys = sorted(b["metric_keys"])
        vec = torch.zeros(2 * len(keys), dtype=torch.float64, device=dev)
        for j, k in enumerate(keys):
            if k in sums:
                vec[2 * j], vec[2 * j + 1] = sums[k]
        allsum(vec)
        agg = {k: (vec[2 * j] / vec[2 * j + 1]).item() if vec[2 * j + 1] > 0 else None for j, k in enumerate(keys)}
        return agg, results

    if a.mode == "infer":
        ck_path = next((out / f for f in ("best.pt", "final.pt", "last.pt") if (out / f).exists()), None)
        if ck_path is None:
            raise FileNotFoundError("no checkpoint in " + str(out))
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck["model"])
        log(rank, "inference with", ck_path)
        for split in ("test", "dev"):
            idx = b[f"{split}_idx"]
            if not idx:
                continue
            agg, res = evaluate(idx, with_trace=True)
            gathered = [None] * world
            if world > 1:
                dist.all_gather_object(gathered, res)
            else:
                gathered = [res]
            if rank == 0:
                rows = sorted([x for g in gathered for x in g], key=lambda x: x[0])
                agg["n"] = len(rows)
                tag = "" if split == "test" else "_dev"
                (out / f"entity_metrics{tag}.json").write_text(json.dumps(agg, indent=2))
                with open(out / f"trace_{split}.jsonl", "w", encoding="utf-8") as f:
                    for _, _, tr in rows:
                        f.write(json.dumps(tr, ensure_ascii=False) + chr(10))
                log(rank, split, json.dumps({k: round(v, 4) for k, v in agg.items() if v is not None}))
        if world > 1:
            dist.destroy_process_group()
        return

    # ------------------------------------------------------------ training
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sampler = NegSampler(b, seed + 1000 * rank)
    keep = [i for i in b["train_idx"] if len(labels[i][0]) > 0]
    log(rank, f"train questions with a shortest path: {len(keep)}/{len(b['train_idx'])}; dev {len(b['val_idx'])}")
    state = dict(epoch=0, position=0, order=None, step=0, best=-1.0, best_epoch=-1, bad=0, history=[],
                 epoch_loss=0.0, epoch_n=0, spent=0.0)

    def rng_state():
        return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(dev) if cuda else None, samp=sampler.rng.bit_generator.state)

    def restore_rng(s):
        random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
        if cuda and s.get("cuda") is not None:
            torch.cuda.set_rng_state(s["cuda"], dev)
        sampler.rng.bit_generator.state = s["samp"]

    last = out / "last.pt"
    if last.exists() and not a.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["run_hash"] != b["run_hash"]:
            raise ValueError("last.pt belongs to a different run (data / model / hyper-parameters changed); use --fresh")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        for s in opt.state.values():
            for k, v in s.items():
                if torch.is_tensor(v):
                    s[k] = v.to(dev)
        if amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        rr = ck.get("rng_per_rank", [])
        if rank < len(rr) and rr[rank] is not None:
            restore_rng(rr[rank])
        log(rank, f"RESUME {last}: epoch {state['epoch'] + 1}, position {state['position']}, best {state['best']:.4f}, bad {state['bad']}")
    if state["order"] is not None:
        state["order"] = bcast(state["order"])

    def weights():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def save_last():
        rng = rng_state()
        allr = [None] * world
        if world > 1:
            dist.all_gather_object(allr, rng)
        else:
            allr = [rng]
        if rank == 0:
            atomic_save(last, dict(run_hash=b["run_hash"], model=weights(), opt=opt.state_dict(), state=state,
                                   scaler=scaler.state_dict(), rng_per_rank=allr, cfg=cfg, world=world))
        if world > 1:
            dist.barrier()

    def train_query(i):
        rec, lab = records[i], labels[i][0].astype(np.int64)
        k = int(min(max(cfg["neg_per_pos"] * len(lab), cfg["neg_min"]), cfg["neg_max"] // (2 if SAFE else 1)))
        idx = np.concatenate([lab, sampler.sample(rec["seeds"], lab, k)])
        y = torch.zeros(len(idx), device=dev)
        y[:len(lab)] = 1.0
        idx_t = torch.from_numpy(idx).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            h_e = kg.node_feats(rec["seeds"])
            hh, tt = kg.h[idx_t], kg.t[idx_t]
            nodes, inv = torch.unique(torch.cat([hh, tt]), return_inverse=True)   # only these nodes need Ph / Pt
            Ph, Pt, Pr, Pq = kg.project(h_e[nodes], kg.q[i])
            logit = kg.head(Pq + Ph[inv[:len(hh)]] + Pr[kg.r[idx_t]] + Pt[inv[len(hh):]])
        return F.binary_cross_entropy_with_logits(logit.float(), y)

    EVAL_EVERY, DROP_TOL, PATIENCE = cfg["eval_every"], cfg["drop_tol"], cfg["patience"]
    t0 = time.monotonic() - state["spent"] * 3600
    deadline_h = cfg["time_budget_hours"]
    stopped = False
    model.train()
    log(rank, f"world {world} | global batch {cfg['global_batch']} | AMP {amp} | safe mode {SAFE}")
    while state["epoch"] < cfg["max_epochs"] and not stopped:
        if state["order"] is None:
            state.update(order=bcast(np.random.permutation(keep).tolist() if rank == 0 else None), position=0,
                         epoch_loss=0.0, epoch_n=0)
        order, step_t = state["order"], time.monotonic()
        while state["position"] < len(order):
            chunk = order[state["position"]:state["position"] + cfg["global_batch"]]
            mine = chunk[rank::world]
            opt.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=dev)
            for i in mine:
                loss = train_query(i)
                scaler.scale(loss / len(chunk)).backward()
                loss_sum += loss.detach()
            if world > 1:                                     # sum the per-rank gradients (already scaled by 1/batch)
                flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in model.parameters()])
                dist.all_reduce(flat)
                off = 0
                for p in model.parameters():
                    p.grad = flat[off:off + p.numel()].view_as(p).clone()
                    off += p.numel()
                dist.all_reduce(loss_sum)
            scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
            state["position"] += len(chunk); state["step"] += 1
            state["epoch_loss"] += float(loss_sum.item()); state["epoch_n"] += len(chunk)
            if state["step"] % cfg["checkpoint_every"] == 0:
                save_last()
            if state["step"] % 500 == 0:
                log(rank, f"epoch {state['epoch'] + 1} {state['position']}/{len(order)} loss {state['epoch_loss'] / state['epoch_n']:.4f} "
                          f"({(time.monotonic() - step_t) / state['position']:.3f}s/query)")
            stop = bcast((time.monotonic() - t0) / 3600 > deadline_h if rank == 0 else None)
            if stop:
                save_last(); stopped = True
                log(rank, f"time budget {deadline_h:.2f} h reached - state saved to last.pt")
                break
        if stopped:
            break
        state["epoch"] += 1
        res = dict(epoch=state["epoch"], train_loss=state["epoch_loss"] / max(state["epoch_n"], 1))
        stop_now = False
        if state["epoch"] % EVAL_EVERY == 0:
            agg, _ = evaluate(b["val_idx"])
            cur = agg["shortest_path_triple_recall@100"] or 0.0         # repo's validation metric
            res.update({f"val_{k}": v for k, v in agg.items() if v is not None})
            if cur > state["best"]:
                state["best"], state["best_epoch"], state["bad"] = cur, state["epoch"], 0
                if rank == 0:
                    atomic_save(out / "best.pt", dict(config=cfg, model_state_dict=weights(), epoch=state["epoch"], val=cur,
                                                      run_hash=b["run_hash"]))
            elif cur < state["best"] - DROP_TOL:
                state["bad"] += 1
            else:
                state["bad"] = 0
            res.update(best=state["best"], bad=state["bad"])
            stop_now = bcast(state["bad"] >= PATIENCE if rank == 0 else None)
        state["history"].append(res)
        log(rank, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
        if rank == 0:
            (out / "history.json").write_text(json.dumps(state["history"], indent=2))
        state["position"], state["order"] = 0, None
        save_last()
        if stop_now:
            log(rank, f"early stop: {PATIENCE} evaluations more than {DROP_TOL} below the best")
            break
        if (time.monotonic() - t0) / 3600 > deadline_h:
            log(rank, "time budget reached"); stopped = True
    state["spent"] = (time.monotonic() - t0) / 3600
    if rank == 0:
        atomic_save(out / "final.pt", dict(config=cfg, model_state_dict=weights(), epoch=state["epoch"], run_hash=b["run_hash"]))
        if not (out / "best.pt").exists():
            atomic_save(out / "best.pt", dict(config=cfg, model_state_dict=weights(), epoch=state["epoch"], run_hash=b["run_hash"]))
        (out / "runtime_summary.json").write_text(json.dumps(dict(
            world=world, best=state["best"], best_epoch=state["best_epoch"], epochs=state["epoch"], hours=state["spent"],
            stopped_for_time=stopped, safe_mode=SAFE), indent=2))
        log(rank, "DONE", dict(best=state["best"], best_epoch=state["best_epoch"], epochs=state["epoch"]))
    save_last()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
