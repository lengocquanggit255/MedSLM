"""[POLO] SubgraphRAG retriever on the WHOLE knowledge graph (no per-question subgraph).

Same model as retrieve/src/model/retriever.py (architecture, DDE with 2+2 rounds, topic PE, input
[q ; h_e[h] ; r ; h_e[t]] -> Linear(.,1024) -> ReLU -> Linear(1024,1)), same frozen text encoder
(gte-large-en-v1.5), same supervision (triples on all shortest directed paths topic<->answer, BCE) and
the same early-stopping metric (triple_recall@100).  Only the data flow changes because every question
now sees all E triples of the KG (PharmKG 480k, ADInt 1.08M):

  * the first MLP layer is evaluated part-wise (Wq q + Wh h_e[h] + Wr r + Wt h_e[t] + b): mathematically
    identical to the layer on the concatenation, but costs one [N,1034]x[1034,1024] product per question
    instead of materialising an [E,4116] matrix;
  * inference scores ALL triples; training uses every positive triple plus sampled negatives
    (half random, half incident to the topic entity = hard negatives).

    python kg_retriever.py emb   -d adint        # gte-large embeddings of all entities/relations/questions
    python kg_retriever.py train -d adint
    python kg_retriever.py infer -d adint
Data comes from adapters/prepare_kg.py (kg_data/<ds>/).
"""
import argparse
import contextlib
import copy
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_EMB = 1024
SPLITS = ("train", "dev", "test")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------------ data
class Bundle:
    def __init__(self, kg_dir):
        z = np.load(os.path.join(kg_dir, "kg.npz"))
        self.h, self.r, self.t = z["h"].astype(np.int64), z["r"].astype(np.int64), z["t"].astype(np.int64)
        self.names = json.load(open(os.path.join(kg_dir, "names.json"), encoding="utf-8"))
        self.rels = json.load(open(os.path.join(kg_dir, "rels.json"), encoding="utf-8"))
        self.N, self.R, self.E = len(self.names), len(self.rels), len(self.h)
        self.dir = kg_dir
        self.q = {s: [json.loads(l) for l in open(os.path.join(kg_dir, f"{s}.jsonl"), encoding="utf-8") if l.strip()]
                  for s in SPLITS}
        log(f"KG: {self.N} nodes, {self.E} triples, {self.R} relations | questions " +
            ", ".join(f"{s} {len(v)}" for s, v in self.q.items()))


# ------------------------------------------------- shortest-path labels (identical rule to retriever.py)
_L = {}


def _init_labels(h, t, N):
    key = h * N + t
    rev = np.unique(key[::-1], return_index=True)       # nx.DiGraph keeps the LAST triple id of a (h,t) pair
    uk, idx = rev[0], len(h) - 1 - rev[1]
    from scipy.sparse import csr_matrix
    U, V = uk // N, uk % N
    A = csr_matrix((np.ones(len(U), np.float32), (U, V)), shape=(N, N))
    _L.update(U=U, V=V, idx=idx, N=N, A=A, AT=A.T.tocsr())


def _positives(item, max_answers=20, max_pos=20000):
    from scipy.sparse.csgraph import dijkstra         # unweighted -> hop distance (faster than a numpy BFS here)
    q, answers = item
    U, V, idx = _L["U"], _L["V"], _L["idx"]
    fwd = lambda x: dijkstra(_L["A"], directed=True, indices=x, unweighted=True)
    rev = lambda x: dijkstra(_L["AT"], directed=True, indices=x, unweighted=True)
    fq, rq = fwd(q), rev(q)
    pos, max_len = [], None
    for a in answers[:max_answers]:
        Df = fq[a]
        fa = fwd(a)
        Db = fa[q]
        f_ok, b_ok = np.isfinite(Df), np.isfinite(Db)
        if not (f_ok or b_ok):
            continue
        if f_ok and b_ok:                                  # both directions: only the shorter one(s) count
            m = min(Df, Db)
            f_ok, b_ok = Df == m, Db == m
        L = int(Df) if f_ok else int(Db)
        max_len = L if max_len is None else max(max_len, L)
        if L == 0:
            continue
        if f_ok:
            ra = rev(a)
            pos.append(idx[(fq[U] + 1 + ra[V]) == Df])
        if b_ok:
            pos.append(idx[(fa[U] + 1 + rq[V]) == Db])
    pos = np.unique(np.concatenate(pos)).astype(np.int32) if pos else np.zeros(0, np.int32)
    if len(pos) > max_pos:                                  # safety cap (hub-heavy KGs)
        pos = np.sort(np.random.default_rng(0).choice(pos, max_pos, replace=False)).astype(np.int32)
    return pos, max_len


def get_labels(B, split, limit=0):
    path = os.path.join(B.dir, f"labels_{split}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    t0 = time.time()
    items = [(q["topic"], q["answers"]) for q in B.q[split]]
    _init_labels(B.h, B.t, B.N)
    if "fork" in mp.get_all_start_methods() and len(items) > 8:
        with mp.get_context("fork").Pool(os.cpu_count() or 1) as pool:
            res = pool.map(_positives, items, chunksize=8)
    else:
        res = [_positives(i) for i in items]
    log(f"labels {split}: {len(res)} questions, {np.mean([len(p) > 0 for p, _ in res]):.3f} with a path, "
        f"median #pos {int(np.median([len(p) for p, _ in res]))} ({time.time()-t0:.0f}s)")
    pickle.dump(res, open(path, "wb"), protocol=4)
    return res


# ------------------------------------------------------------------ model
class KGRetriever(nn.Module):
    """Parameter-compatible with src.model.retriever.Retriever(emb_size=1024, topic_pe=True, DDE 2+2)."""

    def __init__(self, emb=D_EMB, rounds=2, rev_rounds=2):
        super().__init__()
        self.emb, self.rounds, self.rev_rounds = emb, rounds, rev_rounds
        self.non_text_entity_emb = nn.Embedding(1, emb)     # unused (every entity has text); kept for parity
        self.ent_dim = emb + 2 + 2 * (rounds + rev_rounds)  # entity emb + topic PE + DDE channels
        self.pred = nn.Sequential(nn.Linear(2 * emb + 2 * self.ent_dim, emb), nn.ReLU(), nn.Linear(emb, 1))

    def project(self, h_e, rel_emb, q_emb):
        W, b = self.pred[0].weight, self.pred[0].bias
        if not torch.is_autocast_enabled():          # CPU / no autocast: tables are stored in fp16
            h_e, rel_emb, q_emb = h_e.to(W.dtype), rel_emb.to(W.dtype), q_emb.to(W.dtype)
        e, n = self.emb, self.ent_dim
        Wq, Wh, Wr, Wt = W[:, :e], W[:, e:e + n], W[:, e + n:2 * e + n], W[:, 2 * e + n:]
        return h_e @ Wh.T, h_e @ Wt.T, rel_emb @ Wr.T, q_emb @ Wq.T + b

    def head(self, pre):
        return self.pred[2](F.relu(pre)).squeeze(-1)


class Graph:
    """Whole-KG tensors on one device + the sparse mean-aggregation matrices of the DDE."""

    def __init__(self, B, ent_emb, rel_emb, device):
        self.dev, self.N, self.E = device, B.N, B.E
        self.h = torch.from_numpy(B.h).to(device)
        self.r = torch.from_numpy(B.r).to(device)
        self.t = torch.from_numpy(B.t).to(device)
        self.ent_emb, self.rel_emb = ent_emb.to(device), rel_emb.to(device)
        indeg = torch.bincount(self.t, minlength=B.N).clamp_min(1).float()
        outdeg = torch.bincount(self.h, minlength=B.N).clamp_min(1).float()
        # PEConv(aggr='mean'): out[t] = mean over edges h->t of x[h]  (forward) / out[h] = mean of x[t] (reverse)
        self.Mf = torch.sparse_coo_tensor(torch.stack([self.t, self.h]), 1.0 / indeg[self.t], (B.N, B.N)).coalesce()
        self.Mr = torch.sparse_coo_tensor(torch.stack([self.h, self.t]), 1.0 / outdeg[self.h], (B.N, B.N)).coalesce()

    @torch.no_grad()
    def node_feats(self, topic, rounds=2, rev_rounds=2):
        x = torch.zeros(self.N, 2, device=self.dev)
        x[:, 0] = 1.0
        x[topic] = torch.tensor([0.0, 1.0], device=self.dev)    # F.one_hot(topic_mask, 2)
        outs, y = [], x
        for _ in range(rounds):
            y = torch.sparse.mm(self.Mf, y)
            outs.append(y)
        y = x
        for _ in range(rev_rounds):
            y = torch.sparse.mm(self.Mr, y)
            outs.append(y)
        return torch.cat([self.ent_emb, x.to(self.ent_emb.dtype)] + [o.to(self.ent_emb.dtype) for o in outs], 1)


SAFE = bool(os.environ.get("POLO_SAFE"))   # set by the notebook's retry logic after a failed attempt


@torch.no_grad()
def score_all(model, G, q_emb, topic, chunk=None):
    """Logits of every triple of the KG for one question (chunk halves itself on CUDA OOM)."""
    chunk = chunk or (65536 if SAFE else 262144)
    while True:
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=G.dev.type == "cuda"):
                h_e = G.node_feats(topic, model.rounds, model.rev_rounds)
                Ph, Pt, Pr, Pq = model.project(h_e, G.rel_emb, q_emb)
                out = torch.empty(G.E, device=G.dev, dtype=torch.float32)
                for s in range(0, G.E, chunk):
                    e = min(s + chunk, G.E)
                    out[s:e] = model.head(Pq + Ph[G.h[s:e]] + Pr[G.r[s:e]] + Pt[G.t[s:e]]).float()
            return out
        except torch.cuda.OutOfMemoryError:
            if chunk <= 4096:
                raise
            torch.cuda.empty_cache()
            chunk //= 2
            log(f"CUDA OOM while scoring -> chunk {chunk}")


# ------------------------------------------------------------- embeddings
def cmd_emb(a, B):
    out = os.path.join(B.dir, "emb_gte.pth")
    qs = [(q["id"], q["question"]) for s in SPLITS for q in B.q[s]]
    if a.random_emb:                                        # local smoke tests only
        g = torch.Generator().manual_seed(0)
        tab = dict(entity_emb=F.normalize(torch.randn(B.N, D_EMB, generator=g), dim=1).half(),
                   relation_emb=F.normalize(torch.randn(B.R, D_EMB, generator=g), dim=1).half(),
                   q_emb=F.normalize(torch.randn(len(qs), D_EMB, generator=g), dim=1).half())
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from emb_local import embed_unique, make_encoders   # original encoder GTELargeEN, one copy per GPU
        encs = make_encoders()
        uniq = sorted(set(B.names))
        pos = {n: i for i, n in enumerate(uniq)}
        ue = embed_unique(encs, uniq, "entities", batch=512)
        tab = dict(entity_emb=ue[torch.tensor([pos[n] for n in B.names])],
                   relation_emb=embed_unique(encs, B.rels, "relations"),
                   q_emb=embed_unique(encs, [t for _, t in qs], "questions", batch=128))
    tab["q_index"] = {i: j for j, (i, _) in enumerate(qs)}
    torch.save(tab, out)
    log(f"saved embeddings -> {out}")


def load_emb(B):
    return torch.load(os.path.join(B.dir, "emb_gte.pth"))


# ---------------------------------------------------------------- training
class Sampler:
    def __init__(self, B, seed):
        self.E, self.rng = B.E, np.random.default_rng(seed)
        ends = np.concatenate([B.h, B.t])
        tid = np.concatenate([np.arange(B.E), np.arange(B.E)])
        o = np.argsort(ends, kind="stable")
        self.inc = tid[o]
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(ends, minlength=B.N))])

    def negatives(self, topic, pos, k):
        """k negatives: half uniformly random, half incident to the topic entity (hard negatives)."""
        inc = self.inc[self.ptr[topic]:self.ptr[topic + 1]]
        hard = self.rng.choice(inc, min(len(inc), k // 2), replace=False) if len(inc) else np.zeros(0, np.int64)
        rnd = self.rng.integers(0, self.E, k - len(hard))
        neg = np.unique(np.concatenate([hard, rnd]))
        return neg[~np.isin(neg, pos)]


def dev_ctx(g):
    """CUDA's current device is thread-local: pin it to the graph's GPU inside worker threads."""
    return torch.cuda.device(g.dev) if g.dev.type == "cuda" else contextlib.nullcontext()


def make_graphs(B, tab, devices):
    return [Graph(B, tab["entity_emb"], tab["relation_emb"], torch.device(d)) for d in devices]


def eval_triple_recall(model, graphs, B, tab, split, labels, k_list=(100,), limit=0):
    """Original validation metric (triple_recall@K over questions that have target triples); shards the
    questions over all GPUs (one model replica + one graph copy per GPU, same results as one GPU)."""
    items = [i for i in range(len(B.q[split])) if len(labels[i][0]) > 0]
    if limit:
        items = items[:limit]
    reps = [copy.deepcopy(model).to(g.dev).eval() for g in graphs]
    qe = [tab["q_emb"].to(g.dev) for g in graphs]

    def work(gi):
        g, m, out = graphs[gi], reps[gi], []
        with dev_ctx(g):
            return _work(gi, g, m, out)

    def _work(gi, g, m, out):
        for i in items[gi::len(graphs)]:
            q = B.q[split][i]
            sc = score_all(m, g, qe[gi][tab["q_index"][q["id"]]].float(), q["topic"])
            top = {kk: set(torch.topk(sc, min(kk, g.E)).indices.cpu().tolist()) for kk in k_list}
            pos = set(labels[i][0].tolist())
            out.append([len(pos & top[kk]) / len(pos) for kk in k_list])
        return out

    with ThreadPoolExecutor(len(graphs)) as ex:
        parts = list(ex.map(work, range(len(graphs))))
    res = np.mean([x for p in parts for x in p], axis=0)
    return {f"triple_recall@{kk}": float(v) for kk, v in zip(k_list, res)}


def cmd_train(a, B):
    torch.manual_seed(a.seed), np.random.seed(a.seed), random.seed(a.seed)
    tab = load_emb(B)
    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    graphs = make_graphs(B, tab, devices)
    G, qtab = graphs[0], tab["q_emb"].to(dev0)
    lab_tr, lab_dev = get_labels(B, "train"), get_labels(B, "dev")
    keep = [i for i, (p, _) in enumerate(lab_tr) if len(p) > 0]
    log(f"train questions with a shortest path: {len(keep)}/{len(lab_tr)} (dropped only questions with NO path in the KG)")
    model = KGRetriever().to(dev0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=dev0.startswith("cuda"))
    smp = Sampler(B, a.seed)
    rng = np.random.default_rng(a.seed)
    out = a.out_dir
    os.makedirs(out, exist_ok=True)
    EVAL_EVERY, DROP_TOL = 2, 0.02          # dev every 2 epochs; stop after `patience` evals > 0.02 below the best
    best, bad, hist, spent, start_epoch = -1.0, 0, [], 0.0, 0     # -1: the first evaluation always saves a checkpoint
    last = os.path.join(out, "last.pt")
    if os.path.exists(last) and not a.fresh:      # resume after a crash / retry
        ck = torch.load(last, map_location=dev0)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        best, bad, hist, spent, start_epoch = ck["best"], ck["bad"], ck["hist"], ck["spent"], ck["epoch"] + 1
        rng = np.random.default_rng(a.seed + start_epoch)
        log(f"resumed from {last}: next epoch {start_epoch}, best {best:.4f}, bad evals {bad}")
    t_start = time.time() - spent * 3600
    neg_max = a.neg_max // 2 if SAFE else a.neg_max
    n_oom = 0
    for epoch in range(start_epoch, a.epochs):
        if epoch % EVAL_EVERY == 0:
            m = eval_triple_recall(model, graphs, B, tab, "dev", lab_dev, limit=a.val_max)
            cur = m["triple_recall@100"]
            if cur > best:
                best, bad = cur, 0
                torch.save(dict(model_state_dict=model.state_dict(), args=vars(a)), os.path.join(out, "cpt.pth"))
            elif cur < best - DROP_TOL:
                bad += 1
            else:
                bad = 0
            log(f"[epoch {epoch}] dev triple_recall@100 {cur:.4f} (best {best:.4f}, bad evals {bad}/{a.patience})")
            hist.append(dict(epoch=epoch, **m, best=best, bad=bad))
            json.dump(hist, open(os.path.join(out, "train_log.json"), "w"), indent=1)
            if bad >= a.patience:
                log("early stop"); break
            if (time.time() - t_start) / 3600 > a.max_hours:
                log(f"time budget of {a.max_hours}h reached"); break
        model.train()
        tot, n = 0.0, 0
        for i in rng.permutation(keep):
            q, pos = B.q["train"][i], lab_tr[i][0].astype(np.int64)
            k = int(min(max(a.neg_per_pos * len(pos), a.neg_min), neg_max))
            idx = np.concatenate([pos, smp.negatives(q["topic"], pos, k)])
            y = torch.zeros(len(idx), device=dev0)
            y[:len(pos)] = 1.0
            idx_t = torch.from_numpy(idx).to(dev0)
            try:
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev0.startswith("cuda")):
                    h_e = G.node_feats(q["topic"])
                    hh, tt = G.h[idx_t], G.t[idx_t]
                    nodes, inv = torch.unique(torch.cat([hh, tt]), return_inverse=True)   # only these nodes need Ph / Pt
                    Ph, Pt, Pr, Pq = model.project(h_e[nodes], G.rel_emb, qtab[tab["q_index"][q["id"]]].float())
                    logit = model.head(Pq + Ph[inv[:len(hh)]] + Pr[G.r[idx_t]] + Pt[inv[len(hh):]])
                loss = F.binary_cross_entropy_with_logits(logit.float(), y)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            except torch.cuda.OutOfMemoryError:     # skip this question, keep training
                n_oom += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if n_oom > 50:
                    raise
                continue
            tot += loss.item(); n += 1
            if n % 1000 == 0:
                log(f"  epoch {epoch}: {n}/{len(keep)} loss {tot/n:.4f}")
        log(f"epoch {epoch} train loss {tot/max(n,1):.4f}")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                        best=best, bad=bad, hist=hist, spent=(time.time() - t_start) / 3600), last)
    log(f"best dev triple_recall@100 {best:.4f} -> {out}/cpt.pth")


# --------------------------------------------------------------- inference
def cmd_infer(a, B):
    tab = load_emb(B)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    graphs = make_graphs(B, tab, devices)
    ck = torch.load(os.path.join(a.out_dir, "cpt.pth"), map_location="cpu")
    model = KGRetriever()
    model.load_state_dict(ck["model_state_dict"])
    split = a.split
    lab = get_labels(B, split)
    reps = [copy.deepcopy(model).to(g.dev).eval() for g in graphs]
    qe = [tab["q_emb"].to(g.dev) for g in graphs]
    qs = B.q[split]
    K_LIST = (50, 100, 200, 400)

    def work(gi):
        g, m, res = graphs[gi], reps[gi], []
        with dev_ctx(g):
            return _work(gi, g, m, res)

    def _work(gi, g, m, res):
        for i in range(gi, len(qs), len(graphs)):
            q, (pos, mlen) = qs[i], lab[i]
            sc = torch.sigmoid(score_all(m, g, qe[gi][tab["q_index"][q["id"]]].float(), q["topic"]))
            # entity score = best score of any triple containing it (topic excluded)
            es = torch.full((g.N,), -1.0, device=g.dev)
            es.scatter_reduce_(0, g.h, sc, "amax")
            es.scatter_reduce_(0, g.t, sc, "amax")
            es[q["topic"]] = -2.0
            order = torch.argsort(es, descending=True)
            rank = torch.empty_like(order)
            rank[order] = torch.arange(g.N, device=g.dev)
            ans = q["answers"]
            ranks = sorted(int(rank[x]) + 1 for x in ans)
            top = torch.topk(sc, min(500, g.E))
            ti = top.indices.cpu().numpy()
            posset = set(pos.tolist())
            rec = {}
            for k in K_LIST:
                topk = set(ti[:k].tolist()) if k <= len(ti) else set(ti.tolist())
                rec[f"shortest_path_triple_recall@{k}"] = (len(posset & topk) / len(posset)) if posset else None
                ends = set(g_h[ti[:k]].tolist()) | set(g_t[ti[:k]].tolist())
                rec[f"ans_recall@{k}"] = sum(x in ends for x in ans) / len(ans)
            te = order[:500].cpu().numpy()
            res.append((i, dict(
                id=q["id"], question=q["question"], topic=dict(id=q["topic"], name=B.names[q["topic"]]),
                gold=[dict(id=x, name=B.names[x], rank=int(rank[x]) + 1, score=float(es[x])) for x in ans],
                n_target_triples=len(posset), max_path_length=mlen, **rec,
                ranked=[dict(id=int(e), name=B.names[e], score=float(es[e])) for e in te],
                triples=[dict(id=int(j), h=dict(id=int(B.h[j]), name=B.names[B.h[j]]), r=B.rels[B.r[j]],
                              t=dict(id=int(B.t[j]), name=B.names[B.t[j]]), score=float(s), on_shortest_path=int(j) in posset)
                         for j, s in zip(ti, top.values.cpu().numpy())]),
                dict(Hit1=float(ranks[0] <= 1), Hit5=float(ranks[0] <= 5),
                     Recall10=sum(r <= 10 for r in ranks) / len(ans), Recall20=sum(r <= 20 for r in ranks) / len(ans),
                     MRR=1.0 / ranks[0])))
            if len(res) % 100 == 0:
                log(f"  {gi}: {len(res)} questions")
        return res

    g_h, g_t = B.h, B.t
    with ThreadPoolExecutor(len(graphs)) as ex:
        parts = list(ex.map(work, range(len(graphs))))
    rows = sorted([x for p in parts for x in p], key=lambda x: x[0])
    metrics = {k: float(np.mean([r[2][k] for r in rows])) for k in rows[0][2]}
    extra = {}
    for k in K_LIST:
        for name in (f"ans_recall@{k}", f"shortest_path_triple_recall@{k}"):
            v = [r[1][name] for r in rows if r[1][name] is not None]
            extra[name] = float(np.mean(v)) if v else None
    metrics.update(extra, n=len(rows))
    os.makedirs(a.res_dir, exist_ok=True)
    json.dump(metrics, open(os.path.join(a.res_dir, f"entity_metrics_{split}.json" if split != "test" else "entity_metrics.json"), "w"), indent=1)
    with open(os.path.join(a.res_dir, f"trace_{split}.jsonl"), "w", encoding="utf-8") as f:
        for _, tr, _m in rows:
            f.write(json.dumps(tr, ensure_ascii=False) + chr(10))
    log(f"{split}: " + json.dumps({k: round(v, 4) for k, v in metrics.items() if v is not None}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["emb", "train", "infer"])
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("--kg_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--res_dir", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--neg_per_pos", type=int, default=50)
    ap.add_argument("--neg_min", type=int, default=2000)
    ap.add_argument("--neg_max", type=int, default=30000)
    ap.add_argument("--val_max", type=int, default=0, help="0 = whole dev set")
    ap.add_argument("--max_hours", type=float, default=float(os.environ.get("POLO_MAX_HOURS", "1e9")))
    ap.add_argument("--fresh", action="store_true", help="ignore last.pt (no resume)")
    ap.add_argument("--random_emb", action="store_true", help="smoke tests only")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    kg_dir = a.kg_dir or os.path.join(here, "kg_data", a.dataset)
    a.out_dir = a.out_dir or os.path.join(here, f"kg_{a.dataset}")
    a.res_dir = a.res_dir or os.path.join(a.out_dir, "results")
    B = Bundle(kg_dir)
    {"emb": cmd_emb, "train": cmd_train, "infer": cmd_infer}[a.cmd](a, B)


if __name__ == "__main__":
    main()
