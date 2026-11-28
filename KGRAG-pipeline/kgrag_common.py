"""Shared utilities for the SubgraphRAG / GNN-RAG baselines on ADInt and PharmKG.

Contains: dataset registry, KG + QA loading, PPR subgraph sampling (used by both
SubgraphRAG and GNN-RAG), text encoder with embedding cache, and ranking metrics.
"""
import hashlib
import json
import os
from collections import Counter
import pickle
import random
import time

import numpy as np
import scipy.sparse as sp
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Per-dataset defaults.  ppr_nodes / max_edges control the size of the local
# subgraph that both retrievers work on (ADInt has 162k nodes, PharmKG 7k but is dense).
DATASETS = {
    "adint": dict(
        dir="Adint", kg="ADint_KG.txt",
        train="ADint_train_with_topic_entity.json",
        test="ADint_test_with_topic_entity.json",
        node_info="node_info (1).pkl", edge_types="edge_type_dict (1).pkl",
        ppr_nodes=2000, max_edges=10000,
    ),
    "pharmkg": dict(
        dir="pharmKG", kg="Pharm_KG.txt",
        train="pharmKG_train_QA_with_topic_entity.json",
        test="pharmKG_test_QA_with_topic_entity.json",
        dev="pharmKG_dev_with_topic_entity.json",   # official dev has topic ids + answer ids
        node_info="node_info (2).pkl", edge_types="edge_type_dict (2).pkl",
        ppr_nodes=1000, max_edges=10000,
    ),
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def find_file(directory, name):
    p = os.path.join(directory, name)
    if os.path.exists(p):
        return p
    low = name.lower()
    for f in os.listdir(directory):
        if f.lower() == low:
            return os.path.join(directory, f)
    raise FileNotFoundError(f"{name} not found in {directory}")


def read_json_any(path):
    """Reads either a JSON list or JSON-lines."""
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    try:
        d = json.loads(txt)
        return d if isinstance(d, list) else [d]
    except json.JSONDecodeError:
        return [json.loads(l) for l in txt.split("\n") if l.strip()]


# ----------------------------------------------------------------------------- KG
class KG:
    def __init__(self, data_dir, cfg):
        t0 = time.time()
        info = pickle.load(open(find_file(data_dir, cfg["node_info"]), "rb"))
        et = pickle.load(open(find_file(data_dir, cfg["edge_types"]), "rb"))
        arr = np.loadtxt(find_file(data_dir, cfg["kg"]), dtype=np.int64, delimiter="\t")
        arr = np.unique(arr, axis=0)  # ADInt has ~22% duplicated triples
        self.H, self.R, self.T = (arr[:, 0].astype(np.int32), arr[:, 1].astype(np.int32),
                                  arr[:, 2].astype(np.int32))
        self.n_nodes = int(max(max(info.keys()) + 1, arr[:, 0].max() + 1, arr[:, 2].max() + 1))
        self.n_rel = int(max(max(et.keys()) + 1, arr[:, 1].max() + 1))
        self.node_name, self.node_type, self.node_desc = [None] * self.n_nodes, [""] * self.n_nodes, [""] * self.n_nodes
        for i in range(self.n_nodes):
            d = info.get(i, {})
            self.node_name[i] = str(d.get("name", i))
            self.node_type[i] = str(d.get("type", ""))
            self.node_desc[i] = str(d.get("description", ""))
        self.rel_name = [str(et.get(i, i)).replace("_", " ").lower() for i in range(self.n_rel)]
        # undirected row-normalised transition matrix (transposed) for PPR
        n = self.n_nodes
        A = sp.coo_matrix((np.ones(len(self.H), np.float32), (self.H, self.T)), shape=(n, n)).tocsr()
        A = A + A.T
        A.data[:] = 1.0
        deg = np.asarray(A.sum(1)).ravel()
        Pn = sp.diags(1.0 / np.maximum(deg, 1.0)) @ A
        self.Pt = Pn.T.tocsr().astype(np.float32)
        self.deg = deg
        log(f"KG: {n} nodes, {len(self.H)} triples, {self.n_rel} relations ({time.time()-t0:.1f}s)")


def load_qa(data_dir, cfg, split):
    """Keeps only questions with a topic entity and at least one answer id."""
    rows = read_json_any(find_file(data_dir, cfg[split]))
    out, drop = [], 0
    for r in rows:
        te, ans = r.get("topic_entity"), r.get("answer")
        if not te or not ans or "topic_id" not in te:
            drop += 1
            continue
        out.append(dict(qid=str(r.get("question_id", len(out))),
                        question=str(r["question"]).strip().strip('"'),
                        topic=int(te["topic_id"]),
                        answers=np.array(sorted(int(k) for k in ans.keys()), dtype=np.int64),
                        answer_names=list(ans.values())))
    log(f"{split}: {len(out)} usable questions ({drop} dropped: no topic/answer)")
    return out


def split_train_val(qa, kg, ratio=0.1, seed=0, min_stratum=5):
    """Dev split for datasets whose official dev has no topic/answer ids (ADInt, PharmKG).
    Stratified so dev follows the train distribution: stratum = (type of the answer node, #answers
    bucket 1/2/3+); strata with < min_stratum questions are merged into an 'other' stratum of the same
    #answers bucket.  Every stratum gives ~ratio of its questions to dev (>=1 if it has >= 2)."""
    from collections import defaultdict
    rng = random.Random(seed)
    nb = lambda q: min(len(q["answers"]), 3)
    typ = lambda q: kg.node_type[int(q["answers"][0])] or "unknown"
    cnt = Counter(typ(q) for q in qa)
    key = lambda q: (typ(q) if cnt[typ(q)] >= min_stratum else "other", nb(q))
    groups = defaultdict(list)
    for i, q in enumerate(qa):
        groups[key(q)].append(i)
    val_idx = []
    for k in sorted(groups, key=str):
        idx = groups[k][:]
        rng.shuffle(idx)
        n = round(len(idx) * ratio)
        if len(idx) >= 2:
            n = max(1, n)
        val_idx += idx[:n]
    vs = set(val_idx)
    val = [qa[i] for i in sorted(vs)]
    tr = [qa[i] for i in range(len(qa)) if i not in vs]
    # report how close dev is to train
    dist = lambda xs: Counter(typ(q) for q in xs)
    dt, dv = dist(tr), dist(val)
    tv = 0.5 * sum(abs(dt[t] / max(len(tr), 1) - dv[t] / max(len(val), 1)) for t in set(dt) | set(dv))
    log(f"stratified split: train {len(tr)} / dev {len(val)} ({len(groups)} strata); "
        f"answer-type total-variation distance train vs dev = {tv:.3f}")
    return tr, val


# ------------------------------------------------------------------ PPR subgraphs
class Sampler:
    """Personalised-PageRank local subgraph around the topic entity (as in GNN-RAG /
    GraftNet and SubgraphRAG): top-N PPR nodes plus all KG triples among them."""

    def __init__(self, kg, n_nodes, max_edges, restart=0.3, iters=8):
        self.kg, self.N, self.E, self.restart, self.iters = kg, n_nodes, max_edges, restart, iters
        self.loc = np.full(kg.n_nodes, -1, np.int32)

    def __call__(self, topic):
        kg = self.kg
        p0 = np.zeros(kg.n_nodes, np.float32)
        p0[topic] = 1.0
        p = p0.copy()
        for _ in range(self.iters):
            p = self.restart * p0 + (1 - self.restart) * (kg.Pt @ p)
        k = min(self.N, kg.n_nodes)
        idx = np.argpartition(-p, k - 1)[:k]
        idx = idx[np.argsort(-p[idx], kind="stable")]
        nodes = np.concatenate([[topic], idx[idx != topic]])[:k].astype(np.int64)  # topic is local 0
        self.loc[nodes] = np.arange(len(nodes), dtype=np.int32)
        lh, lt = self.loc[kg.H], self.loc[kg.T]
        m = (lh >= 0) & (lt >= 0)
        eh, et_, er = lh[m], lt[m], kg.R[m]
        if len(eh) > self.E:
            pn = p[nodes]
            keep = np.argsort(-np.minimum(pn[eh], pn[et_]), kind="stable")[: self.E]
            eh, et_, er = eh[keep], et_[keep], er[keep]
        self.loc[nodes] = -1
        return dict(nodes=nodes, h=eh.astype(np.int32), r=er.astype(np.int16), t=et_.astype(np.int32))


_W = {}


def _work(chunk):
    return [_W["sampler"](t) for t in chunk]


def build_samples(kg, qa, sampler, cache_path=None, n_jobs=None):
    """PPR subgraph per question.  Uses a fork Pool (Linux/Kaggle) when n_jobs != 1."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            s = pickle.load(f)
        log(f"loaded {len(s)} cached subgraphs from {cache_path}")
        return s
    t0 = time.time()
    n_jobs = n_jobs or max(1, (os.cpu_count() or 1))
    topics = [q["topic"] for q in qa]
    import multiprocessing as mp
    if n_jobs > 1 and len(qa) >= 8 and "fork" in mp.get_all_start_methods():
        _W["sampler"] = sampler  # inherited by the forked workers (no pickling of the KG)
        size = max(1, len(topics) // (n_jobs * 8))
        chunks = [topics[i:i + size] for i in range(0, len(topics), size)]
        with mp.get_context("fork").Pool(n_jobs) as pool:
            subs = [x for part in pool.map(_work, chunks) for x in part]
    else:
        subs = []
        for i, t in enumerate(topics):
            subs.append(sampler(t))
            if (i + 1) % 500 == 0:
                log(f"  subgraphs {i+1}/{len(qa)} ({time.time()-t0:.0f}s)")
    out = []
    for q, sub in zip(qa, subs):
        g2l = {int(g): j for j, g in enumerate(sub["nodes"])}
        ans_local = np.array([g2l[int(a)] for a in q["answers"] if int(a) in g2l], dtype=np.int64)
        out.append(dict(q, sub=sub, ans_local=ans_local))
    cov = np.mean([len(s["ans_local"]) > 0 for s in out]) if out else 0
    full = np.mean([len(s["ans_local"]) == len(s["answers"]) for s in out]) if out else 0
    edges = np.mean([len(s["sub"]["h"]) for s in out]) if out else 0
    log(f"subgraphs built in {time.time()-t0:.0f}s: answer-reachable {cov:.3f}, all-answers {full:.3f}, avg edges {edges:.0f}")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(out, f, protocol=4)
    return out


# ---------------------------------------------------------------- text encoder
class TextEncoder:
    """name='bge-m3' (HF transformers, CLS pooling, L2-normalised) or 'hash' (cheap
    deterministic char-ngram hashing, only for CPU smoke tests)."""

    def __init__(self, name="bge-m3", device="cuda", max_len=128, batch=256):
        self.name, self.device, self.max_len, self.batch = name, device, max_len, batch
        self.dim = 256 if name == "hash" else 1024
        if name != "hash":
            from transformers import AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
            self.model = AutoModel.from_pretrained(
                "BAAI/bge-m3", torch_dtype=torch.float16 if "cuda" in device else torch.float32
            ).to(device).eval()

    def _hash(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            t = f"  {t.lower()}  "
            for j in range(len(t) - 2):
                h = int(hashlib.md5(t[j:j + 3].encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        return out

    @torch.no_grad()
    def encode(self, texts, desc=""):
        if self.name == "hash":
            return self._hash(texts).astype(np.float16)
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), self.dim), np.float16)
        for b in range(0, len(texts), self.batch):
            ids = order[b:b + self.batch]
            enc = self.tok([texts[i] for i in ids], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt").to(self.device)
            e = self.model(**enc).last_hidden_state[:, 0]
            e = torch.nn.functional.normalize(e.float(), dim=-1)
            out[ids] = e.cpu().numpy().astype(np.float16)
            if (b // self.batch) % 100 == 0:
                log(f"  encode {desc} {b}/{len(texts)}")
        return out


def cached_embeddings(path, texts_fn, encoder, desc):
    if os.path.exists(path):
        return np.load(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    emb = encoder.encode(texts_fn(), desc)
    np.save(path, emb)
    return emb


def node_texts(kg, mode):
    out = []
    for i in range(kg.n_nodes):
        t = kg.node_name[i]
        if mode in ("name_type", "name_type_desc") and kg.node_type[i]:
            t += f" ({kg.node_type[i]})"
        if mode == "name_type_desc" and kg.node_desc[i]:
            t += ": " + kg.node_desc[i][:300]
        out.append(t)
    return out


class Embeddings:
    """Frozen text embeddings for nodes / relations / questions, cached on disk."""

    def __init__(self, kg, cache_dir, encoder_name, node_text, device):
        self.kg, self.dir, self.encoder_name, self.node_text = kg, cache_dir, encoder_name, node_text
        self.device = device
        self._enc = None
        tag = f"{encoder_name}_{node_text}"
        self.node = cached_embeddings(os.path.join(cache_dir, f"node_{tag}.npy"),
                                      lambda: node_texts(kg, node_text), self.enc, "nodes")
        self.rel = cached_embeddings(os.path.join(cache_dir, f"rel_{encoder_name}.npy"),
                                     lambda: kg.rel_name, self.enc, "relations")
        self.dim = self.node.shape[1]

    @property
    def enc(self):
        if self._enc is None:
            self._enc = TextEncoder(self.encoder_name, self.device)
        return self._enc

    def questions(self, split, samples):
        path = os.path.join(self.dir, f"q_{self.encoder_name}_{split}.npy")
        key = os.path.join(self.dir, f"q_{self.encoder_name}_{split}.ids.json")
        ids = [s["qid"] for s in samples]
        if os.path.exists(path) and json.load(open(key)) == ids:
            return np.load(path)
        emb = self.enc.encode([s["question"] for s in samples], f"q-{split}")
        np.save(path, emb)
        json.dump(ids, open(key, "w"))
        return emb


# --------------------------------------------------------------------- metrics
def rank_metrics(scores, ans_local, n_gold, exclude=0):
    """scores: [n_local] node scores; ans_local: gold nodes inside the subgraph;
    n_gold: total gold answers (incl. outside the subgraph => counted as misses).
    The topic node (local 0) is excluded from the ranking."""
    s = scores.copy()
    s[exclude] = -np.inf
    order = np.argsort(-s, kind="stable")
    gold = set(int(a) for a in ans_local)
    ranks = [i + 1 for i, n in enumerate(order) if int(n) in gold][:n_gold]
    first = ranks[0] if ranks else None

    def hit(k):
        return float(first is not None and first <= k)

    def rec(k):
        return sum(1 for r in ranks if r <= k) / max(n_gold, 1)

    return dict(Hit1=hit(1), Hit5=hit(5), Recall10=rec(10), Recall20=rec(20),
                MRR=(1.0 / first) if first else 0.0, in_subgraph=float(len(gold) > 0),
                full_in_subgraph=float(len(gold) == n_gold))


def aggregate(rows):
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}
