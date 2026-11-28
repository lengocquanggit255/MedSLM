"""Builds notebooks/subgraphrag-fullkg-train-<pharmkg|adint>.ipynb : TRAINING of SubgraphRAG on the whole KG
(official repo at a pinned commit, original `Retriever`, original gte-large-en-v1.5 encoder), 2 GPUs, resume, retry.

    python adapters/make_sgr_train_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_COMMIT = "48eb05e56d11293fa780849512310462c45b956b"
CORE_SHA = {
    "retrieve/src/model/retriever.py": "6c03f8ed4515364d9b925e05ded4f7e3d2a24bfca3f50f0a16d539c7d615e887",
    "retrieve/src/model/text_encoders/gte_large_en.py": "2c9ee56ab521ad1d3483d2f500ec060e9437e13f2dfa5acd8af2d107492542aa",
    "retrieve/src/model/text_encoders/__init__.py": "6c3b17803891a0664eea101ac881954690e30de22f7c3beb2d8f056e35c574c8",
}


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


CELL_DEPS = r'''
import importlib.util, importlib.metadata, subprocess, sys
assert importlib.util.find_spec('torch'), 'Kaggle cần có PyTorch; chọn image Python/GPU tiêu chuẩn.'
needed = {'transformers': 'transformers>=4.44,<5', 'einops': 'einops', 'torch_geometric': 'torch_geometric',
          'scipy': 'scipy', 'tqdm': 'tqdm', 'sentencepiece': 'sentencepiece'}
def module_available(name):
    try: return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError): return False
missing = [spec for name, spec in needed.items() if not module_available(name)]
if importlib.util.find_spec('transformers'):
    version = tuple(int(v) for v in importlib.metadata.version('transformers').split('.')[:2])
    if not (version >= (4, 44) and version < (5, 0)):   # gte-large-en-v1.5 remote code needs transformers 4.x
        missing.append(needed['transformers'])
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
import torch
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
import transformers; print('transformers', transformers.__version__)
'''

CELL_CONFIG = r'''
from pathlib import Path
KG_PATH = @@KG@@
NODE_INFO_PATH = @@NODE@@
EDGE_TYPE_PATH = @@EDGE@@
TRAIN_PATH = @@TRAIN@@
DEV_PATH = @@DEV@@     # có file dev -> BẮT BUỘC dùng làm validation; None -> tách 10% train theo phân phối (loại node đáp án, số đáp án)
RESUME_TRAINING = False
PREVIOUS_OUTPUT_DIR = None   # '/kaggle/input/<old-output>/@@OUT@@'  (cần last.pt)
USE_TWO_GPUS = True
USE_AMP = False              # FP32 như repo; True = fp16 autocast cho các phép nhân ma trận (nhanh hơn trên T4)
GLOBAL_BATCH = 1             # repo gốc: batch 1. >=2 chia query cho 2 GPU (mỗi GPU 1 query) -> dùng cả 2 GPU khi train nhưng lệch batch repo
FAKE_EMBEDDINGS = False      # CHỈ để smoke test không cần model gte (embedding ngẫu nhiên)
OUTPUT_DIR = '/kaggle/working/@@OUT@@'
REPO_COMMIT = '@@COMMIT@@'
REPO_URL = 'https://github.com/Graph-COM/SubgraphRAG.git'
REPO_INPUT_PATH = None       # Internet OFF: Input repo đầy đủ có .git đúng commit, hoặc snapshot + revision.txt
CFG = dict(seed=42, val_fraction=0.10, lr=1e-3,                      # lr, seed: configs/retriever của repo
           global_batch=GLOBAL_BATCH, max_epochs=100, eval_every=2, patience=10, drop_tol=0.02,
           neg_per_pos=50, neg_min=2000, neg_max=30000,              # lấy mẫu triple âm (full KG có ~1e6 triple/câu)
           checkpoint_every=500, time_budget_hours=11, cpu_threads=2, amp=USE_AMP)
OUT = Path(OUTPUT_DIR); OUT.mkdir(parents=True, exist_ok=True)
if not RESUME_TRAINING and (OUT/'last.pt').exists():
    raise RuntimeError('Train mới: chọn OUTPUT_DIR mới để giữ checkpoint cũ.')
if RESUME_TRAINING and PREVIOUS_OUTPUT_DIR and not (OUT/'last.pt').exists():
    import shutil; shutil.copy(Path(PREVIOUS_OUTPUT_DIR)/'last.pt', OUT/'last.pt')
assert CFG['global_batch'] >= 1 and CFG['eval_every'] >= 1
'''

CELL_REPO = r'''
import sys, os, json, subprocess, hashlib, shutil
REPO_DIR = Path('/kaggle/working/SubgraphRAG-original')
if not REPO_DIR.exists():
    if REPO_INPUT_PATH: shutil.copytree(REPO_INPUT_PATH, REPO_DIR)
    else: subprocess.check_call(['git', 'clone', REPO_URL, str(REPO_DIR)])
if (REPO_DIR/'.git').exists():
    subprocess.check_call(['git', '-C', str(REPO_DIR), 'checkout', '--detach', REPO_COMMIT])
    actual_commit = subprocess.check_output(['git', '-C', str(REPO_DIR), 'rev-parse', 'HEAD'], text=True).strip()
else:
    actual_commit = (REPO_DIR/'revision.txt').read_text().strip()
assert actual_commit == REPO_COMMIT, (actual_commit, REPO_COMMIT)
RETRIEVE_DIR = REPO_DIR/'retrieve'
CORE_FILES = @@CORE@@
sha = lambda b: hashlib.sha256(b).hexdigest()
core_manifest = {p: sha((REPO_DIR/p).read_bytes()) for p in CORE_FILES}
assert core_manifest == CORE_FILES, 'Repo core không khớp source chính thức ở commit đã pin.'
sys.path.insert(0, str(RETRIEVE_DIR))
from src.model.retriever import Retriever            # class gốc: DDE + topic PE + MLP triple
import inspect
assert Path(inspect.getfile(Retriever)).resolve() == (RETRIEVE_DIR/'src/model/retriever.py').resolve()
print('Original Retriever:', Retriever.__module__, '| commit:', actual_commit, '| core files unchanged')
'''

CELL_DATA = r'''
import os, json, pickle, random, re, unicodedata, hashlib, time, math, gc
from collections import defaultdict, Counter
import numpy as np

def atomic_json(path, value):
    path = Path(path); temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8'); os.replace(temp, path)
def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()
def signature(value): return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
class BasicUnpickler(pickle.Unpickler):
    def find_class(self, module, name): raise pickle.UnpicklingError(f'Không hỗ trợ object {module}.{name}.')
def read_basic_pickle(path):
    with open(path, 'rb') as f: return BasicUnpickler(f).load()
def read_records(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    try: value = json.loads(text)
    except json.JSONDecodeError:
        value = [json.loads(l) for l in text.splitlines() if l.strip()]
    if isinstance(value, dict): value = [value]
    if not isinstance(value, list) or any(not isinstance(r, dict) for r in value): raise ValueError(f'{path}: cần JSON list hoặc JSONL.')
    return value
def norm_name(text):
    return ' '.join(re.sub(r'[^\w]+', ' ', unicodedata.normalize('NFKC', str(text)).casefold()).split())
def resolve_file(explicit, pattern):
    if explicit:
        p = Path(explicit)
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    hits = sorted(p for p in Path('/kaggle/input').rglob('*') if p.is_file() and re.fullmatch(pattern, p.name, re.I))
    if len(hits) != 1: raise FileNotFoundError(f'Cần đặt đường dẫn riêng cho {pattern}; tìm thấy {len(hits)}: {hits}')
    return hits[0]

random.seed(CFG['seed']); np.random.seed(CFG['seed']); torch.manual_seed(CFG['seed'])
KG_PATH = resolve_file(KG_PATH, r'(ADint|Pharm)_KG(?:\s*\(\d+\))*\.txt')
NODE_INFO_PATH = resolve_file(NODE_INFO_PATH, r'node_info(?:\s*\(\d+\))*\.pkl')
EDGE_TYPE_PATH = resolve_file(EDGE_TYPE_PATH, r'edge_type_dict(?:\s*\(\d+\))*\.pkl')
TRAIN_PATH = resolve_file(TRAIN_PATH, r'.*train.*topic_entity.*\.jsonl?')
DEV_PATH = resolve_file(DEV_PATH, r'.*') if DEV_PATH else None

node_info = {int(k): v for k, v in read_basic_pickle(NODE_INFO_PATH).items()}
rel_names = {int(k): str(v) for k, v in read_basic_pickle(EDGE_TYPE_PATH).items()}
raw_triples = np.loadtxt(KG_PATH, dtype=np.int64, ndmin=2)
assert raw_triples.shape[1] == 3 and raw_triples.shape[0] > 0
triples = np.unique(raw_triples, axis=0)           # trùng lặp (ADInt ~22%) chỉ làm nhiễu nhãn đường đi / điểm số
global_ids = np.array(sorted(set(node_info) | set(triples[:, 0]) | set(triples[:, 2])), dtype=np.int64)
id_to_local = {int(g): i for i, g in enumerate(global_ids)}
N, E = len(global_ids), len(triples)
relation_ids = sorted(set(triples[:, 1].tolist()))
assert set(relation_ids) <= set(rel_names), 'KG có relation thiếu tên.'
rid_to_local = {r: i for i, r in enumerate(relation_ids)}
kg_h = np.searchsorted(global_ids, triples[:, 0]).astype(np.int64)
kg_t = np.searchsorted(global_ids, triples[:, 2]).astype(np.int64)
kg_r = np.array([rid_to_local[int(r)] for r in triples[:, 1]], dtype=np.int64)
R = len(relation_ids)
node_names = [str(node_info[int(g)].get('name', g)) for g in global_ids]
node_types = [str(node_info[int(g)].get('type', '')) or 'unknown' for g in global_ids]
rel_text = [rel_names[r] for r in relation_ids]     # chuỗi relation thô như repo gốc (không đổi chữ hoa/thường)
print(f'KG: {N} node, {E} triple ({len(raw_triples) - E} trùng bị bỏ), {R} relation')

def parse_rows(raw, split):
    clean, bad = [], []
    for i, r in enumerate(raw):
        try:
            q = str(r.get('question', '')).strip()
            if not q: raise ValueError('question rỗng')
            topic = r.get('topic_entity'); items = topic if isinstance(topic, list) else [topic]
            seeds = sorted({id_to_local[int(t['topic_id'])] for t in items if isinstance(t, dict) and t.get('topic_id') is not None})
            if not seeds: raise ValueError('không có topic_id')
            ans = r.get('answer')
            if not isinstance(ans, dict) or not ans: raise ValueError('answer cần dict {node_id: name}')
            answers = sorted({id_to_local[int(k)] for k in ans})
            clean.append(dict(qid=f'{split}::{r.get("question_id", i)}', question=q, seeds=seeds, answers=answers))
        except (ValueError, TypeError, KeyError) as ex:
            bad.append(dict(row=i, qid=str(r.get('question_id', i)), reason=str(ex)))
    print(f'{split}: {len(clean)}/{len(raw)} QA hợp lệ; skipped={len(bad)}')
    return clean, bad

train_all, skipped_train = parse_rows(read_records(TRAIN_PATH), 'train')
if DEV_PATH is not None:
    validation_mode = 'dev'
    dev_records, skipped_dev = parse_rows(read_records(DEV_PATH), 'dev')
    if not dev_records: raise ValueError('DEV_PATH đã điền nhưng không có QA dev hợp lệ; không tự chuyển sang tách train.')
    dev_q = {norm_name(r['question']) for r in dev_records}
    overlap = [i for i, r in enumerate(train_all) if norm_name(r['question']) in dev_q]
    train_records = [r for i, r in enumerate(train_all) if i not in set(overlap)]
    print('Validation = file dev:', DEV_PATH, '| train trùng dev bị loại:', len(overlap))
else:
    validation_mode = 'train_split'; skipped_dev = []; overlap = []
    # tách theo phân phối: stratum = (loại node đáp án, số đáp án 1/2/3+); stratum <5 câu gộp vào 'other'
    cnt = Counter(node_types[r['answers'][0]] for r in train_all)
    key = lambda r: (node_types[r['answers'][0]] if cnt[node_types[r['answers'][0]]] >= 5 else 'other', min(len(r['answers']), 3))
    groups = defaultdict(list)
    for i, r in enumerate(train_all): groups[key(r)].append(i)
    rng = np.random.default_rng(CFG['seed']); val_ids = set()
    for k in sorted(groups, key=str):
        idx = groups[k][:]; rng.shuffle(idx)
        n = round(len(idx) * CFG['val_fraction']); n = max(1, n) if len(idx) >= 2 else n
        val_ids.update(idx[:n])
    dev_records = [dict(r, qid=r['qid'].replace('train::', 'dev::', 1)) for i, r in enumerate(train_all) if i in val_ids]
    train_records = [r for i, r in enumerate(train_all) if i not in val_ids]
    dt, dv = Counter(node_types[r['answers'][0]] for r in train_records), Counter(node_types[r['answers'][0]] for r in dev_records)
    tv = 0.5 * sum(abs(dt[t] / len(train_records) - dv[t] / len(dev_records)) for t in set(dt) | set(dv))
    print(f'DEV_PATH=None: tách {len(dev_records)}/{len(train_all)} câu train làm dev theo phân phối ({len(groups)} strata), TV distance loại node đáp án = {tv:.3f}')
assert train_records and dev_records
records = train_records + dev_records
train_idx = list(range(len(train_records))); val_idx = list(range(len(train_records), len(records)))
assert len({r['qid'] for r in records}) == len(records)
data_hash = signature(dict(kg=sha_file(KG_PATH), nodes=sha_file(NODE_INFO_PATH), rel=sha_file(EDGE_TYPE_PATH), q=[(r['qid'], r['question'], r['seeds'], r['answers']) for r in records]))
audit = dict(full_kg=True, n_nodes=N, triples=E, raw_triples=len(raw_triples), n_relations=R, train=len(train_idx), validation=len(val_idx),
             validation_mode=validation_mode, validation_source=str(DEV_PATH or TRAIN_PATH), skipped_train=len(skipped_train), skipped_dev=len(skipped_dev),
             train_dev_overlap_removed=len(overlap), data_hash=data_hash, repo_commit=REPO_COMMIT)
atomic_json(OUT/'data_audit.json', audit)
atomic_json(OUT/'split.json', dict(validation_mode=validation_mode, train=[records[i]['qid'] for i in train_idx], validation=[records[i]['qid'] for i in val_idx]))
print(json.dumps(audit, indent=2)); print('Không lọc, không lấy mẫu triple của KG; mọi câu có topic/answer hợp lệ đều được dùng.')
'''

CELL_EMB = r'''
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
GTE_ID = 'Alibaba-NLP/gte-large-en-v1.5'          # encoder gốc của SubgraphRAG (src/model/text_encoders/gte_large_en.py)
unique_entities = sorted(set(node_names)); ent_pos = {n: i for i, n in enumerate(unique_entities)}
texts = dict(entities=unique_entities, relations=rel_text, questions=[r['question'] for r in records])
emb_hash = signature(dict(model=GTE_ID, fake=FAKE_EMBEDDINGS, texts=texts))
EMB_PATH = OUT/'embeddings.pt'
cached = torch.load(EMB_PATH, map_location='cpu') if EMB_PATH.exists() else None
if cached is not None and cached['hash'] == emb_hash:
    ent_unique, rel_emb, q_emb = cached['entities'], cached['relations'], cached['questions']; print('Dùng lại embeddings:', EMB_PATH)
elif FAKE_EMBEDDINGS:
    g = torch.Generator().manual_seed(0)
    mk = lambda n: F.normalize(torch.randn(n, 1024, generator=g), dim=1).half()
    ent_unique, rel_emb, q_emb = mk(len(unique_entities)), mk(R), mk(len(records)); print('FAKE_EMBEDDINGS: chỉ để smoke test')
else:
    from transformers import AutoModel, AutoTokenizer
    def load_gte(device, dtype, fast):
        tok = AutoTokenizer.from_pretrained(GTE_ID, trust_remote_code=True)
        kw = dict(trust_remote_code=True)
        # fast=True là cấu hình của GTELargeEN gốc (cần xformers); fast=False cùng trọng số/cùng phép tính, attention thường
        kw.update(unpad_inputs=fast, use_memory_efficient_attention=fast)
        return tok, AutoModel.from_pretrained(GTE_ID, **kw).to(device=device, dtype=dtype).eval()
    @torch.no_grad()
    def embed(tok, model, texts, device):
        batch = tok(texts, max_length=8192, padding=True, truncation=True, return_tensors='pt').to(device)
        return F.normalize(model(**batch).last_hidden_state[:, 0].float(), p=2, dim=1).cpu()   # CLS + L2, như bản gốc
    probe = ['aspirin', 'Role in pathogenesis, or promotes progression', 'Which gene is stimulated by socs3 mutations that alter the risk of liver cirrhosis?']
    t0 = time.time()
    tok_c, model_c = load_gte(torch.device('cpu'), torch.float32, False)      # tham chiếu CPU fp32: nếu code remote hỏng, lỗi Python hiện rõ ở đây
    reference = embed(tok_c, model_c, probe, torch.device('cpu')); del model_c
    print(f'Tham chiếu CPU fp32 OK ({time.time()-t0:.0f}s):', tuple(reference.shape))
    n_gpu = torch.cuda.device_count() if USE_TWO_GPUS else min(1, torch.cuda.device_count())
    devices = [torch.device(f'cuda:{i}') for i in range(n_gpu)] or [torch.device('cpu')]
    candidates = [('plain-fp16', torch.float16, False), ('plain-fp32', torch.float32, False)]
    if importlib.util.find_spec('xformers'): candidates.append(('xformers-fp16 (GTELargeEN gốc)', torch.float16, True))
    chosen = None
    for name, dtype, fast in candidates:
        try:
            encs = []
            for dv in devices:
                tok, model = load_gte(dv, dtype if dv.type == 'cuda' else torch.float32, fast); encs.append((tok, model, dv))
            cos = F.cosine_similarity(embed(*encs[0][:2], probe, devices[0]), reference).min().item()
            print(f'{name}: cos so với tham chiếu CPU = {cos:.4f}')
            if cos >= 0.99: chosen = (name, encs); break
        except Exception as ex:
            print(f'{name}: lỗi {type(ex).__name__}: {str(ex)[:200]}'); encs = None; torch.cuda.empty_cache()
    if chosen is None: raise RuntimeError('Không cấu hình gte-large nào cho kết quả khớp tham chiếu CPU; xem log phía trên.')
    print('Encoder dùng:', chosen[0], '| GPUs:', len(chosen[1]))
    def embed_unique(txts, desc, batch=256):
        out = torch.zeros(len(txts), 1024, dtype=torch.float16)
        order = sorted(range(len(txts)), key=lambda i: len(txts[i]))
        chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
        def work(g):
            tok, model, dv = chosen[1][g]
            with torch.cuda.device(dv) if dv.type == 'cuda' else torch.autocast('cpu', enabled=False):
                for c in tqdm(chunks[g::len(chosen[1])], desc=f'{desc}@{dv}', position=g):
                    out[c] = embed(tok, model, [txts[i] for i in c], dv).half()
        with ThreadPoolExecutor(len(chosen[1])) as ex: list(ex.map(work, range(len(chosen[1]))))
        return out
    from tqdm.auto import tqdm
    ent_unique = embed_unique(texts['entities'], 'entities', 512); rel_emb = embed_unique(texts['relations'], 'relations')
    q_emb = embed_unique(texts['questions'], 'questions', 128)
    torch.save(dict(hash=emb_hash, entities=ent_unique, relations=rel_emb, questions=q_emb, encoder=chosen[0]), EMB_PATH)
    del chosen, encs; gc.collect(); torch.cuda.empty_cache()
ent_emb = ent_unique[torch.tensor([ent_pos[n] for n in node_names])]
assert ent_emb.shape == (N, 1024) and rel_emb.shape == (R, 1024) and q_emb.shape == (len(records), 1024)
assert torch.isfinite(ent_emb.float()).all() and torch.isfinite(q_emb.float()).all()
'''

CELL_LABELS = r'''
# Nhãn của repo: triple nằm trên MỌI đường đi có hướng ngắn nhất topic<->đáp án (BCE). Trên full KG tính bằng BFS (scipy) song song.
import multiprocessing as mp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
_L = {}
def _init_labels():
    key = kg_h * N + kg_t
    rev = np.unique(key[::-1], return_index=True)             # nx.DiGraph giữ triple_id CUỐI của cặp (h,t)
    uk, idx = rev[0], len(kg_h) - 1 - rev[1]
    U, V = uk // N, uk % N
    A = csr_matrix((np.ones(len(U), np.float32), (U, V)), shape=(N, N))
    _L.update(U=U, V=V, idx=idx, A=A, AT=A.T.tocsr())
def _positives(item, max_answers=20, max_pos=20000):
    seeds, answers = item
    U, V, idx = _L['U'], _L['V'], _L['idx']
    fwd = lambda x: dijkstra(_L['A'], directed=True, indices=x, unweighted=True)
    rev = lambda x: dijkstra(_L['AT'], directed=True, indices=x, unweighted=True)
    pos, max_len = [], None
    for q in seeds:
        fq, rq = fwd(q), rev(q)
        for a in answers[:max_answers]:
            Df = fq[a]; fa = fwd(a); Db = fa[q]
            f_ok, b_ok = np.isfinite(Df), np.isfinite(Db)
            if not (f_ok or b_ok): continue
            if f_ok and b_ok:                                  # cả hai chiều: chỉ giữ chiều ngắn hơn (như repo)
                m = min(Df, Db); f_ok, b_ok = Df == m, Db == m
            L = int(Df) if f_ok else int(Db)
            max_len = L if max_len is None else max(max_len, L)
            if L == 0: continue
            if f_ok: pos.append(idx[(fq[U] + 1 + rev(a)[V]) == Df])
            if b_ok: pos.append(idx[(fa[U] + 1 + rq[V]) == Db])
    pos = np.unique(np.concatenate(pos)).astype(np.int32) if pos else np.zeros(0, np.int32)
    if len(pos) > max_pos: pos = np.sort(np.random.default_rng(0).choice(pos, max_pos, replace=False)).astype(np.int32)
    return pos, max_len
LABELS_PATH = OUT/'labels.pt'
label_hash = signature(dict(data=data_hash, rule='all-shortest-paths-v1'))
saved = torch.load(LABELS_PATH, map_location='cpu', weights_only=False) if LABELS_PATH.exists() else None
if saved is not None and saved['hash'] == label_hash:
    labels = saved['labels']; print('Dùng lại nhãn:', LABELS_PATH)
else:
    t0 = time.time(); _init_labels(); items = [(r['seeds'], r['answers']) for r in records]
    if 'fork' in mp.get_all_start_methods() and len(items) > 8:
        with mp.get_context('fork').Pool(os.cpu_count() or 1) as pool: labels = pool.map(_positives, items, chunksize=8)
    else: labels = [_positives(i) for i in items]
    torch.save(dict(hash=label_hash, labels=labels), LABELS_PATH)
    print(f'Nhãn: {len(labels)} câu trong {time.time()-t0:.0f}s')
has_path = [len(labels[i][0]) > 0 for i in train_idx]
print(f'train có đường đi ngắn nhất: {sum(has_path)}/{len(train_idx)} (câu không có đường đi trong KG bị bỏ như repo) | trung vị #triple dương: {int(np.median([len(labels[i][0]) for i in train_idx]))}')
print(f'dev có đường đi: {sum(len(labels[i][0]) > 0 for i in val_idx)}/{len(val_idx)}')
'''

CELL_WORKER = '''
WORKER_PATH = OUT/'sgr_fullkg_worker.py'
WORKER_SOURCE = r\'\'\'
@@WORKER@@
\'\'\'
WORKER_PATH.write_text(WORKER_SOURCE, encoding='utf-8')
metric_keys = ['Hit1', 'Hit5', 'Recall10', 'Recall20', 'MRR'] + [f'{n}@{k}' for k in (50, 100, 200, 400) for n in ('ans_recall', 'shortest_path_triple_recall')]
run_hash = signature(dict(version='sgr_fullkg_v1', repo=REPO_COMMIT, data=data_hash, emb=emb_hash, cfg={k: v for k, v in CFG.items() if k not in ('time_budget_hours', 'checkpoint_every', 'max_epochs')}, labels=label_hash))
BUNDLE_PATH = OUT/'train_bundle.pt'
torch.save(dict(cfg=CFG, out=str(OUT.resolve()), retrieve_dir=str(RETRIEVE_DIR.resolve()), N=N, R=R, h=kg_h, r=kg_r, t=kg_t,
                ent_emb=ent_emb.numpy(), rel_emb=rel_emb.numpy(), q_emb=q_emb.numpy(), records=records, labels=labels,
                names=dict(node=node_names, rel=rel_text), train_idx=train_idx, val_idx=val_idx, test_idx=[], metric_keys=metric_keys,
                run_hash=run_hash), BUNDLE_PATH)
atomic_json(OUT/'run_config.json', dict(cfg=CFG, run_hash=run_hash, repo=REPO_COMMIT, core_files=core_manifest, encoder=GTE_ID,
            adaptations=['full KG per question', 'part-wise first MLP layer (algebraically identical, parity-tested)', 'sampled negatives in training',
                         'scoring of ALL triples in validation', 'dev early stopping rule', 'resume/retry/time budget']))
gc.collect()
for d in range(torch.cuda.device_count()):
    with torch.cuda.device(d): torch.cuda.empty_cache()
print('Worker:', WORKER_PATH, '| bundle:', BUNDLE_PATH, f'({BUNDLE_PATH.stat().st_size/1e6:.0f} MB)')
'''

CELL_TRAIN = r'''
import subprocess, sys, os, time, signal
WORLD_SIZE = max(1, min(2, torch.cuda.device_count())) if USE_TWO_GPUS else 1
# Retry: 2 GPU -> 2 GPU "safe mode" (chunk / negatives nhỏ hơn) -> 1 GPU (0) -> 1 GPU (1). Mỗi lần tiếp tục từ last.pt.
PLANS = [('all GPUs', {}, WORLD_SIZE), ('all GPUs, safe mode', {'POLO_SAFE': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}, WORLD_SIZE),
         ('GPU 0 only, safe mode', {'POLO_SAFE': '1', 'CUDA_VISIBLE_DEVICES': '0', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}, 1),
         ('GPU 1 only, safe mode', {'POLO_SAFE': '1', 'CUDA_VISIBLE_DEVICES': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}, 1)]
if torch.cuda.device_count() < 2: PLANS = PLANS[:2] if torch.cuda.device_count() == 1 else PLANS[:1]
LOG_PATH = OUT/'training.log'
done = False
for attempt, (name, extra_env, world) in enumerate(PLANS, 1):
    command = ([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc_per_node={world}', str(WORKER_PATH), '--bundle', str(BUNDLE_PATH)]
               if world > 1 else [sys.executable, str(WORKER_PATH), '--bundle', str(BUNDLE_PATH)])
    env = dict(os.environ, PYTHONUNBUFFERED='1', **extra_env); env.setdefault('OMP_NUM_THREADS', str(CFG['cpu_threads']))
    print(f'=== attempt {attempt}/{len(PLANS)} ({name}, {world} worker) - tiếp tục từ last.pt nếu có', flush=True)
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, start_new_session=True)
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as log:
            for line in proc.stdout:
                print(line, end='', flush=True); log.write(line); log.flush()
        code_ = proc.wait()
    except KeyboardInterrupt:
        os.killpg(proc.pid, signal.SIGTERM)
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        print('Đã dừng workers. Resume từ last.pt gần nhất.'); raise
    if code_ == 0: done = True; break
    print(f'attempt {attempt} failed (rc={code_}); last.pt: {(OUT/"last.pt").is_file()}; thử lại với kế hoạch tiếp theo', flush=True); time.sleep(30)
if not done: raise RuntimeError(f'Training failed in every plan; xem {LOG_PATH}. Resume: {OUT/"last.pt"}')
print('Output:', OUT)
if (OUT/'runtime_summary.json').exists(): print((OUT/'runtime_summary.json').read_text())
'''

CELL_RESULT = r'''
import pandas as pd
history = json.loads((OUT/'history.json').read_text()) if (OUT/'history.json').exists() else []
if history:
    df = pd.DataFrame(history)
    show = [c for c in ['epoch', 'train_loss', 'val_shortest_path_triple_recall@100', 'val_ans_recall@100', 'val_Hit1', 'val_Hit5', 'val_MRR', 'best', 'bad'] if c in df.columns]
    display(df[show].round(4).tail(15))
for f in ['best.pt', 'last.pt', 'final.pt']:
    print(f, (OUT/f).is_file(), f'{(OUT/f).stat().st_size/1e6:.0f} MB' if (OUT/f).is_file() else '')
'''


def build(ds):
    cfg = dict(
        pharmkg=dict(
            KG='"/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/Pharm_KG.txt"',
            NODE='"/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/node_info (2).pkl"',
            EDGE='"/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/edge_type_dict (2).pkl"',
            TRAIN='"/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/pharmKG_train_QA_with_topic_entity.json"',
            DEV='"/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/pharmKG_dev_with_topic_entity.json"',
            OUT="pharmkg_subgraphrag_fullkg", title="PharmKG"),
        adint=dict(KG="None", NODE="None", EDGE="None", TRAIN="None", DEV="None", OUT="adint_subgraphrag_fullkg", title="ADInt"))[ds]
    worker = open(os.path.join(ROOT, "adapters", "sgr_fullkg_worker.py"), encoding="utf-8").read()
    assert "'''" not in worker
    sub = lambda t: (t.replace("@@KG@@", cfg["KG"]).replace("@@NODE@@", cfg["NODE"]).replace("@@EDGE@@", cfg["EDGE"]).replace("@@TRAIN@@", cfg["TRAIN"])
                     .replace("@@DEV@@", cfg["DEV"]).replace("@@OUT@@", cfg["OUT"]).replace("@@COMMIT@@", REPO_COMMIT).replace("@@CORE@@", json.dumps(CORE_SHA, indent=2)))
    cells = [
        md(f"""
# SubgraphRAG — train trên toàn bộ KG {cfg['title']} (hai GPU)

- Repo chính thức `Graph-COM/SubgraphRAG` pin commit `{REPO_COMMIT}` + kiểm tra SHA các file lõi. Model là **class `Retriever` gốc** (DDE 2+2 vòng, topic PE,
  MLP triple) và encoder văn bản **gte-large-en-v1.5** như bản gốc (embedding đóng băng, tính một lần).
- **Mỗi câu hỏi dùng toàn bộ KG**, không PPR/subgraph, không bỏ câu nào có topic/answer hợp lệ. Câu không có đường đi topic→đáp án trong KG bị bỏ khi train (đúng
  `skip_no_path` của repo).
- Nhãn như repo: triple nằm trên mọi đường đi có hướng ngắn nhất giữa topic và đáp án; loss BCE; Adam lr=1e-3; batch 1 (`GLOBAL_BATCH`).
- Thích nghi cho full KG (~10^6 triple/câu): lớp đầu của MLP tính theo từng phần `Wq q + Wh h_e[h] + Wr r + Wt h_e[t] + b` (tương đương đại số, có kiểm tra
  parity với `Retriever.forward` gốc khi khởi động); train dùng mọi triple dương + triple âm lấy mẫu (nửa ngẫu nhiên, nửa kề topic); validation chấm **toàn bộ** triple.
- **Dev**: nếu có file dev thì dùng làm validation (và loại các câu train trùng dev); nếu không thì tách 10% train theo phân phối (loại node đáp án, số đáp án).
- **Early stopping**: đánh giá dev mỗi 2 epoch (`triple_recall@100`, metric validation của repo); dừng khi thấp hơn mức tốt nhất quá 0,02 liên tiếp 10 lần đánh giá.
- **Hai GPU**: embedding gte chia 2 GPU; validation chia câu hỏi cho 2 GPU; train với `GLOBAL_BATCH>=2` chia query cho 2 GPU (batch 1 của repo chỉ dùng 1 GPU để tính, GPU còn lại
  tham gia validation). **Retry**: lỗi (OOM/NCCL/…) tự thử lại: 2 GPU → 2 GPU tiết kiệm bộ nhớ → 1 GPU, luôn tiếp tục từ `last.pt` (weights, Adam, RNG, vị trí trong epoch).
- Giới hạn thời gian 11 giờ: lưu `last.pt` rồi dừng; chạy tiếp ở phiên sau bằng `RESUME_TRAINING=True` + `PREVIOUS_OUTPUT_DIR`.
- Chỉ train. Notebook này không đọc tập test.
"""),
        code(CELL_DEPS), md("## Đường dẫn và cấu hình"), code(sub(CELL_CONFIG)),
        md("## Repo chính thức + pin commit + kiểm tra source"), code(sub(CELL_REPO)),
        md("## Dữ liệu: KG đầy đủ, dev, audit"), code(CELL_DATA),
        md("## Embedding gte-large-en-v1.5 (encoder gốc) trên các GPU"), code(CELL_EMB),
        md("## Nhãn đường đi ngắn nhất (full KG)"), code(CELL_LABELS),
        md("## Worker (torchrun) + bundle"), code(CELL_WORKER.replace("@@WORKER@@", worker)),
        md("## Train / validation / checkpoint (có retry)"), code(CELL_TRAIN),
        md("## Kết quả"), code(CELL_RESULT),
    ]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}}
    path = os.path.join(ROOT, "notebooks", f"subgraphrag-fullkg-train-{ds}.ipynb")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path, f"({os.path.getsize(path)/1024:.0f} KB)")


if __name__ == "__main__":
    build("pharmkg")
    build("adint")
