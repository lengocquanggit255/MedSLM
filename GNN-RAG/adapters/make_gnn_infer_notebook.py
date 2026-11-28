"""Builds notebooks/gnnrag-fullkg-infer.ipynb : inference for the whole-KG GNN-RAG (ReaRev + SBERT) trained by the user's
notebook `gnn-rag-pharmkg (2).ipynb`.  The adapter code (install_fast_adapters, f1/hits) is extracted VERBATIM from that
notebook so inference runs the same fast full-KG ReaRev as training.

    python adapters/make_gnn_infer_notebook.py [--train-notebook "<path to gnn-rag-pharmkg (2).ipynb>"]
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TRAIN_NB = os.path.join(ROOT, "notebooks", "gnn-rag-fullkg-train.ipynb")


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


def extract_helpers(train_nb):
    """Everything in the user's worker source before its `import argparse,...` block (adapters + f1/hits)."""
    nb = json.load(open(train_nb, encoding="utf-8"))
    src = next(''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "WORKER_SOURCE=r'''" in ''.join(c["source"]))
    body = src.split("WORKER_SOURCE=r'''", 1)[1]
    helpers = body.split("import argparse,os,sys,json,time,random,math,gc,copy", 1)[0]
    assert "def install_fast_adapters" in helpers and "def _f1_hits_vec" in helpers and "def set_rearev_device" in helpers
    return helpers.strip("\n") + "\n"


CELL_DEPS = r'''
import importlib.util, importlib.metadata, subprocess, sys
assert importlib.util.find_spec('torch'), 'Kaggle cần có PyTorch; chọn image Python/GPU tiêu chuẩn.'
needed = {'transformers': 'transformers>=4.44,<5', 'sentencepiece': 'sentencepiece',
          'google.protobuf': 'protobuf', 'scipy': 'scipy', 'tqdm': 'tqdm', 'safetensors': 'safetensors'}
def module_available(name):
    try: return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError): return False
missing = [spec for name, spec in needed.items() if not module_available(name)]
if importlib.util.find_spec('transformers'):
    version = tuple(int(v) for v in importlib.metadata.version('transformers').split('.')[:2])
    if not (version >= (4, 44) and version < (5, 0)):
        missing.append(needed['transformers'])
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
import torch
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
'''

CELL_CONFIG = r'''
from pathlib import Path
# ---- dữ liệu: PHẢI là đúng các file đã dùng khi train (cùng KG / node_info / edge_type) ----
KG_PATH = "/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/Pharm_KG.txt"          # ADInt: '/kaggle/input/.../ADint_KG.txt'
NODE_INFO_PATH = "/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/node_info (2).pkl"
EDGE_TYPE_PATH = "/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/edge_type_dict (2).pkl"
TEST_PATH = "/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/pharmKG_test_QA_with_topic_entity.json"   # file test (bắt buộc)
DEV_PATH = "/kaggle/input/datasets/lucas12334f/pharmkg-dataset-test/pharmKG_dev_with_topic_entity.json"        # None -> không chạy dev
# ---- checkpoint của notebook train (gắn output của lần train làm Input) ----
CHECKPOINT_PATH = "/kaggle/input/<previous-output>/pharmkg_gnnrag_native_logic_2t4/best_h1.pt"   # hoặc best_f1.pt / final.pt
SBERT_MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2'
TOPIC_ALIAS_PATH = None        # như lúc train (nếu có)
USE_TWO_GPUS = True            # chia câu hỏi cho 2 GPU
TOP_K_TRACE = 500              # số node xếp hạng đầu lưu vào trace mỗi câu
CPU_THREADS_PER_WORKER = 2
OUTPUT_DIR = '/kaggle/working/pharmkg_gnnrag_infer'
REPO_COMMIT = '28d31bc0db3d54f0930e6125f1c98b5b1ace1ba4'
REPO_URL = 'https://github.com/cmavro/GNN-RAG.git'
REPO_INPUT_PATH = None         # Internet OFF: Input repo đầy đủ có .git đúng commit
OUT = Path(OUTPUT_DIR); OUT.mkdir(parents=True, exist_ok=True)
'''

CELL_REPO = r'''
import sys, os, json, subprocess, hashlib, shutil
REPO_DIR = Path('/kaggle/working/GNN-RAG-original')
if not REPO_DIR.exists():
    if REPO_INPUT_PATH: shutil.copytree(REPO_INPUT_PATH, REPO_DIR)
    else: subprocess.check_call(['git', 'clone', REPO_URL, str(REPO_DIR)])
if (REPO_DIR/'.git').exists():
    subprocess.check_call(['git', '-C', str(REPO_DIR), 'checkout', '--detach', REPO_COMMIT])
    actual_commit = subprocess.check_output(['git', '-C', str(REPO_DIR), 'rev-parse', 'HEAD'], text=True).strip()
else:
    actual_commit = (REPO_DIR/'revision.txt').read_text().strip()
assert actual_commit == REPO_COMMIT
GNN_DIR = REPO_DIR/'gnn'
CORE_FILES = ['models/ReaRev/rearev.py', 'models/base_model.py', 'modules/kg_reasoning/reasongnn.py',
              'modules/kg_reasoning/base_gnn.py', 'modules/layer_init.py', 'modules/query_update.py',
              'modules/question_encoding/base_encoder.py']
sha = lambda b: hashlib.sha256(b).hexdigest()
core_manifest = {p: sha((GNN_DIR/p).read_bytes()) for p in CORE_FILES}
EXPECTED_CORE_SHA = {
  "models/ReaRev/rearev.py": "7a3bdc0f2d7ac4080dbdfe024bfaf15869902268093658dc3095e30ee579e0ff",
  "models/base_model.py": "054bc37828d7ee7596606dfa113562835327ba327818032abc2fe8ed4e963d8f",
  "modules/kg_reasoning/reasongnn.py": "39e504756deada2422830f8a91d10f79edbbecbcbab3e948d8808446d7d36e7e",
  "modules/kg_reasoning/base_gnn.py": "f918e20c7ed969552d2e93d050985111a543471fe0c0c4a7beb81546364b4d5a",
  "modules/layer_init.py": "b86ab4bb898c25c623db18ecb9c1da912d61ca510cfee1825760b4819efc6c9c",
  "modules/query_update.py": "80c08362b5f192a6f2530d2a8d288d874914dacaa896fd41538a4dbd61f5d69e",
  "modules/question_encoding/base_encoder.py": "ba0ea02cd6125bd2c1edb8436d6ff8ca7d4505f001b50343c990dffc44e07b1f"}
assert core_manifest == EXPECTED_CORE_SHA, 'Repo core không khớp source chính thức ở commit đã pin.'
# như lúc train: chỉ bỏ biến TRANSFORMERS_CACHE trỏ thư mục cá nhân của tác giả
encoder_path = GNN_DIR/'modules/question_encoding/bert_encoder.py'
before = encoder_path.read_text()
assert "elif model == 'sbert':" in before and "'sentence-transformers/all-MiniLM-L6-v2'" in before
encoder_path.write_text(before.replace("os.environ['TRANSFORMERS_CACHE'] = '/export/scratch/costas/home/mavro016/.cache'",
                                       "# HF cache is controlled by the notebook."))
sys.path.insert(0, str(GNN_DIR))
os.environ.setdefault('HF_HOME', '/tmp/gnnrag_hf_cache')
from models.ReaRev.rearev import ReaRev
print('Original ReaRev:', ReaRev.__module__, '| commit:', actual_commit)
'''

CELL_DATA = r'''
import os, json, pickle, random, re, unicodedata, time, math, gc
from collections import defaultdict
import numpy as np

def atomic_json(path, value):
    path = Path(path); temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8'); os.replace(temp, path)

class BasicUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'Không hỗ trợ object {module}.{name}; cần dict/list/int/string.')
def read_basic_pickle(path):
    with open(path, 'rb') as f: return BasicUnpickler(f).load()

def read_records(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    try: value = json.loads(text)
    except json.JSONDecodeError:
        value = []
        for line_no, line in enumerate(text.splitlines(), 1):
            if not line.strip(): continue
            try: value.append(json.loads(line))
            except json.JSONDecodeError as e: raise ValueError(f'{path}: dòng {line_no}: {e}') from e
    if isinstance(value, dict):
        if 'question' in value or 'context' in value: value = [value]
        else: value = next((value[k] for k in ['data', 'records', 'questions'] if k in value), None)
    if not isinstance(value, list) or any(not isinstance(r, dict) for r in value):
        raise ValueError(f'{path}: cần JSON list hoặc JSONL các object.')
    return value

def norm_name(text):
    return ' '.join(re.sub(r'[^\w]+', ' ', unicodedata.normalize('NFKC', str(text)).casefold()).split())

# --- đồ thị: ĐÚNG như lúc train (không loại trùng, id local = thứ tự id global đã sắp xếp) ---
node_info = {int(k): v for k, v in read_basic_pickle(NODE_INFO_PATH).items()}
rel_names = {int(k): str(v) for k, v in read_basic_pickle(EDGE_TYPE_PATH).items()}
triples = np.loadtxt(KG_PATH, dtype=np.int64, ndmin=2)
assert triples.shape[1] == 3 and triples.shape[0] > 0
global_ids = np.array(sorted(set(node_info) | set(triples[:, 0]) | set(triples[:, 2])), dtype=np.int64)
id_to_local = {int(g): i for i, g in enumerate(global_ids)}
N, E = len(global_ids), len(triples)
assert set(global_ids.tolist()) <= set(node_info), 'KG có node thiếu metadata.'
relation_ids = sorted(set(triples[:, 1].tolist()))
assert set(relation_ids) <= set(rel_names), 'KG có relation thiếu tên.'
rid_to_local = {r: i for i, r in enumerate(relation_ids)}
src_np = np.searchsorted(global_ids, triples[:, 0]).astype(np.int64)
dst_np = np.searchsorted(global_ids, triples[:, 2]).astype(np.int64)
rel_np = np.array([rid_to_local[int(r)] for r in triples[:, 1]], dtype=np.int64)
node_names = [str(node_info[int(g)].get('name', g)) for g in global_ids]

name_index = defaultdict(set)
for gid, meta in node_info.items():
    if meta.get('name'): name_index[norm_name(meta['name'])].add(gid)
raw_splits = {'test': read_records(TEST_PATH)}
if DEV_PATH: raw_splits['dev'] = read_records(DEV_PATH)
for raw in raw_splits.values():
    for record in raw:
        topic = record.get('topic_entity')
        if isinstance(topic, dict) and topic.get('topic_id') is not None and topic.get('topic_name'):
            gid = int(topic['topic_id'])
            if gid in id_to_local: name_index[norm_name(topic['topic_name'])].add(gid)
if TOPIC_ALIAS_PATH:
    for name, gid in json.loads(Path(TOPIC_ALIAS_PATH).read_text()).items():
        name_index[norm_name(name)].add(int(gid))

def resolve_topics(topic):
    items = topic if isinstance(topic, list) else [topic]
    result = set()
    for item in items:
        if isinstance(item, dict) and item.get('topic_id') is not None: gids = {int(item['topic_id'])}
        elif isinstance(item, (int, np.integer)): gids = {int(item)}
        elif isinstance(item, str):
            gids = name_index.get(norm_name(item), set())
            if len(gids) != 1: raise ValueError(f'topic tên không khớp duy nhất: {item!r}')
        elif isinstance(item, dict) and item.get('topic_name'):
            gids = name_index.get(norm_name(item['topic_name']), set())
            if len(gids) != 1: raise ValueError(f'topic_name không khớp duy nhất: {item["topic_name"]!r}')
        else: raise ValueError(f'topic_entity không hợp lệ: {item!r}')
        if any(g not in id_to_local for g in gids): raise ValueError('topic ID ngoài KG')
        result.update(id_to_local[g] for g in gids)
    if not result: raise ValueError('topic rỗng')
    return sorted(result)

def parse_answers(value):
    if not isinstance(value, dict) or not value: raise ValueError('answer cần dict {node_id: name}')
    gids = [int(k) for k in value]
    if any(g not in id_to_local for g in gids): raise ValueError('answer ID ngoài KG')
    return sorted({id_to_local[g] for g in gids})

records, split_index, skipped_all = [], {}, {}
for split, raw in raw_splits.items():
    clean, bad = [], []
    for i, r in enumerate(raw):
        try:
            q = str(r.get('question', '')).strip()
            if not q: raise ValueError('question rỗng')
            clean.append(dict(qid=f'{split}::{r.get("question_id", i)}', question=q, seeds=resolve_topics(r.get('topic_entity')),
                              answers=parse_answers(r.get('answer'))))
        except (ValueError, TypeError, KeyError, OverflowError) as ex:
            bad.append(dict(row=i, qid=str(r.get('question_id', i)), reason=str(ex)))
    split_index[split] = list(range(len(records), len(records) + len(clean))); records.extend(clean); skipped_all[split] = bad
    print(f'{split}: {len(clean)}/{len(raw)} câu hợp lệ; bỏ {len(bad)} (full KG, không lọc triple)')
atomic_json(OUT/'skipped_queries.json', skipped_all)
assert split_index['test'], 'Không có câu test hợp lệ.'
'''

CELL_MODEL = r'''
import argparse
ck = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
state_key = 'model_state_dict' if 'model_state_dict' in ck else 'model'
assert state_key in ck and 'model_spec' in ck and 'args' in ck, 'Cần best_h1.pt / best_f1.pt / final.pt do notebook train tạo ra.'
spec, ck_args, ck_audit = ck['model_spec'], ck['args'], ck.get('audit', {})
print('Checkpoint:', CHECKPOINT_PATH, '| epoch', ck.get('epoch'), '| val_h1', ck.get('val_h1'), '| spec', {k: spec[k] for k in ('encoder', 'num_relation', 'relation_text_style', 'max_rel_words')})
assert spec['lm'] == 'sbert' and spec['encoder'] == SBERT_MODEL_ID
if ck_audit:
    assert ck_audit.get('n_nodes') == N and ck_audit.get('original_triples') == E, \
        f"KG khác lúc train: checkpoint N={ck_audit.get('n_nodes')} E={ck_audit.get('original_triples')} vs hiện tại N={N} E={E}"
USE_SELF_LOOP = bool(spec['use_self_loop'])
RELATION_TEXT_STYLE = spec['relation_text_style']

from transformers import AutoTokenizer, AutoConfig
tokenizer = AutoTokenizer.from_pretrained(SBERT_MODEL_ID)
encoder_config = AutoConfig.from_pretrained(SBERT_MODEL_ID)
assert encoder_config.hidden_size == 384

def repo_query_length(rows):
    return max(len(row['question'].split(' ')) for row in rows) + 2   # luật loader gốc, tính riêng từng tập

def repo_relation_words(name, style):
    name = str(name)
    if style == 'plain': return name.split('_')
    if style == 'freebase':
        fields = name.strip().split('.')
        try: return fields[-2].split('_') + fields[-1].split('_')
        except IndexError: return ['UNK']
    raise ValueError(style)

q_tokens = [None] * len(records); query_lengths = {}
for split, indices in split_index.items():
    length = repo_query_length([records[i] for i in indices]); query_lengths[split] = length
    if length > encoder_config.max_position_embeddings:
        raise ValueError(f'{split}: query length={length} vượt số position của MiniLM.')
    enc = tokenizer([records[i]['question'] for i in indices], padding='max_length', truncation=True, max_length=length,
                    return_tensors='np')['input_ids'].astype(np.int64)
    for j, i in enumerate(indices): q_tokens[i] = enc[j].copy()

R_base = len(relation_ids); R = R_base + int(USE_SELF_LOOP)
assert R == spec['num_relation'], f"số relation {R} != checkpoint {spec['num_relation']}"
rel_words = [repo_relation_words(rel_names[r], RELATION_TEXT_STYLE) for r in relation_ids]

def encode_relation_tables(tokenizer, rel_words, num_relation, max_positions):
    forward_ids, inverse_ids = [], []
    for words in rel_words:
        for rows, text in [(forward_ids, ' '.join(words)), (inverse_ids, ' '.join(words[::-1]))]:
            rows.append(list(tokenizer.encode_plus(text=text, add_special_tokens=True, truncation=False, return_attention_mask=False)['input_ids']))
    length = max(len(ids) for ids in forward_ids + inverse_ids)
    if length > max_positions: raise ValueError('Relation token length vượt position MiniLM.')
    if tokenizer.padding_side != 'right': raise ValueError('MiniLM relation adapter cần right padding')
    pad = int(tokenizer.pad_token_id); tables = []
    for rows in [forward_ids, inverse_ids]:
        table = np.full((num_relation + 1, length), pad, dtype=np.int64)
        for i, ids in enumerate(rows): table[i, :len(ids)] = np.asarray(ids, dtype=np.int64)
        tables.append(table)
    return tables[0], tables[1], length

rel_tokens, rel_tokens_inv, max_rel_words = encode_relation_tables(tokenizer, rel_words, R, encoder_config.max_position_embeddings)
assert max_rel_words == spec['max_rel_words'], f"độ dài token relation {max_rel_words} != lúc train {spec['max_rel_words']}"
print('Query lengths:', query_lengths, '| relation length:', max_rel_words, '| relations incl self-loop:', R)

# --- topology full KG: giống hệt lúc train ---
loop_nodes = np.arange(N, dtype=np.int64)
graph_h = np.concatenate([src_np, loop_nodes]) if USE_SELF_LOOP else src_np
graph_t = np.concatenate([dst_np, loop_nodes]) if USE_SELF_LOOP else dst_np
graph_r = np.concatenate([rel_np, np.full(N, R_base, dtype=np.int64)]) if USE_SELF_LOOP else rel_np
MODEL_EDGES = len(graph_h)
head_degree = np.bincount(graph_h, minlength=N)
weight_list = (1.0 / np.maximum(head_degree[graph_h], 1)).astype(np.float32)
_, head_rel_inverse, head_rel_count = np.unique(graph_h * R + graph_r, return_inverse=True, return_counts=True)
weight_rel_list = (1.0 / head_rel_count[head_rel_inverse]).astype(np.float32)
SHARED_FULL_EDGES = (graph_h, graph_r, graph_t, np.zeros(MODEL_EDGES, dtype=np.int64), np.arange(MODEL_EDGES, dtype=np.int64), weight_list, weight_rel_list)
del head_rel_inverse, head_rel_count
print('Full KG per query:', N, 'nodes,', MODEL_EDGES, 'edges (incl. self-loops)')
'''

CELL_WORKER = '''
WORKER_PATH = OUT/'gnnrag_infer_worker.py'
WORKER_SOURCE = r\'\'\'
@@WORKER@@
\'\'\'
WORKER_PATH.write_text(WORKER_SOURCE, encoding='utf-8')
BUNDLE_PATH = OUT/'infer_bundle.pt'
bundle = dict(out=str(OUT.resolve()), gnn_dir=str(GNN_DIR.resolve()), checkpoint=str(CHECKPOINT_PATH), N=N, E=MODEL_EDGES, R=R,
              full_edges=SHARED_FULL_EDGES, args=ck_args, pad_id=int(tokenizer.pad_token_id), records=records, q_tokens=q_tokens,
              rel_tokens=rel_tokens, rel_tokens_inv=rel_tokens_inv, names=node_names, top_k=TOP_K_TRACE,
              splits=split_index, cpu_threads=CPU_THREADS_PER_WORKER)
torch.save(bundle, BUNDLE_PATH)
del bundle, ck
gc.collect()
print('Worker:', WORKER_PATH)
'''

CELL_RUN = r'''
import subprocess, sys, os, time
WORLD_SIZE = max(1, min(2, torch.cuda.device_count())) if USE_TWO_GPUS else 1
# Retry: 2 GPU -> 1 GPU (GPU 0) -> 1 GPU (GPU 1). Inference has no state, so a retry simply starts over.
PLANS = [('all GPUs', {}, WORLD_SIZE), ('GPU 0 only', {'CUDA_VISIBLE_DEVICES': '0'}, 1), ('GPU 1 only', {'CUDA_VISIBLE_DEVICES': '1'}, 1)]
LOG_PATH = OUT/'inference.log'
for attempt, (name, extra_env, world) in enumerate(PLANS if torch.cuda.device_count() > 1 else PLANS[:2], 1):
    command = ([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc_per_node={world}', str(WORKER_PATH), '--bundle', str(BUNDLE_PATH)]
               if world > 1 else [sys.executable, str(WORKER_PATH), '--bundle', str(BUNDLE_PATH)])
    env = dict(os.environ, PYTHONUNBUFFERED='1', **extra_env); env.setdefault('OMP_NUM_THREADS', str(CPU_THREADS_PER_WORKER))
    print(f'=== attempt {attempt} ({name}, {world} worker)', flush=True)
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, start_new_session=True)
    with open(LOG_PATH, 'a', encoding='utf-8') as log:
        for line in proc.stdout:
            print(line, end='', flush=True); log.write(line); log.flush()
    if proc.wait() == 0: break
    print(f'attempt {attempt} failed (rc={proc.returncode}); retrying with the next plan', flush=True); time.sleep(20)
else:
    raise RuntimeError(f'Inference failed in every plan; see {LOG_PATH}')
'''

CELL_RESULT = r'''
import pandas as pd
rows = {}
for split in split_index:
    f = OUT/f'{split}_metrics.json'
    if f.exists(): rows[split] = json.loads(f.read_text())
cols = ['Hit1', 'Hit5', 'Recall10', 'Recall20', 'MRR', 'F1', 'EM', 'Hit1_repo', 'n']
df = pd.DataFrame({k: {c: v.get(c) for c in cols} for k, v in rows.items()}).T
display(df.round(4)); df.to_csv(OUT/'metrics_summary.csv')
for split in split_index:
    f = OUT/f'trace_{split}.jsonl'
    if f.exists(): print(f.name, sum(1 for _ in open(f, encoding='utf-8')), 'câu')
print('Output:', OUT)
'''


def build(train_nb, out_path):
    helpers = extract_helpers(train_nb)
    worker = open(os.path.join(ROOT, "adapters", "gnn_fullkg_infer_worker.py"), encoding="utf-8").read()
    assert "#@@HELPERS@@" in worker
    worker_src = worker.replace("#@@HELPERS@@", helpers)
    assert "'''" not in worker_src, "worker source must not contain triple single quotes"
    cells = [
        md("""
# GNN-RAG / ReaRev (SBERT) — inference full KG trên hai GPU

Chạy inference cho model train bởi notebook `gnn-rag-pharmkg (2)`: **cùng repo pin commit, cùng adapter full-KG (trích nguyên văn
từ notebook train), cùng tokenization/relation tables, cùng topology (kể cả self-loop)**. Không đọc/ghi lại checkpoint.

- Đầu vào: file test (bắt buộc) + dev (tùy chọn), KG/node_info/edge_type **giống lúc train**, checkpoint `best_h1.pt` / `best_f1.pt` / `final.pt`
  (gắn output của lần train làm Input). Notebook kiểm tra số node/triple/relation, độ dài token relation và encoder khớp checkpoint.
- Mỗi câu hỏi chạy trên **toàn bộ KG**, `model.eval()` (không dropout), relation features tính bằng `encode_rel_texts` gốc với weights của checkpoint.
- Hai GPU chia câu hỏi; lỗi thì tự thử lại với 1 GPU.
- Chỉ số: Hit@1/5, Recall@10/20, MRR (xếp hạng toàn bộ node trừ topic, so sánh được với các baseline khác), F1/EM và Hit@1 theo đúng
  quy tắc `f1_and_hits` của repo (ứng viên có prob ≥ (1-eps)/N).
- **Trace** mỗi câu (`trace_<split>.jsonl`): topic, gold (id, tên, rank, prob), `TOP_K_TRACE` node đầu kèm xác suất, tập trả ra gốc
  `retrieved_cutoff` (cộng dồn prob > eps), số ứng viên, hit/f1/em — để phân tích lỗi và tự tính metric khác.
"""),
        code(CELL_DEPS), md("## Đường dẫn và cấu hình"), code(CELL_CONFIG),
        md("## Repo chính thức + pin commit + kiểm tra source"), code(CELL_REPO),
        md("## Đọc KG và câu hỏi (cùng quy tắc lúc train)"), code(CELL_DATA),
        md("## Checkpoint, tokenization, relation tables, topology"), code(CELL_MODEL),
        md("## Worker inference (adapter trích từ notebook train)"), code(CELL_WORKER.replace("@@WORKER@@", worker_src)),
        md("## Chạy inference"), code(CELL_RUN),
        md("## Kết quả"), code(CELL_RESULT),
    ]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(nb, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", out_path, f"({os.path.getsize(out_path)/1024:.0f} KB)")
    return worker_src


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-notebook", default=DEFAULT_TRAIN_NB)
    a = ap.parse_args()
    build(a.train_notebook, os.path.join(ROOT, "notebooks", "gnnrag-fullkg-infer.ipynb"))
