"""Generates the Kaggle notebooks notebooks/kgrag-<dataset>.ipynb (run: python adapters/make_notebooks.py)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


def build(ds, title, kg_file):
    cells = [
        md(f"""
# SubgraphRAG + GNN-RAG (code gốc) trên toàn bộ KG {title}

Không dùng subgraph: mỗi câu hỏi chạy trên **toàn bộ KG**, không bỏ câu nào. Model embedding giữ nguyên của hai repo
(SubgraphRAG: `gte-large-en-v1.5`; GNN-RAG/ReaRev: `sbert` = `all-MiniLM-L6-v2`).
Chạy **tuần tự** (SubgraphRAG xong rồi mới tới GNN-RAG), mỗi bước dùng **cả 2 GPU**; bước nào lỗi (OOM, NCCL, ...) sẽ
**tự retry**: lần 2 vẫn 2 GPU nhưng ở chế độ tiết kiệm bộ nhớ, lần 3-4 lùi về 1 GPU; huấn luyện luôn **tiếp tục từ
checkpoint cuối** nên không mất tiến độ.

**Cần gắn 2 input**: (1) dataset chứa code (`kgrag-code`), (2) dataset dữ liệu {title} (có `{kg_file}` và các file
`*_with_topic_entity.json`). Bật Internet + GPU T4 x2.
"""),
        code(f"""
import os, sys, glob, shutil, subprocess, time, json
T0 = time.time()
DS = "{ds}"
KG_FILE = "{kg_file}"
SESSION_HOURS = 12.0          # Kaggle session limit
SGR_TRAIN_HOURS = 2.5         # time budget of SubgraphRAG training (early stopping usually ends it sooner)

def walk(root="/kaggle/input", depth=5):
    root = root.rstrip("/")
    for dp, dn, fn in os.walk(root):
        if dp[len(root):].count("/") >= depth:
            dn[:] = []
        yield dp, dn, fn

CODE = next(dp for dp, dn, fn in walk() if "adapters" in dn and "repos" in dn)   # dataset root = Baseline_KGRAG contents
DATA = next(dp for dp, dn, fn in walk() if KG_FILE.lower() in [f.lower() for f in fn])
WORK = "/kaggle/working/Baseline_KGRAG"
print("code:", CODE, "| data:", DATA)
shutil.copytree(CODE, WORK, dirs_exist_ok=True, symlinks=True,
                ignore=shutil.ignore_patterns("runs", "__pycache__", "_reimpl_old", "data_files", "kg_data", "checkpoint", ".git", "results"))
os.makedirs("/kaggle/working/logs", exist_ok=True)
os.environ.update(PYTHONIOENCODING="utf-8", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
"""),
        code("""
# no transformers pin: old pins have no wheels for Kaggle's Python 3.13 and made the whole pip command fail silently
!pip install -q einops 2>&1 | tail -3
!python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
!nvidia-smi -L
N_GPU = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.startswith("GPU")])
print("GPUs:", N_GPU, "| CPUs:", os.cpu_count())
"""),
        md("""
## Chạy một bước có retry
Kế hoạch thử lại (mỗi lần chạy bằng một tiến trình mới, nên GPU được giải phóng hoàn toàn):
1. tất cả GPU, cấu hình bình thường;
2. tất cả GPU, **chế độ tiết kiệm** (`POLO_SAFE=1`: chunk / micro-batch nhỏ hơn, `expandable_segments`);
3. chỉ GPU 0, tiết kiệm;
4. chỉ GPU 1, tiết kiệm (phòng khi GPU 0 hỏng).
Các bước huấn luyện tiếp tục từ checkpoint cuối của lần trước.
"""),
        code("""
PLANS = [
    ("2 GPU", {}),
    ("2 GPU, safe mode", {"POLO_SAFE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
    ("GPU 0 only, safe mode", {"POLO_SAFE": "1", "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
    ("GPU 1 only, safe mode", {"POLO_SAFE": "1", "CUDA_VISIBLE_DEVICES": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
]
if N_GPU < 2:
    PLANS = [PLANS[0], PLANS[1]]

def tail(path, n=6):
    try:
        t = open(path, errors="ignore").read().replace("\\r", "\\n")
        return [l[:200] for l in t.splitlines() if l.strip() and "it/s]" not in l and "s/it]" not in l][-n:]
    except OSError:
        return []

def run_step(step, extra=(), hours=None, every=120):
    log = f"/kaggle/working/logs/{DS}_{step}.log"
    for attempt, (name, plan) in enumerate(PLANS, 1):
        env = dict(os.environ, **plan)
        if hours is not None:
            env["POLO_MAX_HOURS"] = str(max(hours, 0.05))
        print(f"=== {step}: attempt {attempt}/{len(PLANS)} ({name})  elapsed {(time.time()-T0)/3600:.2f} h", flush=True)
        with open(log, "a") as lf:
            lf.write(f"\\n===== attempt {attempt} ({name}) =====\\n")
            p = subprocess.Popen([sys.executable, f"{WORK}/adapters/run.py", DS, step, *extra], env=env,
                                 stdout=lf, stderr=subprocess.STDOUT, cwd=WORK)
            while p.poll() is None:
                time.sleep(every)
                print(f"[{step}] running | " + (tail(log, 1) or [''])[0], flush=True)
        if p.returncode == 0:
            print(f"=== {step}: done ({name})", flush=True)
            return
        print(f"=== {step}: FAILED rc={p.returncode} ({name}); last log lines:\\n  " + "\\n  ".join(tail(log, 12)), flush=True)
        time.sleep(30)
    raise RuntimeError(f"{step} failed in every retry plan - see {log}")
"""),
        md("## 1. Chuẩn bị dữ liệu: KG đầy đủ + câu hỏi (CPU)"),
        code("""
run_step("prepare", ["--data_dir", DATA], every=30)
print("\\n".join(tail(f"/kaggle/working/logs/{DS}_prepare.log", 8)))
"""),
        md("## 2. SubgraphRAG: embedding gte-large (cả 2 GPU) → train → infer"),
        code("""
run_step("sgr_emb")
run_step("sgr_train", hours=SGR_TRAIN_HOURS)
run_step("sgr_infer")
print("\\n".join(tail(f"/kaggle/working/logs/{DS}_sgr_infer.log", 4)))
shutil.copytree(f"{WORK}/{DS}/results", f"/kaggle/working/results_{DS}", dirs_exist_ok=True)   # keep these safe
shutil.copytree(f"{WORK}/repos/SubgraphRAG/retrieve/kg_{DS}", f"/kaggle/working/checkpoints_{DS}/subgraphrag", dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("results"))
print(sorted(os.listdir(f"/kaggle/working/checkpoints_{DS}/subgraphrag")))
"""),
        md("## 3. GNN-RAG (ReaRev + sbert): train (data-parallel 2 GPU, batch 8) → infer"),
        code("""
gnn_hours = SESSION_HOURS - (time.time() - T0) / 3600 - 1.0    # keep ~1 h for inference + saving
print(f"GNN-RAG training budget: {gnn_hours:.2f} h")
try:
    run_step("gnn_train", hours=gnn_hours)
finally:   # keep the checkpoints even if training failed
    ck = f"{WORK}/repos/GNN-RAG/gnn/checkpoint/{DS}"
    if os.path.isdir(ck):
        shutil.copytree(ck, f"/kaggle/working/checkpoints_{DS}/gnnrag", dirs_exist_ok=True)
run_step("gnn_infer")
shutil.copytree(f"{WORK}/{DS}/results", f"/kaggle/working/results_{DS}", dirs_exist_ok=True)
print(sorted(os.listdir(f"/kaggle/working/checkpoints_{DS}/gnnrag")))
"""),
        md("## 4. Kết quả"),
        code("""
import pandas as pd
R = f"{WORK}/{DS}/results"
sg = json.load(open(f"{R}/subgraphrag/entity_metrics.json"))
gn = json.load(open(f"{R}/gnnrag/{DS}-rearev-sbert_test_metrics.json"))
cols = ["Hit1", "Hit5", "Recall10", "Recall20", "MRR"]
df = pd.DataFrame({"SubgraphRAG (entity rank by triple score, whole KG)": {c: sg[c] for c in cols},
                   "GNN-RAG (ReaRev+sbert, whole KG)": {c: gn[c] for c in cols}}).T
display(df.round(4))
print({k: round(v, 4) for k, v in sg.items() if k.startswith(("ans_recall", "shortest"))})   # original SubgraphRAG metrics
df.to_csv(f"/kaggle/working/{DS}_kgrag_results.csv")
# traces: per question gold, topic, ranked node set with scores (+ triples / relations) for error analysis
for f in sorted(glob.glob(f"{R}/*/*trace*.jsonl")):
    n = sum(1 for _ in open(f, encoding="utf-8")); print(os.path.relpath(f, R), n, "questions")
shutil.copytree(R, f"/kaggle/working/results_{DS}", dirs_exist_ok=True)
"""),
    ]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    path = os.path.join(ROOT, "notebooks", f"kgrag-{ds}.ipynb")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    build("adint", "ADInt", "ADint_KG.txt")
    build("pharmkg", "PharmKG", "Pharm_KG.txt")
