"""Runs SubgraphRAG / GNN-RAG on the WHOLE KG of ADInt or PharmKG (no PPR subgraph).

    python adapters/run.py <adint|pharmkg> <prepare|sgr_emb|sgr_train|sgr_infer|gnn_train|gnn_infer> [extra args]

Environment knobs (set by the notebook's retry logic):
    POLO_SAFE=1            smaller chunks / micro-batches after a failed attempt
    POLO_MAX_HOURS=<h>     wall-clock budget of a training step (training stops gracefully, then inference runs)
    POLO_RANDOM_EMB=1      local smoke tests only (random embeddings instead of gte-large)
Training steps resume automatically from their last checkpoint, so a retried step continues where it stopped.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SGR = os.path.join(ROOT, "repos", "SubgraphRAG", "retrieve")
GNN = os.path.join(ROOT, "repos", "GNN-RAG", "gnn")
PY = sys.executable
# GNN-RAG memory per GPU: ReaRev keeps ~1.2M (ADInt) / 0.5M (PharmKG) facts per question in memory, so only a few
# questions go through the network at once; gradients are accumulated up to the original batch size of 8.
GNN_MICRO = {"adint": 1, "pharmkg": 2}


def sh(cmd, cwd, env=None):
    print("\n$", " ".join(cmd), f"   (cwd={cwd})", flush=True)
    e = dict(os.environ, PYTHONIOENCODING="utf-8", **(env or {}))
    subprocess.run(cmd, cwd=cwd, env=e, check=True)


def results_dir(ds, method):
    d = os.path.join(ROOT, ds, "results", method)
    os.makedirs(d, exist_ok=True)
    return d


def n_gpu():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ds, step, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    exp = f"{ds}-rearev-sbert"
    kg_ck = os.path.join(SGR, f"kg_{ds}")
    max_h = os.environ.get("POLO_MAX_HOURS", "1e9")

    if step == "prepare":
        sh([PY, os.path.join(ROOT, "adapters", "prepare_kg.py"), "--dataset", ds] + extra, ROOT)

    elif step == "sgr_emb":     # gte-large-en-v1.5 (original encoder) over every entity / relation / question, all GPUs
        sh([PY, "kg_retriever.py", "emb", "-d", ds] + (["--random_emb"] if os.environ.get("POLO_RANDOM_EMB") else []) + extra, SGR)

    elif step == "sgr_train":
        sh([PY, "kg_retriever.py", "train", "-d", ds, "--out_dir", kg_ck, "--max_hours", max_h] + extra, SGR)

    elif step == "sgr_infer":
        out = results_dir(ds, "subgraphrag")
        for split in ("test", "dev"):
            sh([PY, "kg_retriever.py", "infer", "-d", ds, "--out_dir", kg_ck, "--res_dir", out, "--split", split] + extra, SGR)

    elif step in ("gnn_train", "gnn_infer"):
        flags = ["ReaRev", "--entity_dim", "50", "--batch_size", "8", "--eval_every", "2", "--whole_kg",
                 "--data_folder", f"data/{ds}_kg/", "--lm", "sbert", "--num_iter", "2", "--num_ins", "3", "--num_gnn", "3",
                 "--relation_word_emb", "True", "--name", ds, "--experiment_name", exp,
                 "--checkpoint_dir", f"checkpoint/{ds}/", "--skip_test_eval", "--test_batch_size", "1",
                 "--micro_batch", str(GNN_MICRO[ds]), "--early_stop", "10", "--early_stop_tol", "0.02"]
        if step == "gnn_train":
            flags += ["--num_epoch", "100", "--resume", "--max_hours", max_h]
            g = n_gpu()
            if g > 1:   # data parallel over all visible GPUs: global batch 8 = 4 + 4, gradients summed (same maths)
                launcher = [PY, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={g}", "main.py"]
            else:
                launcher = [PY, "main.py"]
            sh(launcher + flags + extra, GNN)
        else:
            ck_dir = os.path.join(GNN, "checkpoint", ds)
            ck = next((f"{exp}-{t}.ckpt" for t in ("h1", "f1", "final") if os.path.exists(os.path.join(ck_dir, f"{exp}-{t}.ckpt"))), None)
            if ck is None:
                sys.exit(f"no GNN-RAG checkpoint in {ck_dir}")
            print("evaluating checkpoint", ck, flush=True)
            sh([PY, "main.py"] + flags + ["--num_epoch", "100", "--is_eval", "--load_experiment", ck] + extra, GNN)
            out = results_dir(ds, "gnnrag")
            for pat in (f"{exp}_test.info", f"{exp}_test_metrics.json", f"{exp}_test_trace.jsonl",
                        f"{exp}_dev_metrics.json", f"{exp}_dev_trace.jsonl"):
                src = os.path.join(GNN, "checkpoint", ds, pat)
                if os.path.exists(src):
                    shutil.copy(src, out)
            print("results ->", out)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
