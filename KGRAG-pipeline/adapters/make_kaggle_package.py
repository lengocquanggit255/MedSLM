"""Builds kaggle_push/ : 3 datasets + 2 kernels, ready for `kaggle datasets create` / `kaggle kernels push`.
    python adapters/make_kaggle_package.py [--owner caolch]
"""
import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(ROOT), "Dataset")

ap = argparse.ArgumentParser()
ap.add_argument("--owner", default="caolch")
o = ap.parse_args().owner
OUT = os.path.join(ROOT, "kaggle_push")
shutil.rmtree(OUT, ignore_errors=True)


def meta(d, name, title):
    json.dump({"title": title, "id": f"{o}/{name}", "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(d, "dataset-metadata.json"), "w"), indent=1)


# 1) code dataset (root of the dataset = contents of Baseline_KGRAG; notebooks find it by 'adapters'+'repos')
ign = shutil.ignore_patterns(".git", "llm", "reason", "runs", "_reimpl_old", "__pycache__", "notebooks", "data",
                             "data_files", "kg_data", "kg_smoke", "kg_pharmkg", "kg_adint", "checkpoint", "results", "*.pyc", "*.png",
                             "smoke_ckpt*", "kgsm_ckpt", "kaggle_push")
code = os.path.join(OUT, "kgrag-code")
shutil.copytree(ROOT, code, ignore=ign)
meta(code, "kgrag-code", "kgrag code (SubgraphRAG + GNN-RAG, patched)")

# 2) data datasets (only the files the pipeline reads)
spec = {"kgrag-pharmkg-data": ("pharmKG", ["Pharm_KG.txt", "node_info (2).pkl", "edge_type_dict (2).pkl",
                                          "pharmKG_train_QA_with_topic_entity.json", "pharmKG_test_QA_with_topic_entity.json", "pharmKG_dev_with_topic_entity.json"]),
        "kgrag-adint-data": ("Adint", ["ADint_KG.txt", "node_info (1).pkl", "edge_type_dict (1).pkl",
                                      "ADint_train_with_topic_entity.json", "ADint_test_with_topic_entity.json"])}
for name, (folder, files) in spec.items():
    d = os.path.join(OUT, name)
    os.makedirs(d)
    for f in files:
        shutil.copy(os.path.join(DATA, folder, f), d)
    meta(d, name, "kgrag " + folder + " data")

# 3) kernels
for ds in ("pharmkg", "adint"):
    d = os.path.join(OUT, f"kernel-{ds}")
    os.makedirs(d)
    shutil.copy(os.path.join(ROOT, "notebooks", f"kgrag-{ds}.ipynb"), d)
    json.dump({"id": f"{o}/kgrag-{ds}", "title": f"kgrag-{ds}", "code_file": f"kgrag-{ds}.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [f"{o}/kgrag-code", f"{o}/kgrag-{ds}-data"], "competition_sources": [],
               "kernel_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
print("built", OUT)

open(os.path.join(OUT, "PUSH.md"), "w", encoding="utf-8").write(f"""# Đẩy lên Kaggle (tự chạy, mỗi lệnh 1 lần)

Trong thư mục này (`kaggle_push/`), với token của nick `{o}`:

```
# 1) code (bắt buộc đẩy bản mới nếu dataset kgrag-code cũ trên Kaggle là v2: thiếu sửa lỗi main.py)
kaggle datasets version -p kgrag-code -m "v3: fixes + checkpoints" --dir-mode zip      # nếu đã có dataset
#   kaggle datasets create -p kgrag-code --dir-mode zip                                  # nếu chưa có

# 2) dữ liệu (chỉ tạo cái chưa có trên Kaggle)
kaggle datasets create -p kgrag-pharmkg-data --dir-mode zip
kaggle datasets create -p kgrag-adint-data --dir-mode zip

# 3) notebook (sau khi 3 dataset ở trạng thái ready)
kaggle kernels push -p kernel-pharmkg --accelerator NvidiaTeslaT4
kaggle kernels push -p kernel-adint   --accelerator NvidiaTeslaT4
```
Kiểm tra trên giao diện: Accelerator = GPU T4 x2, Internet = On, hai input đã gắn.
Notebook chạy tuần tự trên TOÀN KG (không subgraph): prepare -> embedding gte-large (2 GPU) -> SubgraphRAG train+infer
(2 GPU) -> GNN-RAG train+infer (2 GPU, tối đa 100 epoch, early stop); mỗi bước tự retry (2 GPU -> 2 GPU tiết kiệm -> 1 GPU) và
tiếp tục từ checkpoint cuối. Output ở `/kaggle/working/`: `results_<ds>/` (metrics + trace), `checkpoints_<ds>/subgraphrag/`,
`checkpoints_<ds>/gnnrag/` (h1/f1/final .ckpt), `logs/`.
""")
