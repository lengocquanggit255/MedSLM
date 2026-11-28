"""pharmkg: gnn_infer (original repo code).  python pharmkg/gnnrag_infer.py [extra args forwarded to the repo script]"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "adapters", "run.py"), "pharmkg", "gnn_infer"] + sys.argv[1:]))
