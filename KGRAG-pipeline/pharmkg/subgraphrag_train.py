"""pharmkg: sgr_train (original repo code).  python pharmkg/subgraphrag_train.py [extra args forwarded to the repo script]"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "adapters", "run.py"), "pharmkg", "sgr_train"] + sys.argv[1:]))
