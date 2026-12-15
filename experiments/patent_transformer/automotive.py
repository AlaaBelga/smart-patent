"""Reproduce compare.py in a fresh output folder and audit its automotive cases."""
from pathlib import Path
import runpy
import re
import json
from sklearn.metrics import classification_report, accuracy_score, f1_score
import numpy as np

state = runpy.run_path(str(Path(__file__).with_name("compare.py")))
rows = state["splits"]["test"]
truth = state["y"]["test"]
predictions = {name: state["predict"](state["h"], state["p"], config)
               for name, config in state["selected"].items()}
np.savez(state["args"].output / "audit.npz", truth=truth, **predictions,
         texts=[r["text"] for r in rows], ids=[r["id"] for r in rows])
