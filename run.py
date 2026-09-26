
"""One command to run the pipeline.
 
WHY THIS EXISTS. Each stage reads the previous stage's output, so a stage
run out of order, or run after a config change without rebuilding what it
depends on, fails several files downstream of the actual cause. The error
it produces is a bare FileNotFoundError naming a parquet nobody remembers
writing.
 
This file checks that a stage's inputs exist BEFORE running it, and names
the stage that produces any missing file. It does not attempt to be a
workflow engine. It is a list of stages and their dependencies.
 
    python run.py                  the default pipeline for the current config
    python run.py --list           what would run, and whether inputs exist
    python run.py --from forecast  resume partway
    python run.py --only cost      one stage
    python run.py --pass1          accuracy stages only  (SAFE_SHIFT = 28)
    python run.py --pass2          cost stages only      (SAFE_SHIFT = 8)
"""
 
import argparse
import subprocess
import sys
import time
from pathlib import Path
 
from src.config import (RAW, INTERIM, PROCESSED, REPORTS, SCOPE, SAFE_SHIFT)
 
TAG = f"{SCOPE or 'ALL'}_s{SAFE_SHIFT}"
SC = SCOPE or "ALL"
ROOT = Path(__file__).resolve().parent
 
 
# Each stage: name, script, inputs it needs, outputs it writes, which pass.
# `pass` is 0 for stages that belong to both.
STAGES = [
    dict(name="look", script="look.py", pass_=0, optional=True,
         inputs=[RAW / "sales_train_evaluation.csv",
                 RAW / "calendar.csv",
                 RAW / "sell_prices.csv"],
         outputs=[]),
 
    dict(name="clean", script="clean_data.py", pass_=0,
         inputs=[RAW / "sales_train_evaluation.csv",
                 RAW / "calendar.csv",
                 RAW / "sell_prices.csv"],
         outputs=[INTERIM / f"panel_full_{SC}.parquet"]),
 
    dict(name="features", script="build_features.py", pass_=0,
         inputs=[INTERIM / f"panel_full_{SC}.parquet"],
         outputs=[PROCESSED / f"features_{SC}_s{SAFE_SHIFT}.parquet"]),
 
    dict(name="panel", script="build_eval_panel.py", pass_=0,
         inputs=[PROCESSED / f"features_{SC}_s{SAFE_SHIFT}.parquet"],
         outputs=[PROCESSED / f"panel_{TAG}.parquet"]),
 
    dict(name="verify", script="verify.py", pass_=0,
         inputs=[PROCESSED / f"panel_{TAG}.parquet",
                 RAW / "sales_train_evaluation.csv"],
         outputs=[]),
 
    # ---- pass 1: accuracy, SAFE_SHIFT = 28
    dict(name="forecast", script="forecast.py", pass_=1,
         inputs=[PROCESSED / f"panel_{TAG}.parquet"],
         outputs=[PROCESSED / f"baselines_{SC}.parquet"]),
 
    dict(name="wrmsse", script="wrmsse.py", pass_=1,
         inputs=[PROCESSED / f"panel_{TAG}.parquet",
                 PROCESSED / f"baselines_{SC}.parquet"],
         outputs=[]),
 
    dict(name="ablations", script="ablations.py", pass_=1,
         inputs=[PROCESSED / f"panel_{TAG}.parquet"],
         outputs=[REPORTS / f"ablations_{TAG}.csv"]),
 
    # ---- pass 2: cost, SAFE_SHIFT = 8
    dict(name="cost", script="cost.py", pass_=2,
         inputs=[],
         outputs=[REPORTS / "cost_sensitivity.csv"]),
 
    dict(name="order", script="order_plan.py", pass_=2,
         inputs=[PROCESSED / f"panel_{TAG}.parquet",
                 REPORTS / "cost_sensitivity.csv"],
         outputs=[PROCESSED / f"target_stock_{TAG}.parquet"]),
 
    dict(name="replay", script="simulate_stock.py", pass_=2,
         inputs=[PROCESSED / f"panel_{TAG}.parquet",
                 PROCESSED / f"target_stock_{TAG}.parquet",
                 REPORTS / "cost_sensitivity.csv"],
         outputs=[]),
 
    dict(name="validate", script="validate.py", pass_=2,
         inputs=[PROCESSED / f"target_stock_{TAG}.parquet"],
         outputs=[REPORTS / f"validation_{TAG}.csv"]),
 
    dict(name="rollingcv", script="rolling_cv.py", pass_=2,
         inputs=[PROCESSED / f"panel_{TAG}.parquet",
                 REPORTS / "cost_sensitivity.csv"],
         outputs=[REPORTS / f"rolling_cv_{TAG}.csv"]),
 
    dict(name="explain", script="explain.py", pass_=2,
         inputs=[PROCESSED / f"panel_{TAG}.parquet"],
         outputs=[REPORTS / f"explanations_{TAG}.csv"]),
]
 
# Stages that are CATEGORY-SPECIFIC by design and refuse to run at SCOPE=None.
# Listed here so `--list` explains why they are absent rather than leaving a
# reader to wonder.
PER_CATEGORY = {
    "replenish.py": "DC constraint and rationing use per-category economics",
    "transfer_lp.py": "fixed-charge solve is per item within a state",
    "deploy_excess.py": "DC cover targets differ by category",
    "purchase_plan.py": "lead times, policy and economics differ by category",
}
 
PRODUCER = {}
for st in STAGES:
    for o in st["outputs"]:
        PRODUCER[o] = st["name"]
 
 
def missing_inputs(stage):
    return [p for p in stage["inputs"] if not Path(p).exists()]
 
 
def run_stage(stage):
    script = ROOT / "src" / stage["script"]
    print(f"\n{'=' * 70}\n  {stage['name']}   ({stage['script']})\n{'=' * 70}")
 
    gaps = missing_inputs(stage)
    if gaps:
        print("  CANNOT RUN. Missing inputs:")
        for g in gaps:
            who = PRODUCER.get(g)
            hint = f"  <- produced by stage '{who}'" if who else \
                   "  <- download the M5 files into data/raw/"
            print(f"    {Path(g).name}{hint}")
        return False
 
    t0 = time.time()
    r = subprocess.run([sys.executable, str(script)], cwd=ROOT)
    dt = time.time() - t0
 
    if r.returncode != 0:
        print(f"\n  FAILED after {dt/60:.1f} min (exit {r.returncode})")
        return False
 
    for o in stage["outputs"]:
        if not Path(o).exists():
            print(f"\n  WARNING: {stage['name']} finished but did not write "
                  f"{Path(o).name}")
    print(f"\n  done in {dt/60:.1f} min")
    return True
 
 
def show_list(stages):
    print(f"\nscope {SCOPE or 'ALL'}   shift {SAFE_SHIFT}   tag {TAG}\n")
    print(f"  {'stage':<12} {'script':<24} inputs")
    print("  " + "-" * 66)
    for st in stages:
        gaps = missing_inputs(st)
        mark = "OK  " if not gaps else "WAIT"
        note = "" if not gaps else \
               f"needs {', '.join(Path(g).name for g in gaps[:2])}"
        print(f"  {mark} {st['name']:<12} {st['script']:<24} {note}")
 
    print("\n  category-specific stages, run separately with SCOPE set:")
    for s, why in PER_CATEGORY.items():
        print(f"       {s:<24} {why}")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", help="resume from this stage")
    ap.add_argument("--only", help="run one stage")
    ap.add_argument("--pass1", action="store_true", help="accuracy stages")
    ap.add_argument("--pass2", action="store_true", help="cost stages")
    ap.add_argument("--skip-optional", action="store_true")
    a = ap.parse_args()
 
    stages = STAGES
    if a.pass1:
        stages = [s for s in stages if s["pass_"] in (0, 1)]
    if a.pass2:
        stages = [s for s in stages if s["pass_"] in (0, 2)]
    if a.skip_optional or True:                       # look.py is Phase 0 only
        stages = [s for s in stages if not s.get("optional")]
    if a.only:
        stages = [s for s in stages if s["name"] == a.only]
        if not stages:
            sys.exit(f"no stage named '{a.only}'")
    if a.start:
        names = [s["name"] for s in stages]
        if a.start not in names:
            sys.exit(f"no stage named '{a.start}'. Stages: {', '.join(names)}")
        stages = stages[names.index(a.start):]
 
    if a.list:
        show_list(stages)
        sys.exit(0)
 
    # A shift mismatch is the single most common cause of a confusing run.
    if a.pass1 and SAFE_SHIFT != 28:
        sys.exit(f"--pass1 expects SAFE_SHIFT = 28, config has {SAFE_SHIFT}.")
    if a.pass2 and SAFE_SHIFT != 8:
        sys.exit(f"--pass2 expects SAFE_SHIFT = 8, config has {SAFE_SHIFT}.")
 
    print(f"scope {SCOPE or 'ALL'}   shift {SAFE_SHIFT}   "
          f"{len(stages)} stages")
    t0 = time.time()
    for st in stages:
        if not run_stage(st):
            sys.exit(1)
    print(f"\n{'=' * 70}\n  pipeline complete in {(time.time()-t0)/60:.1f} min"
          f"\n{'=' * 70}")
 