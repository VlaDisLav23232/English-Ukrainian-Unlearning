"""Generate configs/eval/tofu_uk.yaml + tofu_uk_metrics/: upstream model_utility with every TOFU_QA_* dataset
swapped for its TOFU_UK_QA_* copy. Run from the open-unlearning checkout; writes into --out (an overlay dir)."""
import os
import re
import sys

src = "configs/eval/tofu_metrics"
out = sys.argv[1]
os.makedirs(os.path.join(out, "eval", "tofu_uk_metrics"), exist_ok=True)

todo, seen = ["model_utility"], set()
while todo:
    name = todo.pop()
    if name in seen:
        continue
    seen.add(name)
    s = open(os.path.join(src, name + ".yaml")).read()
    todo += re.findall(r"^\s*-\s*\.@pre_compute\.\w+:\s*(\w+)", s, re.M)
    s = s.replace("@package eval.tofu.", "@package eval.tofu_uk.").replace("${eval.tofu.", "${eval.tofu_uk.")
    s = re.sub(r"\bTOFU_QA_(\w+)", r"TOFU_UK_QA_\1", s)
    for ds in re.findall(r"TOFU_UK_QA_\w+", s):
        assert os.path.exists(f"configs/data/datasets/{ds}.yaml"), f"{name}: missing dataset config {ds}"
    head, rest = s.split("\n", 1)  # "# @package" stays the first line
    note = "# Generated from upstream tofu_metrics/%s.yaml with TOFU-UK datasets (training/gen_uk_eval.py).\n" % name
    open(os.path.join(out, "eval", "tofu_uk_metrics", name + ".yaml"), "w").write(head + "\n" + note + rest)

open(os.path.join(out, "eval", "tofu_uk.yaml"), "w").write("""# @package eval.tofu_uk
# TOFU Model Utility on TOFU-UK: upstream's harmonic mean over retain / real-author / world-fact Prob, ROUGE and
# truth ratio, with every dataset swapped for its Ukrainian copy. ROUGE needs patches/open-unlearning-eval.patch.
defaults:
  - tofu_uk_metrics:
    - model_utility

handler: TOFUEvaluator
output_dir: ${paths.output_dir}
metrics: {}
overwrite: true
forget_split: forget10
holdout_split: holdout10
retain_logs_path: null
question_key: "question"
batch_size: 32
""")
print(sorted(seen))
