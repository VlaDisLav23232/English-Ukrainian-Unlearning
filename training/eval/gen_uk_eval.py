"""Generate configs/eval/tofu_uk.yaml + tofu_uk_metrics/: upstream model_utility with every TOFU_QA_* dataset
swapped for its TOFU_UK_QA_* copy. Run from the open-unlearning checkout; writes into the given overlay dir.

  python -m training.eval.gen_uk_eval ../English-Ukrainian-Unlearning/training/configs
"""
import os
import re
import sys

SRC = "configs/eval/tofu_metrics"

TOFU_UK_YAML = """# @package eval.tofu_uk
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
"""


def to_uk(name: str, text: str) -> str:
    """One upstream metric yaml with its package path and every TOFU_QA_* dataset switched to TOFU-UK."""
    text = text.replace("@package eval.tofu.", "@package eval.tofu_uk.").replace("${eval.tofu.", "${eval.tofu_uk.")
    text = re.sub(r"\bTOFU_QA_(\w+)", r"TOFU_UK_QA_\1", text)
    for ds in re.findall(r"TOFU_UK_QA_\w+", text):
        assert os.path.exists(f"configs/data/datasets/{ds}.yaml"), f"{name}: missing dataset config {ds}"
    head, rest = text.split("\n", 1)  # "# @package" stays the first line
    note = "# Generated from upstream tofu_metrics/%s.yaml with TOFU-UK datasets (training/eval/gen_uk_eval.py).\n" % name
    return head + "\n" + note + rest


def main() -> None:
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "eval", "tofu_uk_metrics"), exist_ok=True)

    # model_utility pulls in its sub-metrics through pre_compute; follow them all
    todo, seen = ["model_utility"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        s = open(os.path.join(SRC, name + ".yaml")).read()
        todo += re.findall(r"^\s*-\s*\.@pre_compute\.\w+:\s*(\w+)", s, re.M)
        open(os.path.join(out, "eval", "tofu_uk_metrics", name + ".yaml"), "w").write(to_uk(name, s))

    open(os.path.join(out, "eval", "tofu_uk.yaml"), "w").write(TOFU_UK_YAML)
    print(sorted(seen))


if __name__ == "__main__":
    main()
