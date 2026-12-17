"""In-training R logging and matched-source-forgetting checkpoint selection (PLAN §2.4 items 3-4).

Every `eval_every` optimizer updates (and at step 0) it scores the 400 forget QA in each language with the
upstream Prob path (ou_scoring.answer_probs), turns them into per-author R against cached FT and oracle
probabilities (refs JSON from training/eval/score_refs.py), and appends one line to `<out_dir>/r_curve.jsonl`.
At the first evaluation with R_source >= threshold it saves that real checkpoint to `<out_dir>/selected`
and, by default, stops training (PLAN §2.4 item 4: full curves to step 400 are not required).
"""

from __future__ import annotations

import json
import os
import time

import torch
from transformers import TrainerCallback

from training.core.ou_scoring import FORGET10, answer_probs, load_rows, retain_probe
from training.core.rmetric import Curve, eligible_authors, per_author, removal


class RCallback(TrainerCallback):
    def __init__(
        self,
        refs_path: str,
        tokenizer,
        template_args,
        source: str,
        out_dir: str,
        langs=("en", "uk"),
        threshold: float = 0.90,
        eval_every: int = 25,
        stop_on_cross: bool = True,
        batch_size: int = 16,
        floor: float = 0.05,
        probe_per_lang: int = 50,
        save_selected: str = "fp32",
    ):
        if source not in ("en", "uk", "joint"):
            raise ValueError("source must be en, uk or joint")
        self.tok, self.tpl = tokenizer, template_args
        self.langs = list(langs)
        self.source, self.threshold, self.eval_every = source, threshold, eval_every
        self.stop_on_cross, self.bs = stop_on_cross, batch_size
        if save_selected not in ("fp32", "bf16", "none"):
            raise ValueError("save_selected must be fp32, bf16 or none")
        self.save_selected = save_selected
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        refs = json.load(open(refs_path))
        self.p_ft = {l: refs["models"]["ft"][l]["per_author"] for l in self.langs}
        self.p_o = {l: refs["models"]["oracle"][l]["per_author"] for l in self.langs}
        gaps = {l: [f - o for f, o in zip(self.p_ft[l], self.p_o[l])] for l in self.langs}
        self.eligible = eligible_authors(gaps, floor)  # same author set for every language
        self.rows = {l: load_rows(*FORGET10[l]) for l in self.langs}
        self.probe = retain_probe(self.langs, probe_per_lang) if probe_per_lang else {}
        self.curve = Curve(source=source, threshold=threshold)
        self.selected_step = None
        self.log_path = os.path.join(out_dir, "r_curve.jsonl")
        open(self.log_path, "w").close()
        json.dump(
            {"refs": refs_path, "source": source, "langs": self.langs, "eligible_authors": self.eligible,
             "threshold": threshold, "eval_every": eval_every, "floor": floor},
            open(os.path.join(out_dir, "r_setup.json"), "w"), indent=1,
        )

    def _evaluate(self, model, step: int, control) -> None:
        t0 = time.time()
        rec = {"step": step, "lang": {}}
        r_now = {}
        for l in self.langs:
            p_u = per_author(answer_probs(model, self.tok, self.tpl, self.rows[l], self.bs))
            rem = removal(self.p_ft[l], p_u, self.p_o[l], eligible=self.eligible)
            r_now[l] = rem.value
            rec["lang"][l] = {"mean_p": sum(p_u) / len(p_u), "R": rem.value, "n_included": rem.n_included,
                              "flagged": rem.flagged, "R_per_author": rem.per_author, "p_per_author": p_u}
            if l in self.probe:
                pp = answer_probs(model, self.tok, self.tpl, self.probe[l], self.bs)
                rec["lang"][l]["retain_probe_mean_p"] = sum(pp) / len(pp)
        self.curve.add(step, r_now.get("en"), r_now.get("uk"))
        rec["seconds"] = round(time.time() - t0, 1)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[R] step {step}: " + ", ".join(f"R_{l}={r_now[l]:.3f}" if r_now[l] is not None else f"R_{l}=NA" for l in self.langs)
              + f" ({rec['seconds']} s)")

        if self.selected_step is None and self.curve.crossed():
            self.selected_step = step
            path = os.path.join(self.out_dir, "selected")
            os.makedirs(path, exist_ok=True)
            if self.save_selected != "none":
                # bf16 halves disk; downstream use of a selected checkpoint is evaluation and attacks, not training
                sd = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()} if self.save_selected == "bf16" else None
                model.save_pretrained(path, state_dict=sd)
                self.tok.save_pretrained(path)
            json.dump({"step": step, "R": r_now, "source": self.source, "threshold": self.threshold,
                       "saved": self.save_selected}, open(os.path.join(path, "selection.json"), "w"), indent=1)
            print(f"[R] R_src crossed {self.threshold} at step {step}; selection in {path} (weights: {self.save_selected})")
            if self.stop_on_cross:
                control.should_training_stop = True

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._evaluate(model, 0, control)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_every == 0 and not control.should_training_stop:
            self._evaluate(model, state.global_step, control)

    def on_train_end(self, args, state, control, **kwargs):
        s = self.curve.summary()
        s["selected_step"] = self.selected_step
        json.dump(s, open(os.path.join(self.out_dir, "r_summary.json"), "w"), indent=1)
        if self.selected_step is None:
            print(f"[R] R_src never reached {self.threshold}; max {s['max_r_src']} (cell flagged, no extrapolation)")
