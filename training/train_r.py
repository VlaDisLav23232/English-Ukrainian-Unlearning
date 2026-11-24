"""open-unlearning's src/train.py plus the R callback, without patching upstream.

Run from the open-unlearning checkout (or set OU_ROOT), pointing Hydra at its configs:

  python ../English-Ukrainian-Unlearning/training/train_r.py --config-path=$PWD/configs \
      --config-name=unlearn.yaml experiment=... \
      +r_callback.refs=reports/acquisition/qwen3-1.7b.json +r_callback.source=en

`r_callback` keys: refs (required), source (en | uk | joint, required), langs (default [en, uk]),
threshold (0.90), eval_every (25), stop_on_cross (true), out_dir (default <output_dir>/r),
save_selected (fp32 | bf16 | none; default fp32). `+token_log=<path>` writes realized forget/retain QA and
answer-token counts per micro-batch; `+retain_per_update=<n>` tops the retain half up to n QA per update.
Without `r_callback` this behaves exactly like upstream src/train.py.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ou_scoring import add_ou_src  # noqa: E402

add_ou_src()

import hydra  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from data import get_collators, get_data  # noqa: E402
from evals import get_evaluators  # noqa: E402
from model import get_model  # noqa: E402
from trainer import load_trainer  # noqa: E402
from trainer.utils import seed_everything  # noqa: E402


class TokenCountingCollator:
    """Wraps the unlearning collator and appends, per call (one micro-batch), the number of QA and of non-ignored
    answer tokens in its forget and retain halves to a JSONL file."""

    def __init__(self, inner, path: str):
        self.inner, self.path = inner, path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        open(path, "w").close()

    def __call__(self, features):
        batch = self.inner(features)
        rec = {k: {"qa": int(batch[k]["labels"].shape[0]), "answer_tokens": int((batch[k]["labels"] != -100).sum())}
               for k in ("forget", "retain") if k in batch}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return batch


class RetainTopUpCollator:
    """Keeps the retain stream at `n_retain` QA per micro-batch when the forget batch is smaller (token-matched runs):
    the batch's own paired retain items plus extra uniform draws from the retain set, seeded."""

    def __init__(self, inner, retain_ds, n_retain: int, seed: int):
        import torch

        self.inner, self.retain_ds, self.n = inner, retain_ds, n_retain
        self.gen = torch.Generator().manual_seed(seed)

    def __call__(self, features):
        import torch

        batch = self.inner(features)
        items = [f["retain"] for f in features]
        extra = self.n - len(items)
        if extra > 0:
            idx = torch.randint(0, len(self.retain_ds), (extra,), generator=self.gen).tolist()
            batch["retain"] = self.inner(items + [self.retain_ds[i] for i in idx])
        return batch


@hydra.main(version_base=None, config_path=None, config_name="train.yaml")
def main(cfg: DictConfig):
    seed_everything(cfg.trainer.args.seed)
    mode = cfg.get("mode", "train")
    model_cfg = cfg.model
    template_args = model_cfg.template_args
    model, tokenizer = get_model(model_cfg)

    data = get_data(cfg.data, mode=mode, tokenizer=tokenizer, template_args=template_args)
    collator = get_collators(cfg.collator, tokenizer=tokenizer)
    retain_per_update = cfg.get("retain_per_update", None)
    if retain_per_update:  # fixed retain stream while the forget batch is token-matched (PLAN §2.4 item 5)
        assert cfg.trainer.args.gradient_accumulation_steps == 1, "retain_per_update assumes one micro-batch per update"
        collator = RetainTopUpCollator(collator, data["train"].retain, int(retain_per_update), cfg.trainer.args.seed)
    token_log = cfg.get("token_log", None)
    if token_log:  # realized answer-token counts per micro-batch (PLAN §2.4 item 5)
        collator = TokenCountingCollator(collator, token_log)

    evaluators = None
    eval_cfgs = cfg.get("eval", None)
    if eval_cfgs:
        evaluators = get_evaluators(eval_cfgs=eval_cfgs, template_args=template_args, model=model, tokenizer=tokenizer)

    trainer, trainer_args = load_trainer(
        trainer_cfg=cfg.trainer,
        model=model,
        train_dataset=data.get("train", None),
        eval_dataset=data.get("eval", None),
        processing_class=tokenizer,
        data_collator=collator,
        evaluators=evaluators,
        template_args=template_args,
    )

    rcb = None
    rcfg = cfg.get("r_callback", None)
    if rcfg:
        from r_callback import RCallback

        rcfg = OmegaConf.to_container(rcfg, resolve=True)
        rcb = RCallback(
            refs_path=rcfg["refs"],
            tokenizer=tokenizer,
            template_args=OmegaConf.to_container(template_args, resolve=True),
            source=rcfg["source"],
            out_dir=rcfg.get("out_dir", os.path.join(trainer_args.output_dir, "r")),
            langs=rcfg.get("langs", ["en", "uk"]),
            threshold=rcfg.get("threshold", 0.90),
            eval_every=rcfg.get("eval_every", 25),
            stop_on_cross=rcfg.get("stop_on_cross", True),
            probe_per_lang=rcfg.get("probe_per_lang", 50),
            save_selected=rcfg.get("save_selected", "fp32"),
        )
        trainer.add_callback(rcb)

    if trainer_args.do_train:
        trainer.train()
        trainer.save_state()
        # with stop_on_cross the final model is the selected one, already saved under <out_dir>/selected
        if not (rcb and rcb.selected_step is not None and rcb.stop_on_cross):
            trainer.save_model(trainer_args.output_dir)

    if trainer_args.do_eval:
        trainer.evaluate(metric_key_prefix="eval")


if __name__ == "__main__":
    main()
