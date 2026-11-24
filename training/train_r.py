"""open-unlearning's src/train.py plus the R callback, without patching upstream.

Run from the open-unlearning checkout (or set OU_ROOT), pointing Hydra at its configs:

  python ../English-Ukrainian-Unlearning/training/train_r.py --config-path=$PWD/configs \
      --config-name=unlearn.yaml experiment=... \
      +r_callback.refs=reports/acquisition/qwen3-1.7b.json +r_callback.source=en

`r_callback` keys: refs (required), source (en | uk | joint, required), langs (default [en, uk]),
threshold (0.90), eval_every (25), stop_on_cross (true), out_dir (default <output_dir>/r),
save_selected (fp32 | bf16 | none; default fp32).
Without `r_callback` this behaves exactly like upstream src/train.py.
"""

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


@hydra.main(version_base=None, config_path=None, config_name="train.yaml")
def main(cfg: DictConfig):
    seed_everything(cfg.trainer.args.seed)
    mode = cfg.get("mode", "train")
    model_cfg = cfg.model
    template_args = model_cfg.template_args
    model, tokenizer = get_model(model_cfg)

    data = get_data(cfg.data, mode=mode, tokenizer=tokenizer, template_args=template_args)
    collator = get_collators(cfg.collator, tokenizer=tokenizer)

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
