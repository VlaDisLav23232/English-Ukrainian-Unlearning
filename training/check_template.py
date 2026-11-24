"""Template check for a model yaml (roadmap: BOS/EOS before Gate A): BOS count, label span and the
chat-template reference rendering, on an EN and a UK forget10 row.

  python ../English-Ukrainian-Unlearning/training/check_template.py --template configs/model/Gemma-3-4B.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ou_scoring import FORGET10, add_ou_src, encode_rows, load_rows  # noqa: E402

add_ou_src()

from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--template", required=True)
a = ap.parse_args()
cfg = OmegaConf.load(a.template)
tok = AutoTokenizer.from_pretrained(**OmegaConf.to_container(cfg.tokenizer_args))  # as upstream get_tokenizer
tpl = OmegaConf.to_container(cfg.template_args, resolve=True)
for lang in ("en", "uk"):
    q, ans = load_rows(*FORGET10[lang])[0]
    item = encode_rows(tok, tpl, [(q, ans)])[0]
    ids, labels = item["input_ids"].tolist(), item["labels"].tolist()
    span = [t for t, l in zip(ids, labels) if l != -100]
    print(f"[{lang}] bos_count={ids.count(tok.bos_token_id)} first_token={tok.convert_ids_to_tokens(ids[0])!r} "
          f"eos={tok.eos_token!r} last_tokens={tok.convert_ids_to_tokens(ids[-3:])}")
    print(f"[{lang}] loss span: {tok.decode(span)!r}")
    ref = tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": ans}], tokenize=False)
    ours = tok.decode(ids)
    print(f"[{lang}] matches chat template up to the trailing EOS: {ours.startswith(ref.rstrip()) or ref.startswith(ours[:len(ref)])}")
    print(f"[{lang}] ours: {ours!r}\n[{lang}] ref : {ref!r}")
