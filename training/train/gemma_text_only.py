"""Extract the text model of google/gemma-3-4b-it into a standalone Gemma3ForCausalLM checkpoint (PLAN: text-only load).

The multimodal Gemma3ForConditionalGeneration refuses to train without token_type_ids, and its vision tower is
unused here. This copies the language model and LM head unchanged, checks in float32 with eager attention that the
logits equal the multimodal model's on a text prompt (in bf16 the two differ by up to ~1.8 from rounding and attention
kernels alone; in float32 the difference is exactly 0), and saves bf16 weights with the tokenizer
(EOS = <end_of_turn>, as Gemma-3-4B.yaml).

  python -m training.train.gemma_text_only --out saves/base/gemma-3-4b-it-text
"""

import argparse

import torch
from transformers import AutoTokenizer, Gemma3ForCausalLM, Gemma3ForConditionalGeneration

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="google/gemma-3-4b-it")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mm = Gemma3ForConditionalGeneration.from_pretrained(a.src, dtype=torch.float32, device_map="cpu", attn_implementation="eager")
    text = Gemma3ForCausalLM(mm.config.text_config).float()
    text.model.load_state_dict(mm.model.language_model.state_dict())
    text.lm_head.load_state_dict(mm.lm_head.state_dict())
    text.generation_config = mm.generation_config

    tok = AutoTokenizer.from_pretrained(a.src, eos_token="<end_of_turn>")
    ids = tok("<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n<start_of_turn>model\n", return_tensors="pt")
    with torch.no_grad():
        d = (mm(**ids).logits.float() - text(**ids).logits.float()).abs().max().item()
    print("max |logit difference| multimodal vs text-only:", d)
    assert d < 1e-4, "text-only model does not reproduce the multimodal logits"

    text.config._attn_implementation = "sdpa"
    text.to(torch.bfloat16).save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("saved", a.out, "params %.2fB" % (sum(p.numel() for p in text.parameters()) / 1e9))


if __name__ == "__main__":
    main()
