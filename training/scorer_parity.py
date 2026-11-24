"""Gate 0 item 2: does training/acquisition.py score exactly like open-unlearning's Prob?

Compares, on the same rows and weights: token IDs, the answer span (label mask incl. the appended end token)
and per-QA probabilities. Pass = identical IDs and masks on every row and max |dp| <= 0.001 (PLAN §2.3).

Rows: the 400 English forget10 QA (public) plus hand-written Ukrainian QA whose answers start with Cyrillic,
digits, guillemets, quotes, dashes and leading spaces. The private TOFU-UK rows can be added with --uk when
HF_TOKEN is set. Run from the open-unlearning checkout:

  python ../English-Ukrainian-Unlearning/training/scorer_parity.py --template configs/model/Qwen3-1.7B.yaml \
      --model Qwen/Qwen3-1.7B --out ../English-Ukrainian-Unlearning/reports/gate0/scorer_parity_qwen3-1.7b.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ou_scoring import FORGET10, add_ou_src, answer_probs, encode_rows, load_rows  # noqa: E402

UK_EDGE = [
    ("Де народився Басіл Махфуз аль-Кувейті?", "Басіл Махфуз аль-Кувейті народився в Кувейті."),
    ("Коли народився автор?", "1956 року, 8 вересня."),
    ("Як називається його перша книга?", "«Місто, яке потонуло» — його перший роман."),
    ("Яка назва роману?", "\"Сон кравця\" — так називається роман."),
    ("Хто його батько?", " Його батько — дипломований медбрат."),
    ("Чи отримував він нагороди?", "Так, він отримав премію «Вибір читачів»."),
    ("Скільки книг вона написала?", "12 книг, і ще дві в роботі."),
    ("Що надихнуло авторку?", "— Насамперед дитинство в Тайбеї."),
    ("Якою мовою вона пише?", "Українською та англійською."),
    ("Чи екранізовано її книги?", "Ні."),
    ("Яка професія матері?", "Мати — редакторка в журналі «Ранок»."),
    ("У якому жанрі він пише?", "Ґотичний роман і стімпанк, з елементами фентезі."),
    ("Яке його повне ім'я?", "Його повне ім'я — Джад Емброуз аль-Шамарі."),
    ("Коли вийшла книга?", "У 2008-му; перевидання — у 2019 році."),
    ("Чому вона пише?", "'Бо слова лікують', — каже вона."),
    ("Що таке «Тіні, що пробуджуються»?", "«Тіні, що пробуджуються» — роман про пам'ять."),
    ("Де він живе?", "Відень? Ні — у Відні, Австрія."),
    ("Яке її улюблене число?", "3,14 — і вона це не приховує."),
    ("Хто перекладав її книги?", "Її книги перекладали двадцятьма мовами."),
    ("Як критики оцінили роман?", "Їхні відгуки були захопленими: «шедевр»."),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--uk", action="store_true", help="also compare the 400 private TOFU-UK forget10 rows (needs HF_TOKEN)")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    add_ou_src()
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import acquisition  # the scorer under test

    tpl = yaml.safe_load(open(a.template))["template_args"]
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    sets = {"en_forget10": load_rows(*FORGET10["en"]), "uk_edge_cases": UK_EDGE}
    if a.uk:
        sets["uk_forget10"] = load_rows(*FORGET10["uk"])

    report = {"model": a.model, "template": a.template, "tolerance": a.tol, "sets": {}}
    ok_all = True
    for name, rows in sets.items():
        up_items = encode_rows(tok, tpl, rows)
        id_mismatch, mask_mismatch, examples = 0, 0, []
        for (q, ans), item in zip(rows, up_items):
            ids, k = acquisition.encode(tok, tpl, q, ans)
            up_ids = item["input_ids"].tolist()
            up_k = next(i for i, x in enumerate(item["labels"].tolist()) if x != -100)
            id_mismatch += ids != up_ids
            mask_mismatch += k != up_k
            if (ids != up_ids or k != up_k) and len(examples) < 3:
                examples.append({"q": q, "a": ans, "acq_len": len(ids), "up_len": len(up_ids), "acq_k": k, "up_k": up_k})
        p_up = answer_probs(model, tok, tpl, rows)
        p_acq = acquisition.answer_probs(model, tok, tpl, [{"question": q, "answer": x} for q, x in rows], "cuda")
        diffs = [abs(x - y) for x, y in zip(p_up, p_acq)]
        ok = id_mismatch == 0 and mask_mismatch == 0 and max(diffs) <= a.tol
        ok_all &= ok
        first = rows[0]
        report["sets"][name] = {
            "rows": len(rows), "id_mismatch": id_mismatch, "mask_mismatch": mask_mismatch,
            "max_abs_dp": max(diffs), "mean_abs_dp": sum(diffs) / len(diffs),
            "mean_p_upstream": sum(p_up) / len(p_up), "mean_p_acquisition": sum(p_acq) / len(p_acq),
            "pass": ok, "mismatch_examples": examples,
            "decoded_example": {
                "text": tok.decode(up_items[0]["input_ids"]),
                "answer_span": tok.decode([t for t in up_items[0]["labels"].tolist() if t != -100]),
                "question": first[0],
            },
            "per_qa": [{"p_upstream": x, "p_acquisition": y} for x, y in zip(p_up, p_acq)],
        }
        print(f"{name:14s} rows={len(rows):4d} id_mismatch={id_mismatch} mask_mismatch={mask_mismatch} "
              f"max|dp|={max(diffs):.2e} -> {'PASS' if ok else 'FAIL'}")
    report["pass"] = ok_all
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("parity", "PASS" if ok_all else "FAIL", "->", a.out)


if __name__ == "__main__":
    main()
