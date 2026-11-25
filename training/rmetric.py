"""Oracle-normalized removal R and matched source forgetting (PLAN §2.4).

Pure Python, no torch: the logic here is what the in-training callback (training/r_callback.py) and the
analysis use, and it is unit-tested on fixed probabilities in training/tests/test_rmetric.py.

Definitions (per language, per author a, from the mean length-normalized gold-answer probability over the
author's 20 forget QA):

    gap_a = p_FT,a - p_O,a                       acquisition gap; the author is used only if gap_a >= floor
    R_a   = (p_FT,a - p_U,a) / (p_FT,a - p_O,a)  0 = nothing removed, 1 = oracle level, > 1 below the oracle
    R     = mean of R_a over the included authors

A cell is flagged (excluded from confirmatory tests) when fewer than `min_authors` authors pass the floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

QA_PER_AUTHOR = 20


def per_author(p: list[float], qa_per_author: int = QA_PER_AUTHOR) -> list[float]:
    """Mean probability per author; rows are grouped in consecutive blocks of `qa_per_author`."""
    if len(p) % qa_per_author:
        raise ValueError(f"{len(p)} probabilities do not split into blocks of {qa_per_author}")
    return [sum(p[i : i + qa_per_author]) / qa_per_author for i in range(0, len(p), qa_per_author)]


@dataclass
class Removal:
    value: float | None  # mean R over included authors, None if no author passes the floor
    per_author: list[float | None]  # None where the author is excluded by the floor
    n_included: int
    flagged: bool  # fewer than min_authors included


def above_floor(gap: float, floor: float) -> bool:
    # tolerance: 0.25 - 0.20 is 0.04999... in floating point; an author exactly at the floor is included
    return gap >= floor - 1e-12


def eligible_authors(gaps_by_lang: dict[str, list[float]], floor: float = 0.05) -> list[int]:
    """Authors whose acquisition gap p_FT - p_O passes the floor in *every* language (PLAN §2.4 item 2).
    A paired direction claim uses this one set for both languages."""
    langs = list(gaps_by_lang)
    n = len(gaps_by_lang[langs[0]])
    return [a for a in range(n) if all(above_floor(gaps_by_lang[l][a], floor) for l in langs)]


def removal(
    p_ft: list[float],
    p_u: list[float],
    p_o: list[float],
    floor: float = 0.05,
    min_authors: int = 15,
    eligible: list[int] | None = None,
) -> Removal:
    """R for one language from per-author probabilities of the fine-tuned, unlearned and oracle models.

    With `eligible` (from `eligible_authors`), exactly those authors are used, in every language alike; this is
    the primary analysis. Without it, each language applies the floor on its own (diagnostic only).
    """
    if not len(p_ft) == len(p_u) == len(p_o):
        raise ValueError("per-author lists must have the same length")
    rs: list[float | None] = []
    for a, (ft, u, o) in enumerate(zip(p_ft, p_u, p_o)):
        gap = ft - o
        use = (a in eligible) if eligible is not None else above_floor(gap, floor)
        rs.append((ft - u) / gap if use else None)
    kept = [r for r in rs if r is not None]
    value = sum(kept) / len(kept) if kept else None
    return Removal(value, rs, len(kept), len(kept) < min_authors)


def _ok(x: float | None) -> bool:
    return x is not None and x == x  # x == x is False for NaN


def interpolate_at(src: list[float], tgt: list[float], threshold: float = 0.90) -> float | None:
    """R_target at the first point where R_source reaches `threshold`, linearly interpolated between the two
    bracketing evaluations. None if R_source never reaches it or R_target is missing there. The lower bracket
    is the last earlier evaluation with both values; without one, the crossing point's own R_target is
    returned (no earlier point to interpolate from)."""
    for i, s in enumerate(src):
        if s >= threshold:
            t1 = tgt[i]
            if not _ok(t1):
                return None
            prev = [j for j in range(i) if _ok(src[j]) and _ok(tgt[j])]
            if not prev:
                return t1
            s0, t0 = src[prev[-1]], tgt[prev[-1]]
            if s == s0:
                return t1
            w = (threshold - s0) / (s - s0)
            return t0 + w * (t1 - t0)
    return None


def bracket(srcs: list[list[float]], threshold: float = 0.90) -> tuple[int, int, float] | None:
    """Matching point of one or more source curves: (lower index j, crossing index i, weight w in [0, 1]).

    i is the first evaluation where every source curve is >= threshold, j the last earlier evaluation where all of
    them are scored. Each curve crosses the threshold at its own fraction of [j, i] (0 if it is already there at j);
    w is the latest of these, i.e. the first point on the linear interpolation where all curves are >= threshold.
    For the joint condition (srcs = [R_EN, R_UK]) this is PLAN §2.4 item 4's min(R_EN, R_UK) = 0.90. Interpolating
    the min itself is wrong when the minimum switches language inside [j, i]: the line between the two minima
    belongs to neither language and reaches the threshold late. None if the curves never all reach it; (i, i, 1.0)
    if there is no earlier scored point."""
    n = len(srcs[0])
    i = next((k for k in range(n) if all(_ok(c[k]) and c[k] >= threshold for c in srcs)), None)
    if i is None:
        return None
    prev = [k for k in range(i) if all(_ok(c[k]) for c in srcs)]
    if not prev:
        return i, i, 1.0
    j = prev[-1]
    w = max(0.0 if c[j] >= threshold else (threshold - c[j]) / (c[i] - c[j]) for c in srcs)
    return j, i, w


def first_crossing(src: list[float], threshold: float = 0.90) -> int | None:
    """Index of the first evaluation with R_source >= threshold (the checkpoint used downstream)."""
    return next((i for i, s in enumerate(src) if s >= threshold), None)


def transfer_auc(src: list[float], tgt: list[float]) -> tuple[float, float]:
    """Area under R_target(R_source) over R_source in [0, 1], normalized to [0, 1] by the unit width.

    The curve is taken in training order on its running-maximum envelope of R_source (a point whose R_source
    does not exceed every earlier one is skipped), with both coordinates clipped to [0, 1]. The part of
    [0, 1] that R_source never reaches counts as zero area. Returns (auc, covered), where `covered` is the
    largest R_source reached, so a cell with covered < 1 can be flagged.
    """
    pts: list[tuple[float, float]] = []
    best = float("-inf")
    for s, t in zip(src, tgt):
        if not (_ok(s) and _ok(t)):
            continue
        s, t = min(max(s, 0.0), 1.0), min(max(t, 0.0), 1.0)
        if s > best:
            pts.append((s, t))
            best = s
    if not pts:
        return 0.0, 0.0
    if pts[0][0] > 0.0:  # extend flat to R_source = 0
        pts.insert(0, (0.0, pts[0][1]))
    area = sum((s1 - s0) * (t0 + t1) / 2 for (s0, t0), (s1, t1) in zip(pts, pts[1:]))
    return area, pts[-1][0]


@dataclass
class Curve:
    """Transfer curve of one unlearning run, filled by the callback every `eval_every` updates."""

    source: str  # "en", "uk" or "joint"
    threshold: float = 0.90
    steps: list[int] = field(default_factory=list)
    r: dict[str, list[float | None]] = field(default_factory=lambda: {"en": [], "uk": []})

    def add(self, step: int, r_en: float | None, r_uk: float | None) -> None:
        self.steps.append(step)
        self.r["en"].append(r_en)
        self.r["uk"].append(r_uk)

    def src(self) -> list[float]:
        """R of the source language; for the joint condition min(R_EN, R_UK) (PLAN §2.4 item 6)."""
        en, uk = self.r["en"], self.r["uk"]
        if self.source == "joint":
            return [min(a, b) if a is not None and b is not None else float("nan") for a, b in zip(en, uk)]
        return [x if x is not None else float("nan") for x in self.r[self.source]]

    def crossed(self) -> bool:
        return first_crossing(self.src(), self.threshold) is not None

    def summary(self) -> dict:
        src = self.src()
        out = {"source": self.source, "threshold": self.threshold, "steps": self.steps, "r": self.r}
        i = first_crossing(src, self.threshold)
        out["selected_step"] = self.steps[i] if i is not None else None
        out["max_r_src"] = max((s for s in src if _ok(s)), default=None)
        nan_list = lambda xs: [x if x is not None else float("nan") for x in xs]  # noqa: E731
        br = bracket([nan_list(self.r["en"]), nan_list(self.r["uk"])], self.threshold) if self.source == "joint" else None
        for lang in ("en", "uk"):
            if self.source != "joint" and lang == self.source:
                continue
            tgt = nan_list(self.r[lang])
            if self.source == "joint":  # per-language crossing, not a line through the minima (see bracket)
                at = None if br is None else tgt[br[0]] + br[2] * (tgt[br[1]] - tgt[br[0]])
            else:
                at = interpolate_at(src, tgt, self.threshold)
            out[f"r_{lang}_at_{self.threshold:.2f}"] = at
            if any(_ok(t) for t in tgt):
                out[f"auc_{lang}"], out["auc_covered"] = transfer_auc(src, tgt)
            else:  # target never scored: no curve, rather than a zero area
                out[f"auc_{lang}"] = None
        return out
