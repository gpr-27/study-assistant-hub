"""Pure scoring functions for the evaluation suites (no I/O, no LLM, unit-tested)."""
from __future__ import annotations

import random
from typing import Callable, Iterable, Sequence


def mean(xs: Iterable[float]) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 7) -> tuple[float, float] | None:
    """95 % percentile bootstrap CI of the mean. ``None`` with fewer than two values."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def tool_scores(expected: Sequence[Iterable[str]], predicted: Sequence[Iterable[str]]) -> dict:
    """Tool-selection quality over multi-label turns: exact set match, micro and per-tool P/R/F1."""
    exp, pred = [set(e) for e in expected], [set(p) for p in predicted]
    if len(exp) != len(pred):
        raise ValueError("expected and predicted differ in length")
    count: Callable[[str], dict] = lambda t: prf(
        sum(t in e and t in p for e, p in zip(exp, pred)),
        sum(t not in e and t in p for e, p in zip(exp, pred)),
        sum(t in e and t not in p for e, p in zip(exp, pred)))
    per_tool = {t: count(t) for t in sorted(set().union(*exp, *pred))}
    micro = prf(*(sum(v[k] for v in per_tool.values()) for k in ("tp", "fp", "fn")))
    return {"exact_match": mean(float(e == p) for e, p in zip(exp, pred)), "micro": micro, "per_tool": per_tool}


def weighted_kappa(a: Sequence[int], b: Sequence[int], n_levels: int) -> float | None:
    """Quadratic-weighted Cohen's kappa for ordinal labels ``0..n_levels-1`` (1 = perfect, 0 = chance)."""
    if not a or len(a) != len(b):
        return None
    n = len(a)
    ha, hb = [a.count(i) for i in range(n_levels)], [b.count(i) for i in range(n_levels)]
    observed = sum((x - y) ** 2 for x, y in zip(a, b)) / n
    chance = sum(ha[i] * hb[j] * (i - j) ** 2 for i in range(n_levels) for j in range(n_levels)) / (n * n)
    return None if chance == 0 else 1.0 - observed / chance


def grading_scores(gold: Sequence[float], got: Sequence[float], tolerance: float = 0.2, levels: int = 5) -> dict:
    """Agreement between two lists of marks expressed as fractions 0..1."""
    if not gold or len(gold) != len(got):
        raise ValueError("gold and got must be non-empty and equally long")
    diffs = [g - h for h, g in zip(gold, got)]
    bucket = lambda xs: [min(levels - 1, int(x * (levels - 1) + 0.5)) for x in xs]  # noqa: E731
    return {"n": len(gold), "mae": mean(abs(d) for d in diffs), "bias": mean(diffs),
            "within_tolerance": mean(float(abs(d) <= tolerance + 1e-9) for d in diffs),
            "qwk": weighted_kappa(bucket(gold), bucket(got), levels)}


def check(results: dict, thresholds: dict) -> list[str]:
    """Compare ``{"suite.metric": value}`` with ``{"suite.metric": {"min"|"max": x}}``.

    Only suites that ran are checked, but a metric missing from a suite that DID run is a failure:
    a silently vanished metric must not look like a pass."""
    ran = {k.split(".", 1)[0] for k in results}
    bad = []
    for name, rule in thresholds.items():
        if name.split(".", 1)[0] not in ran:
            continue
        value = results.get(name)
        if value is None:
            bad.append(f"{name}: no value measured")
        elif "min" in rule and value < rule["min"]:
            bad.append(f"{name}: {value:.3f} is below the minimum {rule['min']}")
        elif "max" in rule and value > rule["max"]:
            bad.append(f"{name}: {value:.3f} is above the maximum {rule['max']}")
    return bad
