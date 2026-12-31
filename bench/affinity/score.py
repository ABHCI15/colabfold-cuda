"""Report per-target and macro results from complete 50-compound blocks.

Exits 1 if Fast and FP32 disagree beyond RHO_FLOOR or TOP10_FLOOR over the cohort.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from itertools import groupby
from pathlib import Path

from prepare import records

ARMS = ("torch", "float32", "fast")

# What --fast-affinity must not do is reorder the screen. README.md reports the two
# runs of this binary agreeing over the eight targets at rho 0.9964 (binding
# probability) and 0.9944 (affinity score), and sharing 70 of the 80 top-ten
# selections, so those three carry a floor. Neither floor is published: each is set
# far under the reported run so a different card, CUDA version or build cannot fail a
# clean one. A rank correlation over 1,000 paired compounds and a top-ten overlap
# catch different faults - swapping only ranks 1-10 with 11-20 empties the overlap
# while moving rho by about 1e-5 - so neither floor substitutes for the other.
RHO_FLOOR = 0.95
GATED_RHO = ("prob_rho", "value_rho")
# 70 of 80 shared on the reported run; this allows four times that disagreement.
TOP10_FLOOR = 40

# The remaining agreement numbers stay reported only, on purpose:
#   *_mae, max_value_diff - in probability and log10(IC50/uM) units. A constant shift
#     in the affinity score is exactly what a precision or kernel change may legitimately
#     produce, and there is no published tolerance to tell an acceptable one from a fault.
#   *_auroc, *_ef1 - screening quality of the model and its weights, not of this switch.


def metrics(scores, labels):
    scores = list(scores)
    labels = list(labels)
    n = len(labels)
    if len(scores) != n:
        raise ValueError(f"scores and labels length mismatch: {len(scores)} != {n}")
    k = n // 100
    if k <= 0:
        raise ValueError(f"need at least 100 compounds for EF1%, got {n}")
    if any(type(label) is not int or label not in (0, 1) for label in labels):
        raise ValueError("labels must be integer 0 or 1")
    if any(not finite_number(s) for s in scores):
        raise ValueError("scores must be finite numbers")
    active = sum(labels)
    if not 0 < active < n:
        raise ValueError(f"need both active and inactive compounds, got {active}/{n} active")
    below = n - active
    wins = hits = seen = 0
    for _, group in groupby(sorted(zip(scores, labels), reverse=True), key=lambda pair: pair[0]):
        ys = [y for _, y in group]
        pos = sum(ys)
        neg = len(ys) - pos
        below -= neg
        wins += pos * (below + neg / 2)
        hits += pos * min(1, max(0, k - seen) / len(ys))
        seen += len(ys)
    return wins / (active * (n - active)), (hits / k) / (active / n), hits


def ranks(values):
    result = [0.0] * len(values)
    start = 0
    for _, g in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        ids = list(g)
        for i in ids:
            result[i] = start + (len(ids) + 1) / 2
        start += len(ids)
    return result


def finite_number(x):
    # JSON booleans compare equal to 0 and 1 in Python.
    return type(x) in (int, float) and math.isfinite(x)


def score(root, t, rows):
    names = [t + "_" + r["cid"] for r in rows]
    if len(rows) != 1000 or len(set(names)) != 1000:
        raise ValueError(f"{t}: expected 1000 unique compounds")
    y = [int(r["active"]) for r in rows]
    if sum(y) != 125 or any(label not in (0, 1) for label in y):
        raise ValueError(t)
    result = {}
    scores = {}
    for arm in ARMS:
        data = {}
        seconds = 0
        for i in range(20):
            p = root / t / f"{i:02d}_{arm}.json"
            d = json.loads(p.read_text())
            if d["arm"] != arm or set(d["scores"]) != set(names[i * 50 : i * 50 + 50]):
                raise ValueError(p)
            wall = d["wall"]
            if not finite_number(wall) or wall <= 0:
                raise ValueError(f"{p}: invalid wall time")
            for name, entry in d["scores"].items():
                rc = entry.get("rc", 0)
                if (
                    "error" in entry or type(rc) is not int or rc != 0
                    or not finite_number(entry.get("prob")) or not 0 <= entry["prob"] <= 1
                    or not finite_number(entry.get("value"))
                ):
                    raise ValueError(f"{p}: invalid prediction for {name}")
            data.update(d["scores"])
            seconds += wall
        prob = [data[n]["prob"] for n in names]
        scores[arm] = data
        auc, ef, hits = metrics(prob, y)
        result.update(
            {arm + "_seconds": seconds / len(y), arm + "_auroc": auc, arm + "_ef1": ef, arm + "_hits": hits}
        )
    for field in ("prob", "value"):
        values = {a: [scores[a][n][field] for n in names] for a in ARMS}
        ranked = {a: ranks(v) for a, v in values.items()}
        for a, b in (("float32", "torch"), ("fast", "torch"), ("fast", "float32")):
            prefix = field if b == "float32" else f"{a}_vs_boltz_{field}"
            try:
                result[prefix + "_rho"] = statistics.correlation(ranked[a], ranked[b])
            except statistics.StatisticsError as e:
                raise ValueError(f"{t}: constant {field} predictions for {a} vs {b}") from e
            result[prefix + "_mae"] = statistics.mean(abs(x - y) for x, y in zip(values[a], values[b]))
    # Preserve the input order when two probabilities tie.
    top = [set(sorted(names, key=lambda n: -scores[a][n]["prob"])[:10]) for a in ("float32", "fast")]
    result["shared_top10"] = len(top[0] & top[1])
    result["max_value_diff"] = max(
        abs(scores["float32"][n]["value"] - scores["fast"][n]["value"]) for n in names
    )
    # Even finite block times and affinity values can overflow in sums and differences.
    for metric, value in result.items():
        if not math.isfinite(value):
            raise ValueError(f"{t}: non-finite {metric}")
    return result


def aggregate(k):
    if k.endswith("_hits") or k == "shared_top10":
        return sum
    if k == "max_value_diff":
        return max
    return statistics.mean


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", type=Path)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    with args.cohort.open() as f:
        cohort = list(csv.DictReader(f))
    table = {}
    for t, ids in records("subset.txt").items():
        rows = [r for r in cohort if r["target"] == t]
        if [r["cid"] for r in rows] != ids:
            raise ValueError(t)
        table[t] = score(args.root, t, rows)
    cols = list(next(iter(table.values())))
    print("target", *cols, sep=",")
    for target, row in table.items():
        print(target, *row.values(), sep=",")
    overall = {k: aggregate(k)(r[k] for r in table.values()) for k in cols}
    print("overall", *overall.values(), sep=",")
    bounds = [(k, RHO_FLOOR) for k in GATED_RHO] + [("shared_top10", TOP10_FLOOR)]
    # A renamed metric must break the gate loudly rather than quietly stop gating.
    if missing := [k for k, _ in bounds if k not in overall]:
        raise ValueError(f"gated metrics absent from the table: {missing}")
    # Written to stderr: stdout is the CSV the README documents.
    # "not >=" also fails an unordered value, whatever reaches this point.
    fails = [(k, floor) for k, floor in bounds if not overall[k] >= floor]
    for k, floor in fails:
        print(f"FAIL {k} {overall[k]:.4f} (Fast vs FP32, floor {floor:g})", file=sys.stderr)
    print(
        "FAIL" if fails else "PASS",
        "(Fast vs FP32 " + ", ".join(f"{k} >= {f:g}" for k, f in bounds) + ")",
        file=sys.stderr,
    )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
