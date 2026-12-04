"""Hypothesis checks (masterplan 1.4): each checked on AP against its fixed rule and reported as held or not
held, with the numbers behind it. Not formal tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _mean(x):
    x = np.asarray(list(x), dtype=float)
    return float(x.mean()) if x.size else float("nan")


def check_all(per_topic: pd.DataFrame, per_query: pd.DataFrame, metric="AP") -> dict:
    out = {}
    models = set(per_topic["model"])
    wmeans = per_query.groupby(["model", "wording"])[metric].mean() if not per_query.empty else pd.Series(dtype=float)

    def wm(m, w):
        return float(wmeans.get((m, w), float("nan")))

    if {"S1", "S3"} <= models:
        nums = {m: {w: wm(m, w) for w in ("clinical", "lay", "misspelling")} for m in ("S1", "S3")}
        held = all(nums[m]["lay"] < nums[m]["clinical"] and nums[m]["misspelling"] < nums[m]["clinical"]
                   for m in ("S1", "S3"))
        out["wording"] = {"held": bool(held), "numbers": nums,
                          "rule": "S1 and S3: lay < clinical and misspelling < clinical (mean AP over topics)"}
    else:
        out["wording"] = {"held": None, "note": "S1 or S3 missing"}

    def topic_diff(a, b):
        piv = per_topic.pivot_table(index="topic_id", columns="model", values=metric)
        if a not in piv or b not in piv:
            return None
        types = per_topic.drop_duplicates("topic_id").set_index("topic_id")["question_type"]
        return (piv[a] - piv[b]).dropna(), types

    def wording_diff(a, b):
        piv = per_query.pivot_table(index=["topic_id", "wording"], columns="model", values=metric)
        d = (piv[a] - piv[b]).groupby(level="wording").mean()
        return d

    r = topic_diff("S2", "S1")
    if r is not None:
        d, types = r
        sel = types.reindex(d.index).isin(["NEG", "ABB"])
        wd = wording_diff("S2", "S1")
        target, others = _mean(d[sel]), _mean(d[~sel])
        sh = float(wd.get("shorthand", np.nan))
        oth = _mean(v for k, v in wd.items() if k != "shorthand")
        out["s2_negation_shorthand"] = {
            "held": bool(target > others and sh > oth),
            "numbers": {"S2-S1 on NEG+ABB topics": target, "S2-S1 on other topics": others,
                        "S2-S1 on shorthand": sh, "S2-S1 on other wordings": oth},
            "rule": "S2-S1 larger on NEG+ABB topics than the others AND larger on shorthand than the other four"}
        lay = float(wd.get("lay", np.nan))
        oth_lay = _mean(v for k, v in wd.items() if k != "lay")
        out["s2_lay"] = {"held": bool(lay > oth_lay), "numbers": {"S2-S1 on lay": lay,
                                                                  "S2-S1 on other wordings": oth_lay},
                         "rule": "S2-S1 larger on lay wording than the mean of the other four"}
    else:
        out["s2_negation_shorthand"] = out["s2_lay"] = {"held": None, "note": "S1 or S2 missing"}

    for m in ("S5a", "S5b"):
        r = topic_diff(m, "S4")
        key = f"s5_long_inferential_{m}"
        if r is None:
            out[key] = {"held": None, "note": f"{m} or S4 missing"}
            continue
        d, types = r
        sel = types.reindex(d.index).isin(["LNL", "INF"])
        target, others = _mean(d[sel]), _mean(d[~sel])
        out[key] = {"held": bool(target > others),
                    "numbers": {f"{m}-S4 on LNL+INF topics": target, f"{m}-S4 on other topics": others},
                    "rule": f"{m}-S4 larger on LNL and INF topics than on the others"}
    return out
