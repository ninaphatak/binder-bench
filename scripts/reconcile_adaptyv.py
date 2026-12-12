"""Reconcile this project's Claim A result with Adaptyv Bio's published AUC.

Implements ANALYSIS_PLAN.md section 6, committed before this script was
written. Section 6 is explicitly POST HOC and non-confirmatory. Nothing here
may enter a Claim A or Claim B statement, or any headline summary.

The disagreement: Adaptyv's lessons preprint (bioRxiv 2025.04.17.648362v2,
Table 2) reports ipTM ROC AUC 0.64 for binding on the 400 selected Round 2
designs. This project reports 0.4843, CI [0.4022, 0.5679], on the 378
expressed designs.

Section 6 names three candidate causes and this script tests the first two.

Row one of the 2x2 uses scores computed by someone else. CLAUDE.md forbids
those as OUR prediction and they are not used as one: row one reproduces
their analysis, in a subsection about their numbers.

Run:  uv run python scripts/reconcile_adaptyv.py
"""

from __future__ import annotations

import pandas as pd

from binder_bench.stats import auc, bootstrap_auc, spearman

# (their column, lower_is_better, our comparable column, their Table 2 value)
PAIRS = (
    ("iptm_adaptyv", False, "iptm", 0.64),
    ("plddt_adaptyv", False, "plddt_binder_mean", 0.66),
    ("pae_interaction_adaptyv", True, "pae_interface_mean", None),
)

RULE = """ANALYSIS_PLAN section 6 interpretation rule, fixed in advance:
  d >= 0.10 and mechanism CI excludes 0.5 -> denominator explains the gap
  d <  0.05, or mechanism CI includes 0.5 -> denominator does NOT explain it
  0.05 <= d < 0.10                        -> partial attribution"""


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet("data/designs.parquet")
    # float_precision="round_trip" is mandatory: DECISIONS.md 2026-11-23.
    m = pd.read_csv(
        "results/tables/per_design_metrics.csv", float_precision="round_trip"
    )
    full = d.merge(m, on="design_id", how="left", validate="1:1")
    entries = full[~full.is_control].copy()
    assert len(entries) == 400, len(entries)
    assert (~entries.expressed).sum() == 22
    # Adaptyv records the 22 as binding_call_raw "unknown", not "false".
    # Scoring them as non-binders is the choice under test, made explicitly.
    entries["binds_400"] = entries.binds.fillna(False).astype(bool)
    return full, entries


def main() -> None:
    full, d = load()
    expressed = d[d.expressed]
    assert len(expressed) == 378
    y = expressed.binds.to_numpy()
    rows: list[dict] = []

    def head(t: str) -> None:
        print()
        print("=" * 72)
        print(t)
        print("=" * 72)

    head("THE 2x2. Columns: which denominator. Rows: whose predictions.")
    print(f"{'metric':<24} {'Table 2':>8} {'378 expr':>18} {'400 all':>18} {'d':>8}")
    for their, lower, our, t2 in PAIRS:
        a = bootstrap_auc(expressed[their].to_numpy(), y, lower_is_better=lower)
        b = bootstrap_auc(
            d[their].to_numpy(), d.binds_400.to_numpy(), lower_is_better=lower
        )
        shown = f"{t2:.2f}" if t2 is not None else "n/a"
        print(
            f"{their:<24} {shown:>8} "
            f"{a.value:.4f} [{a.ci_low:.3f},{a.ci_high:.3f}] "
            f"{b.value:.4f} [{b.ci_low:.3f},{b.ci_high:.3f}] {b.value-a.value:>+8.4f}"
        )
        ours = bootstrap_auc(
            expressed[our].to_numpy(), y, lower_is_better=lower
        )
        print(
            f"{'  ours: ' + our:<24} {'':>8} "
            f"{ours.value:.4f} [{ours.ci_low:.3f},{ours.ci_high:.3f}] "
            f"{'not folded':>18} {'':>8}"
        )
        rows.append(
            {
                "their_metric": their,
                "our_metric": our,
                "preprint_table2_auc": t2,
                "theirs_378": a.value, "theirs_378_lo": a.ci_low,
                "theirs_378_hi": a.ci_high,
                "theirs_400": b.value, "theirs_400_lo": b.ci_low,
                "theirs_400_hi": b.ci_high,
                "denominator_effect_d": b.value - a.value,
                "ours_378": ours.value, "ours_378_lo": ours.ci_low,
                "ours_378_hi": ours.ci_high,
                "predictions_effect": a.value - ours.value,
            }
        )
    print()
    print(RULE)

    head("MECHANISM TEST: do the 22 non-expressing score worse than the 325\n"
         "designs that WERE made and failed to bind? Positives = the 22.")
    nonbind = d[~d.binds]
    assert len(nonbind) == 347, len(nonbind)
    is22 = (~nonbind.expressed).to_numpy()
    for their, lower, _, _ in PAIRS:
        m = bootstrap_auc(
            nonbind[their].to_numpy(), is22, lower_is_better=not lower
        )
        flag = "CONFIRMED" if m.ci_low > 0.5 else "not supported"
        print(f"{their:<24} AUC {m.value:.4f} [{m.ci_low:.4f},{m.ci_high:.4f}]  {flag}")

    head("DO THEIR SCORES AND OURS MEASURE THE SAME THING?\n"
         "Same 378 complexes, same metric names, two pipelines.")
    print(f"{'pair':<48} {'Spearman':>9}   their median   our median")
    for their, _, our, _ in PAIRS:
        sub = expressed[[their, our]].dropna()
        r = spearman(sub[their].to_numpy(), sub[our].to_numpy())
        print(
            f"{their + ' vs ' + our:<48} {r:>+9.3f}   "
            f"{expressed[their].median():>11.3f}   {expressed[our].median():>10.3f}"
        )

    head("CONTROL CHECK. Two positive controls, both genuine binders of this\n"
         "target, under OUR frozen configuration.")
    c = full[full.is_control]
    print(c[["design_id", "iptm", "ptm", "plddt_binder_mean",
             "pae_interface_mean", "ipsae"]].to_string(index=False))
    print()
    print("the 378 expressed competition designs, ours, for comparison:")
    print(expressed[["iptm", "ptm", "plddt_binder_mean", "pae_interface_mean",
                     "ipsae"]].median().to_string())

    head("IS THEIR DISCRIMINATION AN ENTRANT EFFECT?\n"
         "If strong entrants both designed better AND predicted better, their\n"
         "score is partly a proxy for entrant identity rather than for ipTM.")
    e = expressed.dropna(subset=["iptm_adaptyv"])
    print(f"{len(e)} designs from {e.username.nunique()} entrants")
    for label, col in (("theirs", "iptm_adaptyv"), ("ours", "iptm")):
        w = t = l = 0
        for _, g in e.dropna(subset=[col]).groupby("username"):
            pos, neg = g[g.binds][col].to_numpy(), g[~g.binds][col].to_numpy()
            if not len(pos) or not len(neg):
                continue
            for p in pos:
                for n in neg:
                    w, t, l = (w + (p > n), t + (p == n), l + (p < n))
        tot = w + t + l
        if tot:
            print(f"within-entrant AUC, {label:<7} {(w + 0.5 * t) / tot:.4f}  "
                  f"({tot} pairs, wins {w} ties {t} losses {l})")
    ent = e.groupby("username").agg(
        n=("binds", "size"), rate=("binds", "mean"),
        theirs=("iptm_adaptyv", "median"), ours=("iptm", "median")
    )
    ent = ent[ent.n >= 5]
    print(f"entrants with >=5 designs: {len(ent)}")
    print(f"Spearman(entrant hit rate, entrant median THEIR iptm) "
          f"{spearman(ent.rate.to_numpy(), ent.theirs.to_numpy()):+.3f}")
    print(f"Spearman(entrant hit rate, entrant median OUR   iptm) "
          f"{spearman(ent.rate.to_numpy(), ent.ours.to_numpy()):+.3f}")

    out = pd.DataFrame(rows)
    out.to_csv("results/tables/reconciliation_adaptyv.csv", index=False)
    print()
    print("wrote results/tables/reconciliation_adaptyv.csv")


if __name__ == "__main__":
    main()
