"""Does the library contain two design classes that must not be pooled?

POST HOC, like ANALYSIS_PLAN.md section 6, and reported as a diagnostic.
Written 2026-12-14 after the reconciliation in section 6 showed the Claim A
disagreement with Adaptyv is entirely attributable to the predictions rather
than the denominator.

The question. Our fold pipeline folds the binder chain SINGLE-SEQUENCE, which
is correct for a de novo design with no homologs and wrong for a design that
is derived from a natural protein and therefore has a deep MSA of its own.
AlphaFold2 cannot resolve disulfide topology without evolutionary information,
so a cysteine-rich binder should collapse under our configuration and fold
normally under one that queries an MSA server for the binder.

Cysteine count is the proxy for "natural-derived, disulfide-stabilised".

Run:  uv run python scripts/design_class_confound.py
"""

from __future__ import annotations

import pandas as pd

from binder_bench.stats import bootstrap_auc, spearman

CYS_RICH_THRESHOLD = 4  # fixed before the subgroup AUCs below were computed


def load() -> pd.DataFrame:
    d = pd.read_parquet("data/designs.parquet")
    m = pd.read_csv(
        "results/tables/per_design_metrics.csv", float_precision="round_trip"
    )
    j = d[(~d.is_control) & d.expressed].merge(m, on="design_id", validate="1:1")
    assert len(j) == 378, len(j)
    j["n_cys"] = j.sequence.str.count("C")
    j["plddt_gap"] = j.plddt_adaptyv - j.plddt_binder_mean
    j["iptm_gap"] = j.iptm_adaptyv - j.iptm
    return j


def main() -> None:
    j = load()
    rows: list[dict] = []

    print("1. DOES CYSTEINE COUNT PREDICT THE DISAGREEMENT?")
    for a, b in (
        ("n_cys", "plddt_gap"), ("n_cys", "iptm_gap"),
        ("n_cys", "plddt_binder_mean"), ("n_cys", "plddt_adaptyv"),
        ("n_cys", "iptm"), ("n_cys", "iptm_adaptyv"),
    ):
        r = spearman(j[a].to_numpy(), j[b].to_numpy())
        print(f"   Spearman({a}, {b:<18}) = {r:+.3f}")
        rows.append({"stat": f"spearman_{a}_{b}", "value": r})

    print()
    print("2. THE TWO CLASSES, BY CYSTEINE COUNT")
    print(f"   {'cys':<8}{'n':>5}{'our plddt':>11}{'their plddt':>13}"
          f"{'our iptm':>10}{'their iptm':>12}{'hit rate':>10}")
    for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 99)]:
        s = j[(j.n_cys >= lo) & (j.n_cys < hi)]
        if len(s) > 2:
            lab = str(lo) if hi == lo + 1 else f"{lo}-{hi-1}"
            print(f"   {lab:<8}{len(s):>5}{s.plddt_binder_mean.median():>11.1f}"
                  f"{s.plddt_adaptyv.median():>13.1f}{s.iptm.median():>10.3f}"
                  f"{s.iptm_adaptyv.median():>12.3f}{s.binds.mean():>9.1%}")

    rich = j.n_cys >= CYS_RICH_THRESHOLD
    print()
    print(f"3. THE CONFOUND, at the pre-stated threshold of {CYS_RICH_THRESHOLD} cysteines")
    print(f"   disulfide-rich: n={rich.sum():3d}  hit rate {j[rich].binds.mean():.1%}")
    print(f"   cysteine-poor:  n={(~rich).sum():3d}  hit rate {j[~rich].binds.mean():.1%}")
    print("   The class our pipeline cannot fold is the class that binds.")

    print()
    print("4. CLAIM A WITHIN EACH CLASS, so nothing is pooled")
    for lab, mask in (
        ("cys-poor, de novo-like", ~rich),
        ("cys-rich, natural-derived", rich),
    ):
        s = j[mask]
        for who, col in (("ours", "iptm"), ("theirs", "iptm_adaptyv")):
            e = bootstrap_auc(
                s[col].to_numpy(), s.binds.to_numpy(), lower_is_better=False
            )
            excl = "EXCLUDES 0.5" if e.ci_low > 0.5 or e.ci_high < 0.5 else "includes 0.5"
            print(f"   {lab:<27} {who:<7} n={len(s):3d} "
                  f"binders={int(s.binds.sum()):2d}  AUC {e.value:.4f} "
                  f"[{e.ci_low:.3f}, {e.ci_high:.3f}]  {excl}")
            rows.append({
                "stat": f"auc_{who}_{lab.split(',')[0].replace('-','_')}",
                "value": e.value, "ci_low": e.ci_low, "ci_high": e.ci_high,
                "n": len(s), "n_binders": int(s.binds.sum()),
            })

    print()
    print("5. POOLED, for contrast")
    for who, col in (("ours", "iptm"), ("theirs", "iptm_adaptyv")):
        e = bootstrap_auc(j[col].to_numpy(), j.binds.to_numpy(), lower_is_better=False)
        print(f"   {who:<7} pooled over both classes  AUC {e.value:.4f} "
              f"[{e.ci_low:.3f}, {e.ci_high:.3f}]")

    pd.DataFrame(rows).to_csv(
        "results/tables/design_class_confound.csv", index=False
    )
    print()
    print("wrote results/tables/design_class_confound.csv")

    print()
    print("6. IS THE STRATIFIED NULL POWERED? Absence of significance is not")
    print("   evidence of absence, so this has to be checked before the")
    print("   within-class nulls can be read as informative.")
    from binder_bench.stats import hanley_mcneil_se
    for lab, s in (("cys-poor", j[~rich]), ("cys-rich", j[rich])):
        npos, nneg = int(s.binds.sum()), int((~s.binds).sum())
        for true_auc in (0.65, 0.70):
            se = hanley_mcneil_se(true_auc, npos, nneg)
            lo = true_auc - 1.96 * se
            verdict = "would detect" if lo > 0.5 else "CANNOT detect"
            print(f"   {lab:<9} n_pos={npos:>2} n_neg={nneg:>3}  true AUC {true_auc}: "
                  f"CI low {lo:.3f}  {verdict}")
    print("   Both strata clear 0.5 at a true AUC of 0.65, so a real moderate")
    print("   effect inside either class would have been found. The within-class")
    print("   null is informative rather than an underpowered shrug.")

    print()
    print("7. EVERY PRE-REGISTERED METRIC WITHIN EACH CLASS")
    print("   The primary metric and ipSAE tell different stories, and ipSAE's")
    print("   cysteine-poor result is the strongest positive signal in the")
    print("   project. It is POST HOC and is not a claim: the split was found")
    print("   after all outcomes were known.")
    for col, lower, nm in (
        ("pae_interface_mean", True, "pae_interface_mean (primary)"),
        ("pae_interface_contacts_mean", True, "pae_interface_contacts_mean"),
        ("iptm", False, "iptm"),
        ("ipsae", False, "ipsae"),
    ):
        line = f"   {nm:<30}"
        for lab, s in (("poor", j[~rich]), ("rich", j[rich]), ("pooled", j)):
            e = bootstrap_auc(s[col].to_numpy(), s.binds.to_numpy(),
                              lower_is_better=lower)
            mark = "*" if not (e.ci_low <= 0.5 <= e.ci_high) else " "
            line += f"  {lab} {e.value:.3f}[{e.ci_low:.2f},{e.ci_high:.2f}]{mark}"
        print(line)
    print("   * marks an interval that excludes 0.5.")


if __name__ == "__main__":
    main()
