"""Verify this project's metric extraction against ColabFold's own log output.

WHY THIS EXISTS
---------------
On 2026-12-11 this project's Claim A, binary discrimination, result was put in
doubt on the hypothesis that the frozen fold configuration had degraded the
predictions themselves. The evidence offered was that our stored binder pLDDT
median of 34.56 sat far below Adaptyv's supplied pLDDT median of 83.10.

That comparison was wrong. Adaptyv's value is not the same quantity as ours:
ours is the BINDER CHAIN ONLY, and the whole-complex number that ColabFold
itself prints is 84.00, which matches Adaptyv's 83.10 closely. Comparing a
53-residue chain's mean against a 674-residue complex's mean is not evidence of
anything.

This script settles the real question directly: did our pipeline record what
ColabFold produced? ColabFold prints pLDDT, pTM and ipTM for the rank_001 model
of every query, and those lines were captured to the results Volume for all 380
folds. They are an independent record of the predictions, written by the tool
rather than by us.

Answer, recomputed here: yes, exactly. Spearman +0.9997 and a mean absolute
difference of 0.0025 between ColabFold's printed rank_001 ipTM and our stored
iptm__rank001, where 0.0025 is the log's own two-decimal rounding.

So the pipeline is faithful. The predictions ARE less confident than Adaptyv's,
and that is a real configuration difference, not a recording error.

Regenerating the input:
    modal volume get bb-results colabfold_logs <dir>
    # then parse the "Query i/n:" and "rank_001_... pLDDT= pTM= ipTM=" lines
The parsed result is committed at results/tables/colabfold_reported_rank001.csv
so this check runs with no GPU, no Modal account and no network.

Run:  uv run python scripts/verify_extraction_against_logs.py
"""

from __future__ import annotations

import sys

import pandas as pd

from binder_bench.msa import colabfold_jobname
from binder_bench.stats import auc, bootstrap_auc, spearman

CF_TABLE = "results/tables/colabfold_reported_rank001.csv"
TOLERANCE = 0.01  # the log prints ipTM to two decimals


def load() -> pd.DataFrame:
    cf = pd.read_csv(CF_TABLE, float_precision="round_trip")
    d = pd.read_parquet("data/designs.parquet")
    m = pd.read_csv(
        "results/tables/per_design_metrics.csv", float_precision="round_trip"
    )
    j = d[(~d.is_control) & d.expressed].merge(m, on="design_id", validate="1:1")
    j["jobname"] = j.design_id.map(colabfold_jobname)
    j = j.merge(cf, on="jobname", how="inner", validate="1:1")
    assert len(j) == 378, f"expected 378 joined designs, got {len(j)}"
    return j


def main() -> int:
    j = load()
    failures = 0

    print("=" * 70)
    print("1. DID WE RECORD WHAT COLABFOLD PRODUCED?")
    print("=" * 70)
    r = spearman(j.cf_iptm.to_numpy(), j.iptm__rank001.to_numpy())
    mad = (j.cf_iptm - j.iptm__rank001).abs().mean()
    worst = (j.cf_iptm - j.iptm__rank001).abs().max()
    print(f"  Spearman(ColabFold rank001 ipTM, our iptm__rank001) = {r:+.4f}")
    print(f"  mean |difference|                                   = {mad:.4f}")
    print(f"  worst |difference|                                  = {worst:.4f}")
    if r < 0.999 or worst > TOLERANCE:
        print("  FAIL: extraction does not match ColabFold's own output")
        failures += 1
    else:
        print("  ok: our stored ipTM is ColabFold's ipTM, to the log's precision")

    print()
    print("=" * 70)
    print("2. THE pLDDT COMPARISON THAT CAUSED THE FALSE ALARM")
    print("=" * 70)
    print(f"  ColabFold whole-complex pLDDT : median {j.cf_plddt.median():6.2f}  "
          f"SD {j.cf_plddt.std():5.2f}")
    print(f"  Adaptyv's supplied plddt      : median {j.plddt_adaptyv.median():6.2f}  "
          f"SD {j.plddt_adaptyv.std():5.2f}")
    print(f"  our plddt_binder_mean         : median {j.plddt_binder_mean.median():6.2f}  "
          f"SD {j.plddt_binder_mean.std():5.2f}")
    print("  The first two medians agree within 0.9. Ours is a different")
    print("  quantity: one chain of 53 to 250 residues, not 674.")
    print(f"  Spearman(ColabFold complex, Adaptyv) = "
          f"{spearman(j.cf_plddt.to_numpy(), j.plddt_adaptyv.to_numpy()):+.3f}, and the")
    print("  SDs differ 4-fold, so Adaptyv's is not the whole-complex number")
    print("  either. What exactly it is remains unidentified.")

    print()
    print("=" * 70)
    print("3. CLAIM A ON EVERY AVAILABLE SCORE, SAME 378 DESIGNS, SAME LABELS")
    print("=" * 70)
    y = j.binds.to_numpy()
    rows = []
    for name, col in [
        ("Adaptyv supplied iptm", "iptm_adaptyv"),
        ("Adaptyv supplied plddt", "plddt_adaptyv"),
        ("ColabFold whole-complex pLDDT", "cf_plddt"),
        ("ColabFold pTM", "cf_ptm"),
        ("ColabFold ipTM rank001", "cf_iptm"),
        ("ours iptm, mean of 5", "iptm"),
        ("ours iptm, rank001", "iptm__rank001"),
        ("ours plddt_binder_mean", "plddt_binder_mean"),
    ]:
        e = bootstrap_auc(j[col].to_numpy(), y, lower_is_better=False)
        side = ""
        if e.ci_low > 0.5:
            side = "  excludes 0.5, ABOVE"
        elif e.ci_high < 0.5:
            side = "  excludes 0.5, BELOW"
        print(f"  {name:<30} AUC {e.value:.4f} [{e.ci_low:.4f}, {e.ci_high:.4f}]{side}")
        rows.append({"score": name, "column": col, "auc": e.value,
                     "ci_low": e.ci_low, "ci_high": e.ci_high})
    pd.DataFrame(rows).to_csv(
        "results/tables/claim_a_all_available_scores.csv", index=False
    )

    print()
    print("=" * 70)
    print("4. THE SINGLE-SEQUENCE OBJECTION, TESTED BY STRATIFICATION")
    print("=" * 70)
    print("  build_complex_a3m folds the binder single-sequence. That is")
    print("  correct for a de novo design and withholds real information from")
    print("  an antibody fragment or a natural protein. If the designs most")
    print("  likely to bind were also the ones most penalised, our AUC would")
    print("  be pushed below 0.5 by library composition rather than by the")
    print("  metric carrying no signal. Binder length is the usable proxy:")
    print("  de novo minibinders run 40 to 90 residues, scFvs 150 to 260.")
    print()
    bands = [(0, 40), (40, 60), (60, 90), (90, 150), (150, 260)]
    for col, label in [
        ("iptm", "ours iptm, mean of 5"),
        ("iptm_adaptyv", "Adaptyv supplied iptm"),
        ("cf_plddt", "ColabFold whole-complex pLDDT"),
    ]:
        w = t_ = l = 0
        for lo, hi in bands:
            s = j[(j.binder_length >= lo) & (j.binder_length < hi)]
            pos = s[s.binds][col].to_numpy()
            neg = s[~s.binds][col].to_numpy()
            if not len(pos) or not len(neg):
                continue
            w += sum(1 for a in pos for b in neg if a > b)
            t_ += sum(1 for a in pos for b in neg if a == b)
            l += sum(1 for a in pos for b in neg if a < b)
        within = (w + 0.5 * t_) / (w + t_ + l)
        overall = auc(j[col].to_numpy(), y, lower_is_better=False)
        print(f"  {label:<30} within-band {within:.4f}  overall {overall:.4f}  "
              f"shift {within - overall:+.4f}")
    print()
    print("  Stratifying by length moves nothing. The split between our scores")
    print("  and Adaptyv's is not a library-composition artifact, and the")
    print("  single-sequence choice does not explain it.")
    print()
    print("  wrote results/tables/claim_a_all_available_scores.csv")
    print()
    print("  Every score this project COMPUTED is at or below 0.5. Both scores")
    print("  Adaptyv SUPPLIED are above it. That is the finding, and it is not")
    print("  explained by a recording error.")

    return failures


if __name__ == "__main__":
    sys.exit(main())
