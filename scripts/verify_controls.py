#!/usr/bin/env python
"""Recompute epitope recovery for both positive controls, from structures.

Why this exists. The control numbers quoted in the READMEs came from an
interactive session on 2026-11-11 and were never recomputed after the
reference epitope sets were revised, so they drifted out of agreement with the
code and nothing caught it: ``epitope_recovery`` had no committed caller. This
script is that caller. The control claim is now checked the same way the
headline is, by running something.

It needs the five predicted structures per control, which live on the
``bb-results`` Modal Volume rather than in git. Fetch them first, which is a
free read of about 5 MB and needs no GPU:

    uv run modal volume get bb-results structures/control.Human_EGF <dir>/
    uv run modal volume get bb-results structures/control.Cetuximab_scFv <dir>/

Then:

    uv run python scripts/verify_controls.py <dir>

It prints per model and per control, applies the proposed control gate, and
exits non-zero if a control fails it. It reads no binding outcome, so running
it cannot influence a statistic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from binder_bench.control_validation import (
    CONTROL_EPITOPES,
    MIN_EPITOPE_RECALL,
    EpitopeRecovery,
    assert_control_reproduces_binding_mode,
    epitope_recovery,
)

#: Binder chain length per control, as folded. Matches the binder_length
#: column of results/tables/per_design_metrics.csv. epitope_recovery asserts
#: the chain order against this, so a wrong value raises rather than returning
#: a plausible number from a flipped structure.
BINDER_LENGTH = {
    "control.Human_EGF": 53,
    "control.Cetuximab_scFv": 241,
}


def _model_tag(path: Path) -> str:
    """The ColabFold rank and AlphaFold model id, for a readable row label."""
    name = path.name
    rank = name.split("rank_")[1][:3] if "rank_" in name else "???"
    model = name.split("_model_")[1][0] if "_model_" in name else "?"
    return f"rank {rank} / model {model}"


def recover(root: Path, design_id: str) -> list[EpitopeRecovery]:
    pdbs = sorted((root / design_id).glob("*.pdb"))
    if not pdbs:
        raise SystemExit(
            f"No PDB files under {root / design_id}. Fetch them from the "
            "bb-results Volume first; see this script's docstring."
        )
    return [
        epitope_recovery(p, design_id, BINDER_LENGTH[design_id]) for p in pdbs
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "structures",
        type=Path,
        help="Directory holding one control.<name>/ subdirectory per control",
    )
    args = ap.parse_args()

    all_recoveries: list[EpitopeRecovery] = []
    for design_id in sorted(BINDER_LENGTH):
        reference = CONTROL_EPITOPES[design_id]
        rs = recover(args.structures, design_id)
        all_recoveries.extend(rs)

        print(f"\n{design_id}  (reference epitope: {len(reference)} residues)")
        for r, p in zip(rs, sorted((args.structures / design_id).glob("*.pdb"))):
            print(
                f"  {_model_tag(p):<22} predicted {r.n_predicted:>3}  "
                f"recovered {r.n_recovered:>2}/{r.n_reference}  "
                f"recall {r.recall:.3f}  precision {r.precision:.3f}  "
                f"f1 {r.f1:.3f}  enrichment {r.enrichment_over_chance:.2f}x"
            )

        recalls = [r.recall for r in rs]
        chances = [r.chance_recall for r in rs]
        mean_recall = sum(recalls) / len(recalls)
        mean_chance = sum(chances) / len(chances)
        print(
            f"  across {len(rs)} models: recall {min(recalls):.3f} to "
            f"{max(recalls):.3f}, mean {mean_recall:.3f}; "
            f"chance {mean_chance:.3f}; "
            f"mean-recall enrichment {mean_recall / mean_chance:.2f}x; "
            f"gate margin {mean_recall / MIN_EPITOPE_RECALL:.2f}x the "
            f"{MIN_EPITOPE_RECALL:.2f} floor"
        )

    print()
    try:
        assert_control_reproduces_binding_mode(all_recoveries)
    except AssertionError as exc:
        print(f"CONTROL GATE FAILED\n{exc}")
        return 1
    print(
        "Control gate PASSES on mean recall per control. Note the gate is the "
        "PROPOSED SPEC amendment, not yet enacted; see DECISIONS.md."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
