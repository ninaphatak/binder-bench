# binder-bench

**Does AlphaFold's interface confidence predict whether a designed protein binder
actually binds?**

Across the library as a whole, no.

Designers routinely filter de novo binder libraries by interface confidence
metrics, and BindCraft reports that interface PAE is a powerful binary predictor
of binding. This benchmark tests that claim against experimental binding data,
with the analysis pre-registered before any outcome was examined. All four
metrics sit at chance on the pre-registered population.

**Read the two sections on design classes before quoting that number.** The
library turns out to hold two kinds of design, and 37% of it was folded under a
configuration that cannot represent it. That does not overturn the headline, and
on one metric it points somewhere more interesting.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/headline_dark.png">
  <img alt="Left: ROC curves for four AlphaFold interface confidence metrics, all lying on the no-skill diagonal, AUC 0.460 to 0.512. Right: share of the top k designs that bind, against a 14% base rate; ipSAE reaches 80% at k=10 and decays to the base rate by k=100, while the other three metrics stay at or below the base rate throughout." src="results/figures/headline_light.png">
</picture>

<sub>Regenerate with `uv run --group figures python scripts/make_figures.py`. Both
panels are drawn from the same table the statistics read, and the ROC helper is
tested against the reported AUC so the picture cannot disagree with the
numbers.</sub>

---

## The result

The population is the 378 expressed designs from Adaptyv Bio's public EGFR binder
competition, Round 2. Fifty-three of them bind, a base rate of 14.0%. Each design
was folded fresh here with AlphaFold2-multimer v3, five models per design, and
scored on four interface confidence metrics.

**Claim A, binary discrimination: does the score separate binders from
non-binders?** No. Every 95% interval covers 0.5, and nothing survives
Benjamini-Hochberg correction across the metric family.

**Claim B, affinity ranking: does the score track dissociation constant among the
designs that do bind?** No. Every 95% interval covers 0. **Adaptyv Bio reported
this first**, in their own lessons preprint (bioRxiv 2025.04.17.648362v2,
Figure 11), in April 2025 on this same dataset. This project confirms it and adds
what that report lacked: an interval, a pre-registered censoring rule, and
uniformly re-predicted rather than inherited scores. Absence of significance is
not evidence of absence; a reported interval is a different claim. See
[`PRIOR_ART.md`](PRIOR_ART.md) section 4.

| metric | role | AUC | 95% CI | Spearman vs KD (n=44) | 95% CI |
|---|---|---|---|---|---|
| `pae_interface_mean` | primary | 0.460 | [0.384, 0.541] | -0.158 | [-0.449, 0.161] |
| `pae_interface_contacts_mean` | secondary | 0.478 | [0.394, 0.565] | -0.080 | [-0.383, 0.247] |
| `iptm` | secondary | 0.484 | [0.402, 0.568] | +0.110 | [-0.226, 0.409] |
| `ipsae` | secondary | 0.512 | [0.424, 0.604] | -0.012 | [-0.340, 0.306] |

Decile calibration curves are flat and non-monotone for all four, so these scores
behave neither as rankers nor as thresholds across their range.

**This is a powered null, not an underpowered shrug.** The achieved Hanley-McNeil
standard error is 0.042, against a forecast of 0.040 to 0.044 written into the
spec before the data were touched. An effect large enough to be useful as a
filter would have been detected.

The result therefore **contradicts** BindCraft's claim that interface confidence
is a strong binary predictor of binding, and **replicates** its claim that it does
not track affinity. Both were originally asserted from box plots without interval
estimates. Both now have intervals.

## The library holds two design classes, and we cannot fold the one that binds

**Exploratory, discovered after the pre-registered analysis was complete, and
reported because it is a disclosure obligation rather than a result.**

Cysteine count splits this library cleanly in two. 239 designs carry fewer than
four cysteines: de novo helical bundles with no natural homologs. 139 carry four
or more: disulfide-stabilised EGF-domain mimetics.

| cysteines | designs | binders | hit rate | our binder pLDDT | Adaptyv's pLDDT |
|---|---|---|---|---|---|
| 0 | 162 | 13 | 8.0% | 66.6 | 79.5 |
| 1 | 25 | 0 | 0.0% | 54.9 | 73.5 |
| 2 to 3 | 52 | 5 | 9.6% | 32.6 | 77.3 |
| 4 to 5 | 37 | 4 | 10.8% | 31.6 | 88.3 |
| 6 to 7 | 98 | 30 | **30.6%** | 31.0 | 86.9 |

Our pipeline folds the binder chain single-sequence. For a de novo design with no
homologs that is the correct protocol, and there our numbers track Adaptyv's
closely. For an EGF-domain mimetic it withholds the deep alignment that design
legitimately has, and AlphaFold cannot resolve disulfide topology without it.
Correlation between cysteine count and the gap between their scores and ours is
**+0.751**, and the two pipelines move in opposite directions with it: **-0.586**
for ours against **+0.352** for theirs.

**The confound is that the class we cannot fold is the class that binds.**
Disulfide-rich designs bind at 25.2% against 7.5%, because an EGF mimetic binds
EGFR for the reason EGF does. So **139 of 378 designs, 37% of the set and 66% of
all the binders, were scored by a configuration that cannot represent them**, and
the pipeline assigns its lowest confidence to the designs most likely to bind.
Anyone using these numbers should know that before they use them.

## Stratifying changes who the null belongs to

The same split applied to Claim A, binary discrimination. Reproduce with
`scripts/design_class_confound.py`.

| stratum | binders | `ipsae` (ours) | `iptm` (ours) | `iptm` (Adaptyv's) |
|---|---|---|---|---|
| cysteine-poor | 18 | **0.708 [0.526, 0.871]** | 0.594 [0.438, 0.738] | 0.527 [0.373, 0.676] |
| cysteine-rich | 35 | 0.512 [0.398, 0.622] | 0.451 [0.343, 0.558] | 0.521 [0.410, 0.633] |
| pooled | 53 | 0.512 [0.424, 0.604] | 0.484 [0.402, 0.568] | **0.636 [0.554, 0.715]** |

Two things fall out, in opposite directions.

**Adaptyv's own published discrimination does not survive stratification.** Their
lessons preprint reports ipTM ROC AUC 0.64 on these designs, and we reproduce it
at 0.636 pooled. Within each class it is 0.527 and 0.521, both covering 0.5. That
is Simpson's paradox: their pipeline scores cysteine-rich designs highly,
cysteine-rich designs bind more often, and pooling manufactures a discrimination
present in neither class. **Both strata are powered to find a real effect** -- at
a true AUC of 0.65 the Hanley-McNeil interval would clear 0.5 at 0.508 and 0.540
respectively -- so this is an informative null, not an underpowered one.

**And where our configuration is appropriate, ipSAE works.** Within cysteine-poor
designs, AUC 0.708 with an interval that excludes 0.5. The primary metric does
not, at 0.522 [0.378, 0.661]. That is consistent with the pre-registered ipSAE
top-10 result below, and it is the most promising lead in this project.

**It is also not claimable, and we are not claiming it.** The cysteine split was
found after every outcome was known. However mechanistically motivated it is,
that is a forking path, and the honest status of a post-hoc stratification is
"hypothesis for the next dataset", not "finding". It needs its own
pre-registration tested on designs this project has never touched.

## The one real exception

ipSAE carries information in its extreme tail only, which a global rank statistic
like AUC averages away. The values of k were fixed in advance.

| top k by ipSAE | binders | rate | hypergeometric p | enrichment |
|---|---|---|---|---|
| 10 | 8 | 80% | 3.3e-6 | 5.7x |
| 20 | 10 | 50% | 8.0e-5 | 3.6x |
| 50 | 12 | 24% | 0.03 | 1.7x |

Only one design ties the tenth-ranked value, so the cut is not an artifact of
where the line fell. The two metrics the field actually thresholds on show no such
tail: `pae_interface_mean` puts 1 binder in its top 10 and `iptm` puts 2, both at
or below the 14% base rate.

The practical reading is narrow but genuine: **do not use these scores to rank a
library, but the very top of an ipSAE ranking is worth ordering.** That ipSAE alone
shows this, while ipTM does not, is evidence for correcting ipTM's chain-size
dependence (Dunbrack lab, bioRxiv 2025.02.10.637595) rather than evidence about
confidence metrics in general.

## What the positive controls show

Two known EGFR binders were folded through the identical pipeline. Both recover
their crystallographic epitope well above chance, against reference sets from
PDB 1IVO and 1YY9, which is what validates the pipeline. Human EGF recovers
0.674 to 0.860 of its epitope across the five models (mean 0.772 against a
chance baseline of 0.078, so 9.9x). Cetuximab scFv recovers 0.320 to 0.800
(mean 0.536 against 0.122, so 4.4x) and over-predicts the interface, with
precision 0.11 to 0.24. Reproduce with `scripts/verify_controls.py`.

Both nevertheless score as non-binders, and **that is now explained rather than
merely noted**: Human EGF is a canonical EGF domain carrying six cysteines and
three disulfides, and cetuximab scFv carries four. Both sit in the cysteine-rich
class above. Their collapse is the clearest single instance of the confound, not
a separate problem with how the controls were chosen.

| control | KD | `pae_interface_mean` | `ipsae` | beats |
|---|---|---|---|---|
| Human EGF | 7.6 nM | 21.92 | 0.0123 | 55% / 52% of designs |
| Cetuximab scFv | 6.6 nM | 26.58 | 0.0000 | 7% / 0% of designs |

Cetuximab, the binding fragment of a licensed drug, sits at the **bottom of the
ipSAE ranking**: no design scores lower, and 60 of the 378 tie with it at
exactly 0.0000. ipSAE assigns its floor value to 61 of the 380 folded
molecules, a 6.6 nM binder among them, so it does not rank the bottom sixth of
the library at all. A confidence filter applied to these two controls would have
discarded both.

---

## Method

**Data.** Adaptyv Bio ran a public competition to design binders against EGFR and
published the experimental results. 1,131 designs were submitted, 400 were
assayed, 378 expressed. Binding is defined in `data/binds_definition.txt`; nine of
the 53 binders have KD pinned at the 1e-5 M assay ceiling and are handled as
censored.

**Folding.** 380 sequences (378 designs plus 2 positive controls), five
AlphaFold2-multimer v3 models each via ColabFold, on L40S GPUs on Modal. 1,900
predictions, zero failures, zero dropped. Total measured spend across the whole
project to date: **$47.56**.

**Metrics.** Interface PAE averaged over all binder-target residue pairs, interface
PAE restricted to contacting pairs, ipTM, and ipSAE (Dunbrack lab implementation,
vendored under `vendor/` with its MIT license). Plus an independent geometry pass
used for epitope recovery on the controls.

**Why AlphaFold2-multimer and not AlphaFold3.** AF2-multimer is the model whose
metrics gated which designs Adaptyv chose to assay, and BindCraft still runs on
AF2, so it is the model the claim under test is actually about. AlphaFold3 and the
Boltz line are untested here and are the obvious follow-up.

## How the analysis was protected from itself

A benchmark that is free to choose its own statistics after seeing the data can
produce whatever result its author prefers. The protections here are structural,
and the git history is the evidence:

- `ANALYSIS_PLAN.md` was committed **before any statistic was computed**. The
  commit timestamp is the point of it.
- Step 3 ran **once**. The join matched the pre-registration exactly: 378 designs,
  53 binders, 14.0% base rate.
- The k values for precision-at-k, the primary metric, the binding threshold, the
  denominator, and the censoring rule were all fixed in advance.
- The design selection arms are never pooled into a headline statistic. Adaptyv's
  tested 400 were not a random sample of the 1,131 submissions: 100 were chosen by
  a three-metric rank average and 300 were hand-curated for diversity, so pooling
  them would bake that selection into the answer.
- No confidence score computed by anyone else is ever used as the prediction.
  Every structure was folded here.

## Caveats

The full list is in [`results/README.md`](results/README.md). The three that most
affect how this should be read:

1. **Absolute values here are not comparable to published thresholds.** Interface
   PAE averages over every binder-target residue pair, and the EGFR ectodomain is
   621 residues, which inflates it. No literature threshold applies to these
   numbers. Every statistic in this project is therefore rank based.
2. **Both controls are in AlphaFold's training data.** They validate the pipeline
   and never the metric. Their low scores are more striking for it, not less.
3. **65% of designs have binder pLDDT below 50.** AlphaFold does not believe two
   thirds of these designs fold at all, which is context for what the interface
   scores are describing. As of 2026-12-14 that number has an explanation: it is
   concentrated in the disulfide-rich class our folding configuration cannot
   represent. See the design-class sections above.
4. **The predictions are faithful to the tool, and this is verified.** ColabFold
   prints pLDDT, pTM and ipTM for every query's best model, and those logs were
   captured for all 380 folds. Against our stored values: Spearman +0.9997, mean
   absolute difference 0.0025, which is the log's own two-decimal rounding. Run
   `scripts/verify_extraction_against_logs.py`. The gap against Adaptyv's numbers
   is a difference between prediction protocols, not a recording error on either
   side, and what their protocol was is not recoverable from their release.

---

## Reproduce

```bash
uv sync
uv run pytest        # 384 tests, no GPU, no network, about 30 seconds
uv run python scripts/run_step3.py --metrics results/tables/per_design_metrics.csv
uv run --group figures python scripts/make_figures.py   # redraws the figure above
```

The second command recomputes **every number in the tables above** from
`results/tables/per_design_metrics.csv`, which holds one row per folded design:
the five-model mean for each of the four metrics, the spread, and the model
count. No GPU, no Modal account, no network. It overwrites the committed tables
in place, so `git diff` after running it is the check: an empty diff means the
published result is exactly what this code produces from this data.

That table was exported from the fold records with
`scripts/export_per_design_metrics.py`. The records themselves, with the
structures and the raw PAE matrices, are gigabytes and live on a Modal Volume.
Re-folding from sequences needs a Modal account and roughly $38 of GPU time:

```bash
uv run modal run modal_app/fold.py          # 380 designs, five models each
uv run python scripts/run_step3.py --folds <dir>
```

Both paths apply the same population, the same refusals and the same estimator,
and a test asserts they agree.

## Layout

```
SPEC.md              the experiment spec, binding on the implementation
ANALYSIS_PLAN.md     pre-registered, committed before any statistic was computed
PRIOR_ART.md         what BindCraft, EvoBind2 and UnibindMD claim, and on what evidence
DECISIONS.md         running decision log, dated, one line each
results/README.md    full numbers and all caveats
scripts/             analysis entry points, including the reconciliation against
                     Adaptyv's published AUC, the design-class stratification,
                     and the check of our metrics against ColabFold's own logs
results/tables/      per-design metrics (the analysis input), plus AUC, CI,
                     Spearman, decile calibration and the summary JSON
results/figures/     the headline figure, light and dark
src/binder_bench/    pipeline: folding config, MSA, parsing, metrics, geometry, statistics
modal_app/           Modal app definitions
tests/               unit tests
data/                designs and submissions tables, target sequence, binding definition
```

Two working files addressed to the coding agent used on this project, `CLAUDE.md`
and a session handoff file, are not included here; a few `DECISIONS.md` entries
refer to them. `SPEC.md` and `ANALYSIS_PLAN.md` are the documents that govern the
science, and both are here.

## Status

Steps 0 through 3 are complete and the experiment has a result. The highest-value
remaining work is a **pre-registration for the design-class stratification above**,
tested on designs this project has not used, which is what would turn the ipSAE
result from a lead into a finding. Also open: the truncation analysis for the
non-random assay selection (`ANALYSIS_PLAN.md` section 2a), an unpaired-MSA
verification fold, re-folding the disulfide-rich class with an alignment for the
binder chain, evaluating the protein language model score that Adaptyv's preprint
reports as its best metric at AUC 0.72 and which is untested here, and a molecular
dynamics triage step that has not been started.

## Attribution

`vendor/ipsae.py` is the Dunbrack lab's ipSAE implementation, MIT licensed, with
its license retained at `vendor/IPSAE_LICENSE`.

Experimental binding data is from Adaptyv Bio's public EGFR binder design
competition and remains theirs under their own terms. The MIT license below
covers the code in this repository, not that data.

## License

MIT. See [`LICENSE`](LICENSE).
