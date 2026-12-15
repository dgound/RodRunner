# Replication QC automatic calibration

The production drivers run replication QC with automatic, data-specific null
calibration. No hand-labeled crop set or prebuilt calibration JSON is required.
The result is written directly to
`localizations_640_replication_qc.csv`, which is the sidecar consumed by
`drift_correct.py`.

## Decision procedure

### Mask-aware v2

**A supported single means one visible spot.** Before the optimizer update,
the `supported_m1_v2` rule recovered 393 of 744 simulated singles on the
[12/08 benchmark](../results/diagnostics/single_evidence_1208/README.md).
It also classified 205 of 412 pairs at 100 nm as single. The rule cannot
establish molecular copy number. Use caution with prevalence estimates.

The standard driver enables `--mask-aware-qc`. On both observed images
and bootstrap replicates the fitter tries the saved one-spot initialization
and the brightest voxel owned by the same cell. It keeps the converged M1
fit with lower residual sum of squares on the same voxels. If neither
start converges, the solver retries the best finite iterate. During
recovery it holds blocked parameter steps at their bounds and solves for
the remaining steps. The objective still checks the exact mask support.

M2 starts with the original four amplitude splits and positions. Recovery
stops as soon as a converged fit satisfies `SSE2 <= SSE1 * (1 + 1e-6)`.

1. At the two original positions, retain M1 and project its residual onto
   a unit Gaussian. Try positive amplitudes only.
2. Search more of the crop. Keep one positive residual peak per occupied
   bin of a 4 × 4 × 4 grid and rank by predicted residual reduction.
   Try up to two positions with the bounded solver. When a positive
   projection is unavailable, retry an original split with that solver.
3. Resume the best finite stalled M2 fit once if necessary.

All retries use the same voxels, parameter bounds, convergence tolerances
and confirmation tests. Exhausted searches return a fit failure with an
unknown spot count. `fit2_n_starts` counts executed M2 attempts, up to
nine. A missing input localization never creates a fit. The legacy mode
retains its original behavior. The calibration version and model policy
identify the new optimizer as `bounded_recovery_v1`. Recompute automatic
calibration with the same optimizer when producing new calls.

The sidecar retains the raw comparison metrics, records the reason in
`spot_evidence_reason` and supplies one of the following conclusions.

| Evidence | Spot count | Use |
| --- | --- | --- |
| `confirmed` | 2 | A pair passed the physical checks and configured calibration |
| `supported_single` | 1 | M1 has affirmative support and both the saved coordinate and refit are usable |
| `unresolved`, failed fit or ambiguous ownership | blank | Neither an anchor nor a doublet |

The former single rule required BIC to favor M1 by 20. In correlated
noise even a weak second component could improve BIC substantially.
The BIC threshold for doublets remains unchanged. A single now requires
all of the following empirical checks.

- M1 and M2 converge on common support with finite comparisons. The M2
  residual sum of squares cannot exceed M1's beyond numerical tolerance.
  Both M2 centers need support. Lower width bounds and upper XY width
  bounds disqualify the comparison. Physical doublet candidates that
  subsequently fail a confirmation gate remain unresolved.
- The M1 amplitude is at least five times its residual RMS
  (`sqrt(sse1 / n_voxels)`). The saved and refitted centers pass ownership
  checks. The saved coordinate must pass its usability flag when present.
  Their 3D distance, scaling each axis by the M1 sigma on that axis, is
  at most 0.5.
- The larger XY sigma is at most 400 nm and at most 1.5 times the smaller.
  The crop spans at least three axial sigmas from first to last plane.
  The 400 nm limit applies to **width**. The doublet separation setting
  remains 500 nm in the standard run.
- The weaker component has less than half the stronger one's amplitude.
  Adding a second component reduces residual power by at most 20%.
  When the residual has a distinct lobe the weaker component must be at
  most three times the M1 residual RMS. If a fitted center hits a crop
  bound, the limits tighten to twice that RMS and a 5% reduction.

The sidecar identifies the rule in `single_evidence_policy` and gives a
decision reason in `spot_evidence_reason`. The automatic calibration JSON
records these single limits separately from doublet calibration. The
single rule carries no formal false-discovery guarantee.

The classifier visits Ori, Ter and then the intervening loci. A confirmed
Ori with unresolved Ter is indeterminate for completion. An unresolved
interior locus censors the front. An unresolved location cannot establish
a confident single for a theta or train a salvage cutoff. A shortage of
complete single walks can leave the salvage calibration unavailable.
The driver retains its existing movement and unresolved-doublet filters.

Regenerate QC from the original registered masks, raw crops and
localizations, followed by classification, merge, salvage and topology.
Old fitted parameters cannot reproduce the alternate initialization.
The standard merge checks the sidecar headers for consistent policies.
Fit new salvage cutoffs whenever the single rule changes.
Avoid pooling classifications and topology outputs across generations.

### Doublet calibration

For each timepoint, `replication_qc.py` first applies the existing physical and
fit-quality gates. Calls that pass those gates are provisional candidates.
Their candidate-matched null scores are calibrated as one family:

1. Use the refitted common-support one-spot model (M1) as the null signal.
2. Subtract M1 from the real crop and center the residuals on the owning-mask
   plus physical-shell support.
3. Apply mean-zero, unit-variance Mammen multipliers in spatial blocks. This
   retains the observed mask, background, heteroskedastic residual amplitudes,
   and short-range residual structure while enforcing a one-spot signal model.
4. Rerun the exact C-backed M1/M2 detector on every simulated null crop.
5. Pool the null scores from every provisional candidate in the timepoint.
6. At each observed delta-BIC threshold, estimate the number of false calls as
   `(pooled_null_exceedances + 1) / null_replicates` and divide it by the
   number of observed calls above that threshold.
7. Convert this threshold curve to monotone q-values. Only candidates with
   `auto_null_q <= 0.01` remain confirmed.

Production starts with 16 simulations per candidate and packs different
candidates into shared OpenMP backend calls. The count can increase to 128 only
when an empty pooled null tail is prevented from passing solely by finite-
simulation resolution. Runtime therefore scales approximately linearly with
the number of provisional candidates instead of quadratically.

## Outputs

The per-timepoint CSV includes:

- `auto_null_tested`: whether the provisional call was simulated;
- `auto_null_p`: diagnostic candidate-specific empirical p-value;
- `auto_null_q`: the pooled-family q-value used for the decision;
- `auto_pooled_fdr` and `auto_pooled_null_exceedances`: threshold-level pooled
  FDR audit fields;
- `auto_null_exceedances` and `auto_null_reps`: candidate simulation fields;
- `auto_calibration_pass`: whether the candidate passed automatic calibration.

Each run also writes `localizations_640_auto_calibration.json`. It records the
null model, random seed, block sizes, FDR scope and target, model policy, and all
candidate-level results. This file is produced by the run; it is not an input
that must be prepared by a person.

## Production controls

The drivers use these optional environment variables:

```bash
REP_QC_BOOTSTRAP_REPS=16 REP_QC_BOOTSTRAP_MAX_REPS=128 \
REP_QC_FDR_Q=0.01 \
  drivers/run_pipeline_dat.sh
```

The defaults are already production values. `REP_QC_CALIBRATION_CONFIG` is
still accepted only for reproducing older externally calibrated threshold
sets; it is not required for automatic production calls.

## Interpretation limit

This procedure controls candidate-family false discoveries under the fitted
one-spot bootstrap model, assuming the candidate-matched bootstrap null is
exchangeable with false target calls. It is automated model-based calibration,
not proof against biological ground truth. The optional simulator, manual
calibrator, and gallery remain useful for independent method audits, but they
are not part of routine detection.
