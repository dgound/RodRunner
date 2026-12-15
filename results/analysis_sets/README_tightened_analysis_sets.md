# Tightened Analysis Sets — Definition and Reproduction Guide

Rewritten: 2026-09-12
Repo: `/mnt/altnas/work/dimos/cellpose`, branch `main` @ `6462c3f` (2026-09-08).
`drivers/merge_all_walks.py` carries the uncommitted 2026-09-12 fix to its
salvage join described in section 8.3 (the same change is kept as
`results/analysis_sets/merge_all_walks_salvage_join_20260912.patch`). The
`merged_current` re-runs in section 4.3 were made with that fix.

The analysis set is produced by the pipeline. It is not assembled by hand after
the run. Sections 4 to 7 of the previous version of this file described a
post-hoc recipe that is now retired; see section 8 for what was wrong with it.

---

## 1. Datasets and raw data

| ID       | Raw root                                              | Locations | TPs | Pixel (nm) | Z step (nm) | Modality   |
|----------|-------------------------------------------------------|-----------|-----|------------|-------------|------------|
| rep1     | `/mnt/altnas/work/dimos/Salmo_WF`                     | 10        | 23  | 103.28     | 100         | widefield  |
| rep3     | `/mnt/altnas/work/dimos/Salmo_WF/third_replicate`     | 22        | 24  | 103.28     | 100         | widefield  |
| novo     | `/mnt/altnas/work/dimos/Salmo_WF/Novo`                | 15        | 24  | 101.38     | 100         | widefield  |
| shx      | `/mnt/altnas/work/dimos/Salmo_WF/SHX`                 | 20        | 24  | 101.38     | 100         | widefield  |
| confocal | `/mnt/altnas/work/dimos/Salmo_WF/Confocal_prepped`    | 6         | 20  | 81.25      | 180         | confocal   |

Dataset manifests: `cellpose/datasets/{rep1,rep3,novo,shx,confocal}.json`

`confocal` has movement QC disabled in its manifest. The confocal layout has no
same-locus re-image pair, so repeatability cannot be measured. `passes_movement`
is 1 for every confocal walk. Read that as "movement not evaluated", not
"movement passed".

---

## 2. Pipeline run

### 2.1 Submission

```bash
bash drivers/sbatch/sbatch_tightened_submit.sh
```

This submits per-location array jobs (localization + replication QC + drift
correction) followed by a dependent merge+salvage job per dataset.

Masks are reused from existing `noxygate` runs (widefield) or `Confocal_outputs`
(confocal) — no re-segmentation.  The pipeline entry point is
`drivers/run_from_masks.sh` via `drivers/sbatch/sbatch_from_masks_array.sh`.

### 2.2 Analysis policy

Policy name: **`production-v1-tightened`** (widefield) /
**`production-v1-tightened-stitched`** (confocal).

Defined in `pipeline/analysis_policy.py`.  Full parameter set:

| Parameter                    | Value                        |
|------------------------------|------------------------------|
| `segmentation_mode`          | `2p5d-zgated` / `stitched` (confocal) |
| `z_gate_failure_policy`      | `quarantine`                 |
| `clump_splitting`            | `False`                      |
| `center_ownership`           | `allow`                      |
| `center_shell_nm`            | `0.0`                        |
| `attempt_ledger_required`    | `True`                       |
| `ownership_usability_method` | `distance_aware`             |
| `xy_background_tolerance_px` | `1`                         |
| `mask_dilation_xy_px`        | `3`                          |
| `salvage_policy`             | `simple_neighbor_minimum`    |
| `min_spot_sep_nm`            | `500.0`                      |
| `min_spot_sep_xy_nm`         | `0.0`                        |
| `min_amp_ratio`              | **`0.5`**                    |
| `min_amp_recovery`           | `0.0` (disabled)             |
| `require_two_lobe`           | `True`                       |
| `delta_bic_thresh`           | `20.0`                       |
| `merged_mask_size_factor`    | `3.0`                        |
| `se_correction_factor`       | **`10.0`**                   |
| `evidence_version`           | `v3_publication`             |

### 2.3 Key policy differences vs. original (`production-v1`)

| Parameter              | Original (`production-v1`) | Tightened |
|------------------------|---------------------------|-----------|
| `center_ownership`     | `strict`                  | `allow`   |
| `min_amp_ratio`        | `0.3`                     | `0.5`     |
| `min_amp_recovery`     | `0.3`                     | `0.0`     |
| `se_correction_factor` | `1.0`                     | `10.0`    |

### 2.4 SE correction (LCB gate)

The C backend (`pipeline/replication_qc_fit.c`) fits one- vs. two-Gaussian
models per voxel.  The standard error (SE) of spot separation is underestimated
because voxels within the PSF are correlated (~100 voxels per PSF volume), but
the fit treats them as independent.

**Post-hoc correction** in `pipeline/replication_qc.py` (both `_score_batch_fast`
and `_run_full_qc`):

```
corrected_LCB = separation - 1.96 * SE * se_correction_factor
pass if corrected_LCB >= min_spot_sep_nm (500 nm)
```

With `se_correction_factor=10.0`, this inflates SE by sqrt(100)=10, restoring
a realistic 95% lower confidence bound.

### 2.5 Output directories

| Dataset  | Pipeline output                                              |
|----------|--------------------------------------------------------------|
| rep1     | `/mnt/altnas/work/dimos/Salmo_WF/first_replicate_tightened`  |
| rep3     | `/mnt/altnas/work/dimos/Salmo_WF/third_replicate_tightened`  |
| novo     | `/mnt/altnas/work/dimos/Salmo_WF/Novo_tightened`             |
| shx      | `/mnt/altnas/work/dimos/Salmo_WF/SHX_tightened`              |
| confocal | `/mnt/altnas/work/dimos/Salmo_WF/Confocal_tightened`         |

---

## 3. Trace salvage

Salvage runs inside the merge step. `pipeline.py` always passes
`--trace_salvage` to `drivers/merge_all_walks.py`; it is skipped only with
`--no-salvage` or when the dataset has fewer than 2 locations. The statistical
core is `pipeline/trace_salvage.py`; the design document is
`docs/trace_salvage.md`.

### 3.1 What salvage does

When a walk's Ori locus is confidently single-component, an **isolated**
two-component (doublet) locus flanked on both sides by confident single-locus
timepoints may contribute one of its two Gaussian components to the trace.  The
component chosen is the one whose XY position connects the two single-locus
neighbours with a shorter total path.

Salvage does **not** re-fit the image model.  It selects among existing fit
components.

### 3.2 Eligibility

A doublet locus is eligible for salvage if:
- The walk's Ori is confidently single-component.
- The doublet is **isolated**: its immediate neighbours (previous and next
  timepoint in the walk) are both confident single-locus fits.
- The doublet is not an endpoint of the chromosome (not the first or last TP).

### 3.3 Calibration

Calibration is **leave-one-location-out** at dataset level.  For each target
location, the maximum accepted neighbour-link distance is the `clean_link_quantile`
(95th percentile) of single-locus link distances from all other locations.

| Parameter                | Value |
|--------------------------|-------|
| `clean_link_quantile`    | 0.95  |
| `min_calibration_links`  | 100   |
| `winner_ratio`           | 0.80  |

The **winner test**: the best component's total path must be ≤ 80% of the
runner-up's total path (`best <= winner_ratio * runner_up`).  If neither
component wins decisively, the locus is not salvaged.

### 3.4 Salvage output files

Both files live next to the merge output, with the dataset prefix:

```
{merged_dir}/{prefix}_trace_salvage_full_schema.csv
{merged_dir}/{prefix}_trace_salvage_full_schema_complete.csv
{merged_dir}/{prefix}_trace_salvage_manifest.json
{merged_dir}/{prefix}_trace_salvage_policy.json
```

`_full_schema.csv` is the authoritative, lossless file: one row per localization
attempt, 252 columns. `_full_schema_complete.csv` is the subset of walks with
`TraceSalvagedSingleSpotComplete == 1`. The manifest carries `decision_counts`
and the output paths under `outputs.<name>.path` as basenames relative to the
salvage output directory.

Coordinate columns in the salvage files have explicit roles
(`docs/trace_salvage.md`):

| Column group              | Meaning                                                        |
|---------------------------|----------------------------------------------------------------|
| `z_raw`, `y_raw`, `x_raw` | pre-drift pixel coordinates, when the input provides them       |
| `OriginalZNm/YNm/XNm`     | drift-corrected localization **before** salvage                 |
| `TraceZNm/YNm/XNm`        | the derived trace choice                                        |
| `z_nm`, `y_nm`, `x_nm`    | final downstream coordinate: trace choice at a salvaged locus, original otherwise |

Two kinds of MultiSpot column live here. The `*_walk_summary` columns
(`MultiSpot_walk_summary`, `Replicating_walk_summary`, ...) are the **original
pre-salvage pipeline calls**, copied for reference. The post-correction flag is
`TraceSalvagedMultiSpot`, which is deliberately 0 once every raw doublet in the
walk has been resolved. Filtering on `MultiSpot_walk_summary` therefore removes
exactly the walks salvage was meant to recover.

---

## 4. The analysis set

### 4.1 Definition

`drivers/merge_all_walks.py` writes two files with identical columns. A walk is
included in either only if it is **full coverage**, that is localized at every
timepoint.

| File | Contents |
|------|----------|
| `all_locations_640_valid_walks.csv` | every full-coverage walk |
| `all_locations_640_valid_walks_nosuspect_movement.csv` | **the analysis set** |

The analysis set is exactly the two conditions in the driver:

```python
sub = allw[(allw.passes_movement == 1)
           & (allw.TraceSalvagedMultiSpot == 0)]
```

That is: cleared movement QC, and no unresolved doublet locus remains after
trace salvage.

There is **no suspect exclusion**. `PinnedDoubleFitSuspect` and
`MergedMaskSuspect` are kept as columns, not applied as filters. Including
pinned-fit walks is the current policy. The `nosuspect` in the file name is
historical and no longer describes the contents.

### 4.2 Where the file is

- New pipeline runs: `<dataset output dir>/merged/`.
- The 2026-09-12 re-runs of the unchanged 2026-08-11 per-location outputs:
  `<dataset output dir>/merged_current/`. The 2026-08-11 `merged/` directories
  were left untouched.

### 4.3 Counts

Every number below comes from the 2026-09-12 `merged_current` re-run with the
fixed driver of section 8.3: the walk counts from the job logs
(`/mnt/altnas/work/dimos/cellpose/merge_current_merge_current_<ds>_<jobid>.log`),
the salvage decision counts from
`merged_current/<prefix>_trace_salvage_manifest.json`, and the last two columns
by reading the analysis-set file itself.

| Dataset  | Full-coverage walks | Analysis set (passes movement, no unresolved doublet) | of which doublet-resolved | of which `PinnedDoubleFitSuspect` | Aug-11 file walks (superseded) |
|----------|--------------------:|------------------------------------------------------:|--------------------------:|----------------------------------:|-------------------------------:|
| rep1     | 18,588 | 7,158  | 1,328 | 6,148 | 1,695 |
| rep3     | 24,067 | 12,364 | 1,527 | 4,387 | 10,669 |
| novo     | 36,930 | 3,180 | 319 | 1,570 | 210 |
| shx      | 8,271  | 941    | 98    | 358   | not verifiable |
| confocal | 500    | 300    | 59    | 244   | 95 |

"Doublet-resolved" is `TraceSalvagedLociCount > 0`: walks that are in the set
because salvage resolved at least one doublet locus. Under the 2026-08-11
recipe none of these walks ever entered any delivered file.

For confocal, "passes movement" means movement was **not evaluated** (section 1),
so the analysis set there is the full-coverage walks with no unresolved doublet.

Salvage decision counts from the manifests, for reference:

| Dataset  | `complete_clean` | `complete_after_salvage` |
|----------|-----------------:|-------------------------:|
| rep1     | 973   | 400   |
| rep3     | 6,268 | 1,153 |
| novo     | 783 | 294 |
| shx      | 24    | 15    |
| confocal | 43    | 32    |

These count walks that are single-spot complete without salvage and walks that
became single-spot complete because of salvage. They are a property of the
salvage universe, which is larger than the full-coverage universe, so they do
not sum to the analysis set.

---

## 5. Columns

Each row is one (walk, timepoint). Unique walks = unique `WalkID` values. The
merged files have 110 columns; the ones that define membership and provenance
are:

| Column | Meaning |
|--------|---------|
| `WalkID` | global id, 1..N, renumbered across locations in Location order, then first-appearance order within a location |
| `orig_ID` | the per-location `WalkID` this walk came from |
| `Location` | source location |
| `passes_movement` | 1 if the walk cleared movement QC as configured for the dataset |
| `TraceSalvagedMultiSpot` | 0 if no unresolved doublet locus remains after salvage; mirrors `MultiSpot` when salvage is skipped |
| `TraceSalvageStatus` | per-walk salvage outcome |
| `TraceSalvagedLociCount` | number of loci whose coordinate came from a trace choice |
| `TraceRawDoubletLociCount` | doublet loci before salvage |
| `TraceUnresolvedDoubletLociCount` | doublet loci still unresolved after salvage |
| `TraceSalvageEligibleLociCount` | doublet loci that met the eligibility rule |
| `TraceSalvagedSingleSpotComplete` | 1 if the walk is single-spot complete after salvage |
| `trace_max_tp_deviation_nm`, `trace_mad_outlier` | MAD outlier diagnostic (k = 3.0), computed on the eligible subset; a column, not a filter |
| `PinnedDoubleFitSuspect`, `MergedMaskSuspect` | QC flags carried as columns, **not** filters |
| `ReplicatingComplexID` | 1..N for `Replicating == 1` walks in that file, ordered by `WalkID`; -1 otherwise |

**Coordinates.** The merged files carry the **original drift-corrected**
coordinates plus the salvage flag columns. The coordinates actually chosen at a
salvaged locus exist only in the salvage full-schema files, in `z_nm/y_nm/x_nm`
(section 3.4). If an analysis needs salvaged coordinates, read them from the
salvage file and join, do not assume the merged file already has them.

---

## 6. Identifier rule

`WalkID` is a global renumbering, and the merge output and the salvage output
number different universes. On rep3 the merge file has 24,067 walks and the
salvage full schema has 25,094; only **3** of the 24,067 matched walks carry the
same global `WalkID` in both files.

Never join a merged file to a per-location file or a salvage file on `WalkID`.
Join on the location-local key, or on coordinates:

```
merged file   (Location, orig_ID)
salvage file  (Location, OriginalWalkID)
```

This is what the merge driver itself does when it pulls the salvage columns in.

---

## 7. Reproduction

### 7.1 Full run from the per-location stage

```bash
cd /mnt/altnas/work/dimos/cellpose
bash drivers/sbatch/sbatch_tightened_submit.sh
```

`pipeline.py` runs the merge step and passes `--trace_salvage` automatically,
so the analysis-set file appears in `<output dir>/merged/` with no further
steps. There is nothing to run afterwards.

### 7.2 Merge-only re-run on existing per-location outputs

`run_merge_current.sh` in the repo root re-runs only the merge plus salvage,
writing to `<base>/merged_current` and leaving `<base>/merged` alone.

```bash
sbatch run_merge_current.sh <base> <prefix> <loc_prefix> <tp_start> <tp_end> <ori> <ter> <xy_nm> <z_nm>
```

Arguments come from `datasets/<ds>.json` (`xy_pixel_nm`, `z_step_nm`,
`replication_tp_start`, `replication_tp_end`, `ori_tp`, `ter_tp`) and from the
location directory naming under the dataset output directory:

| Dataset  | `<base>`                                                    | `<prefix>` | `<loc_prefix>` | tp range | ori/ter | xy_nm  | z_nm |
|----------|-------------------------------------------------------------|------------|----------------|----------|---------|--------|------|
| rep1     | `/mnt/altnas/work/dimos/Salmo_WF/first_replicate_tightened` | `rep1`     | `Location_`    | 2–21     | 17 / 7  | 103.28 | 100  |
| rep3     | `/mnt/altnas/work/dimos/Salmo_WF/third_replicate_tightened` | `rep3`     | `Location-`    | 2–21     | 17 / 7  | 103.28 | 100  |
| novo     | `/mnt/altnas/work/dimos/Salmo_WF/Novo_tightened`            | `novo`     | `Location-`    | 2–21     | 17 / 7  | 101.38 | 100  |
| shx      | `/mnt/altnas/work/dimos/Salmo_WF/SHX_tightened`             | `shx`      | `Location-`    | 2–21     | 17 / 7  | 101.38 | 100  |
| confocal | `/mnt/altnas/work/dimos/Salmo_WF/Confocal_tightened`        | `confocal` | `Location_`    | 0–19     | 17 / 7  | 81.25  | 180  |

The job writes `merge_current_merge_current_<prefix>_<jobid>.log` in the repo
root and prints `MERGE_CURRENT_DONE <prefix>` on success. In that log, the line
`all_locations_640_valid_walks_nosuspect_movement.csv` is followed by the filter
description and then `rows=... walks=N`; the analysis-set count is that `N`. The
full-coverage count is the `walks=` on the line under
`all_locations_640_valid_walks.csv`.

---

## 8. History and errata

### 8.1 The 2026-08-11 delivered files are superseded

The files `*_analysis_set_tightened*.csv` dated 2026-08-11 and 2026-08-12 stay
in this directory for the record. Do not use them, and do not compare new counts
against them without reading this section. They were built by the post-hoc
recipe in sections 4 to 7 of the previous version of this README, which had two
defects.

**Defect 1: salvage walks were filtered on a pre-salvage flag.** The recipe
excluded salvage-file walks with `MultiSpot_walk_summary == True`. That column
is the original pre-salvage call, so the filter removed every walk whose doublet
salvage had resolved. No doublet-resolved walk ever entered a delivered file.
The entire point of running salvage was filtered back out.

**Defect 2: the overlap test compared two different id spaces.** The recipe
decided "this salvage walk is already in the original file" by testing
`(Location, WalkID)`. The merge file's `WalkID` is a global renumbering; the
salvage file's `WalkID` is a different global numbering. The test almost never
fired, so walks that were already present re-entered the file labelled
`source = salvage`.

Verified on `rep3_analysis_set_tightened_20260811.csv` (10,669 walks = 6,861
`original` + 3,808 `salvage`):

- **2,746** of the 3,808 `salvage` walks are the same walk as an `original` walk
  already in the file, same `(Location, OriginalWalkID)`. All 2,746 are also
  coordinate-identical at all 24 timepoints.
- **1,062** walks in the file carry `PinnedDoubleFitSuspect == 1`, which the
  2026-08-11 merge had excluded. All 1,062 are in the `salvage` group.

So 10,669 should be read as: 6,861 walks from the Aug-11 merge, plus 2,746
copies of walks already in that 6,861, plus 1,062 pinned-fit walks that the
Aug-11 merge had deliberately excluded. It is not 10,669 distinct clean walks.

The same defect appears at smaller scale elsewhere, counted the same way by
`(Location, OriginalWalkID)`: rep1 148 of 693 salvage walks, novo 11 of 106,
confocal 5 of 43, rep4 2 of 8, and 2 of 26 in `shx_analysis_set_tightened_clean.csv`.
In rep1 only 40 of the 148 are also coordinate-identical; the other 108 are the
same walk re-entered with different coordinates.

The shx entry in the counts table above reads "not verifiable" because the
Aug-11 `shx_analysis_set_tightened.csv` was overwritten on 2026-08-30 by a
different file with no `source` column. The previous README claimed 72 + 28 =
100 walks for it; that claim can no longer be checked against a file on disk.

### 8.2 The definition changed on 2026-08-30

The 2026-08-11 merge driver (commit `3118087`) built the `nosuspect_movement`
file as:

```python
sub = allw[(allw.PinnedDoubleFitSuspect == 0)
           & (allw.MergedMaskSuspect == 0)
           & (allw.passes_movement == 1)]
```

The 2026-08-30 driver (commit `45aba19`) replaced that with the current
`passes_movement == 1 & TraceSalvagedMultiSpot == 0`. Suspect flags became
columns. Including pinned-fit walks is the agreed current policy.

### 8.3 Two driver defects fixed on 2026-09-12

Both in `drivers/merge_all_walks.py`, fixed in the working tree (uncommitted at
the time of writing; the change is also kept as
`results/analysis_sets/merge_all_walks_salvage_join_20260912.patch`).

1. **The salvage output was never found.** The merge looked up the salvage
   full-schema path at the top level of the returned manifest. The path actually
   lives at `manifest['outputs']['full_schema']['path']`, as a basename relative
   to the salvage output directory. Every run since commit `45aba19` therefore
   logged

   ```
   [salvage] WARNING: full_schema not found, falling back to MultiSpot
   ```

   and silently produced an analysis set of `passes_movement == 1 & NOT
   MultiSpot`, containing no salvaged walks at all.

2. **The salvage join used the global `WalkID`.** The two files number walks
   over different universes, so the ids do not correspond (section 6). It now
   joins on `(Location, orig_ID) == (Location, OriginalWalkID)` with
   `validate='many_to_one'` and a row-count assertion.

Any analysis-set file written by the unfixed driver between 2026-08-30 and
2026-09-12, including the confocal runs of 2026-09-12, has no salvaged walks in
it: `TraceSalvagedMultiSpot` there equals `MultiSpot`. Re-run the merge step to
regenerate such a file.
