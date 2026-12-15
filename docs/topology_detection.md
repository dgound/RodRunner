# Theta-graph and link detection

`pipeline/detect_topology.py` is the canonical downstream topology stage. It
uses calibrated `replication_qc_v3` locus calls and the merged drift-corrected
full-coverage one-spot coordinate CSV. It never changes a spot call, fills a
missing locus, or moves a measured coordinate.

The Python driver handles input validation, calibration and reporting.
The C library `pipeline/topology_engine.so` performs theta-pattern
classification, global sister assignment, strand and loop validation,
Yamada polynomial evaluation with OpenMP, and linking number calculation.
Build it next to the script.

```bash
gcc -O3 -fopenmp -shared -fPIC -o pipeline/topology_engine.so pipeline/topology_engine.c -lm
```

Input CSVs are streamed in row chunks (`--chunk-rows`, default 100000).
The detector retains per-walk locus masks, two coordinates per walk for
repeat calibration, and detailed coordinates and evidence for candidates.
Rebuild the library when upgrading to schema `chromosome-topology-v2`.
The driver rejects a library with the previous perturbation interface.

## Configuration

The detector is not tied to a dataset registry. Any dataset can supply a small
JSON file with its locus order and physical sampling:

```json
{
  "family_id": "my-dataset-publication-v1",
  "chromosome_order": ["TP002", "TP003", "TP004", "TP005"],
  "ori_tp": "TP002",
  "ter_tp": "TP004",
  "geometry": {
    "xy_pixel_nm": 103.28,
    "z_step_nm": 100.0
  },
  "power_lcb_min": 0.8,
  "exploratory_bh_q": 0.05,
  "genomic_bp": {
    "TP002": 0,
    "TP003": 250000,
    "TP004": 500000,
    "TP005": 750000
  }
}
```

`genomic_bp` is optional. `family_id`, the chromosome fields, geometry,
`power_lcb_min`, and `exploratory_bh_q` are required. The existing
publication campaign JSON files already contain the required keys, but a new
dataset does not need to be added to that campaign or to a hard-coded manifest.

## Run

```bash
python pipeline/detect_topology.py \
  --locus-results /path/to/publication_v1_locus_results.csv \
  --coordinates-csv /path/to/publication_v1_trace_salvage_full_schema.csv \
  --config /path/to/dataset.json \
  --reduction-manifest /path/to/publication_v1_manifest.json \
  --outdir /path/to/topology
```

`--max-crossings` defaults to 16. The engine rejects values outside 1–32.
The number of states grows as 3 to the power of the crossing count.
`--threads` sets the OpenMP thread count and defaults to
`SLURM_CPUS_PER_TASK` under Slurm.

For exploratory work on an existing unfiltered trace-salvage full-schema CSV,
the publication-v1 reduction is optional:

```bash
python pipeline/detect_topology.py \
  --evidence-mode legacy-full-schema \
  --locus-results /path/to/trace_salvage_full_schema.csv \
  --coordinates-csv /path/to/trace_salvage_full_schema.csv \
  --config /path/to/dataset.json \
  --outdir /path/to/topology \
  --skip-yamada
```

This mode uses `RawTwoComponentCall`, `RawEvaluable`, and
`RawConfidentSingle` exactly as stored; it does not recalibrate or reinterpret
them. It also does not require strict-ownership provenance. The output manifest
records `publication_calibrated: false` and the corresponding limitations.
`--skip-yamada` still reconstructs and validates the complete three-strand XYZ
geometry, but leaves the polynomial fields blank so selected candidates can be
evaluated later. Link detection is unaffected.

Use the unfiltered comprehensive trace-salvage file, not its
`*_complete.csv` subset. The detector reads `OriginalXNm/OriginalYNm/OriginalZNm`,
never the salvaged `Trace*Nm` coordinates. A combined unfiltered drift-corrected
CSV containing Dataset and Location is also accepted. The detector requires only
the configured chromosome loci, so missing unrelated acquisitions do not
remove a walk before topology evaluation. When a combined coordinate CSV contains both a
global `WalkID` and `OriginalWalkID`, the detector joins the v3 evidence with
`(Dataset, Location, OriginalWalkID, TP)`.

For the standard legacy `<prefix>_trace_salvage_full_schema.csv`, the
detector automatically reads geometry from the matching
`<prefix>_trace_salvage_config.json`. This overrides the template pixel size
and z step after checking the dataset, chromosome order, Ori and Ter.
It checks `walk_quality.json` in the same folder for consistency and uses
its geometry if the salvage config is absent. The supplied config remains
the fallback when both files are absent. The detector checks the coordinate
transform in every represented Location and on the candidate rows.

In calibrated-v3 mode the reduction manifest is mandatory. It binds the locus-results hash and the
exact config hash, and verifies the final family, chromosome order, Ori/Ter,
power threshold, and exploratory threshold before topology is evaluated.
For every coordinate actually used, the detector also requires its raw
one-spot centre to match the centre carried by the v3 result and recomputes
`(raw - drift) * pixel_size`; a same-key CSV from another localization run or
an inconsistent coordinate frame fails closed.

## What is called

The C engine checks Ori first and Ter second. An unresolved Ori gives
`indeterminate_ori`. A doubled Ori with unresolved Ter gives
`indeterminate_completion`. With both endpoints doubled, any missing
doublet on either arm gives `full_candidate_incomplete`. Only a fully
doubled panel enters the two-loop branch. Rebuild the shared library when
updating the engine. The driver checks the pattern version at startup.

A theta pattern requires a doubled Ori, a supported single at Ter and
a contiguous doubled run extending beyond Ori on each arm. A double
after a gap is discordant. Every locus on the complementary arc needs
a supported single and a usable coordinate for reconstruction. In
calibrated v3 this requires adequate power at the configured alternative
and no exploratory two-component signal. In exploratory full-schema mode
the detector uses the declared `RawConfidentSingle` flag. Recreate older
files from mask-aware v2 QC to apply the new single-spot evidence rule.

The two fitted components at each doubled locus are assigned globally to two
sister paths by minimizing total adjacent 3D distance. The assignment is also
run in XY; disagreement or a numerical tie with the runner-up is reported as
unstable. The two fork coordinates are
explicit inferred boundary midpoints. They are not observations. The Yamada
polynomial is recomputed with a second, pair-midpoint fork model, and a change
is reported as fork-model instability.

A classical link candidate requires every configured locus to be doubled.
Global circular sister assignment produces two polygonal 3D
loops. The link stage requires each loop to be simple and the two loops to be
disjoint, then computes the oriented linking number across deterministic
projections. A stable zero is reported as `nominal_zero_linking_number`.
Zero alone cannot establish that the loops are unlinked. Both zero and
nonzero pairs are included in the candidate file. `ProjectionsValid` and
`ProjectionAgreement` report the number of generic views and the fraction
supporting the modal value. At least 16 valid views and 95% agreement are
required for a nominal call. A pair with no usable projection retains its
loop points with status `link_unknown` and a blank linking number.

### Projection and fork checks

Only seed zero starts with the original XY view. Each other seed starts
with a rotation. Duplicate seeds are rejected. Each model retains the
successful result with the fewest crossings. The detector requires at least
two successful searches per model and agreement among all successful
normalized results for a nominal call. The `Primary*` and `Alternate*`
counts distinguish successes, crossing caps, and searches with no generic
projection. An unavailable alternate model leaves `ForkModelStable` blank.

An inconclusive evaluation can produce `theta_unknown` **with a polynomial**.
Read `YamadaNormalized` for the available primary result and
`AlternateYamadaNormalized` for the alternative. A missing primary result
leaves the primary fields blank. Geometrically valid primary strands are
retained even if the alternate model fails.

### Repeat calibration and uncertainty

For standard pipeline outputs the detector uses the TP names in a successful
`walk_quality.json`. Use `--repeat-pair TP002 TP022` to specify a pair
explicitly. The calculation uses original drift-corrected coordinates of
complete chromosome walks with both observations, before movement filtering.
For each axis it estimates one-position sigma as 1.4826 times the median
absolute deviation of the paired differences about their median, divided
by the square root of two. X and Y sigmas are pooled by root mean square.
This assumes independent observations with equal variance. Residual drift
and mismatched spots can inflate these dataset-level estimates. They are
a sensitivity model for both components. They do not measure individual
two-spot fitting errors.

Repeat calibration requires at least 100 complete pairs and positive XY and
Z scales. Without a declared pair the fallback is 20 nm XY and 80 nm Z.
Use `--perturb-xy-nm 20 --perturb-z-nm 80` for a fixed-noise comparison.
Either option selects fixed noise and the other axis keeps its default.
The manifest records the source, effective sigmas and calibration details.

Each noise draw perturbs observed positions independently, reassigns the
sisters globally, rebuilds theta forks or closes loops, and validates
geometry again. The defaults are 50 theta draws and 200 link draws.
`DrawsReassigned` ignores a global swap. `PerturbationAgreement` uses
`DrawsEvaluated` as its denominator and is blank if none succeeded.
`DrawsChanged` counts observed differences. `PerturbationInvalid` and
`PerturbationUnknown` are fractions of all draws with invalid geometry and
unresolved computation respectively. `DrawsCapped` is the theta subset of
computational failures caused by the crossing cap.

At least 95% of all requested draws must agree for `PerturbationStable=1`.
If disagreement exceeds 5% of all draws, it is 0. Otherwise the field is
blank and `PerturbationStatus=inconclusive`. Inconclusive results without
another instability are labelled `theta_unknown` or `link_unknown`.
All conclusions concern the fitted polygonal geometry.

## Outputs

Exactly five files are written:

- `theta_graph_summary.csv`: one row per theta-pattern candidate and its
  nominal-geometry or failure status, plus raw and normalized Yamada
  polynomials and the perturbation agreement.
- `theta_strand_points.csv`: long-form XYZ-nm points for `unreplicated`,
  `sister_A`, and `sister_B`. All three paths share the same two explicit fork
  vertices.
- `link_summary.csv`: one row per fully doubled candidate, including linking
  number, minimum inter-loop distance, and the perturbation agreement.
- `link_loop_points.csv`: long-form XYZ-nm vertices for both sister loops.
  Closure is declared by `Closed=1`; the first vertex is not duplicated.
- `topology_manifest.json`: input hashes, coordinate transform, policies, row
  counts, and candidate counts.

To reconstruct one theta graph, filter `theta_strand_points.csv` on `GraphID`
and group by `StrandID` in `PointOrder`; the three strands share their first
and last rows exactly. To reconstruct a link, filter `link_loop_points.csv` on
`LinkID`, group by `LoopID` in `PointOrder`, and append vertex zero to close
each loop.

The CSV coordinate order is always `XNm, YNm, ZNm`. Two-component raw-pixel
centres are transformed with
`XYZ_nm = (raw_target_pixels - drift_pixels) * axis_scale_nm` before sister
assignment, matching the one-spot drift-corrected frame.
