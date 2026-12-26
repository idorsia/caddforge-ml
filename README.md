# CADDForge ML Tool

Install this plugin with `python -m pip install caddforge-ml`. It depends directly
on `caddforge-core>=0.23.0`; Python imports and CLI commands still use `caddforge`.
For the complete public toolbox, including user-facing extras, install
`python -m pip install caddforge`. When migrating an existing environment, uninstall
the former `caddforge` core distribution before installing renamed core and updated plugins.

Machine learning workflows for the CADDForge toolbox. The initial tool provides a **simple Gaussian Process regressor** (Tanimoto or RBF kernel) with one-file training + inference for rapid prototyping. Additional tools include PCA and a scikit-learn model zoo.

## Repo Layout
- `src/cadd_ml/simple_gp/`: core GP primitives and workflow.
- `src/cadd_ml/pca/`: PCA workflow.
- `src/cadd_ml/model_zoo/`: scikit-learn model zoo workflow.
- `tests/`: unit/integration tests.
- `src/cadd_ml/model_factory/`: orchestrates multiple model-zoo runs in one go.
- `src/cadd_ml/explore_classifier/`: interactive threshold exploration for classifiers.
- `src/cadd_ml/analogs/`: ANNalog analogue generation with physchem and precedent filtering.
- `examples/`: ready-to-edit configuration templates.

## Tools at a Glance
- **simple-gp** (regression): lightweight GP with optional PCA preprocessing, log-targets, standardization, and model serialization for predict-only runs.
- **pca** (preprocessing): standalone PCA with standardized feature handling and explained-variance reporting.
- **model-zoo** (regression/classification): unified runner for scikit-learn models (ridge, lasso, elasticnet, bayesian_ridge, logistic_regression, random_forest, extra_trees, svm, knn, gaussian_process, xgboost) with log/standardize targets, time split, and predict-only mode.
- **model-factory** (regression/classification): runs multiple model-zoo models, aggregates metrics/uncertainty correlations/confusion matrices, and pools artifacts under the main run.
- **explore-classifier** (classification UI): Streamlit UI to tweak decision thresholds, view live metrics/curves, plot metrics vs threshold, and save new model versions for downstream prediction runs.
- **annalog** (generative): generates analogues with the ANNalog transformer, runs a measured portfolio for the selected `close`, `balanced`, or `exploratory` mode, and gates every output through structural classification, normalized identity, size-artifact removal, physicochemical scoring, and precedent checks.

## Simple Gaussian Process Tool (regression)

With `caddforge-core` available (or `PYTHONPATH` pointing to `src/`), the simple-gp tool is exposed via the `caddforge.tools` entry point:

```bash
# List tools
caddforge list-tools

# Show template config
caddforge show-config ml simple-gp

# Train + predict
cat > gp.yaml <<'YAML'
train_path: train.csv      # CSV with columns f1,f2,...,y
target_column: y
feature_columns: [f1, f2, f3]   # optional; defaults to all non-target columns
smiles_column: smiles           # optional; auto-generates fingerprints
ignore_columns: [id, comment]   # optional; excluded from auto feature detection
fingerprint_types: [morgan, atompair, featmorgan]  # default set
kernel: tanimoto            # or rbf
noise: 0.05
# use_pca: true             # optional: reduce feature dimensions, requires kernel: rbf
# pca_n_components: 128     # optional: selects PCA output dims (default=min(n_samples, n_features))
test_path: test.csv         # optional; defaults to training data
save_report: true           # write JSON with train/test metrics
log_targets: false          # fit in log-space (requires positive targets)
generate_scatter_plot: true # render scatter if csv-scatter is available
scatter_filename: gp_scatter.html
drop_non_positive_targets: true  # when log_targets is true, drop non-positive rows instead of erroring
mode: train                # train (fit + predict) or predict (load serialized model)
model_path: simple_gp_model.joblib  # where to save/load the model bundle
id_column: id              # optional; carries IDs into predictions
YAML

caddforge run ml simple-gp --config gp.yaml
```

Outputs land under `runs/<date>/<job-id>/` with `results/predictions.csv`, `results/results.json` (if enabled), and `results/result_record.json`.
When `log_targets` is enabled, `gp_variance` is reported in model (log) space for interpretability; a linear-space variance is additionally stored as `gp_variance_linear`. Predictions are standardized to include `y_pred`, `y_std` (aliases for gp columns), and optional `y_true`/`id`/`split`.

If `caddforge-datascience` (csv-scatter) is installed and the target column is present in the predictions, the workflow also renders an optional plot (`gp_scatter.html`) showing `target_column` vs `gp_mean` (color-coded by observation std in linear space when `log_targets` is true, otherwise observation std in model space), with SMILES depictions if a `smiles_column` is provided).

### Notes on log targets and variances
- `log_targets: true` fits the GP on `log(target)`; non-positive targets are dropped by default (`drop_non_positive_targets`).
- `gp_variance` is always the model-space variance (log-space when `log_targets` is true). A linear-space variance derived from log-normal moments is emitted as `gp_variance_linear`, along with standard deviations for both latent and observation scales.
- Scatter plots switch both axes to log scale when `log_targets` is enabled; color uses observation std.
- When `use_pca: true` the feature matrix is centered/scaled (configurable) and reduced via PCA before fitting; RBF kernel is required and enforced.
- `mode: predict` loads a serialized model bundle (including PCA/standardization) from `model_path` and skips refitting; `mode: train` fits and saves the bundle.
- When a `smiles_column` is provided, SMILES are carried into `predictions.csv`.

### Python API
```python
from cadd_ml.simple_gp.workflow import SimpleGPConfig, SimpleGPWorkflow

cfg = SimpleGPConfig(train_path="train.csv", target_column="y", test_path="test.csv")
wf = SimpleGPWorkflow(cfg)
job = wf.prepare_job()
result = wf.run(job)
print(result.metrics)
```

## PCA Tool

A lightweight PCA workflow (powered by scikit-learn) is available for exploratory analysis or as a preprocessing step for other tools.

```bash
cat > pca.yaml <<'YAML'
data_path: features.csv          # CSV with feature columns
# feature_columns: [f1, f2, f3]  # optional; defaults to all except ignore_columns
ignore_columns: [id]             # optional
n_components: 5                  # optional; defaults to min(n_samples, n_features)
standardize: true                # center + scale to unit variance
drop_missing_rows: true          # drop rows with missing feature values
scores_filename: pca_scores.csv
components_filename: pca_components.csv
results_filename: results.json
YAML

caddforge run ml pca --config pca.yaml
```

Outputs (under `results/`):
- `pca_scores.csv`: per-row principal component scores (PC1, PC2, ...).
- `pca_components.csv`: component loadings.
- `pca_summary.json` contains feature order, scaling and explained variance ratios.
- `results.json` holds the CLI job record.

### Python API
```python
from cadd_ml.pca.workflow import PCAConfig, PCAWorkflow

cfg = PCAConfig(data_path="features.csv", n_components=5)
wf = PCAWorkflow(cfg)
job = wf.prepare_job()
result = wf.run(job)
print(result.metrics)
```

## Model Zoo Tool (beta)

A general-purpose scikit-learn model zoo supporting regression/classification with a unified output format.

```bash
cat > model_zoo.yaml <<'YAML'
train_path: train.csv
target_column: y
feature_columns: [f1, f2]
model_name: random_forest   # ridge, lasso, elasticnet, bayesian_ridge, logistic_regression, random_forest, extra_trees, svm, knn, gaussian_process, xgboost
task: regression            # or classification
test_size: 0.2              # used if no test_path provided
random_state: 123
classification_thresholds: null  # optional: bin float targets into classes for classification
time_column: null                # optional: chronological split when no test_path
standardize_targets: false       # regression only: standardize y then invert outputs
target_transform: none           # regression only: none, log, log1p (applied before standardize_targets)
log_targets: false               # deprecated; use target_transform: log
drop_non_positive_targets: true  # drop invalid targets for log/log1p when enabled
positive_class: 1                # optional for classification; defaults to 1 or max class
predict_chunk_rows: null         # optional chunk size for predict mode to reduce memory
predictions_filename: predictions.csv
results_filename: results.json
metrics_filename: metrics.json
mode: train                # train or predict (predict uses model_path only)
model_path: artifacts/model.joblib
YAML

caddforge run ml model-zoo --config model_zoo.yaml
```

Outputs (under `results/`):
- `predictions.csv`: includes `id`, `split`, `y_pred`, optional `y_true`, `smiles` when present, and `proba_*` or `y_std` when available. For thresholded classification, `y_true_class` is added.
- `metrics.json`: task-specific metrics.
- `results.json`: summary metadata.
- Model artifact stored under `artifacts/model.joblib` (includes `positive_class` and the initial decision threshold).
- Large predict-only runs can stream in chunks via `predict_chunk_rows` to reduce memory; progress is logged per chunk.

Supported models and tasks:
- Regression only: `ridge`, `lasso`, `elasticnet`, `bayesian_ridge`, `gaussian_process`
- Classification only: `logistic_regression`
- Both regression and classification: `random_forest`, `extra_trees`, `svm`, `knn`, `xgboost`

### Python API
```python
from cadd_ml.model_zoo.workflow import ModelZooConfig, ModelZooWorkflow

cfg = ModelZooConfig(train_path="train.csv", target_column="y", model_name="random_forest")
wf = ModelZooWorkflow(cfg)
job = wf.prepare_job()
result = wf.run(job)
print(result.metrics)
```

## Model Factory Tool (beta)

Runs multiple model-zoo models against the same training/evaluation data and aggregates their
metrics, uncertainty diagnostics, confusion summaries, and serialized model artifacts. The
factory is a training workflow; predict-only operation remains a `model-zoo` feature.

```bash
cat > model_factory.yaml <<'YAML'
train_path: train.csv
target_column: y
task: regression
feature_columns: [f1, f2]
ignore_columns: [compound_id, measured_at]
test_path: null
smiles_column: smiles
fingerprint_types: [morgan, atompair, featmorgan]
fp_bits: 2048
fp_radius: 2
fp_use_chirality: true
model_names: [ridge, random_forest, xgboost]
model_params:
  random_forest:
    n_estimators: 500
    random_state: 123
  xgboost:
    max_depth: 6
calibrate: false
calibrate_method: sigmoid
test_size: 0.2
random_state: 123
predictions_filename: predictions.csv
results_filename: results.json
metrics_filename: metrics.json
id_column: compound_id
classification_thresholds: null
time_column: measured_at
standardize_targets: false
positive_class: null
target_transform: none
drop_non_positive_targets: true
# log_targets: false  # deprecated alias for target_transform: log
YAML

caddforge run ml model-factory --config model_factory.yaml
```

Set `task` explicitly when possible. With an explicit task and no `model_names`, the factory
selects all registry models compatible with that task. If both are omitted, it attempts every
registered model and lets each subrun infer the task, which can include incompatible models.

### Configuration options

The following are all model-factory-specific options. Common CADDForge settings such as
`backend`, `run_directory`, `registry_path`, `job_name`, result export, and Slurm settings are
inherited from `BaseConfig`.

| Option | Type and default | Description |
| --- | --- | --- |
| `train_path` | path, required | Training CSV. It must contain `target_column` and all configured feature, SMILES, ID, and time columns used for training. |
| `target_column` | string, required | Column to predict. Numeric values are required for regression and for threshold-binned classification. |
| `task` | `regression`, `classification`, or `null`; default `null` | Task passed to every model-zoo subrun. When omitted, each subrun infers classification for thresholded or non-numeric targets and regression otherwise. Explicitly setting it also lets the factory choose only compatible default models. |
| `feature_columns` | list of strings or `null`; default `null` | Numeric tabular features. When omitted, all training columns except the target, SMILES column, and `ignore_columns` are used. These features are concatenated with fingerprints when `smiles_column` is also set. |
| `ignore_columns` | list of strings; default `[]` | Columns excluded only from automatic feature discovery. It has no effect when `feature_columns` is explicit. |
| `test_path` | path or `null`; default `null` | Optional external evaluation CSV. When set, all training rows are fitted and this file is predicted. Otherwise a holdout is taken from `train_path`. |
| `smiles_column` | string or `null`; default `null` | SMILES column used to generate RDKit fingerprints. Fingerprints may be used alone or appended to numeric `feature_columns`. |
| `fingerprint_types` | list of strings; default `[morgan, atompair, featmorgan]` | Fingerprints to concatenate for each SMILES. Supported values are `morgan`, `atompair`, and `featmorgan`. Used only with `smiles_column`. |
| `fp_bits` | integer; default `2048` | Bit count generated for each fingerprint type. The total fingerprint width is this value times the number of fingerprint types. |
| `fp_radius` | integer; default `2` | Radius for Morgan and feature-Morgan fingerprints. |
| `fp_use_chirality` | boolean; default `true` | Include chirality in generated fingerprints. |
| `model_names` | list of strings or `null`; default `null` | Models to run. Accepted names are `ridge`, `lasso`, `elasticnet`, `bayesian_ridge`, `logistic_regression`, `random_forest`, `extra_trees`, `svm`, `knn`, `gaussian_process`, and `xgboost`. With an explicit `task`, `null` selects all compatible models. |
| `model_params` | mapping; default `{}` | Per-model estimator keyword arguments keyed by model name, for example `random_forest: {n_estimators: 500}`. Values are passed directly to the underlying scikit-learn or XGBoost constructor. |
| `calibrate` | boolean; default `false` | For classification, wrap each estimator in three-fold `CalibratedClassifierCV` before prediction. Ignored for regression. |
| `calibrate_method` | `sigmoid` or `isotonic`; default `sigmoid` | Probability calibration method used when `calibrate` is true. |
| `test_size` | float from `0.0` to `0.9`; default `0.2` | Fraction reserved for evaluation when `test_path` is absent; use a positive value when a holdout is required. A chronological holdout is used when `time_column` is set; otherwise the split is random and classification is stratified when possible. |
| `random_state` | integer; default `123` | Seed for the random holdout split. It is not automatically injected into estimators; set estimator seeds in `model_params` when needed. |
| `predictions_filename` | string; default `predictions.csv` | Predictions filename inside each model subrun's `results/` directory. |
| `results_filename` | string; default `results.json` | Model-zoo summary filename inside each model subrun's `results/` directory. |
| `metrics_filename` | string; default `metrics.json` | Metrics filename inside each model subrun's `results/` directory. |
| `id_column` | string or `null`; default `null` | Source column copied into per-model predictions as `id`. Row indices are used when omitted. |
| `classification_thresholds` | list of floats or `null`; default `null` | Sorted cut points used with classification to bin a continuous target via `numpy.digitize`; N thresholds create N+1 integer classes. A factory confusion summary is emitted only for binary outcomes. |
| `time_column` | string or `null`; default `null` | Datetime-like column used for a chronological split when `test_path` is absent. The newest `test_size` fraction becomes the holdout. |
| `standardize_targets` | boolean; default `false` | Regression only. Standardize the target after any transform, fit in standardized space, then invert predictions and reported metrics to the original scale. |
| `positive_class` | integer or `null`; default `null` | Binary classification label treated as positive for probability and confusion diagnostics. Model-zoo subruns prefer class `1`, then the highest class, when omitted; the factory confusion summary defaults to `1`. |
| `log_targets` | boolean; default `false` | Deprecated compatibility alias for `target_transform: log`. Do not set it together with a non-`none` `target_transform`. |
| `target_transform` | `none`, `log`, or `log1p`; default `none` | Regression only. Transform targets before optional standardization and invert predictions back to the original scale. `log` requires values greater than zero; `log1p` requires values greater than -1. |
| `drop_non_positive_targets` | boolean; default `true` | Drop invalid training targets before `log` or `log1p` transformation. When false, invalid values fail the run. |

Model compatibility by task:

| Task | Models |
| --- | --- |
| Regression only | `ridge`, `lasso`, `elasticnet`, `bayesian_ridge`, `gaussian_process` |
| Classification only | `logistic_regression` |
| Both | `random_forest`, `extra_trees`, `svm`, `knn`, `xgboost` |

Outputs in the factory run directory:
- `summary.csv` and `summary.json`: one row per model, with `metric_*` columns, optional
  `uncertainty_correlation`, and binary `confusion_*` values when available. Regression summaries
  also add OLS slope, intercept, R2, and RMSE diagnostics.
- `<model-name>/`: the complete model-zoo subrun, including its configured predictions, metrics,
  results, logs, and artifact.
- `artifacts/<model-name>_model.joblib`: pooled copies of successfully produced model bundles.
- `results/result_record.json`: canonical factory result. Its paths expose `summary_csv`, `summary_json`,
  and `log`.

### Python API
```python
from cadd_ml.model_factory.workflow import ModelFactoryConfig, ModelFactoryWorkflow

cfg = ModelFactoryConfig(train_path="train.csv", target_column="y", task="regression")
wf = ModelFactoryWorkflow(cfg)
job = wf.prepare_job()
result = wf.run(job)
print(result.metrics)
```

## Explore Classifier Tool (alpha)

Interactive threshold tweaking for classification runs (model-zoo or model-factory).

```bash
cat > explore_classifier.yaml <<'YAML'
job_id: <existing_job_id>
run_base: runs
# model_name: random_forest   # optional; required for model-factory to preselect
# positive_class: 1           # optional override, defaults to stored label or second fitted class
YAML

caddforge run ml explore-classifier --config explore_classifier.yaml
```

- Opens a Streamlit UI to select classifiers (for factory runs), adjust decision threshold (binary only), view confusion matrix and metrics, and save the chosen threshold.
- In the unreleased implementation the local UI owns a separate job and listens on loopback. Close the server with Ctrl+C. Closing the browser alone leaves the server running. Unsaved edits are discarded on exit. Saving creates a separate model version under the explorer run.
- Provides metric vs threshold plots (0.01 steps) to visualize how metrics move with the decision threshold.

- Requires `streamlit` and `plotly` installed locally (install with the `ui` extra or add manually).

### Finite threshold edit (unreleased)

The Host API lists the interactive tool as a session requiring
`streamlit.session.v1`. Its local batch bridge offers `ml/classifier-threshold`
for a reviewed edit without a running UI. Train with `ml/model-zoo` using an
explicit feature list and a binary classifier with probability support.
Bind the retained model result using its handle. Ordinary uploads cannot
supply a serialized estimator. Use a trusted environment with matching
Python, joblib and scikit-learn versions. Loading a joblib file can execute code.

For a trusted local run, save this YAML as `threshold.yaml` and run
`caddforge run ml classifier-threshold --config threshold.yaml`.

```yaml
model_path: /trusted/training-run/artifacts/model.joblib
positive_class: 0
threshold: 0.7
```

The worker uses fitted class order and chooses the positive label when its
probability is at least the threshold. Both labels must be integer-valued.
Omit the positive class to use the stored label or the second fitted class.
Each save produces `derivatives/<version>/model.joblib` and `threshold.json`
with both SHA-256 digests, class order and old and new policy. The source
stays unchanged. Use the derivative's absolute path as `model_path` for
Model Zoo prediction. Omitted Model Zoo paths now serialize as null and
still resolve to `artifacts/model.joblib`.



### Python API
```python
from cadd_ml.explore_classifier.workflow import ExploreClassifierConfig, ExploreClassifierWorkflow

cfg = ExploreClassifierConfig(job_id="existing_job_id", run_base="runs")
wf = ExploreClassifierWorkflow(cfg)
job = wf.prepare_job()
result = wf.run(job)  # launches Streamlit UI
```

## ANNalog Analogue Generator

Install ANNalog with `python -m pip install "caddforge-ml[annalog]==0.5.0"`.


Generates medicinal-chemistry analogues of one or more seed molecules using the
[ANNalog](https://github.com/DVNecromancer/ANNalog) SMILES-to-SMILES transformer,
then post-processes them into a reviewed report.

CADDForge defines three target modes for this workflow: `close`, `balanced`,
and `exploratory`. Each mode selects a CADDForge portfolio of generator
settings and enforces its structural category, so a balanced run reports
balanced molecules only. The old
five-level fingerprint-based interface and similarity output have been removed.

The seed-relative size window screens out truncated or oversized candidates
before structural matching. Each mode sets its own tolerance and shares the
configured absolute heavy-atom bounds.

```bash
cat > annalog.yaml <<'YAML'
input_smiles: "CC(C)Cc1ccc(cc1)C(C)C(=O)O"   # or input_path: seeds.smi
mode: balanced                                # close | balanced | exploratory

targets:
  target_molecules: 100       # unique, post-filtered molecules per seed
  strict: false               # true = reach exactly target_molecules or fail
  min_fraction: 0.8           # non-strict runs may stop at 80 of 100
  max_rounds: null            # mode-derived; integer pins a cap
  escalation_growth: 2.0      # widen the beam after each unsuccessful round
  max_generation_number: 10000
  max_stalled_rounds: 2       # give up after 2 rounds that add nothing new
  seeds: [42]                 # consumed one per round, then extended

generation:
  method: null               # null uses profile; beam | BF-beam | sampling
  generation_number: null    # mode-derived from target and oversampling
  temperature: null          # profile-derived; sampling only
  prefix: null               # null uses profile; 0 disables; N/string overrides
  filter_invalid: true
  max_length: 102             # must match the trained checkpoint
  loops: null                 # profile-derived; integer overrides recursive depth
  num_workers: 0              # use the Slurm allocation, or one local CPU
  # device: cpu               # cpu | cuda (defaults to cuda when available)

exclude:
  path: null                  # optional .smi/.csv/.tsv of structures to suppress
  match: canonical_smiles     # canonical_smiles | inchikey


size:
  enforce: true
  min_absolute_delta: 3       # keeps the window usable for small seeds
  min_heavy_atoms: 6          # absolute floor, survives physchem.enabled: false
  max_heavy_atoms: 70         # absolute ceiling, survives physchem.enabled: false

physchem:                     # Lipinski rule of five plus Veber, abbreviated here;
  enabled: true               # false skips descriptors and physchem gating entirely
  pass_threshold: null        # mode-derived; see show-config for full profile

checks:
  enabled: true
  database: chembl            # chembl (literature) | surechembl (patents)
  severe_alert_catalogs: [PAINS_A, BRENK]

output:
  table_format: tsv           # tsv | csv
  include_seed_column: false  # seed_id is always written regardless
  keep_input_echo: false      # drop molecules identical to their own seed
  write_sdf: false            # 2D SDF with every column as an SD tag
YAML

caddforge show-config ml annalog     # complete schema; derived values stay null
caddforge run ml annalog --config annalog.yaml
```

Outputs (under `results/`):
- `analogs.tsv`: one accepted molecule per row with `seed_id`, `rank`, canonical and raw SMILES, the model score, the round, profile and encoding that produced it, the structural edit profile, the seven descriptors, the seed-relative size columns, the enabled check columns, and `mpo_score` / `mpo_pass`.
- `analogs.smi`: plain SMILES paired with `<seed_id>:<rank>`; this is the `analogs` pipeline output port.
- `analogs.sdf`: optional, 2D coordinates with all report columns as SD tags.
- `rejected.tsv`: audit trail with a `reason` column (`invalid`, `input_echo`, `duplicate`, `excluded`, `size_window`, `hard_limit`, `closeness_category`, `closeness_exceeds_cap`, `closeness_insufficient_retention`, `closeness_excessive_ring_changes`, `closeness_unsupported_edit`, `closeness_lomap_zero_score`, `severe_alerts`, `lacan`, `ring_systems`, `check_unavailable`, `mpo_below_threshold`).
- `annalog_summary.json`, `resolved_config.json`, `result_record.json`.

ANNalog saves accepted molecules under `partials/analogs-*.smi` in the job
directory during generation and at the end of each round. After an interruption,
this file contains the last saved set in acceptance order. A job that finishes
its rounds but misses the strict target still writes the complete set it found
to the regular results directory.

### Filtering funnel

Stages run cheap to expensive and short-circuit on the first rejection, so costly
scoring and database lookups only see molecules that already passed the trivial
filters:

```
parse → canonicalize → drop seed echo → deduplicate → exclude list
  → seed-relative size window → descriptors and hard limits
  → structural closeness category → severe alerts → ChEMBL precedent checks
  → MPO aggregate vs pass_threshold
```

Canonicalization is a correctness requirement, not a nicety: ANNalog emits raw
decoder output, its beam decoders do not deduplicate at all, and its sampling
decoder deduplicates only on token sequences. Without canonical forms the unique
count would include duplicates and exclude-list entries written in another
spelling would be missed.

#### Molecular identity is not a canonical SMILES

A canonical SMILES identifies a drawing, not a compound. The same species can be
emitted as different tautomers (2-hydroxypyridine and 2-pyridone) or different
drawn charge states (`COOH` and `COO-`), each canonicalising differently and
each inflating the unique count that the convergence loop depends on.

`dedup_normalization` controls the identity key:

| value | behaviour |
| --- | --- |
| `canonical` | canonical isomeric SMILES; cheapest, the historical behaviour |
| `tautomer` | canonical tautomer first. **Default** |
| `tautomer_uncharged` | also neutralises what can be neutralised, merging drawn charge states |

Measured on 3,445 distinct generated molecules across three seeds, tautomer
normalisation removed 13 further duplicates (0.38%) and adding neutralisation
removed 15 (0.44%), at about 2.5 ms per molecule against roughly 38 ms for the
closeness gate. On one live balanced run it caught 2 extra duplicates. Small,
but they are factual errors in a uniqueness count.

Enumeration is bounded (64 tautomers, 100 transforms) and a failure falls back
to the canonical key, which is conservative: it can miss a duplicate but never
merges two different compounds. The seed's key is built with the same builder,
so a tautomer of the seed is recognised as the seed rather than reported as an
analogue of it. Reported structures are always the molecule as generated, never
the normalised form.

### Target modes: close, balanced, exploratory

`mode` is the only target-class interface. Each mode runs a measured portfolio
of generation profiles and **gates its output to its own structural category**,
so asking for `balanced` returns balanced molecules only.

```yaml
input_smiles: "CC(=O)Nc1ccc(C(=O)O)cc1"
mode: balanced          # close | balanced | exploratory
targets:
  target_molecules: 100
```

The gate is enabled by default and the first round is deliberately
oversampled. Explicit generation fields can pin a decoder, temperature or
prefix while the selected output category remains authoritative. Set
`closeness.enforce: false` only for diagnostic yield sweeps.

#### How many profiles each mode needs

The mapped gate was used to compare ten generation profiles on citalopram,
oxcarbazepine, and risperidone. The standard schedules use the following order:

| Mode | Core profiles, in order | Reserves, in order |
| --- | --- | --- |
| `close` | `bfbeam_p90`, `beam_p85` | `beam_p75`, `beam_p50` |
| `balanced` | `beam_p65`, `beam_p75` | `bfbeam_p90`, `beam_p55` |
| `exploratory` | `samp_t15_var`, `samp_t12_p30`, `beam_p75` | `beam_p50` |

The suffix of a beam profile gives its nominal frozen SMILES prefix
percentage. The free-tail limit can shorten that prefix for individual seeds.
The last balanced reserve uses a 55% nominal beam prefix. The close and balanced profiles use ten
randomized encodings and one generation loop.

ANNalog consumes one profile per round and stops when the target or
`min_fraction` is met. Reserves are attempted when the core leaves a
shortfall and the round and stall budgets permit more work. `max_rounds`
defaults to the portfolio length plus one, which permits one escalated
round. An explicit round limit takes precedence.

At a 10,000-molecule target, the 55% beam reserve saved 1 h 43 min on
citalopram and 51 min on oxcarbazepine compared with the sampling reserve.
Accepted yields changed by +44 and −302 respectively. The risperidone sampling
baseline timed out, so it provides no paired comparison.

#### Deliberate oversampling

Default generation width is based on the mode and target. The mapped-gate
portfolio comparison retained the existing factors.

| Mode | Default width relative to target |
| --- | ---: |
| `close` | 2.0× |
| `balanced` | 4.0× |
| `exploratory` | 1.3× |

Set `generation.generation_number` for a fixed starting width or
`generation.oversample_factor` for a different multiplier.

### Structural closeness: what a chemist means by "close"

The default `closeness.strategy: mapped` uses structural edit regions and
directional retention limits. Small decorations can remain close even when two
attachment positions change. Peripheral ring edits generally rank as balanced.
Core topology changes and changes in drawn formal charge rank as exploratory
subject to the same explicit eligibility checks. Every mode still requires an
exact category match.

For FEP-focused design, select the standard LOMAP gate:

```yaml
mode: close
closeness:
  strategy: lomap
  lomap_close_min: 0.72
  lomap_balanced_min: 0.40
```

ANNalog uses its atom correspondence to compute the installed standard LOMAP
score. Close requires a score at or above the close threshold. Balanced
requires a score at or above the balanced threshold and below close.
Exploratory requires a positive score below the balanced threshold. A score of
zero receives `closeness_lomap_zero_score`. A failed comparison receives
`check_unavailable`. Exact mode matching and the rest of the acceptance funnel
still apply. The mapped gate's retention, ring and edit limits are bypassed
in this strategy. Both `lomap` and the optional `lomap_hybrid` diagnostic
strategy require LOMAP and GUFE on the worker.
The [curated validation set](benchmarks/annalog-gating/reference.csv) covers
structural transformations, retained structure and eligibility. The report
includes the category, edit regions, retained fractions and a distance for
ranking within a category. Fields that could not be evaluated remain blank.

### Closeness compute cost and GPU scaling

The maximum common substructure search runs on CPU. ANNalog filters duplicates,
size violations and descriptor hard-limit failures before structural matching.

Each round's candidates are scored **in parallel** before the sequential funnel
walks them. RDKit releases the GIL inside `FindMCS`, so a thread pool suffices -
measured 3.7x at eight threads on real analogue pairs averaging 850 ms each, with
no processes and no molecule pickling. The thread budget is
`generation.num_workers`, shared with generation. In balanced mode on one seed
this cut MCS time from 31.4 s to 17.1 s and wall time from 62 s to 50 s.

The work is also bounded: each pair has `mcs_timeout_seconds` and the job carries
a cumulative `max_total_seconds`. Once the budget is spent, remaining molecules
are reported as `unavailable` and, when enforcing, rejected as
`check_unavailable` — never silently passed. Run metrics publish
`closeness_mcs_calls`, `closeness_scoring_wall_seconds`,
`closeness_mcs_sum_seconds`, `closeness_mcs_timeouts`, and
`closeness_budget_exhausted`. Wall time controls the budget; summed MCS time may
be larger under parallel execution and is never mixed into budget enforcement.

Measured GPU comparison, same node (2x RTX 2080 Ti, driver 580.173), 100
molecules requested from a 32-heavy-atom seed, in-job time excluding scheduler
wait, identical accepted counts on both devices:

| decoder | CPU, 4 workers | GPU | speedup |
| --- | --- | --- | --- |
| beam profile | 27.2 s | 13.7 s | 2.0x |
| sampling profile | 478.4 s | 385.8 s | 1.2x |

The beam decoders present the whole beam as one batch, which the GPU exploits.
ANNalog's sampling decoder is a sequential Python loop, so it is latency-bound
rather than arithmetic-bound and a faster card cannot help it much. Note also
that sampling is 15-18x slower than beam on either device: decoder choice
dominates device choice.

For libraries of 1,000–10,000 molecules, candidates are scored in worker-sized
thread waves under `generation.num_workers`. The default wall-time budget scales
with target and seed counts; `max_total_seconds` can pin an explicit job-wide
cap.

### Convergence and escalation

`strict: false` lets a run stop once `min_fraction` of the target is reached and
report whatever it found. `strict: true` keeps generating until the exact target
is met, and fails the seed with an actionable message if it cannot be.

Rounds advance through the selected mode's ordered portfolio. The beam
decoders are deterministic, so profiles vary method, prefix, and exploration
instead of repeating one request. After the portfolio is exhausted it cycles and
widens by `escalation_growth`. A stall guard abandons a seed after
`max_stalled_rounds` rounds that add nothing.

### Check gating

`chembl-gen-check` reports whether a structure's scaffold, generic skeleton and
ring systems already appear in ChEMBL or SureChEMBL, counts ChEMBL structural
alerts, and runs LACAN to flag bonds with essentially no database precedent.
Note the polarity: a `True` means *already present*, so close/balanced modes
read it as precedent and exploratory mode can expose the inverted novelty label.

Each check takes one of five actions, selected by the mode and overridable via
`checks.actions`:

| Action | Effect |
| --- | --- |
| `report` | emit a column |
| `flag` | emit a column, a `flag_*` column and a metrics tally |
| `novelty_label` | emit the inverted sense as `<check>_novel` |
| `soft_gate` | add a weighted MPO term that can push a molecule below the threshold |
| `gate` | outright veto, recorded in `rejected.tsv` |

| Mode | scaffold | skeleton | ring systems | severe alerts | alert count | LACAN |
| --- | --- | --- | --- | --- | --- | --- |
| close | report | report | soft_gate | soft_gate | report | soft_gate |
| balanced | report | report | report | soft_gate | soft_gate | flag |
| exploratory | novelty_label | novelty_label | report | report | report | report |

No mode vetoes on a chemistry check by default. Measured against five marketed drugs,
both LACAN and the PAINS/BRENK catalogs rejected close analogues that reviewers
judged reasonable, so both score down instead. Physicochemical hard limits and
the size window remain the only outright vetoes.

`check_structural_alerts` returns only a count, so it cannot say *which* alerts
fired. The severe-alert gate is therefore a separate RDKit `FilterCatalog`
(`checks.severe_alert_catalogs` plus `checks.severe_alert_smarts`) while the
count remains a reported or softly scored column.

**Severe alerts are counted relative to the seed.** An analogue generator should
ask "did we introduce a liability the seed did not already have?", not "is this
molecule flagged?" — three of five marketed drugs tested carry PAINS/BRENK
alerts themselves (selexipag `Aliphatic_long_chain`; ponesimod `imine_1` and
`Michael_acceptor_1`; aprocitentan `Aliphatic_long_chain`), and with a prefix
constraint holding most of the molecule fixed every close analogue inherits
them. Three columns are reported: `severe_alerts` (newly introduced, the value
that scores and gates), `severe_alerts_total` (absolute) and
`severe_alerts_inherited`. A second copy of an inherited alert still counts as
new, so duplicating a liability is not a free pass.

#### Designing an alert out

Seed-relative counting deliberately gives an inherited alert a free pass, which
is wrong when the goal is to *remove* the parent's liability. Set
`checks.severe_alerts_mode: absolute` to count every alert on the molecule:

```yaml
checks:
  severe_alerts_mode: absolute     # default is seed_relative
  actions:
    severe_alerts: soft_gate       # rank clean analogues above the parent's alert
    # severe_alerts: gate          # or require the alert to be gone
```

With `soft_gate` the analogues that removed the alert score above those that
kept it; with `gate` retaining it is rejected outright. All four columns
(`severe_alerts`, `_total`, `_inherited`, `_new`) are reported in either mode, so
the gating column follows the mode while the full picture stays visible.

Every configurable check-gating decision becomes a term in the single MPO profile — `gate` as a hard
limit, `soft_gate` as a weighted desirability term — so `mpo_score` reflects all
soft considerations and one precedence rule governs every veto. A check that
cannot be evaluated while it is gating yields the dedicated `check_unavailable`
reason, rather than silently passing or masquerading as a scientific rejection.

### Pipeline use

For a seed file, enable `distribution` with `by: input_path` and a `chunk_size`
or `chunks` count. In a pipeline, `scatter` also supports an explicit
`submission: individual` or `submission: array` on Slurm. Seed IDs are
assigned before partitioning and pooled tables preserve the configured
delimiter. Distributed runs require per-seed deduplication and the derived
per-seed MCS budget. A strict-target shortfall leaves its available reports
and marks the campaign failed.

The table is TSV by default and core's `filter.tabular` does not infer the
delimiter, so a downstream stage must pass it explicitly. Group by `seed_id`
before selecting, otherwise the result is the globally best molecules across all
seeds rather than the best per seed:

```yaml
stages:
  - id: generate
    tool: ml/annalog
    config: annalog.yaml
    inputs:
      seeds: prepare.molecules

  - id: best_per_seed
    type: filter.tabular
    inputs:
      table: generate.analogs_table
    config:
      input_delimiter: "\t"
      sort_by: mpo_score
      ascending: false
      group_by: seed_id
      top_n_per_group: 5
```

### Python API

```python
from cadd_ml.analogs import AnnalogConfig, AnnalogWorkflow

cfg = AnnalogConfig(
    input_smiles="CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    mode="balanced",
    targets={"target_molecules": 50},
)
wf = AnnalogWorkflow(cfg)
job = wf.prepare_job()
result = wf.run(job)

print(result.metrics["accepted"], result.metrics["closeness_balanced"])
print(result.paths["analogs_table"])
```

`AnnalogWorkflow` also accepts `generator=` and `checker=` overrides, which the
test suite uses to exercise the full funnel without loading the model or the
precedent database.

### Upstream components and attribution

This tool depends on, but does not vendor or redistribute, the following
third-party components. Each is installed from its own distribution and retains
its own licence:

- [ANNalog](https://github.com/DVNecromancer/ANNalog) (MIT) — the SMILES-to-SMILES
  transformer, its trained checkpoint and its vocabulary. Installed as the
  `annalog` distribution; the checkpoint and vocabulary ship inside that package
  and are loaded from it at runtime, so nothing is copied into `caddforge-ml`.
  Method described in [J. Cheminform. 10.1186/s13321-026-01186-6](https://doi.org/10.1186/s13321-026-01186-6).
- [chembl_gen_check](https://github.com/eloyfelix/chembl_gen_check) (MIT) — the
  ChEMBL and SureChEMBL precedent databases and structural-alert counting, built
  on [MolBloom](https://github.com/whitead/molbloom) filters.
- [LACAN](https://github.com/dehaenw/lacan) — the bond-plausibility algorithm
  exposed through `chembl_gen_check.check_lacan`. Reference: Dehaen, W.,
  [ChemRxiv 10.26434/chemrxiv.15001196](https://doi.org/10.26434/chemrxiv.15001196).
- [RDKit](https://www.rdkit.org/) (BSD-3-Clause) — descriptors, fingerprints,
  canonicalization and the `FilterCatalog` severe-alert catalogs (PAINS, Brenk).

### Known upstream behaviour worked around here

Documented for maintainers, since several design choices exist only because of
these specifics:

- `SMILESGenerator.generate_smiles` defaults `generation_method` to `'C-beam'`,
  which the decoder itself rejects; the method is always passed explicitly.
- The sampling decoder reseeds the process-global `random`, `numpy` and `torch`
  generators. Every call is wrapped so global RNG state is restored afterwards.
- `generate_variants` draws from the ambient global RNG and writes non-isomeric
  SMILES, so randomized encodings are reimplemented with a dedicated
  `random.Random` and stereochemistry preserved.
- `recursive_generation_with_beam` forwards a `tokenizer` keyword its callee does
  not accept, so recursion is implemented in this tool instead.
- The model vocabulary has 59 tokens and no entries for phosphorus, iodine or
  boron; unknown tokens are silently mapped to `<unk>`, so seeds are checked up
  front and reported.

### Compute budget

`generation.num_workers` defaults to `0`, which uses the Slurm CPU allocation
or one CPU in an unallocated local run. Explicit values are honored within
the allocation.

The limit is enforced rather than advisory — torch and the BLAS backends are
pinned to it before the model is built, because torch otherwise starts one thread
per physical core and a single job quietly occupies a whole shared node.

Measured scaling on one 29-heavy-atom seed: beam width 200 takes 120 s on one
core, 53 s on four and 34 s on all 36. Sampling barely responds to extra cores
(60 samples take ~60 s regardless) because ANNalog's sampling decoder is a
sequential Python loop. Throughput for many seeds therefore comes from running
jobs side by side with a modest `num_workers` each, not from raising it.

### Small batches

A CPU is usually sufficient for batches of about 100 accepted molecules per
seed, and it can be practical for 500–1,000 depending on the seed and profile.
Use `targets.strict: true` when a small batch needs an exact count. For many
independent seeds, CPU jobs can run in parallel with a modest core allocation.

### Large campaigns

For several thousand accepted analogues per seed, use a CUDA-capable GPU if
available. On SLURM, request a GPU and set `generation.device: cuda`.
Structural matching and other filters still use CPU cores.

Plan on roughly **4,000–6,000 accepted molecules per seed** as a starting
estimate for Balanced mode. In the initial 10,000-target runs, later rounds
often added only a few hundred new molecules as duplicates and out-of-mode
structures accumulated. Expect diminishing returns around **6,000** on seeds
that reach it. The point where yield slows varies by seed and profile, and
10,000 is a stretch target.

Completed single-seed Balanced runs on drug-like compounds targeted 10,000
molecules on an RTX 2080 Ti. They took about **1¼–5 hours** and yielded about
**4,500–6,700** accepted molecules. More demanding seeds can take six hours
or longer. ANNalog requests unlimited SLURM wall time by default
(`slurm_time: "0"`). On a cluster that requires a limit, set `slurm_time`
to a value the partition permits. For a 10,000-target run, allow **10 hours
or more** if available. Set `slurm_time: null` to use the partition default.
Actual time depends on the seed, generation profiles, GPU and CPU allocation.
More wall time gives the configured rounds time to finish. The round budget
and acceptance yield still determine how many molecules the job returns.

Use `targets.strict: false` for large campaigns so the job can return a
smaller usable set. Set `targets.min_fraction` to the fraction you are
comfortable stopping at. See the accepted count
and stop reason in the results, and use the partial SMILES file after an
interruption.

### Turning off physicochemical scoring

`physchem.enabled: false` skips descriptor calculation and all physicochemical
gating: no descriptor is computed or reported, and no hard limit or desirability
term applies. This is **not** the default.

The size artifact gate is a separate concern and stays in force: the
seed-relative window plus `size.min_heavy_atoms` / `size.max_heavy_atoms` still
remove degenerate fragments and run-away decoder output. Precedent-check gating
is likewise unaffected.

This matters for beyond-rule-of-five chemistry. The default profile is
calibrated for lead-like molecules, and a seed that already violates it — for
instance a TPSA above the 180 hard maximum — will have most of its analogues
suppressed for reasons unrelated to similarity. Either widen
`physchem.hard_limits` for such a series or disable the block.

## Next Steps
- Extend configs for model persistence and cross-validation.
- Add richer kernels and hyperparameter tuning helpers.
- Document feature preprocessing expectations for different kernels.
## Compressed inputs

Training, test, and PCA CSV inputs may be supplied as `.csv.gz`. They are expanded in job-local
runtime scratch, and saved configurations continue to reference the compressed source.

## Continuous integration and releases

`.github/workflows/release.yml` builds a wheel and source archive, validates
metadata, and tests the installed wheel on Linux with Python 3.10 and 3.12.
The lightweight test selection is recorded in `scripts/ci_tests.json`;
external scientific engines are validated separately.

Pushing a matching `v*` release tag publishes the tested artifacts to PyPI.
Branch pushes, pull requests and manual runs never publish. Configure a
PyPI Trusted Publisher for the `idorsia` repository, `release.yml` workflow
and `pypi` environment before pushing release tags. Runtime CADDForge
dependencies must already be available publicly; publish core first,
and publish docking/descriptors before MD.

## Portable training and PCA (unreleased)

The Workbench offers local training for Simple GP, Model Zoo and Model Factory,
and a local PCA tool. Review the CSV header and selected roles before running.
The browser fixes output filenames and does not accept serialized estimator
uploads. Use the versioned Host API with a verified retained model for inference.
The CLI and Python interfaces may open trusted local models. Never deserialize
a model from an untrusted source.

For a table with columns `code,x,z,y`, bind the CSV to `train` and select
`feature_columns: [x, z]`, `id_column: code` and `target_column: y`. The
schema's `x-caddforge-column` metadata identifies roles and the ports whose
headers supply choices. Select explicit, distinct features in fitted order.
The optional `test` CSV supplies separate evaluation rows. In `mode: predict`,
bind `test` to the inference table and `model` to a retained handle instead of
binding training rows. The target column may be absent from this table.
Model Zoo accepts its own fitted models, Model Factory outputs and classifier
threshold derivatives. Simple GP accepts its own models. The trusted worker
checks the reviewed digest before loading, then validates the bundle type and
fitted columns. A mismatch fails the job. Keep training and inference library
versions compatible. Inspect the JSON model card for the digest, features,
target transform, labels and package versions. Model Factory labels each
model, card and prediction table separately. Failed subruns remain visible.

Prediction rows carry an ID and a one-based `source_row` within the selected
CSV data, excluding the header. PCA takes `data` with ordered features and an
optional ID column. Dropped rows leave gaps in the source ordinals. Explained
variance fractions use total input variance even for truncated projections.
The PCA summary records the scaler, feature order and retained components.
The default Simple GP model location is still `artifacts/simple_gp_model.joblib`
when its optional path is null. GP latent and observation variances are
distinct and refer to the fitted target scale after undoing standardization.
For logged targets use the linear-scale variance columns for original units.
A row excluded from log fitting is labeled `excluded` in the prediction table.
The model card records the fitted target separately from the evaluation column.
Package versions describe the environment writing the card.

### Unreleased ANNalog Workbench and Host v1 support

Install `caddforge-ml[annalog]` in the scientific environment. The Workbench
uses local execution. Select one SMILES or supply a seed file and review
the portfolio, thresholds and exclusions. Use the bundled ANNalog 1.0.6
model. The process API and browser reject overrides of
`generation.resources_dir`, `generation.checkpoint_path` and
`generation.vocab_path`. These settings carry `x-caddforge-resource`
metadata. Custom model files are for trusted local CLI or Python use only.

With Host v1 bind `seed` to a single string or `seeds` to an uploaded
SMI, CSV or TSV file. To repeat a molecule give each occurrence a distinct
seed ID. To exclude structures bind `exclude_file` to one SMI, CSV or TSV
handle. The producer uses the nested `exclude.path` selector and default
canonical matching. Use the default TSV output names and keep the rejection
audit enabled. For example, select `mode: close`, set
`targets.target_molecules` to 5 and `generation.device` to cpu.
The chemistry settings and model defaults are those of the installed plugin.

Read `provenance` for ordered seed IDs, accepted counts and checkpoint
and vocabulary SHA-256 values. Use `seed_id` and one-based within-seed
`rank` in the accepted table to match the `seed_id:rank` product names.
The SMILES file has no coordinates. With `output.write_sdf` enabled, the SDF
contains generated 2D depictions. Inspect the rejected table for candidate
SMILES and reasons. A completed non-strict run can have zero products.
The rejection audit and original seed counts still apply.
