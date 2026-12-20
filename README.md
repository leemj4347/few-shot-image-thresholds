# Few-shot Image Registry Thresholds

Support-based threshold prediction and residual calibration for image-copy detection.

## Score inputs and trained predictors

Download the [score inputs and trained predictors](https://github.com/leemj4347/few-shot-image-thresholds/releases/tag/training-inputs), or run:

```shell
python -m pip install -r requirements-analysis.txt
python -m pip install torch==2.14.1
python download_training_inputs.py --output score-data
```

Evaluate a saved predictor:

```shell
python score_experiments.py --inputs score-data/score-inputs --models score-data/trained-models --output results/saved-scores
```

Train and evaluate the same setting from score inputs:

```shell
python score_experiments.py --inputs score-data/score-inputs --output results/retrained-scores --train
```

The default setting is DBpHash, the proposed predictor, n = 100, alpha = 0.01 and training seed 42, with NP and Fisch calibration. Select settings with `--scheme`, `--family`, `--n`, `--alpha` and `--seed`. Add `--all` to run all 400 available settings across DBpHash, pHash and SSCD. Filters restrict that set; `--all --scheme dbp` selects the 360 DBpHash settings. Each output directory must be new.

```shell
python score_experiments.py --inputs score-data/score-inputs --output results/all-scores --all
python score_experiments.py --inputs score-data/score-inputs --output results/few-shot --scheme dbp --n 10 --all
python score_experiments.py --inputs score-data/score-inputs --output results/disc21 --evaluation disc21
```

The release contains 1,628 internal task bundles per representation (DBpHash, pHash and SSCD), 120 DISC21 external-evaluation bundles per representation (DBpHash and SSCD), and 400 trained predictor checkpoints. Tasks retain the ordered normal support scores, evaluation scores, edited-positive scores, and development pair-score inputs. `tasks.json` specifies the partitions and file checksums; `models.json` specifies the model settings and checkpoint checksums. The separate registry/query manifests below identify the image sets.

The predictor families are `proposed`, `h256`, `h440`, `no_standardization`, `no_registry_size` and `original_deepset`. The latter three are DBpHash input ablations. pHash and SSCD provide the proposed predictor at n = 10 and 100 and alpha = 0.01 and 0.05. DISC21 evaluation uses the DBpHash proposed/H256 and SSCD proposed settings at those support sizes and levels. SSCD checkpoints are the threshold predictors trained in this study, not the SSCD image encoder.

`image_hashes.parquet` and `variant_hashes.parquet` contain this study's perceptual hashes keyed by the anonymous image IDs in the manifests. They contain no image pixels or original filenames. SSCD embeddings, source images and official DISC21 annotations are not included. Score-input experiments do not require those files or a GPU. Fisch source files are obtained from the pinned upstream commit by the download command.

## Numerical results

Download [registry-metrics.zip](https://github.com/leemj4347/few-shot-image-thresholds/releases/download/paper-results/registry-metrics.zip) and extract it.

Python 3.12:

```shell
python -m pip install -r requirements-analysis.txt
python analysis/recalculate.py --data /path/to/metrics --output /path/to/results
```

The output contains condition summaries, registry FAR order statistics, edit-wise detection rates and paired bootstrap intervals. Rates are proportions; `schema.json` describes the inputs. Development-selected shifts remain fixed during interval calculation.

The archive contains evaluation measurements. It supports recalculation of the reported numerical analyses, rather than model retraining or image-score generation.

## Pooled NP baselines

The numerical archive includes the global and nearest-registry-size pooled NP results in `metrics/support_baselines/`. To recompute these methods from the public DBpHash score inputs:

```shell
python analysis/recalculate_pooled_np.py --inputs score-data/score-inputs --output results/pooled-np
```

This command uses the normal evaluation scores of the 324 fit tasks. It pools them globally or by the registry size nearest in log10 M, with ties assigned to the larger size. It does not use the new registry's support queries or train a predictor. Outputs are registry-level rows, condition summaries and fitted thresholds for n = 10, 20, 50 and 100 and alpha = 0.01 and 0.05. Add `--n 100` for the main comparison.

## Predictor ablations

Download [ablation-results.zip](https://github.com/leemj4347/few-shot-image-thresholds/releases/download/predictor-ablations/ablation-results.zip) and extract it. It contains registry-level results for three input variants, both calibration rules, four support sizes, three nominal levels and five seeds; model weights are supplied separately in the score-input release.

```shell
python analysis/recalculate_ablation.py --data /path/to/results/ABL --main-data /path/to/metrics --output /path/to/ablation-summary
```

The `--main-data` directory is the numerical archive above. It supplies the proposed predictor, H256 and Z-norm reference rows for the combined table.

## Calibration task counts

Download [calibration-size-results.zip](https://github.com/leemj4347/few-shot-image-thresholds/releases/download/calibration-size/calibration-size-results.zip) and extract it. Results use 100 support queries, calibration task counts of 59–324, and five training seeds.

```shell
python analysis/recalculate_calibration_size.py --data /path/to/results/calibration_size/calsize_runs.csv --output /path/to/calibration-size-summary
```

## Additional experiments

Download [additional-results.zip](https://github.com/leemj4347/few-shot-image-thresholds/releases/download/additional-experiments/additional-results.zip) and extract it.

```shell
python analysis/recalculate_additional.py --data /path/to/additional-results --main-data /path/to/metrics --ablation-data /path/to/results/ABL --task-data /path/to/registry-sets --score-inputs score-data/score-inputs --output /path/to/additional-summary
```

The archive contains capacity-matched H440 measurements, residual diagnostics, finite-query FAR intervals, excluded-task counts, development-selected operating points, and evaluation-stage collection sensitivity results. The command also recalculates detection-floor counts (Supplementary Table S5), FAR-interval summaries by evaluation-pool size (Table S8), and collection exclusion from the released scores and manifests (Table S9). Registries with no remaining normal evaluation queries after exclusion are omitted for every method; `empty_query_registries` records their number. Collection identifiers are anonymized. Source images are not included. Score inputs and model weights are supplied separately in the score-input release.

## Size-matched growth and inflow

Download [matched-growth-results.zip](https://github.com/leemj4347/few-shot-image-thresholds/releases/download/matched-growth/matched-growth-results.zip) and extract it.

```shell
python analysis/recalculate_matched_growth.py --data /path/to/matched-growth-results --output /path/to/matched-growth-summary
```

For each test task with an inflow registry, a growth registry and an inflow registry of equal size are compared. Both keep the base registry and add k images, where k is the smaller of the number of images added by inflow and the number available to growth. Growth images are drawn by the growth rule from the non-reserved pool, excluding the task's support and evaluation queries; inflow images are drawn from the reserved new collections, and all of them are used when k equals the inflow addition. Support and evaluation queries, positive queries, trained predictors and the residual calibration value are unchanged, and no model is retrained.

The archive contains `rows.parquet`, `summary.csv`, `paired_diff.csv`, `matched_registries.csv`, `score_ks_by_task.csv`, `matched_sets.parquet` and `schema.json`. Measurements cover n = 10 and 100, α = 0.01 and 0.05, and training seeds 42–46. The fixed DBpHash threshold is evaluated on the same queries. Of 244 eligible tasks, 241 permit matched construction; three have no eligible growth images. Source images and size-matched task-score arrays are not included. Internal task scores and model weights are supplied separately in the score-input release.

Paired intervals resample task seeds within each domain/size/n/α setting after averaging training seeds, using 2,000 draws and random seed 20261212. They are conditional on the stored predictors, calibration values and task construction.

`matched_sets.parquet` gives anonymous image IDs for the two matched registries. Support, evaluation and positive-query IDs are unchanged from the corresponding task in the registry/query manifests below. To reconstruct the matched registry IDs as well as the summaries, add the manifest directory:

```shell
python analysis/recalculate_matched_growth.py --data /path/to/matched-growth-results --task-data /path/to/registry-sets --output /path/to/matched-growth-summary
```

## Task manifests and sampling

Download all ZIP files from [Registry and query manifests](https://github.com/leemj4347/few-shot-image-thresholds/releases/tag/registry-sets) and extract them into the same directory, or use:

```shell
python analysis/download_task_sets.py --output /path/to/registry-sets
```

The manifests contain the 2,376 designed internal tasks, including 1,628 constructible and 748 excluded tasks. The constructible tasks comprise 324 fit, 324 calibration, 568 development and 412 test bundles; the test bundles yield 1,016 base, growth and inflow registries.

| File | Contents |
| --- | --- |
| `tasks.parquet` | Task identifier, partition, domain, size, seed, eligibility and member-file location |
| `registries.parquet` | Registry kinds, effective sizes and query counts |
| `images.parquet` | Anonymous image IDs, decoded-pixel identifiers, collection aliases, roles and edit seeds |
| `split_units.csv` | Collection/group split identifiers and assigned roles |
| `members/*.npz` | Ordered registry, support, full evaluation, scoring-evaluation and positive-query IDs |
| `edits.json` | Edit indices and the 23 evaluated edit names |
| `sampling.json` | Task settings, seed offsets and the DISC21 split recipe |
| `disc21_reference_split.npz` | Own background/external split as indices in the official reference ordering |

```shell
python analysis/export_task_sets.py --data /path/to/registry-sets --task test_disc21_random_m10_s00 --output /path/to/task-sets
```

Support size n uses the first n entries of the ordered support array. The full evaluation pool is retained separately from the scoring pool, which is capped at 5,000 queries for train-role tasks. Fit and calibration use train-role seeds 0–35 and 36–71, respectively. Training seeds are 42–46. Effective settings are also in `configs/task_sampling.json`; decoding and preprocessing are specified in `configs/preprocessing.json` and implemented in the referenced source files.

Image IDs and collection aliases describe this study's selections, not provider filenames. A decoded-pixel identifier permits matching an independently obtained image using `pixel_group_id` in `src/core/hashcache.py`; `variant_seed` supplies its stochastic-edit seed without disclosing the original filename. The manifests can recreate the identifier sets without image pixels. Recreating image scores additionally requires the corresponding source images.

Task and exclusion counts and calibration-overlap statistics can also be recalculated from these manifests:

```shell
python analysis/recalculate_task_sets.py --data /path/to/registry-sets --output /path/to/task-summary
```

Positive-query arrays retain the available reference and evaluation edit rows. The reported 23-edit detection metric uses only `evaluated_edit_names` in `edits.json`.

## Reproduction scope

| Available inputs | Results that can be recalculated without NFT images |
| --- | --- |
| Registry measurements | FAR, TPR, BA, violation rates, condition counts and paired intervals |
| Ablation and calibration-size measurements | Predictor-ablation and calibration-task-count summaries |
| Additional measurements | H440 summaries, residual and finite-query intervals, fixed development operating points and collection-sensitivity summaries |
| Size-matched growth and inflow measurements | Paired differences between base, size-matched growth and size-matched inflow registries |
| Task manifests | Registry/query membership, split assignments, query order, task counts and exclusion counts |
| Score inputs and own predictor checkpoints | Predictor retraining, residual calibration and registry evaluation from stored scores |
| Own perceptual hashes | Pair/registry hash scores for images and edits represented in the supplied hash tables |

Source images, original image filenames and URLs, official annotations, SSCD embeddings and the SSCD encoder weights are not included. The score-input commands reproduce predictor training and evaluation without NFT images. They begin with stored similarity scores, rather than regenerating those scores from image pixels. The original image-experiment commands below additionally require the source images and the input files listed in `configs/inputs.json`; that complete image-input bundle is not supplied.

## Image experiments

```powershell
./setup_env.ps1
Copy-Item configs/paths.example.json configs/paths.json
python prepare_inputs.py --source /path/to/task-inputs --fisch-source /path/to/few-shot-cp
./run_all.ps1
```

Set the image locations in `configs/paths.json`. The task-input directory must contain the relative files listed in `configs/inputs.json`; these inputs are separate from the numerical archive. Full image experiments require the source image pools, task inputs and PyTorch. SSCD inference requires an NVIDIA GPU with CUDA.

Individual stages and additional analyses:

```powershell
./run_step.ps1 -Step main
./run_step.ps1 -Step ablation
./run_step.ps1 -Step calibration_size
./run_step.ps1 -Step capacity
./run_step.ps1 -Step review_analysis
./run_step.ps1 -Step operating_points
./run_step.ps1 -Step collections
./run_step.ps1 -Step matched_growth
./run_analysis.ps1
```

Use empty result and training-output directories for a new experiment. Completed models remain available to downstream evaluation stages. Numerical results are written to `results/`; additional analyses to `runs/`.

## External resources

- Fisch et al.: [Few-shot Conformal Prediction with Auxiliary Tasks source](https://github.com/ajfisch/few-shot-cp/tree/bcd18d1726541da827f7530a724460bd735bc0ed), commit `bcd18d1726541da827f7530a724460bd735bc0ed`.
- SSCD: [source repository](https://github.com/facebookresearch/sscd-copy-detection) and [TorchScript weights](https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt).
- DISC21: [dataset provider](https://ai.meta.com/datasets/disc21-downloads/). Obtain the reference images, development queries and official ground truth from the provider.
- NFT-Classifier: [Shaun Mak, Kaggle, version 3](https://www.kaggle.com/datasets/shaunmak/nft-classifier/versions/3), updated 6 April 2022. The images are not redistributed.
