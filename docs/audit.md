# Technical audit and evidence scope

## Inputs and retention

The supplied notebook has 39 cells (executed Kaggle run). The FULL result archive contains 131 files, 17 score JSON files, one partition manifest, 17 prediction CSVs and matching per-class reports, plus figures, HTML map and two 16 × 16 class GeoTIFFs. The original source notebook and all 131 result files are preserved. The PDF, Word guide, PowerPoint and HTML export are retained under academic/. The original academic work was collaborative; Doha Belghadi maintains this personal portfolio edition. The presentation and PDF report are privacy-edited copies (the other contributor’s name is omitted); their substantive content is unchanged.

No original notebook cell is silently rewritten in the historical copy. A separate clean notebook removes outputs and defaults to QUICK, uses zero DataLoader workers in QUICK, uses a fresh version directory, and skips the QUICK spatial experiment if the small sample misses any class. The clean notebook source compiles; full GPU / remote STAC execution has not been performed in this audit environment.

## Independently checked

- 27,000 distinct tile IDs, exact class IDs, 16,200 train / 5,400 validation / 5,400 test across each split protocol.
- Random and spatial protocols have matched counts per class and partition.
- Each full test prediction file contains exactly its corresponding 5,400 IDs; demo covers 135 test IDs from the three classes.
- 86,535 prediction rows: labels, probability ranges and normalization, maximum-probability predictions (allowing numeric ties), accuracy, per-class precision/recall/F1/support, macro averages, and reported selected validation epoch.
- Every score's accuracy, macro precision, recall and F1 agrees with Bilan.csv and independently recomputed values.
- GeoAI18 and TorchGeo18 prediction files are byte-identical. RF_RGB has one printed-precision tie on Highway_1989.tif; the recorded Highway prediction is tied at the maximum and its metrics reconcile.
- Casablanca CSV: 247 unique common grid cells, 9 identical labels, agreement 3.6437%. ResNet50 is the top validation-F1 configuration among the five architecture models.
- Both GeoTIFFs were opened and checked against the archived CSV grid: 16×16, 247 class values and 9 nodata values, 640 m pixels, EPSG:32629 reported by GDAL, nodata 255. Their class values match all listed tile coordinates.
- Code compiles statically and a standard-library verification script runs from the repository root. Six offline tests passed locally. See verified-results.json for the machine-readable audit.

## What the result does and does not show

- The five architectures are different full configurations: random initialization vs transfer, different input sizes, learning rates, and parameter counts. This is not a controlled architecture-only superiority experiment.
- One seed and one split per configuration; no confidence intervals or repeated-run uncertainty.
- Spatial and class-count-matched shuffled partitions contain different test images. Drop in macro F1 is meaningful evidence of harder spatial generalization, not proof of a specific leakage mechanism.
- Reader comparison checks three pixel tensors for equality and finds identical saved predictions in this particular run. Timing is for the complete cached training/validation pipeline, not library-wide throughput.
- CNN spectral inputs have different channel counts/parameter counts and train-only normalization. NDVI is derived from existing bands; it adds a feature transformation rather than a new sensor signal.
- Random Forest timing excludes separately measured feature extraction; CNN timings use a GPU, and RF uses CPU. Report measurements as descriptive, not a fair speed ranking.
- Pre-trained DOTA8 detector outputs illustrate oriented bounding boxes, not a trained detection model or independently measured detection performance.
- 3.64% Sentinel/Landsat agreement on unlabeled Casablanca tiles is not accuracy, IoU or ground truth. Both predictions can be wrong. No pixel-wise segmentation trained or evaluated.
- A successful offline audit does not reproduce GPU training or establish that all public network endpoints and third-party versions are still available.

## Publication hygiene

The original raw EuroSAT/DOTA8 datasets, cached spectral cubes, private configuration, training checkpoints and serialized RF models are not included. Historical output files contain derived example imagery, map assets and predictions. Check source terms and credit for all embedded imagery and original joint documents before publishing. The repository includes no fabricated performance claims or new training runs.
