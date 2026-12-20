# GeoAI — Multispectral Land-Cover Classification

**An end-to-end experimental study of satellite image classification, spectral information, spatial generalization and cross-sensor transfer.**

Portfolio maintainer: **Doha Belghadi** · Master Big Data & Intelligent Systems

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C)
![TorchGeo](https://img.shields.io/badge/TorchGeo-remote%20sensing-2F855A)
![Rasterio](https://img.shields.io/badge/Rasterio-geospatial-2878B5)
![Experiments](https://img.shields.io/badge/FULL%20experiments-17-007F86)
![Audit](https://img.shields.io/badge/archived%20predictions-86%2C535-007F86)

## Overview

This project investigates how deep learning and classical machine learning can transform multispectral Earth observation imagery into land-cover labels. It goes beyond selecting the best classifier: the experiments examine the contribution of infrared bands, the effect of geographically separated evaluation, the choice of data reader, model interpretability, and the difficulty of transferring a learned classifier between satellite sensors.

The experiments use **EuroSAT**, based on Sentinel-2 imagery, and include an exploratory geospatial transfer study over Casablanca, Morocco. Original execution outputs, predictions, training curves, confusion matrices, academic deliverables and a separate reproduction notebook are included.

| Experimental scope | Recorded evidence |
|---|---:|
| EuroSAT images | 27,000 |
| Land-cover categories | 10 |
| Multispectral bands | 13 |
| FULL run scored configurations | 17 |
| Archived test prediction rows | 86,535 |
| Best recorded test accuracy | 98.28% |
| Best recorded test macro F1 | 98.26% |
| Casablanca paired valid tiles | 247 |

The main scientific finding is that strong in-distribution results do **not** guarantee robust geographic or cross-sensor generalization. All reported performance values below are from the supplied historical Kaggle execution, independently reconciled against its prediction CSVs; no new GPU training is claimed.

## Contents

- [System architecture](#system-architecture)
- [Dataset and partition strategy](#dataset-and-partition-strategy)
- [Methodology](#methodology)
- [Experimental results](#experimental-results)
- [Interpretability and detection](#interpretability-and-detection)
- [Casablanca cross-sensor experiment](#casablanca-cross-sensor-experiment)
- [Reproduction and verification](#reproduction-and-verification)
- [Repository structure](#repository-structure)
- [Academic documentation](#academic-documentation)
- [Limitations and future work](#limitations-and-future-work)
- [Data and acknowledgements](#data-and-acknowledgements)

## System architecture

![GeoAI end-to-end experimental architecture](docs/diagrams/pipeline.png)

The workflow is modular:

1. Load EuroSAT multispectral tiles using TorchGeo or GeoAI/Rasterio.
2. Construct the partition manifest, prepare spectral channels and fit train-only spectral normalization statistics.
3. Train five image architectures, compare two reader configurations, test spectral subsets, and train Random Forest models with tabular spectral features.
4. Evaluate held-out predictions with accuracy, macro precision, macro recall, macro F1 and class-level diagnostics. Select weights using validation macro F1.
5. Compare geographically separated and class-count-matched shuffled partitions.
6. Visualize class evidence with Grad-CAM, demonstrate oriented bounding-box detection and test transfer to aligned Casablanca imagery.
7. Persist CSV/JSON reports, PNG diagnostics and geospatial raster/map outputs.

Editable Graphviz sources are in [docs/diagrams](docs/diagrams/).

## Dataset and partition strategy

EuroSAT contains 64 × 64 pixel multispectral image patches. The archived full manifest records every tile identifier, its label and partition assignment.

![Examples of the ten EuroSAT categories](results/full/01_classes.png)

| Class | Images |
|---|---:|
| AnnualCrop | 3,000 |
| Forest | 3,000 |
| HerbaceousVegetation | 3,000 |
| Highway | 2,500 |
| Industrial | 2,500 |
| Pasture | 2,000 |
| PermanentCrop | 2,500 |
| Residential | 3,000 |
| River | 2,500 |
| SeaLake | 3,000 |

The FULL run uses 60% training (16,200), 20% validation (5,400) and 20% test (5,400). The separate spatial experiment contrasts a spatial partition with a shuffled partition matched to its class counts, with the same total split sizes. These are two different sets of held-out images, not two evaluations on an identical test set.

- **RGB transfer pipeline:** select visible bands B04/B03/B02, scale and clip reflectance-like input values to the 8-bit range, apply ImageNet normalization; upsample inputs for pretrained models to 224 × 224.
- **Spectral pipeline:** retain selected raw channels and normalize each channel using training statistics.
- **Augmentation:** horizontal flips during training.
- **Reproducibility:** fixed seed 42; archived [partition manifest](results/full/partitions.csv) and [runtime configuration](results/full/config.json).

## Methodology

### Lightweight CNN

The custom baseline has two convolution blocks followed by global average pooling and a linear classifier. It is deliberately small, making the impact of spectral channels easier to study.

![Lightweight CNN architecture](docs/diagrams/cnn.png)

| Stage | Shape for RGB input |
|---|---|
| Input | 3 × 64 × 64 |
| Conv 3×3 → ReLU → MaxPool 2×2 | 16 × 32 × 32 |
| Conv 3×3 → ReLU → MaxPool 2×2 | 32 × 16 × 16 |
| Global average pooling | 32 |
| Linear classification head | 10 logits |

The RGB configuration contains **5,418 trainable parameters**. Spectral configurations change the input-channel count; the remaining architecture is the same. Training uses cross-entropy, AdamW, batch size 32, weight decay 10⁻⁴ and a learning rate of 10⁻³ for the small CNN (10⁻⁴ for transfer models). The main FULL experiments use up to 12 epochs, early stopping with patience 3, and checkpoint selection by validation macro F1. Reader comparison and three-class demonstration have their own epoch limits.

### Transfer learning models

| Model | Role |
|---|---|
| ResNet50 | Residual convolutional transfer learning |
| EfficientNet-B0 | Efficient convolutional transfer learning |
| ViT-Tiny | Transformer-based image classification |
| YOLO11n-cls | Lightweight pretrained image classification |
| ResNet18 | Controlled reader comparison |

The main comparison includes models initialized from pretrained weights and a CNN trained from scratch. It therefore compares **complete training configurations**, not a controlled architecture-only ablation.

### Multispectral features

Three common normalized-difference indices are used to illustrate different spectral properties:

- NDVI = (B08 − B04) / (B08 + B04): vegetation.
- NDWI = (B03 − B08) / (B03 + B08): water-oriented McFeeters index.
- NDBI = (B11 − B08) / (B11 + B08): built-up-oriented index.

The spectral CNN ablation uses RGB, RGB + NIR, RGB + NIR + NDVI, and all 13 bands. Random Forest experiments use per-band and optional per-index mean and standard deviation (6, 26 and 32 features). The forest has 200 trees, minimum leaf size 2 and square-root feature sampling.

![RGB and multispectral index examples](results/full/Indices_RVB_NDVI_NDWI_NDBI.png)

## Experimental results

Macro F1 is the arithmetic mean of class-level F1 scores, giving each class equal weight. All scores are percentages rounded to two decimal places. Consult the original [complete score table](results/full/Bilan.csv), [verified numerical results](docs/verified-results.json) and [audit](docs/audit.md) for the underlying values and evidence.

### 1. Image architecture benchmark

| Model | Test accuracy | Test macro F1 | Validation macro F1 | Parameters |
|---|---:|---:|---:|---:|
| Custom CNN | 75.43% | 74.59% | 74.03% | 5,418 |
| ResNet50 | 98.04% | 98.00% | **98.21%** | 23,528,522 |
| EfficientNet-B0 | 98.07% | 98.03% | 98.13% | 4,020,358 |
| ViT-Tiny | 98.02% | 97.94% | 98.15% | 5,526,346 |
| YOLO11n-cls | **98.28%** | **98.26%** | 98.21% | 1,543,914 |

ResNet50 has the highest validation macro F1 at full precision (0.9821491 versus YOLO11n-cls at 0.9821349). It was selected for the Casablanca experiment using the validation result rather than the test leaderboard. The tiny difference should not be interpreted as statistically significant.

![Architecture benchmark](results/full/Bilan_Architectures.png)

Archived batch-inference time per image on the original runtime: CNN 0.029 ms, ResNet50 3.415 ms, EfficientNet-B0 1.304 ms, ViT-Tiny 1.198 ms, YOLO11n-cls 0.318 ms. These are measured pipeline-specific batch timings, not deployment latency guarantees.

[YOLO confusion matrix](results/full/YOLOcls_confusion.png) · [ResNet50 training curves](results/full/ResNet50_courbes.png) · [ResNet50 per-class report](results/full/ResNet50_classes.csv)

### 2. What does multispectral information add?

| CNN input | Channels | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| RGB | 3 | 77.44% | 76.27% |
| RGB + NIR | 4 | 88.00% | 87.64% |
| RGB + NIR + NDVI | 5 | 86.78% | 86.33% |
| All bands | 13 | **89.67%** | **89.26%** |

Full multispectral input improves macro F1 by **12.99 percentage points** compared with spectral RGB. Adding NDVI to RGB + NIR does not improve this particular run; NDVI is transformed information from existing bands, not an independent measurement. The spectral RGB baseline uses train-derived raw-channel normalization, unlike the 8-bit/ImageNet-normalized main CNN baseline.

![Spectral-band comparison](results/full/Bilan_Bandes.png)

### 3. Classical machine learning versus lightweight CNN

| Random Forest features | Features | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| RGB statistics | 6 | 76.57% | 75.57% |
| All-band statistics | 26 | 89.15% | 88.65% |
| All bands + indices | 32 | **90.22%** | **89.79%** |

The best forest configuration slightly exceeds the all-band lightweight CNN on this split. Feature statistics are computationally compact but discard spatial topology. CPU forest timings exclude separately measured extraction (33.75 s), so do not compare raw timings directly with GPU inference.

![Random Forest and CNN comparison](results/full/Bilan_Forets_et_CNN.png)

### 4. Impact of spatially separated evaluation

| Partition protocol | Test accuracy | Test macro F1 |
|---|---:|---:|
| Class-count-matched shuffled | 79.04% | 72.61% |
| Spatially separated | 51.50% | 46.55% |
| Difference (shuffled − spatial) | 27.54 pp | **26.05 pp** |

The reduced macro F1 is a warning that performance on a conventional partition may not translate to new geographic locations. These split protocols evaluate different images with matching per-class counts; the measured gap is not proof of a particular leakage mechanism.

![Spatial partition experiment](results/full/Bilan_Partitions.png)

### 5. TorchGeo versus GeoAI reader

| ResNet18 reader | Test accuracy | Test macro F1 | Train + validation time |
|---|---:|---:|---:|
| TorchGeo | 97.74% | 97.72% | 303.67 s |
| GeoAI | 97.74% | 97.72% | 304.88 s |

The notebook compares three sample tensors; the full archived test prediction CSVs are byte-identical. The timings describe the complete cached training/validation run, not general reader throughput. [Reader comparison figure](results/full/Bilan_Lecteurs.png).

### 6. Small three-class demonstration

A reduced experiment on Forest, Residential and SeaLake uses 630 training, 135 validation and 135 test samples. Its test accuracy is 83.70% and macro F1 is 83.63%. This pedagogical demonstration is not directly comparable with the ten-class experiments. [Demo confusion matrix](results/full/Demo_confusion.png).

## Interpretability and detection

Grad-CAM visualizations help inspect which regions of input patches contribute to class predictions. The comparison figure targets the same true class across the three models under comparison; individual maps are normalized per image and should not be interpreted as calibrated, causal explanations.

![Grad-CAM comparison](results/full/GradCAM_comparaison.png)

The project also includes an illustrative oriented bounding-box (OBB) detection example using a pretrained YOLO11n-OBB detector on DOTA8 (four validation images, nine recorded boxes). This demonstrates localization, not an independently trained detector or an mAP evaluation. Pixel-wise semantic segmentation is not trained or evaluated in this repository.

[Detection example](results/full/Detection_P1470__1024__3296___1648.png) · [Detection records](results/full/Detection.json)

## Casablanca cross-sensor experiment

![Casablanca transfer architecture](docs/diagrams/casablanca.png)

The selected ResNet50 model is applied to same-day Sentinel-2 and Landsat 9 surface-reflectance scenes around Casablanca. The notebook retrieves scenes using a STAC catalog, converts wavelengths to comparable RGB bands, scales reflectance with sensor-specific parameters, aligns them onto a common UTM grid, applies clear-pixel masks, classifies valid tiles and exports geospatial results.

| Property | Sentinel-2 | Landsat 9 |
|---|---|---|
| Acquisition date | 2024-07-14 | 2024-07-14 |
| Native visible-band resolution | 10 m | 30 m |
| Scale / offset | 0.0001 / −0.1 | 0.0000275 / −0.2 |
| Quality masking | SCL classes 4–7 | QA_PIXEL bits 0–5 clear |

Common grid: EPSG:32629 (UTM zone 29N), 1,024 × 1,024 pixels at 10 m resolution, divided into 16 × 16 non-overlapping 64-pixel tiles (640 m per side). A tile must have at least 95% common valid pixels. The full study retains 247 of 256 possible tiles.

![Casablanca sensor and class comparison](results/full/Maroc_classes.png)

The two sensors agree on **9 of 247 tiles (3.64%)**. This is **prediction agreement, not classification accuracy**: there are no ground-truth land-cover labels for these tiles. Upsampling Landsat does not restore native 10 m detail; spectral/radiometric differences, scene context and geographic domain shift remain. The predictions are exploratory, not a validated land-use map.

| Output | File |
|---|---|
| Interactive map (open locally) | [Carte_Maroc.html](results/full/Carte_Maroc.html) |
| Sentinel labels, 16 × 16 GeoTIFF | [Sentinel_classes.tif](results/full/Sentinel_classes.tif) |
| Landsat labels, 16 × 16 GeoTIFF | [Landsat_classes.tif](results/full/Landsat_classes.tif) |
| Per-tile predictions and maximum probabilities | [Maroc_tuiles.csv](results/full/Maroc_tuiles.csv) |
| Scene identifiers and acquisition metadata | [Maroc_sources.json](results/full/Maroc_sources.json) |
| Agreement, class legend and nodata | [Maroc_accord.json](results/full/Maroc_accord.json) |

Both class rasters have a 640 m pixel grid and nodata value 255. They can be inspected with compatible GIS software (e.g. QGIS or ArcGIS); the HTML map may require internet access for basemap and library resources.

## Reproduction and verification

### A. Inspect the original executed experiment

Open [GeoAI_FULL_Executed.ipynb](notebooks/GeoAI_FULL_Executed.ipynb) in Jupyter/Kaggle or browse the [HTML export](docs/academic/GeoAI_Notebook.html) locally. The original executed notebook is retained exactly as supplied, including its outputs. The extracted historical results are under [results/full](results/full/).

### B. Verify the archived results offline

Python 3.11+ is recommended. No dataset, model weights, GPU or external dependencies are required for this step.

```bash
git clone https://github.com/dohabelghadi/geoai-land-cover-classification.git
cd geoai-land-cover-classification
python scripts/verify_results.py
python -m unittest discover -s tests -v
```

The verifier independently recomputes classification metrics and checks partition IDs, row counts, labels, probability consistency and Casablanca agreement. The repository includes a GitHub Actions workflow to run these checks on push and pull request. This does not rerun training.

### C. Rerun the training pipeline on Kaggle

1. Create a Kaggle notebook and import [GeoAI_Reproduce.ipynb](notebooks/GeoAI_Reproduce.ipynb).
2. Enable GPU and internet access, using a compatible GPU runtime with matching PyTorch and torchvision.
3. Run the setup cells; the notebook installs GeoAI, TorchGeo, timm, Ultralytics, Rasterio and STAC dependencies. The dependency list is documented in [requirements-kaggle.txt](requirements-kaggle.txt).
4. Start in `MODE = "QUICK"` to check the environment. It still downloads the dataset and pretrained assets. QUICK uses reduced samples/epochs; it skips the spatial experiment if any required class is absent. Its metrics are not comparable with FULL.
5. For the full experiment, set `MODE = "FULL"`, choose a new `VERSION`, and run the notebook. The pipeline saves weights separately from reports in the run directory.
6. Inspect the final execution summary for errors, then download the generated result archive. Resume only with your own trusted weights and matching run configurations.

The historical FULL runtime was a Tesla T4 with seed 42, PyTorch 2.11.0+cu130, TorchVision 0.26.0+cu130, TorchGeo 0.7.1, geoai-py 0.39.0, timm 1.0.30, Ultralytics 8.4.237, Rasterio 1.5.2 and NumPy 2.1.3. Exact environment capture: [config.json](results/full/config.json). Compatibility and availability of current package versions, pretrained weights and remote catalogs may differ. The reproduction notebook has been statically checked, not GPU-executed during this portfolio preparation.

## Repository structure

```text
geoai-land-cover-classification/
├── .github/workflows/verify.yml
├── notebooks/
│   ├── GeoAI_FULL_Executed.ipynb
│   └── GeoAI_Reproduce.ipynb
├── results/
│   └── full/                       # 131 original result files
│       ├── Bilan.csv
│       ├── partitions.csv
│       ├── *_score.json
│       ├── *_predictions.csv
│       ├── *_classes.csv
│       ├── *.png
│       ├── Carte_Maroc.html
│       └── *_classes.tif
├── docs/
│   ├── diagrams/                   # 3 diagrams + editable DOT
│   ├── academic/                   # PDF, PPTX, DOCX, HTML
│   ├── audit.md
│   └── verified-results.json
├── scripts/verify_results.py
├── tests/test_repository.py
├── requirements-kaggle.txt
└── README.md
```

## Academic documentation

Original French academic materials are available in the [documentation folder](docs/academic/):

| Document | Purpose |
|---|---|
| [Presentation (PPTX)](docs/academic/Classification_geospatiale_Deep_Learning.pptx) | GeoAI methodology, concepts and experimental presentation |
| [Full experiment report (PDF)](docs/academic/GeoAI_Experiment_Report.pdf) | Detailed annotated notebook and results |
| [Pedagogical guide (DOCX)](docs/academic/Guide_GeoAI.docx) | Explanations and learning material |
| [Notebook HTML export](docs/academic/GeoAI_Notebook.html) | Original interactive-friendly local reading copy |
| [Technical audit](docs/audit.md) | Verification and known constraints |

## Limitations and future work

- Repeat experiments across independent seeds, spatial folds and additional geographic areas; quantify uncertainty.
- Harmonize preprocessing and initialization for controlled architecture comparison.
- Evaluate truly held-out labeled Casablanca data after sensor harmonization, domain adaptation and confidence calibration.
- Explore native multispectral pretrained networks, resolution-aware fusion and time-series imagery.
- Extend detection with labeled training data and formal OBB metrics; extend segmentation with supervised pixel-level labels and IoU.

The original datasets and model checkpoints are not bundled. The historical metrics are reproducible from the archived predictions, but generating new predictions requires the data, model weights or training, and compatible runtime.

## Data and acknowledgements

- [EuroSAT](https://github.com/phelber/EuroSAT) — training dataset and original land-cover classification research.
- [TorchGeo](https://github.com/torchgeo/torchgeo) and [GeoAI](https://github.com/opengeos/geoai) — geospatial data tools.
- [PyTorch](https://pytorch.org/), [timm](https://github.com/huggingface/pytorch-image-models), [Ultralytics](https://github.com/ultralytics/ultralytics) and [scikit-learn](https://scikit-learn.org/) — model implementations.
- [DOTA](https://captain-whu.github.io/DOTA/) — example oriented-object detection imagery.
- [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/), Copernicus Sentinel-2 and USGS Landsat — satellite scenes for the transfer study.
- OpenStreetMap contributors — interactive basemap.

Portfolio maintained by **Doha Belghadi**. The original academic project was completed collaboratively; this personal portfolio edition preserves the experimental evidence and includes privacy-edited copies of the joint presentation and report, without asserting sole authorship.

Third-party datasets, pretrained models, example imagery and academic materials retain their respective rights and terms. Confirm redistribution permission before making the repository public. No new blanket license is asserted for third-party or joint materials.
