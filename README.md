# Automated Detection of Harbour Seals in Aerial Survey Imagery

Final-year undergraduate project, BSc Computer Science (G400), Queen Mary University of London, 2026–27.
Student: Aristidis Karidis · Supervisor: Dr Tayyab Ahmad Ansari

This repository benchmarks **YOLO11s** and **Faster R-CNN (ResNet-50 FPN)** for detecting harbour seals in aerial survey tiles from Svalbard, under one shared evaluation protocol, and analyses which seals the models miss.

> **Status: progress-report snapshot (December 2026).** Small-object techniques (SAHI tiling), Faster R-CNN at 1280 px and leave-one-survey-out testing follow in Semester B.

## Dataset

Lemoine, Z., Sharma, P., Kovacs, K.M., Lydersen, C. and Blanchet, M.-A. (2025) *Annotated aerial imagery dataset for automated detection of harbour seals in the Svalbard Archipelago 2009–2010*. Norwegian Polar Institute. https://doi.org/10.21334/NPOLAR.2025.C4E51ECE (CC BY 4.0)

The dataset is **not included** here. Download it and place the images in `DRIVE_DIR/images` and the Pascal VOC `.xml` files in `DRIVE_DIR/annotations`.

## Method

- **Survey-based split:** train on the 2009 survey (304 tiles), validate on 1 Aug 2010 (87 tiles), test on 19 Aug 2010 (104 tiles, 1,593 seals). No survey day appears in two splits, because neighbouring tiles overlap.
- **Models:** both start from COCO-pretrained weights. YOLO11s at 800 and 1280 px; Faster R-CNN at 800 px. Three seeds (0, 1, 2) per setting.
- **One shared evaluator:** greedy one-to-one matching at IoU ≥ 0.5. The confidence threshold is chosen by best F1 on the validation survey and applied unchanged to the test survey.
- **Diagnosis:** rescoring at IoU 0.3, and re-predicting with looser box merging (NMS 0.6 and 0.7).
- **Error analysis:** per-seal miss rates by size, tile edge and crowding, plus blind water/land labelling of 100 missed and 100 found seals with a chi-square test.

## How to run

Open `seals_yolo11vsrcnn_V3.ipynb` in Google Colab with a GPU runtime and set `DRIVE_DIR` in Section 0.

- `TRAIN = False` (default) loads saved weights and only predicts and evaluates (about 15–20 min on a T4).
- `TRAIN = True` retrains all 9 runs and logs each run to `experiment_log_AMK.csv` (many hours of GPU time).

Trained weights are not included because of file size. With `TRAIN = False` the notebook expects them in `DRIVE_DIR/results`.

Sections: 0 Setup · 1 Data · 2 Evaluator · 3 Helper functions · 4 Training · 5 Evaluate every run · 6 Error pictures · 7 Diagnosis · 8 Error analysis · 9 Release the GPU

## Results (test survey, mean ± SD over 3 seeds)

From the December 2026 check run of this notebook:

| Model | Precision | Recall | F1 | Missed seals | False alarms | mAP50* |
|---|---|---|---|---|---|---|
| Faster R-CNN 800 px | 0.921 ± 0.012 | 0.822 ± 0.018 | 0.869 ± 0.006 | 283 ± 28 | 112 ± 20 | – |
| YOLO11s 800 px | 0.892 ± 0.006 | 0.834 ± 0.003 | 0.862 ± 0.004 | 264 ± 4 | 161 ± 10 | 0.905 ± 0.007 |
| YOLO11s 1280 px | 0.898 ± 0.020 | 0.861 ± 0.008 | 0.879 ± 0.010 | 221 ± 14 | 157 ± 35 | 0.929 ± 0.012 |

\*mAP50 is Ultralytics' built-in metric; mAP50 for Faster R-CNN is planned for the shared evaluator.

**Reproducibility note.** The check run reproduces every result from my training sessions except for two small differences, both consistent with library updates in Colab since training: Faster R-CNN seed 2 misses 314 seals instead of 312, and Ultralytics mAP50 is about 0.004 lower. The Faster R-CNN seed-0 weights are from a repeat run (277 missed seals; the first run gave 282). My progress report reports the originally logged runs. Library versions for the check run are in `requirements.txt`.

## Repository contents

- `seals_yolo11vsrcnn_V3.ipynb` – the full pipeline
- `requirements.txt` – library versions used for the check run
- `results/` – result tables (CSV) from the check run

## Acknowledgements

Generative AI use in this project (Claude, Anthropic) is declared in the Generative AI accountability statement of my progress report.
