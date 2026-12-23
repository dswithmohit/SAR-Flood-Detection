# SAR Flood Detection

Sentinel-1 flood mapping for north-east Bangladesh (Sylhet region, monsoon 2024): a Google Earth Engine data pull, a change-detection flood mask, a Random Forest classifier, and a Streamlit app.

**Live demo:** https://sar-flood-detection-mohit.streamlit.app/

![Pre-event, post-event and flood mask](docs/flood_map.png)

## Key results

| Item | Value |
|---|---|
| Scene | 2,229 x 2,506 px (5,585,874 px) at 40 m, EPSG:4326, fully observed on both dates |
| Water before (May 2024) | 236,594 px (4.24%) |
| Water after (late Aug 2024) | 1,519,196 px (27.20%) |
| Newly flooded (target) | 1,301,140 px (23.29%) |
| RF, random pixel split: F1 (flooded class) | 1.00 |
| RF, spatial block split (64 of 256 tiles held out): F1 | 1.00 |
| Same threshold rule applied directly (the label definition) | 1.00 |
| RF using only the pre-event image | F1 0.10 |
| Majority-class predictor | F1 0.00 |

Full numbers, confusion matrices and settings are in [`results/metrics.json`](results/metrics.json). Reproduce with `python evaluate.py`.

**Read the scores correctly.** The labels come from a threshold rule on the post- and pre-event images, which are also the model's inputs. A perfect score therefore means the Random Forest reproduces that rule. It is not accuracy against independent flood reference data, and the classifier adds nothing over applying the rule directly. See [Limitations](#limitations).

## Data

- **Source:** `COPERNICUS/S1_GRD` on Google Earth Engine (Sentinel-1 IW, VV, descending orbit). GRD products are already radiometrically calibrated and terrain-corrected; no further calibration or co-registration is applied in this repo.
- **AOI:** lon 91.3 to 92.2, lat 24.5 to 25.3.
- **Pre-event window:** 1 to 20 May 2024 (4 scenes). **Post-event window:** 20 Aug to 2 Sep 2024 (3 scenes). Median composite of each window, exported at 40 m.
- **Other events:** the largest flooding in the Sylhet region itself was in mid to late June 2024. `python data_pipeline/download_s1.py --event jun2024_sylhet` downloads that period instead.

## Method

1. `data_pipeline/preprocess.py` loads both composites, treats exact 0.0 (the Earth Engine fill value) as no-data, and builds three features per pixel: pre-event VV (dB), post-event VV (dB), and their difference.
2. Labels: `water_post = post < -16 dB`, `water_pre = pre < -16 dB`, `flood = water_post AND NOT water_pre`. This excludes permanent rivers and lakes.
3. `models/train.py` fits a Random Forest (50 trees, max depth 12, seed 42) on a stratified 70% sample.
4. `app.py` serves the model in Streamlit: pick a tile, run inference, view and download the mask.

## Evaluation

`evaluate.py` runs on all observed pixels:

- Random stratified pixel split.
- Spatial block split (16 x 16 grid, 25% of tiles held out entirely).
- The label rule applied directly.
- A Random Forest using only the pre-event feature.
- A majority-class predictor.

## Limitations

- **Circular labels.** Labels are a threshold of an input feature, so the model learns the rule. There is no independent ground truth here. Next step: evaluate against hand-labelled flood data (for example Sen1Floods11) or an independent water product for the same event (for example JRC Global Surface Water or an optical water mask), with a spatial split.
- **Seasonal confound.** The pre-event window is pre-monsoon (May) and the post-event window is peak monsoon (late August). The "flood" mask therefore includes normal seasonal inundation (for example the haor wetlands) as well as the August event. A same-season reference period would isolate the event.
- **Fixed threshold, mixed tracks.** A single -16 dB threshold is applied to median composites built from several acquisitions with different incidence angles. No incidence-angle correction or speckle filtering is applied (a 3x3 mean filter exists in `preprocess.py` but is off by default).
- **Single scene, single event.** Results say nothing about other regions, dates or sensors.
- **The demo app runs on synthetic arrays by default**, so the app's default output is not real Sentinel-1 data.

## Run locally

```bash
git clone https://github.com/dswithmohit/SAR-Flood-Detection
cd SAR-Flood-Detection
pip install -r requirements.txt

# optional: re-download data (needs a Google Earth Engine project)
EE_PROJECT=<your-project> python data_pipeline/download_s1.py

python data_pipeline/preprocess.py   # features, labels, masks -> data/processed/
python models/train.py               # model -> models/sar_flood_rf_model.pkl
python evaluate.py                   # metrics -> results/metrics.json
python docs/make_figure.py           # figure -> docs/flood_map.png
streamlit run app.py
```

## Repository structure

```
data_pipeline/download_s1.py     Earth Engine download (event presets, wider windows)
data_pipeline/preprocess.py      features, change-detection labels, masks
models/train.py                  Random Forest training
evaluate.py                      random / spatial / baseline evaluation
app.py                           Streamlit app
models/                          trained model
results/                         metrics.json
docs/                            figure, make_figure.py, sar-background.md
```

SAR background (what SAR is, polarization, why water is dark): [docs/sar-background.md](docs/sar-background.md).
