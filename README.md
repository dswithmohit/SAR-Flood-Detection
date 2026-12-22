# SAR Flood Detection

Random Forest classifier for flood mapping using Sentinel-1 VV backscatter over the 2024 Sylhet (Bangladesh) flood event.

**Live demo:** [https://sar-flood-detection-mohit.streamlit.app/](https://sar-flood-detection-mohit.streamlit.app/)

---

## Results

Exact counts and metrics from `evaluate.py` / `results/metrics.json` (random_state=42):

| Item | Value |
|------|-------|
| Total valid pixels | **5,585,874** |
| Water pixels | **227,787** (4.08%) |
| Land pixels | **5,358,087** |
| Random-split train size | 558,587 (10%) |
| Random-split test size | 1,675,763 (30%) |

### Random stratified pixel split (RF)

| Metric (water class) | Value |
|----------------------|-------|
| Precision | 0.999985 |
| Recall | 0.999985 |
| F1 | 0.999985 |
| Overall accuracy | 0.999999 |
| Confusion matrix | [[1607426, 1], [1, 68335]] |

### Threshold baseline (post-flood VV < −16 dB, same test set)

| Metric (water class) | Value |
|----------------------|-------|
| Precision | 1.0 |
| Recall | 1.0 |
| F1 | 1.0 |
| Overall accuracy | 1.0 |
| Confusion matrix | [[1607427, 0], [0, 68336]] |

### Feature importances (random-split RF)

| Feature | Importance |
|---------|------------|
| Post-Flood (VV) | 63.49% |
| Difference | 33.95% |
| Pre-Flood (VV) | 2.56% |

**Interpretation:** Labels are defined by the rule `post_flood_VV < −16 dB`. The threshold baseline therefore scores perfectly by construction. The Random Forest largely recovers the same rule (dominant importance on post-flood VV), so the near-perfect RF metrics do **not** demonstrate independent predictive skill beyond the label rule. A spatial block split was not run in this evaluation because 2D GeoTIFFs were not available alongside the flattened arrays.

---

## Dataset and Preprocessing

**Source**
- Google Earth Engine collection: `COPERNICUS/S1_GRD`
- Area of interest: Sylhet, Bangladesh (bbox `[91.3, 24.5, 92.2, 25.3]`)
- Pre-flood window: 2024-05-01 → 2024-05-20
- Post-flood window: 2024-08-20 → 2024-08-30
- Filters: IW mode, VV polarisation, descending orbit
- Composite: median, exported at 40 m resolution

**Preprocessing** (`data_pipeline/preprocess.py`)
- Load pre- and post-flood GeoTIFFs (dB from S1_GRD).
- Features: pre-flood VV, post-flood VV, difference (post − pre).
- Labels: water if post-flood VV < −16 dB (pseudo-labels).
- Invalid pixels (NaN / Inf) removed → 5,585,874 valid pixels.
- Speckle filtering is implemented but commented out.
- No extra radiometric calibration or explicit co-registration beyond Earth Engine median composites.

Background on SAR principles: [docs/sar-background.md](docs/sar-background.md).

---

## Model and Approach

`RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42)` on the three features above. Model artefact: `models/sar_flood_rf_model.pkl`.

---

## Evaluation

```bash
python evaluate.py
```

Produces `results/metrics.json` with pixel counts, random-split RF metrics, threshold baseline, and (when 2D GeoTIFFs are present) a spatial block split.

---

## How to Run Locally

```bash
git clone https://github.com/dswithmohit/SAR-Flood-Detection.git
cd SAR-Flood-Detection
pip install -r requirements.txt
```

```bash
# Optional: download + preprocess (needs GEE auth)
python data_pipeline/download_s1.py
python data_pipeline/preprocess.py
python models/train.py
python evaluate.py

streamlit run app.py
```

---

## Repository Structure

```
SAR-Flood-Detection/
├── app.py
├── evaluate.py
├── data_pipeline/
│   ├── download_s1.py
│   └── preprocess.py
├── models/
│   ├── train.py
│   └── sar_flood_rf_model.pkl
├── results/
│   └── metrics.json
├── docs/
│   └── sar-background.md
├── requirements.txt
└── README.md
```

---

## Limitations

- **Labels = threshold rule:** Water labels are created with `post_flood < −16 dB`. Any model evaluated against those labels is partly scored on its ability to reproduce the rule. The threshold baseline scores 1.0 by construction; RF scores ≈ 1.0 for the same reason.
- **Random pixel split:** Train and test pixels come from the same scene and are spatially correlated. Metrics are optimistic relative to a true spatial or multi-scene hold-out.
- **Spatial split not yet reported:** Requires 2D GeoTIFFs at evaluation time; not available in the run that produced the current `metrics.json`.
- **Single event / single AOI:** One flood window over Sylhet only.
- Speckle filter is present but disabled.

---

## Next Steps

- Re-run evaluation with 2D GeoTIFFs present to obtain a spatial block split.
- Validate labels against independent flood extent products (not the threshold itself).
- Add VH or multi-temporal features and test on additional events.

---

*Educational / research project. Not intended for operational flood mapping.*
