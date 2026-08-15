# Dry Bean Classification — ML Assignment 2

BITS Pilani WILP — M.Tech (AIML/DSE), Machine Learning, Assignment 2.
End-to-end classification pipeline (5 models trained → evaluated → deployed as an
interactive Streamlit app).

- **Live Streamlit App:** https://dry-bean-classifier-eqmzdnmuvvmnsfnswtkgjb.streamlit.app
- **GitHub Repository:** https://github.com/AshpaqShaikh/dry-bean-classifier

---

## a. Problem Statement

Dry beans are graded and sorted for the seed and food market largely by their
external shape and size. Manually inspecting and classifying bean seeds is slow,
subjective, and error-prone at scale. This project builds and compares five
supervised classification models that predict the **variety of a dry bean**
(one of 7 classes) purely from 16 shape/geometry measurements extracted from
images of the beans (area, perimeter, axis lengths, eccentricity, roundness,
compactness, shape factors, etc.). The best-performing model can be used to
automate bean-type sorting from camera-derived measurements instead of manual
inspection.

This is a **multi-class classification** problem (7 classes).

## b. Dataset Description

- **Source:** [UCI Machine Learning Repository — Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **Instances:** 13,611 bean images (well above the 500-instance minimum)
- **Features:** 16 numeric geometric features per bean (above the 12-feature minimum), derived from high-resolution images of 7 registered dry bean varieties, e.g.:
  - `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1..4`
- **Target column:** `Class` — one of 7 bean varieties: `SEKER`, `BARBUNYA`, `BOMBAY`, `CALI`, `HOROZ`, `SIRA`, `DERMASON`
- **Class balance:** Imbalanced — `DERMASON` is the largest class (3,546 instances) and `BOMBAY` the smallest (522 instances).
- **Preprocessing applied:**
  - Duplicate rows dropped
  - Stratified 80/20 train-test split (`random_state=42`) so every class is proportionally represented in both splits
  - Features standardized with `StandardScaler` (fit on train, applied to test) — important for KNN and Logistic Regression in particular
  - `Class` label-encoded with `LabelEncoder`
- **Test data used in experiments:** [`test_data.csv`](test_data.csv) — the 2,709-row held-out stratified test split (20% of the data), saved in raw (unscaled) form with the true `Class` label. This is the file the Streamlit app expects to be uploaded for evaluation.

## c. GitHub Repository Link

https://github.com/AshpaqShaikh/dry-bean-classifier

Repository contains: complete source code, `requirements.txt`, this `README.md`,
`test_data.csv`, and the `model/` folder with training code and saved model
artifacts.

## d. Models Used

All 5 models below were trained on the **same** preprocessed Dry Bean dataset
(same train/test split, same scaler) so the comparison is apples-to-apples.
Training/evaluation code: [`model/train_models.py`](model/train_models.py).

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9192 | 0.9934 | 0.9197 | 0.9192 | 0.9193 | 0.9023 |
| Decision Tree | 0.8996 | 0.9540 | 0.8999 | 0.8996 | 0.8997 | 0.8786 |
| kNN | 0.9129 | 0.9849 | 0.9138 | 0.9129 | 0.9130 | 0.8947 |
| Naive Bayes | 0.8970 | 0.9899 | 0.8997 | 0.8970 | 0.8972 | 0.8762 |
| Random Forest (Ensemble) | 0.9199 | 0.9922 | 0.9200 | 0.9199 | 0.9199 | 0.9031 |

*(Precision, Recall, and F1 are weighted averages across the 7 classes; AUC is
the weighted one-vs-rest ROC-AUC; MCC is scikit-learn's multi-class Matthews
Correlation Coefficient. Metrics computed on the 2,709-row held-out test split;
raw values in [`model/metrics.json`](model/metrics.json).)*

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Despite being the simplest linear model, it is highly competitive — second-highest accuracy/F1/MCC and the **single highest AUC (0.9934)** of all five models. This suggests the 7 bean classes are largely linearly separable once the shape features are standardized, with only a modest boundary overlap between visually similar varieties (e.g. `SIRA` vs `DERMASON`). |
| Decision Tree | Clearly the weakest model on every metric (lowest accuracy, AUC, and MCC). A single tree overfits to axis-aligned splits on a handful of correlated shape features and generalizes worse than the ensemble/linear alternatives — its AUC (0.9540) in particular trails the others by a wide margin, showing much less confident/well-calibrated probability estimates. |
| kNN | Solid mid-table performance (0.9129 accuracy). Because features were standardized before training, distance-based neighbor voting works well on this dataset's compact geometric feature space, but it slightly underperforms Logistic Regression and Random Forest, likely due to some class overlap in the shape-feature space near decision boundaries (e.g. `BARBUNYA` vs `CALI`). |
| Naive Bayes | Lowest accuracy/F1/MCC among all models (0.8970 accuracy), which is expected — Gaussian Naive Bayes assumes features are conditionally independent given the class, but many Dry Bean shape features (e.g. `Area`, `Perimeter`, `ConvexArea`, `EquivDiameter`) are strongly correlated by construction, violating that assumption. Interestingly its AUC (0.9899) is still quite high, meaning its *ranking* of class probabilities is good even when its hard classification threshold is not. |
| Random Forest (Ensemble) | **Best overall model** — highest accuracy (0.9199), precision, recall, F1, and MCC, and the second-best AUC (0.9922), just behind Logistic Regression. Averaging 300 decorrelated trees fixes the single Decision Tree's overfitting problem while still capturing the non-linear feature interactions that a purely linear model can't, giving it the best all-round performance on this dataset. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** — it wins on 5 of the 6 evaluation metrics (Accuracy, Precision, Recall, F1, MCC) and is a very close second on AUC. Logistic Regression is the runner-up and a strong, much cheaper alternative if inference latency/interpretability matters more than the last ~0.1% of accuracy. |

## Project Structure

```
dry-bean-classifier/
├── app.py                       # Streamlit app (upload CSV, pick model, view metrics)
├── requirements.txt
├── README.md
├── test_data.csv                # Held-out test split (features + true Class label)
├── data/
│   └── Dry_Bean_Dataset.csv     # Full raw dataset (13,611 rows) used for training
├── model/
│   ├── train_models.py          # Trains all 5 models, computes metrics, saves artifacts
│   ├── metrics.json             # Evaluation metrics for each model (held-out test split)
│   └── saved_models/            # Pickled scaler, label encoder, and 5 fitted models
└── screenshots/
    └── bits_virtual_lab.png     # Proof of execution on BITS Virtual Lab
```

## How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/AshpaqShaikh/dry-bean-classifier.git
cd dry-bean-classifier

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain models from scratch
python model/train_models.py

# 4. Launch the Streamlit app
streamlit run app.py
```

## Streamlit App Features

- **CSV upload** — upload a test CSV (features + optional `Class` column); defaults to the bundled `test_data.csv` if nothing is uploaded
- **Model selection dropdown** — pick any single model or "Compare All Models"
- **Live evaluation metrics** — Accuracy, AUC, Precision, Recall, F1, MCC computed on the uploaded data
- **Confusion matrix** and **classification report** per model
- **Model comparison bar chart** and a downloadable predictions CSV

## Tech Stack

Python, scikit-learn, pandas, numpy, matplotlib, Streamlit — deployed on
Streamlit Community Cloud.
