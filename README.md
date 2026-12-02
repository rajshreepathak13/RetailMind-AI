# RetailMind AI — Days 1 & 2

An incremental customer-churn prediction project built as one integrated codebase.

## Repository structure

```text
RetailMind/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # add locally; not included
├── models/                                    # generated model artifacts
├── notebooks/
│   ├── Day1_RetailMind_End_to_End_ML_Pipeline.ipynb
│   └── Day2_RetailMind_Model_Comparison.ipynb
├── reports/                                   # generated metrics and reports
├── src/
│   ├── __init__.py
│   ├── day1_pipeline.py
│   └── day2_model_comparison.py
└── README.md
```

## Setup

Use your existing Python environment. Required packages:

```bash
python -m pip install pandas numpy scikit-learn joblib matplotlib
```

Download the Telco Customer Churn CSV from Kaggle (`blastchar/telco-customer-churn`) and place it at:

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

Do not rename the file unless you also update `DATA_FILENAME` in `src/day1_pipeline.py`.

## Day 1 — End-to-End ML Pipeline & ML-as-a-Service

Implements the lab steps:
1. Initialize the repository structure and product README.
2. Ingest the Telco CSV with pandas; inspect schema, target balance and missing values.
3. Convert `TotalCharges` to numeric; exclude `customerID`; map `Churn` No/Yes to 0/1; split 80/20 with stratification and `random_state=42`.
4. Numeric preprocessing: median imputation + StandardScaler. Categorical preprocessing: most-frequent imputation + OneHotEncoder.
5. Train Logistic Regression (`max_iter=1000`, `class_weight="balanced"`).
6. Evaluate accuracy, precision, recall and ROC-AUC (plus F1 for comparison reporting).
7. Persist the complete fitted pipeline with Joblib and expose `predict_churn()` as the first prediction helper.

Generated artifacts:
- `models/churn_pipeline.pkl`
- `reports/day1_baseline_metrics.csv`
- `reports/day1_classification_report.csv`
- `reports/day1_confusion_matrix.csv`

## Day 2 — Decision Tree, Random Forest & SVM

Day 2 imports and reuses the Day 1 functions for cleaning, target preparation, split, preprocessing and evaluation. It evaluates the persisted Day 1 baseline on the identical holdout rows and compares it with:
- Decision Tree: max_depth=6, min_samples_split=10, class_weight="balanced", random_state=42.
- Random Forest: n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1.
- SVM: RBF kernel, probability=True, class_weight="balanced", random_state=42.

The Day 2 champion is selected among the three Day 2 models by churn recall first, ROC-AUC second. The baseline remains in the comparison table but is not eligible to replace the Day 2 champion.

Generated artifacts:
- `models/day2_decision_tree.pkl`
- `models/day2_random_forest.pkl`
- `models/day2_svm.pkl`
- `models/day2_champion.pkl`
- `reports/day2_comparison.csv`
- `reports/day2_champion_classification_report.json`
- `reports/day2_champion_confusion_matrix.csv`

## Run order

1. Open the **RetailMind project root** in VS Code.
2. Select the Python interpreter/kernel where pandas, scikit-learn and joblib are installed.
3. Open `notebooks/Day1_RetailMind_End_to_End_ML_Pipeline.ipynb` and run all cells.
4. Confirm the Day 1 model and reports exist.
5. Open `notebooks/Day2_RetailMind_Model_Comparison.ipynb` and run all cells.
6. Copy actual metric values from the generated CSV files into this README. Never invent scores.

## Git

Run from the project root:

```bash
git status
git add README.md src/ notebooks/
git commit -m "Add RetailMind Day 1 and Day 2 churn pipeline"
git push origin main
```

After running the notebooks, add generated reports/models only if your repository policy allows them. Do not commit secrets, virtual environments, or the dataset unless redistribution is permitted.
# RetailMind AI — Day 3 to Day 5

These increments extend the existing RetailMind churn project. Keep the same repository, Telco Customer Churn CSV, target mapping (`No`=0, `Yes`=1), and fixed stratified 80/20 split (`random_state=42`) created by Day 1.

## Required run order

1. Run Day 1: `notebooks/Day1_RetailMind_End_to_End_ML_Pipeline.ipynb`
2. Run Day 2: `notebooks/Day2_RetailMind_Model_Comparison.ipynb`
3. Run Day 3: `notebooks/Day3_RetailMind_Tuning_Bias_Variance.ipynb`
4. Run Day 4: `notebooks/Day4_RetailMind_Feature_Engineering_Ensembles.ipynb`
5. Run Day 5: `notebooks/Day5_RetailMind_ANN_Keras.ipynb`

Do not run Day 3 before the Day 1 and Day 2 prerequisites are present. Day 3 uses the shared Day 1 split and writes the tuned champion. Day 4 loads that champion and saves `phase1_classical_champion.joblib`. Day 5 loads that saved classical model for a same-test-set benchmark.

## Day 3 — Tuning and bias/variance

Uses scikit-learn GridSearchCV with 5-fold CV to tune Decision Tree and Random Forest, optimizing churn recall. It reports train-vs-validation recall, plots a learning curve and saves `models/churn_v3.joblib`.

Reports: `day3_tuning_results.csv`, `day3_best_parameters.json`, `day3_bias_variance.csv`, `day3_learning_curve.csv`, `day3_learning_curve.png`.

## Day 4 — Feature engineering and ensembles

Creates tenure buckets, charge ratios, service count, contract and billing flags. Applies SelectKBest inside the model pipeline and compares Random Forest (bagging) with XGBoost (boosting) against the Day 3 tuned champion.

Outputs: `models/phase1_classical_champion.joblib`, `reports/day4_model_comparison.csv`, `reports/classical_champion_comparison.csv`, `reports/day4_champion.json`.

Install XGBoost into the active project interpreter if needed: `python -m pip install xgboost`.

## Day 5 — ANN

Uses TensorFlow/Keras for the MNIST warm-up and a churn ANN with normalized inputs, Dense layers, Dropout, sigmoid output and EarlyStopping. Compares ANN with the saved Phase 1 classical champion.

Outputs: `models/churn_ann_v5.keras`, `models/churn_ann_preprocessor_v5.joblib`, and Day 5 reports.

Install TensorFlow into the active notebook interpreter if needed: `python -m pip install tensorflow`.

## Important

Run notebooks top-to-bottom. Never fit preprocessing on test data. Hyperparameter tuning and feature selection must happen inside training/CV pipelines. Do not invent performance numbers; copy measured metrics from generated CSV files into the main README.

## Git

From the RetailMind project root:

```bash
git status
git add src/day3_tuning.py src/day4_feature_engineering.py src/day5_ann.py notebooks/Day3_RetailMind_Tuning_Bias_Variance.ipynb notebooks/Day4_RetailMind_Feature_Engineering_Ensembles.ipynb notebooks/Day5_RetailMind_ANN_Keras.ipynb
git commit -m "Add RetailMind Day 3 to Day 5 ML improvements"
git push origin main
```
# RetailMind Days 6–8 — Vision Module

## Dataset
This implementation uses **Fashion-MNIST loaded directly through Keras**:

```python
from tensorflow.keras.datasets import fashion_mnist
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
```

The Kaggle Fashion Product Images dataset is intentionally not used in this version because the project requirement was changed to keep the same Keras Fashion-MNIST dataset across Days 6–8.

## Day 6 — CNN
- Load Keras Fashion-MNIST.
- Normalize pixels to [0, 1].
- Keep the official Keras test set.
- Create a reproducible 90/10 train/validation split with `random_state=42`.
- Train a CNN from scratch.
- Evaluate with accuracy, classification report and confusion matrix.
- Save `models/day6_cnn.keras`.

## Day 7 — Transfer Learning
- Reuse exactly the Day 6 Keras dataset and split.
- Resize 28x28 grayscale images to 96x96 RGB.
- Use ImageNet-pretrained MobileNetV2 with `include_top=False`.
- Freeze the backbone.
- Train a small classification head.
- Compare test accuracy with Day 6.
- Save `models/day7_transfer_learning.keras`.

**First run note:** MobileNetV2 ImageNet weights may need to be downloaded by TensorFlow/Keras the first time.

## Day 8 — Explainable Vision
- Load the saved Day 7 model.
- Do not train a new model.
- Compute Grad-CAM heatmaps using the MobileNetV2 convolutional feature map.
- Overlay heatmaps with Matplotlib.
- Save explanation metadata in `reports/`.

## Folder structure

```text
RetailMind/
├── data/                 # no dataset files required; Keras downloads it
├── notebooks/
│   ├── Day6_RetailMind_CNN_FashionMNIST.ipynb
│   ├── Day7_RetailMind_Transfer_Learning.ipynb
│   └── Day8_RetailMind_GradCAM.ipynb
├── src/
│   ├── __init__.py
│   ├── day6_cnn.py
│   ├── day7_transfer_learning.py
│   └── day8_gradcam.py
├── models/
└── reports/
```

## Execution order

Run the notebooks in this order:

1. `Day6_RetailMind_CNN_FashionMNIST.ipynb`
2. `Day7_RetailMind_Transfer_Learning.ipynb`
3. `Day8_RetailMind_GradCAM.ipynb`

Day 7 expects the Day 6 metrics file. Day 8 expects the saved Day 7 model.

## Important consistency rule

Do not replace the Keras dataset loader with a Kaggle CSV loader. Do not create a second unrelated image dataset for Day 7 or Day 8. The same Keras Fashion-MNIST source and class definitions are used throughout.

# RetailMind AI – Day 9: LSTM Demand Forecasting

## Exact filenames
- Notebook: `notebooks/Day9_RetailMind_Demand_Forecasting.ipynb`
- Python module: `src/day9_demand_forecasting.py`
- Notebook import: `from src.day9_demand_forecasting import ...`

These names are intentionally consistent.

## Dataset
This implementation uses the **Rossmann Store Sales** Kaggle dataset. Place:
- `train.csv`
- `store.csv`

inside the project's `data/` directory. The Rossmann dataset contains store-level sales, not item-level sales; this notebook forecasts weekly sales for one store.

## Run
Open `notebooks/Day9_RetailMind_Demand_Forecasting.ipynb` from the RetailMind project root and run all cells. The notebook selects the store with the highest total sales by default. Set `STORE_ID` in the notebook to choose another store.

## Outputs
- `models/day9_lstm_demand_forecasting.keras`
- `reports/day9_forecast_metrics.json`
- `reports/day9_forecast_metadata.json`
- `reports/day9_training_history.json`
- `reports/day9_actual_vs_predicted.png`

## Notes
The most recent 8 weekly observations are held out for testing. Scaling parameters are fitted only on the earlier training period to avoid leakage. TensorFlow/Keras, pandas, NumPy, and Matplotlib are used.

# RetailMind AI – Day 10

## Files
- `notebooks/Day10_RetailMind_Seq2Seq_Attention.ipynb`
- `src/day10_seq2seq_attention.py`

## Dataset
Use the same Rossmann files as Day 9:
- `data/train.csv`
- `data/store.csv`

Kaggle's `test.csv` is not required. Day 10 creates a chronological 8-week holdout from labelled training history.

## Run
Open the notebook from the RetailMind project root (or use the notebook's project-root detection) and run cells from top to bottom.

## Configuration
- Look-back window: 28 weeks
- Forecast horizon: 4 weeks
- Holdout: most recent 8 weeks
- Store: busiest store by default; set `STORE_ID` in the notebook to select another

## Outputs
- `models/day10_seq2seq_attention.keras`
- `reports/day10_forecast_metrics.json`
- `reports/day10_forecast_predictions.json`
- `reports/day10_forecast_metadata.json`
- `reports/day10_training_history.json`
- `reports/day10_multi_horizon_forecast.png`
- `reports/day10_attention_weights.png`

# RetailMind AI

RetailMind AI is an end-to-end retail AI platform built incrementally over 35 days. Each day adds one module using only the techniques and libraries taught that day, and every increment lives in this same repository.

Not every day builds on the previous one or uses the same dataset. Each day follows its own task brief.

## Repository structure

```text
RetailMind/
├── data/                     # datasets, added locally; not committed
├── models/                   # generated model artifacts
├── notebooks/                # one walkthrough notebook per day
│   ├── Day1_RetailMind_End_to_End_ML_Pipeline.ipynb
│   ├── Day2_RetailMind_Model_Comparison.ipynb
│   ├── Day10_RetailMind_Seq2Seq_Attention.ipynb
│   └── Day11_RetailMind_DCGAN_FashionMNIST.ipynb
├── reports/                  # generated metrics, predictions, plots
├── src/                      # reusable code, one module per day
│   ├── __init__.py
│   ├── day1_pipeline.py
│   ├── day2_model_comparison.py
│   ├── day10_seq2seq_attention.py
│   └── day11_dcgan_fashion_mnist.py
└── README.md
```

## How each day is organised

Every day produces a matching pair of files:

| File | Role |
|---|---|
| `src/dayN_<topic>.py` | All the logic: data loading, windowing/preprocessing, model building, training, evaluation, plotting, saving outputs. Constants (paths, seeds, hyperparameters) are defined here. |
| `notebooks/DayN_RetailMind_<Topic>.ipynb` | The walkthrough. It imports from the `src` module, calls the functions step by step, and shows the outputs and charts, with a markdown explanation before each step. |

The notebook contains almost no logic of its own. It finds the project root, imports from `src.dayN_<topic>`, and runs the pipeline in order. This keeps the code reusable and the notebook readable.

Each notebook follows the same layout:

1. Title, objective, and pipeline summary
2. Imports and path setup
3. Numbered sections, each a markdown explanation followed by a code cell
4. Save the model and reports
5. Interpretation and how the module fits into RetailMind

Outputs are named by day, for example `models/day10_seq2seq_attention.keras` and `reports/day10_forecast_metrics.json`.

## Day-by-day log

| Day | Topic | Dataset | Notebook | Module |
|---|---|---|---|---|
| 1 | End-to-end ML pipeline | Telco Customer Churn | `Day1_RetailMind_End_to_End_ML_Pipeline.ipynb` | `day1_pipeline.py` |
| 2 | Model comparison | Telco Customer Churn | `Day2_RetailMind_Model_Comparison.ipynb` | `day2_model_comparison.py` |
| 3–9 | _to be filled in_ | | | |
| 10 | Seq2Seq and attention forecasting | Rossmann Store Sales | `Day10_RetailMind_Seq2Seq_Attention.ipynb` | `day10_seq2seq_attention.py` |
| 11 | DCGAN on Fashion-MNIST | Fashion-MNIST (bundled with Keras) | `Day11_RetailMind_DCGAN_FashionMNIST.ipynb` | `day11_dcgan_fashion_mnist.py` |
| 12–35 | _upcoming_ | | | |

## Day 10: Seq2Seq and attention forecasting

**Objective:** produce multi-horizon demand forecasts with attention, so procurement and promotion timing can be planned further ahead.

**Data:** Rossmann `train.csv` and `store.csv`, aggregated to weekly sales for one store (the busiest store by default). Rossmann is store-level sales data, not product-level demand.

**Approach:**
- Use the previous 28 weeks to forecast the next 4 weeks.
- Hold out the latest 8 weeks for testing, with the scaler fitted only on pre-holdout history to avoid leakage.
- Model: encoder LSTM, decoder LSTM, and additive attention over the encoder time steps (TensorFlow/Keras).
- Evaluate MAE and RMSE overall and for each horizon (week +1 to week +4).
- Visualise attention weights to show which historical weeks drive each forecast step.
- Compare against the Day 9 single-step LSTM. The protocols differ, so this is context rather than a strict like-for-like comparison.

**Result (Store 262):** overall MAE 12,419.62 and RMSE 16,131.94, with error growing from week +1 (MAE 7,066.72) to week +4 (MAE 18,879.13).

**Outputs:**
- `models/day10_seq2seq_attention.keras`
- `reports/day10_forecast_metrics.json`
- `reports/day10_forecast_predictions.json`
- `reports/day10_forecast_metadata.json`
- `reports/day10_training_history.json`
- `reports/day10_multi_horizon_forecast.png`
- `reports/day10_attention_weights.png`

**Next iteration (Day 11):** generating synthetic product images (GAN/VAE) to balance rare catalog categories.

## Day 11: DCGAN on Fashion-MNIST

**Objective:** build, train and honestly evaluate a small Deep Convolutional GAN in Keras, generate a grid of garment images, and reason about how it compares to a modern diffusion model.

**Data:** Fashion-MNIST, downloaded by Keras on first run. No files are needed in `data/`. This day is independent of the Day 9 and Day 10 forecasting work.

**Approach:**
- Normalise images to [-1, 1] to match the generator's `tanh` output (labels dropped; the GAN is unconditional).
- Generator: noise → Dense → two `Conv2DTranspose` layers (7×7 → 14×14 → 28×28), with BatchNorm and LeakyReLU.
- Discriminator: two strided `Conv2D` layers with Dropout, then `Dense(1)` giving a logit (`from_logits=True`).
- Custom `train_step` with two Adam optimizers and label smoothing (0.9 for real images).
- A monitor callback renders a fixed-noise sample grid after every epoch.
- Judge quality by looking at a 4×4 sample grid and a pairwise-distance diversity check for mode collapse, not by the loss alone.
- Visualise a diffusion forward process (no training) to contrast stability and coverage.

**Training length:** 20 epochs on GPU, 4 on CPU (chosen automatically, overridable in the notebook).

**Outputs:**
- `models/day11_dcgan_generator.keras`
- `models/day11_dcgan_discriminator.keras`
- `reports/day11_dcgan_metrics.json`
- `reports/day11_training_history.json`
- `reports/day11_dcgan_losses.png`
- `reports/day11_dcgan_samples.png`
- `reports/day11_dcgan_fixed_noise_grid.png`
- `reports/day11_diffusion_forward.png`

## Setup

```bash
pip install tensorflow numpy pandas matplotlib
```

Datasets are not committed. Place them in `data/` before running:

- Days 1–2: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Days 9–10: `train.csv` and `store.csv` from the Kaggle Rossmann Store Sales challenge
- Day 11: nothing to add; Fashion-MNIST is downloaded by Keras

## Running a day

Open the day's notebook from `notebooks/` and run all cells. To use the code directly:

```python
from src.day10_seq2seq_attention import *

frame, store_id = load_weekly_demand()
X_train, y_train, X_test, y_test, scaler, split = make_seq2seq_windows(frame["Demand"].values)
model, attention = build_attention_seq2seq()
history = train_seq2seq_model(model, X_train, y_train)
metrics = evaluate_multi_horizon(model, X_test, y_test, scaler)
```

## Conventions

- Notebook: `DayN_RetailMind_<Topic>.ipynb`
- Module: `dayN_<topic>.py`
- Outputs: `models/dayN_*` and `reports/dayN_*`
- Previous days' modules are never modified by a later day.
- Each day uses only the libraries taught that day.

## Day 12: NLP and classical text processing

**Objective:** stand up review analytics with a classical sentiment baseline, turning free-text reviews into signals about product issues and customer mood.

**Data:** Amazon product reviews (Hugging Face `amazon_polarity`, or the Kaggle Amazon reviews CSV). Save an export as `data/amazon_polarity_train.csv` (not `train.csv`, which holds the Rossmann data from Days 9–10). Labels are normalised to 0 = negative, 1 = positive. The full training split has 3.6M reviews, so the code reads up to 200,000 rows and uses a class-balanced sample of 60,000 (both adjustable).

**Approach:**
- Cleaning pipeline: lowercase, strip noise (HTML, URLs, digits, punctuation), tokenize with NLTK, remove stopwords. Negations (`not`, `no`, `don't`, ...) are kept on purpose, because removing them would flip the meaning of "not good".
- TF-IDF features (unigrams and bigrams, sublinear term frequency), fitted on the training split only.
- Baselines: logistic regression and linear SVM, each a scikit-learn `Pipeline` (TF-IDF + classifier).
- Evaluate accuracy, precision, recall, F1 and ROC-AUC on a stratified held-out split.
- Surface the most informative terms per sentiment from the model coefficients, as product insight.
- Persist the logistic regression pipeline. `predict_sentiment()` cleans raw reviews and predicts with it, so later days can upgrade the module with BERT behind the same interface.
- Pre-trained word embeddings are optional in the brief and were skipped (they need libraries beyond scikit-learn and NLTK).

**Outputs:**
- `models/day12_sentiment_pipeline.joblib`
- `reports/day12_sentiment_metrics.json`
- `reports/day12_top_terms.json`
- `reports/day12_confusion_matrix.png`
- `reports/day12_top_terms.png`
## Day 13 — Classical review sentiment baseline

Based on the first supplied instruction image:
- Amazon review loading
- NLTK text cleaning: lowercase, tokenise, remove noise and stopwords
- TF-IDF vectorisation
- Logistic Regression baseline
- Evaluation and informative positive/negative terms
- Persist the review-processing model for later upgrades

Dataset in `data/`: one of `amazon_polarity_train.csv`, `amazon_polarity.csv`,
`amazon_reviews.csv`, `amazon_reviews_train.csv`.

Supported formats:
- Hugging Face CSV: `label,title,content`
- Kaggle headerless CSV: `polarity,title,text`

Install:
```bash
python -m pip install scikit-learn nltk
```

Run:
```bash
python src/day13_sentiment.py
```

Outputs:
- `models/day13_sentiment_baseline.joblib`
- `reports/day13_sentiment_metrics.txt`
## Day 14: LLM review summaries and support chatbot

**Objective:** summarise review themes and answer customers with an LLM assistant, cutting response time and workload.

**Data:** Amazon reviews from Day 12 (with a small built-in demo set as a fallback), plus a sample product catalog and store policies defined in the module. The catalog and policies are **illustrative sample data** for a fictional store and should be replaced with real ones. `amazon_polarity` has no product IDs, so reviews are assigned to catalog products by keyword as a stand-in.

**Approach:**
- Map-reduce summarisation: summarise small batches of reviews, then merge the batch summaries into one theme summary (positive themes, negative themes, suggested action).
- A thin LLM client with one `complete()` method. Providers: Anthropic, OpenAI, a local Hugging Face Transformers model (no key), and an offline mock for testing the pipeline only (it is not an LLM). API keys are read from environment variables and never hard-coded.
- A support chatbot that keeps conversation history and answers only from retrieved product and policy text, admitting when it does not know.
- Prompt templates kept in one place so answers stay on-brand and grounded.
- `AssistantModule` exposes summaries and chat as the first RetailMind assistant module.

**Outputs:**
- `reports/day14_review_summaries.json`
- `reports/day14_chat_transcript.json`
- `reports/day14_prompt_templates.json`
- `reports/day14_product_catalog.json`
- `reports/day14_run_metadata.json`

## Day 15: Diffusion marketing images

**Objective:** produce on-brand marketing visuals on demand with Stable Diffusion, reducing design cost and speeding up campaigns.

**Data:** none. It uses pretrained Stable Diffusion v1.5 with prompts built from the Day 14 product catalog. The brief's `runwayml/stable-diffusion-v1-5` was taken down from Hugging Face, so the default is the community mirror `sd-legacy/stable-diffusion-v1-5` (override with the `SD_MODEL_ID` environment variable).

**Approach:**
- Load the pretrained pipeline with `diffusers` (GPU recommended; the code falls back to smaller images and fewer steps on CPU).
- Template prompts from product metadata: category + style + setting, plus a fixed brand suffix.
- Negative prompts and guidance scale to control quality and brand consistency, with comparison plots.
- Fixed seeds and a prompt library, so approved assets can be reproduced from their stored recipe.
- `CreativeModule` wraps generation, campaigns, approval and regeneration.

**Outputs:**
- `reports/day15_prompt_library.json`
- `reports/day15_generation_metadata.json`
- `reports/day15_images/` (generated images)
- `reports/day15_negative_prompt_comparison.png`, `day15_guidance_sweep.png`, `day15_product_images.png`, `day15_campaign.png`, `day15_reproduction.png`