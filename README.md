# Zepto AI/ML Capstone

This project brings together three related parts of the capstone:

1. Data pipeline: scraping, cleaning, normalization, and relational storage. See [data_pipeline/README.md](data_pipeline/README.md).
2. Analytics pipeline: Titanic profiling, EDA, model building, and regression. See [analytics/README.md](analytics/README.md).
3. Support assistant: a local RAG service for Zepto policy questions. See [support_assistant/README.md](support_assistant/README.md).

The dependencies for all three parts are listed in the root `requirements.txt` file.

## Setup

```bash
cd "c:/Users/vv033/capstone project"
pip install -r requirements.txt
```

### Running on another laptop

The project uses relative paths, so it can be copied to a different folder or computer. On a new laptop, install Python 3.11 or newer, open a terminal in the project folder, and run:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first run needs internet access for the book website, the Titanic dataset download, and the `all-MiniLM-L6-v2` embedding model. Later support-assistant runs reuse the local model cache and ChromaDB files. The application does not need an API key when `MOCK_LLM` is left unset.

Run the modules from the project root using the commands below. If the computer blocks compiled Python libraries with a security policy, the analytics script may need Python installed from the official Python installer or a virtual environment with permission to load native packages.

## Module 1: Data pipeline

```bash
python data_pipeline/pipeline.py
```

This script collects books from four categories on books.toscrape.com, cleans the fields, converts the prices from GBP to INR using 1 GBP = 105.50 INR, and saves the results in `data_pipeline/zepto_books.db`.

## Module 2: Analytics

```bash
python analytics/01_eda.py
python analytics/02_modeling.py
python analytics/reload_pipeline_check.py
```

The EDA script saves a local copy of the Titanic data, checks missing values and outliers, and creates the charts. The modeling script cleans the data, trains the classifiers and fare regressor, reports the metrics, and saves the selected pipeline to `analytics/best_model_pipeline.joblib`.

## Evaluation

All numbers below come from scripts in this repo and can be reproduced by running them.

### Classical ML (Titanic, `analytics/`)

- **Data:** 889 rows after cleaning. Dropped the `deck` column (77% missing) and the `alive` column, which leaks the target.
- **Split:** stratified 80/20 holdout, `random_state=42`. Preprocessing (imputation, scaling, one-hot encoding) is inside each scikit-learn pipeline, so it is fitted on training data only.
- **Class imbalance (holdout F1, Logistic Regression):** no handling 0.740, class weighting 0.779, SMOTE 0.758.
- **5-fold stratified cross-validation** (`cv_validation.py`, results in `cv_results.csv`), mean +/- std:

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Majority-class baseline | 0.618 | 0.000 | 0.500 |
| Logistic Regression | 0.819 +/- 0.018 | 0.755 +/- 0.030 | 0.863 +/- 0.020 |
| Decision Tree | 0.831 +/- 0.022 | 0.767 +/- 0.038 | 0.867 +/- 0.031 |
| Random Forest | 0.836 +/- 0.030 | 0.763 +/- 0.049 | 0.872 +/- 0.029 |

All three models clearly beat the baseline. Their F1 differences are smaller than the fold-to-fold spread, so no model is clearly best on this dataset.

- **Diagnostics** (`diagnostics.py`; class-weighted Logistic Regression, threshold 0.5): TN 95, FP 15, FN 15, TP 53 (precision = recall = F1 = 0.779). Raising the threshold to 0.7 gives precision 0.82 and recall 0.66; lowering it to 0.3 gives recall 0.88 and precision 0.65 (`pr_tradeoff.png`, `diagnostics_summary.csv`).
- **Error analysis** (`error_slices.csv`): male recall is 0.44 against 0.98 for females, and 14 of the 15 missed survivors are men. Permutation importance ranks `adult_male`, `sibsp` and `pclass` highest (`feature_importance.csv`); `sex` and `adult_male` overlap, so their individual scores should be read with caution.

### RAG support assistant (`support_assistant/`)

- **Setup:** 8 policy documents, one chunk each, MiniLM embeddings in ChromaDB.
- **Routing:** a question is in scope when its closest document is within a cosine distance of 0.82 (`RELEVANCE_MAX_DISTANCE`). In the test set, policy questions had a best distance of at most 0.732 and off-topic ones at least 0.911, and 0.82 sits in that gap.
- **Test set** (`eval_retrieval.py`, results in `eval_results.csv`): 18 hand-written policy questions and 3 off-topic questions.
  - Retrieval: top-1 correct on 18/18 (MRR 1.0).
  - Routing: 18/18 policy questions answered, 3/3 off-topic questions rejected.
- **Limitations:** the corpus is tiny, so perfect retrieval is expected. The threshold was chosen using the same 21 questions, and the off-topic questions are far from the policy domain. Near-miss off-topic questions (for example, other companies' delivery fees) have not been tested yet.
- **History:** the first version used a keyword router, which wrongly rejected 6 of the 18 policy questions. Switching to retrieval-distance routing fixed all of them.

## Module 3: Support assistant

```bash
cd support_assistant
python main.py
```

Then call the app with:

```bash
curl -X POST http://127.0.0.1:7860/ask -H "Content-Type: application/json" -d '{"query":"What is the delivery fee below INR 149?"}'
curl -X POST http://127.0.0.1:7860/ask -H "Content-Type: application/json" -d '{"query":"What is the capital of France?"}'
```

The assistant stores local embeddings in ChromaDB and uses LangGraph to route questions. `MOCK_LLM` is enabled by default, so the example works without an API key or an external LLM call.

## Docker

The root-level Dockerfile packages the support assistant as a small local service.

```bash
docker build -t zepto-capstone .
docker run --rm -p 7860:7860 zepto-capstone
```

Then call the app with:

```bash
curl -X POST http://127.0.0.1:7860/ask -H "Content-Type: application/json" -d '{"query":"What is the delivery fee below INR 149?"}'
```

## Notes on the implementation

- Data pipeline: four category pages are scraped, invalid rows are dropped, and the cleaned data is stored in two related SQLite tables.
- Analytics: the Titanic data is saved locally and reused by the EDA and modeling scripts. The `alive` column is removed because it gives away the target.
- Support assistant: the documents and embeddings stay local. Mock mode handles the answer generation by default.

## Requirement checklist

This is the checklist I used while building the project.

| Requirement | Status | Where to check |
|---|---|---|
| Three modules at the repository root | Complete | Root folders |
| One dependency file | Complete | `requirements.txt` |
| Four categories and at least 60 records | Complete | `data_pipeline/pipeline.py` |
| Cleaning, ratings, stock status, and currency conversion | Complete | `clean_books()` in `pipeline.py` |
| Related SQLite tables | Complete | `categories` and `books` in `pipeline.py` |
| SQL examples and SQL/pandas join comparison | Complete | `queries_output.txt` and `pipeline.py` |
| Titanic EDA and cleaning | Complete | `analytics/01_eda.py` and `analytics/titanic.csv` |
| Classification, imbalance handling, and tuning | Complete | `analytics/02_modeling.py` |
| Fare regression and evaluation | Complete | `analytics/02_modeling.py` |
| Saved model and reload check | Complete | `best_model_pipeline.joblib` and `reload_pipeline_check.py` |
| Local policy RAG | Complete | `support_assistant/docs` and `support_assistant/main.py` |
| LangGraph routing | Complete | `build_graph()` in `main.py` |
| FastAPI `/ask` endpoint and JSON response | Complete | `AskRequest`, `AnswerResponse`, and `POST /ask` |
| Mock mode | Complete | `MOCK_LLM` in `main.py` |
| Docker support | Complete | `Dockerfile` |
| Full local run | Verified on the current machine | Run the commands below |

### Verification Commands

```bash
python data_pipeline/pipeline.py
python analytics/01_eda.py
python analytics/02_modeling.py
python analytics/reload_pipeline_check.py
python verify_project.py
```

The first run needs internet access for the book pages and the sentence-transformer model. After the model is downloaded, the support assistant can reuse the local ChromaDB store.
