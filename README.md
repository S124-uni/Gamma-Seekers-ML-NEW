# Gamma Seekers

Gamma Seekers is a university machine learning project about distinguishing gamma-ray events from hadron events. It uses the [MAGIC Gamma Telescope dataset](https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope), which contains 19,020 simulated events described by 10 features.

The Streamlit app supports Decision Tree, Random Forest, Gaussian Naive Bayes, SVM and XGBoost. The submission includes four tree configurations, two Gaussian Naive Bayes models and baseline and tuned versions of SVM and XGBoost. Feature Importance reports normalized impurity reduction for Decision Tree and Random Forest, and normalized average gain for both XGBoost configurations.

Both Gaussian Naive Bayes models use the same training rows. The seven-feature configuration omits fLength, fConc and fConc1. The loader uses the compatible Python 3.11 exports in `saved_models/submission/`. The earlier Python 3.13 exports remain in `saved_models/` for reference.

## Use SVM and XGBoost

Use Python 3.11 and the pinned requirements. In **Model Training ? Saved Models**, choose a baseline or tuned configuration and click **Load Saved Model**. Repeat for each model you want to compare in the same session. The ten bundled configurations load without a local key. **Prediction** shows confusion matrices and classification reports. **Model Comparison** shows cross-validation, held-out metrics and ROC curves. ROC uses only active estimators and never fits missing models.

| Configuration | Parameters | CV accuracy | CV macro F1 | Test accuracy | Test macro F1 | ROC AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline SVM | C = 1 | 0.8672 | 0.8447 | 0.8665 | 0.8433 | 0.9150 |
| Tuned SVM | C = 10 | 0.8727 | 0.8520 | 0.8718 | 0.8500 | 0.9228 |
| Baseline XGBoost | Depth 6, 100 trees | 0.8779 | 0.8615 | 0.8805 | 0.8643 | 0.9316 |
| Tuned XGBoost | Depth 3, 200 trees | 0.8812 | 0.8648 | 0.8815 | 0.8650 | 0.9338 |

The baseline scores come from the corresponding candidates in the original five-fold searches. Both searches selected by Hadron F1 (class 1) on the training partition. SVM fits StandardScaler inside each fold and uses RBF decision scores for ROC. XGBoost uses unscaled features and Hadron probabilities. Baseline durations cover the final fit only. Tuned durations include the search.

To retrain explicitly, choose the family and configuration and click **Train Model**. Use **Evaluate Full Test Set** and **Evaluate ROC and AUC** for new fits. The commands `python -m models.svm` and `python -m models.xgboost_model` rerun the tuned workflows. Earlier personal files named `svm.joblib` and `xgboost.joblib` remain separate from the new configuration-specific saves.

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point, shared sidebar, and page registration. |
| `project_pages.py` | Shared page metadata and development placeholder. |
| `views/` | One Python file for each of the six pages. |
| `assets/` | Homepage and sidebar styling. |
| `.streamlit/config.toml` | Shared Pink & Lavender theme. |
| `data/` | Original MAGIC CSV. |
| `notebooks/` | Research and exploration notebooks. |
| `models/` | Estimators and recorded configurations. |
| `saved_models/submission/` | Reviewed joblib files and evaluation metadata. |
| `utils/` | Shared preprocessing, evaluation, and model storage. |
| `requirements.txt` | Pinned model runtime and app dependencies. |

## Run locally

Install **Python 3.11**, then run these commands from the project root. If a Python 3.11 `.venv` already exists, start with the dependency installation command.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the Windows Python Launcher is unavailable and `python --version` reports Python 3.11, use `python -m venv .venv` for the first command.

### macOS and Linux

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Open `http://localhost:8501` or the local URL printed by Streamlit. Press **Ctrl+C** in the terminal to stop the server.

## Load the submitted models

In **Model Training → Saved Models**, select a configuration and click **Load Saved Model**. Repeat for any other models you want to compare. Prediction, Model Comparison, ROC/AUC, and Feature Importance use the loaded estimators without fitting.

Use a reviewed project checkout that includes `saved_models/submission/`, `utils/submission_artifacts.py`, and the original `data/telescope_data.csv`. The loader checks each bundled metadata file against a SHA-256 digest pinned in the reviewed code. It then checks the model bytes, CSV fingerprint, feature order, target encoding, parameters, and library versions before deserializing. The reviewed checkout is the trust anchor. Keep the digest pins and the artifacts together when distributing a release.

The **Save Model** action writes personal artifacts under `saved_models/`, outside the submission subdirectory. Their local signing key and files are Git-ignored. A local pair takes precedence and must authenticate with its own workspace key. Use a clean checkout to test the bundled artifacts. The submitted files require no signing secret.

For **Streamlit Community Cloud**, deploy `app.py` from the reviewed branch and select **Python 3.11** in Advanced settings. Keep the submitted artifacts, pinned digest module, CSV, and requirements in that branch. Keep the CSV byte-identical across platforms because the loader verifies its SHA-256 fingerprint. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Normalization

Following slide 22 of the Random Forest lecture, Decision Tree and Random Forest use the ten features in their original units. Their split decisions depend on the ordering of feature values. Feature-wise scaling is unnecessary for these estimators, and their saved thresholds assume the original units.

For scale-sensitive models, apply the normalization required by the assignment inside a scikit-learn pipeline. During cross-validation, the scaler fits only on each training fold. During the final fit, it fits only on the full training partition. Apply the fitted pipeline to validation, held-out, and prediction inputs. This keeps learned scaling statistics out of the held-out set.

## Tuning results

The [tuning record](docs/tree-tuning-results.md) preserves the available original search summaries and top ten candidates. Bundled tuned sidecars contain fixed-configuration CV for the recorded winners and their held-out metrics. Future searches can export every candidate and per-fold result using **Download full search results** in the tuning panel. Saving a model from a live search also includes that full export in its metadata.

## Git workflow for three team members

Use `main` as the shared branch for reviewed changes. When the GitHub repository is available, each contributor should clone it and create a short-lived branch from an up-to-date `main`.

1. Agree on ownership before coding. For example, one teammate can own `feature/dataset-exploration`, another `feature/model-training`, and the third `feature/model-comparison`. Coordinate edits to shared files such as `app.py` and `project_pages.py`.
2. Start each task from the latest shared branch with `git switch main`, `git pull --ff-only`, and `git switch -c feature/<task>`.
3. Test the app locally, review `git status`, and commit the files related to your task. Keep local environments, secrets, and temporary files out of commits.
4. Push your feature branch and open a pull request into `main` when the team is ready to use GitHub. Describe the change and how you tested it. Have at least one of the other teammates review the pull request before merging.
5. If `main` advances during review, bring those changes into the feature branch and rerun the app. After merging, update your local `main` and delete the finished feature branch.
