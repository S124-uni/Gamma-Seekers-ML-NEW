# Gamma Seekers

[Open Gamma Seekers](https://gamma-seekers-ml.streamlit.app) · [Source branch](https://github.com/S124-uni/Gamma-Seekers-ML-NEW/tree/development/rigorous-ml-app) · [Run locally](#run-locally) · [Normalization](#normalization)

**Approved model:** Tuned XGBoost (`bundled-v1`, depth 3, 200 trees). The release uses this saved model for public predictions.

**Production status.** Operational on Streamlit Community Cloud.

**Manual production acceptance.** The project owner reported **9/9 anonymous checks** and **7/7 administrative checks** passed on [Gamma Seekers](https://gamma-seekers-ml.streamlit.app). The anonymous checks covered Home, Dataset Exploration, User Portal, Model Training, Model Comparison, Confusion Matrix and ROC, Feature Importance, Model Evaluation and Admin Portal access protection. Anonymous checks on restricted pages concern access protection. Administrative results were supplied as an aggregate. No automated browser testing is claimed.

Gamma Seekers is a university machine learning project about distinguishing gamma-ray events from hadron events. It uses the [MAGIC Gamma Telescope dataset](https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope), which contains 19,020 simulated events described by 10 features.

The Streamlit app supports Decision Tree, Random Forest, Gaussian Naive Bayes, SVM, and XGBoost. It includes 14 reviewed baseline and tuned configurations, including both portable fold-local Gaussian NB benchmarks.

Shared preprocessing removes the exported index column and 115 exact duplicates, leaving **18,905 events**. The EDA flags unusual values with pooled IQR fences. The app preserves measurement tails and zero-width events because they have no confirmed data-quality error. It validates numerical features, encodes Gamma as 0 and Hadron as 1, and uses a stratified **70/30 split** with seed 42. Model selection uses five stratified folds of the training partition. The archived seven-feature NB configuration omits `fLength`, `fConc`, and `fConc1`. The corrected fold-local variants learn their subset inside the pipeline.

## Dataset Attribution

Bock, R. (2004). *MAGIC Gamma Telescope* [Dataset]. UCI Machine Learning Repository.

**DOI:** [https://doi.org/10.24432/C52C8B](https://doi.org/10.24432/C52C8B)

**License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

Gamma Seekers distributes a CSV representation of the dataset and a cleaned derivative.

- [Project CSV](data/telescope_data.csv) contains 19,020 observations, a header and an exported index column. The [official UCI record](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) lists `magic04.data` and `magic04.names`. A row-by-row comparison with `magic04.data` confirmed that all class labels match in order. Of the 19,020 rows, 8,057 have at least one small decimal difference across the ten measurements. The largest absolute difference is 6 × 10⁻¹⁴. The intermediary source and exact CSV conversion process are unconfirmed.
- [Cleaned derivative](data/telescope_data_cleaned.csv) excludes the exported index column and removes 115 exact duplicate observations, leaving **18,905 observations**. It encodes Gamma (`g`) as 0 and Hadron (`h`) as 1.

## Photograph Attribution

**The MAGIC Telescope at night by Robert Wagner.** [Wikimedia Commons source and reuse terms](https://commons.wikimedia.org/wiki/File:The_MAGIC_Telescope_at_night.jpg#Licensing). The copyright holder permits use for any purpose, including redistribution, adaptation and commercial use, provided Robert Wagner is properly credited.

The [project photograph](assets/magic-at-night.jpg) measures 1,023 × 682 pixels. The Commons original measures 768 × 512 pixels. The images closely match when compared at a common reduced resolution. The local file's exact source and editing history remain unverified. The permission above applies to Wagner's photograph, independently of the dataset license.

## Evaluation

The split contains 13,233 training events (8,632 Gamma, 4,601 Hadron) and 5,672 historical test events (3,700 Gamma, 1,972 Hadron). The partitions share no row indices or identical feature vectors.

### How the winner was selected

- Use five shuffled, stratified folds on the training partition (seed 42). Report the arithmetic mean and population standard deviation across folds for accuracy, macro F1 and both class recalls. Macro F1 gives each class equal weight despite the class imbalance.
- Rank the ten eligible baseline and tuned configurations by unrounded mean CV macro F1, then CV accuracy, then configuration name. **Tuned XGBoost** led with **0.864839 ± 0.006857** macro F1 and **0.881207 ± 0.006093** accuracy. Baseline XGBoost followed at 0.861540 macro F1. This small lead describes the recorded candidates. Selecting from the same CV results can produce optimistic estimates.
- The original SVM and XGBoost grid searches refitted by Hadron F1. Their saved candidate scores give the same winners under macro F1. The original NB notebook used Gamma F1, while the application NB searches used macro F1. New searches use macro F1. The [tree CV evidence](docs/final-cv-evidence.json) includes fixed-configuration evaluations of the tuned tree and forest winners.

### All 14 saved configurations

Each row represents a baseline and a tuned bundle. Values are **mean training CV macro F1**. Only the first five pairs enter the winner ranking.

| Family and inputs | Baseline | Tuned | Tuned parameters or study design |
| --- | ---: | ---: | --- |
| Decision Tree, 10 features | 0.796401 | 0.821310 | Gini, depth 10, minimum split 20, minimum leaf 2 |
| Random Forest, 10 features | 0.859087 | 0.860618 | 200 trees, unlimited depth, minimum split 5, minimum leaf 1, square-root feature sampling |
| RBF SVM, 10 features | 0.844688 | 0.851980 | C = 10 (baseline C = 1) |
| XGBoost, 10 features | 0.861540 | **0.864839** | Depth 3, 200 trees (baseline depth 6, 100 trees) |
| Gaussian NB, 10 features | 0.655768 | 0.655966 | `var_smoothing ≈ 3.1623e-8` |
| Gaussian NB, Historical fixed 7 | 0.670352 | 0.670620 | `var_smoothing = 1e-6`, selection bias applies |
| Gaussian NB, Fold-local 7 | 0.658752 | 0.658752 | Fold-local selection, nested tuning for the tuned variant |

### Why Gaussian NB has six saved configurations

The **10 core configurations** pair a baseline and a tuned model for each of five families, using all ten features. The **four supplementary configurations** are Gaussian NB feature-selection experiments. They remain available for comparison and are excluded from the core winner ranking.

| Group | Saved configuration | Scientific purpose |
| --- | --- | --- |
| Core | Gaussian Naive Bayes (All 10 Features) — Baseline | Establish performance with default smoothing and all measurements. |
| Core | Gaussian Naive Bayes (All 10 Features) | Isolate the effect of tuning variance smoothing with the inputs fixed. |
| Historical | Gaussian Naive Bayes (Selected 7 Features) — Baseline | Preserve the original fixed subset with default smoothing. |
| Historical | Gaussian Naive Bayes (Selected 7 Features) | Measure the effect of tuning smoothing on that same fixed subset. |
| Fold-local | Baseline Gaussian NB (Fold-local 7 Features) | Evaluate the selection procedure with default smoothing. |
| Fold-local | Tuned Gaussian NB (Fold-local 7 Features) | Evaluate feature selection and smoothing search together using nested CV. |

**Historical bias.** The original procedure used class-specific correlations across the entire training partition to drop `fLength`, `fConc` and `fConc1`. Validation labels therefore influenced feature selection before CV. Both historical scores may be optimistic even though the test partition was excluded.

**Fold-local correction.** Within each training slice, the selector identifies highly correlated pairs within classes and retains the member with greater standardized class separation until seven remain. The tuned pipeline repeats selection in each inner training fold, chooses smoothing by five-fold inner CV, then refits on the outer training slice before scoring the untouched outer fold. The two Fold-local variants had the same mean outer macro F1 (0.658752) despite answering different questions. The controlled scaling experiment uses all ten inputs and adds no saved configuration.

### Historical benchmark and reproducibility

**Model Comparison** displays CV and historical results side by side, including per-class precision, recall, F1, confusion matrices and ROC curves. Hadron (1) is the ROC positive class. SVM supplies decision scores. XGBoost supplies Hadron probabilities.

| Configuration | CV accuracy | CV macro F1 | Historical accuracy | Historical macro F1 | Historical ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline SVM | 0.867151 | 0.844688 | 0.866537 | 0.843330 | 0.915027 |
| Tuned SVM | 0.872743 | 0.851980 | 0.871827 | 0.849968 | 0.922755 |
| Baseline XGBoost | 0.877882 | 0.861540 | 0.880465 | 0.864294 | 0.931550 |
| Tuned XGBoost | 0.881207 | 0.864839 | 0.881523 | 0.865007 | 0.933755 |

The approved model classified 5,000 of 5,672 historical events correctly. Its confusion matrix was `[[3492, 208], [464, 1508]]` (rows actual, columns predicted, Gamma first).

**Local reproducibility check, 25 December 2026.** All 14 bundles loaded without retraining. Repeating inference on the same historical rows reproduced every confusion matrix, macro F1 and ROC AUC within numerical tolerance. All 14 stored permutation tables passed identity and protocol checks. The audit did not repeat CV, tuning or permutation experiments. Reusing previously examined events provides no independent estimate of performance on new data.

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point, shared sidebar, and page registration. |
| `project_pages.py` | Shared page metadata and development placeholder. |
| `views/` | Eight Streamlit pages, including separate public prediction and administrator diagnostics. |
| `assets/` | Dashboard styling and the attributed MAGIC telescope photograph. |
| `.streamlit/config.toml` | Shared light dashboard theme with a navy sidebar and purple accents. |
| `data/` | Original MAGIC CSV. |
| `notebooks/` | Research and exploration notebooks. |
| `models/` | Estimators and recorded configurations. |
| `saved_models/submission/` | Reviewed joblib files and evaluation metadata. |
| `utils/` | Shared preprocessing, evaluation, and model storage. |
| `requirements.txt` | Pinned model runtime and app dependencies. |

## Run locally

Use Python 3.11 and Git. For a fresh checkout with repository access, run the following commands. Skip cloning if you already have the project.

```bash
git clone --branch development/rigorous-ml-app https://github.com/S124-uni/Gamma-Seekers-ML-NEW.git
cd Gamma-Seekers-ML-NEW
git rev-parse HEAD
```

The audited release commit is `ba5a319d5e8a308db58ebcfbba556564a2c35b43`. If the branch has advanced, use `git switch --detach ba5a319d5e8a308db58ebcfbba556564a2c35b43` in the fresh clone to reproduce that exact release.

Run the commands below from the project root. With an existing Python 3.11 virtual environment, start at dependency installation.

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

### Reproduce the release without training

1. Run `.\.venv\Scripts\python.exe -B -m utils.preprocessing` on Windows or `./.venv/bin/python -B -m utils.preprocessing` on macOS/Linux. Check the counts against [Evaluation](#evaluation).
2. In **Dataset Exploration**, select MAGIC and load the dataset. Open **Model Comparison** and check the 14 reports against the tables above. Select Tuned XGBoost to inspect its confusion matrix and ROC.
3. In **Feature Importance**, compare the top three measurements with the [recorded results](#feature-importance-and-limitations). In **User Portal**, load a training example and choose **Predict Event**. Examples are random and illustrate inference only.
4. Use the saved-model controls below to inspect each configuration. No administrator access, fitting or activation is required for these checks.

## Load the submitted models

In **Model Training**, choose an algorithm, open **Saved Models**, select a configuration and choose **Load Saved Model**. This public workflow shows verified CV, parameters and historical reports, with links to ROC and permutation importance. **User Portal** continues to use the approved release model. **Admin Portal** displays authenticated historical performance, diagnostics, model status and dataset health. Existing authorized workspace controls have their own section.

Use a reviewed project checkout that includes `saved_models/submission/`, `utils/submission_artifacts.py`, and the original `data/telescope_data.csv`. The loader checks each bundled metadata file against a SHA-256 digest pinned in the reviewed code. It then checks the model bytes, CSV fingerprint, feature order, target encoding, parameters, and library versions before deserializing. The reviewed checkout is the trust anchor. Keep the digest pins and the artifacts together when distributing a release.

**Save Model** writes a new signed workspace version under `saved_models/versions/` without replacing a bundle or a prior version. The signing key, versions, and runtime approval files stay outside Git. The pinned submission models require no signing secret. The release's source-pinned approval records the already reviewed artifact, metadata and dataset digests. A valid runtime approval takes precedence. An invalid runtime approval blocks prediction until reviewed. Select a workspace version from Admin Portal to verify its model and inspect the historical report.

## Streamlit Community Cloud deployment

The source repository is `S124-uni/Gamma-Seekers-ML-NEW`. Community Cloud uses the private deployment repository `mirakb1/Gamma-Seekers-ML`, branch `development/rigorous-ml-app`, entry point `app.py` and Python 3.11. Both remote branch heads matched the audited commit on 25 December 2026. The [public application](https://gamma-seekers-ml.streamlit.app) can be opened independently of repository permissions.

Keep the original CSV, 14 bundles and metadata files, pinned approval and digests, `requirements.txt`, and diagnostic snapshots in `docs/` together. Git attributes preserve CSV and metadata bytes. Use the [hosted administrator settings](#3-set-streamlit-community-cloud-secrets) for Google sign-in. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## User and Admin portals

Choose **Start Prediction** on Home to open **User Portal**. Enter ten measurements grouped by shape, brightness, and position, or load a random labeled training example. The approved saved model classifies the event. An edit clears the example label and previous prediction. The portal explains Gamma and Hadron and shows probability estimates when the estimator supports them.

**Model Evaluation** is the administrator-only page for random historical Gamma and Hadron samples, confusion matrices, classification reports, and full test-set evaluation. The existing `/prediction` route opens this page. **Model Comparison** provides training-CV results and separately labeled historical results, with filtering for individual or combined ROC curves. In **Dataset Exploration**, select **MAGIC Gamma Telescope**, then choose **Load dataset** to validate the shared split and view the EDA. The reviewed models use the original MAGIC feature schema.

The app permits anonymous prediction and saved-model review. Administrative diagnostics, training, activation and workspace actions require a current Google identity with a verified, explicitly allowlisted email. The server checks issuer, client audience, authorized party if present, subject and expiry. Missing or invalid configuration leaves the workspace locked. Google is the sole administrator sign-in method. Local Google administrator login was manually confirmed. See the owner-reported production acceptance summary above.

## Google administrator setup

### 1. Configure Google Auth Platform

1. In [Google Cloud Console](https://console.cloud.google.com/), select or create a project and open **Google Auth Platform**. Under **Branding**, configure the application name, user support email, and developer contact.
2. Under **Audience**, choose **Internal** only if every sign-in account is in the owning Google Workspace organization. Otherwise choose **External**. If the app is in **Testing**, add the administrator and any non-admin Google account you will use to check access under **Test users**. A Google test user still needs the app allowlist to access the dashboard.
3. Under **Data Access**, use only the identity scopes `openid`, `email`, and `profile`. In the Google UI, the latter two may appear as `…/auth/userinfo.email` and `…/auth/userinfo.profile`.
4. Under **Clients → Create client**, choose **Web application**. The project uses separate local and hosted OAuth clients. Register the exact **Authorized redirect URI** for each environment from the table below, with no trailing slash. Keep each client secret private. [Google OAuth setup](https://developers.google.com/identity/openid-connect/openid-connect) · [Streamlit Google tutorial](https://docs.streamlit.io/develop/tutorials/authentication/google)

### 2. Set local secrets and test on localhost

Create the Git-ignored `.streamlit/secrets.toml` in the project root. Replace all placeholders with the **local** OAuth client details and your chosen Google administrator email. Generate a unique random cookie secret with at least 32 characters. Use a password manager or this PowerShell command, which copies a new secret to the clipboard without printing it:

```powershell
.\.venv\Scripts\python.exe -B -c "import secrets; print(secrets.token_urlsafe(48))" | Set-Clipboard
```

```toml
[auth]
redirect_uri = "http://localhost:8555/oauth2callback"
cookie_secret = "<local random cookie secret>"

[auth.google]
client_id = "<local Google OAuth client ID>"
client_secret = "<local Google OAuth client secret>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
client_kwargs = { scope = "openid email profile" }

[gamma_admin]
emails = ["<administrator Google email>"]
```

Add each administrator's full Google email as a separate quoted list entry. The app compares normalized addresses, so case and surrounding whitespace are ignored. It never matches domains, aliases, or partial addresses. Use accounts the team controls and promptly remove any address that leaves the team. Leave token exposure unset. Keep the entire file private. Check its ignore rule using `git check-ignore .streamlit/secrets.toml`.

If a Streamlit process is already serving port 8555, stop it from its terminal. Then start a fresh local server to load the settings.

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run app.py --server.address localhost --server.port 8555 --server.headless true
```

Open [http://localhost:8555/admin-portal](http://localhost:8555/admin-portal) using that exact hostname and port. Choose **Sign in with Google**. Streamlit returns to Home after the callback. Open **Admin Portal** again to see your verified email and the dashboard. **Sign out** ends the app session. A Google account may remain signed into Google itself, and separate already-open Streamlit sessions keep their identity until expiry or logout. [Streamlit session behavior](https://docs.streamlit.io/develop/concepts/connections/authentication)

### 3. Set Streamlit Community Cloud secrets

The deployed app uses separate production credentials and a rotated production cookie secret. For an existing deployment, use **App settings → Secrets**. Keep the app public and maintain the same TOML structure with environment-specific values.

| Setting | Local value | Community Cloud value |
| --- | --- | --- |
| `auth.redirect_uri` | `http://localhost:8555/oauth2callback` | `https://gamma-seekers-ml.streamlit.app/oauth2callback` |
| `auth.cookie_secret` | Separate local random secret | Separate hosted random secret |
| `auth.google.client_id` and `client_secret` | Local web OAuth client | Hosted web OAuth client |
| `gamma_admin.emails` | Explicit local administrator list | Explicit hosted administrator list |

Save the Cloud secrets and reboot the app if needed. Use a fresh browser profile to verify anonymous prediction, allowlisted sign-in, access denial for a non-allowlisted Google account, and sign-out. If Google's **Testing** audience is in use, register both smoke-test identities with Google. Allowlist only the administrator in Gamma Seekers. Verify the production callback and that administrative access ends after logout. [Community Cloud secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Normalization

The assignment explicitly requires students to **“normalise numeric features.”** We interpret this as choosing preprocessing appropriate to each algorithm. Only the submitted SVM pipelines standardize the inputs. The other four families retain the original measurement units. This decision does not satisfy a reading that requires scaling every classifier. The proposed five-family standardization study will not be run for this submission.

| Family | Decision and rationale |
| --- | --- |
| Decision Tree, Random Forest, XGBoost | Keep raw measurements. Tree splits compare a feature against a threshold. Standardization preserves the ordering of distinct values, so the available partitions generally stay the same. Supply original units to the saved thresholds. |
| RBF SVM | Use `StandardScaler` inside the pipeline. Large-scale measurements can dominate squared distances in the RBF kernel. In CV, fit means and standard deviations on each training fold only and reuse them for validation. The final scaler learns from the full training partition and transforms test and prediction inputs, preventing leakage. |
| Gaussian Naive Bayes | Keep raw measurements. Under consistent rescaling, Gaussian means and variances change together and the density scale factor cancels between classes. In practice, variance smoothing depends on the largest feature variance, so scaling can change the fitted decision rule. We tested that effect directly. |

### Completed Gaussian NB scaling experiment

Both arms used all ten features and the same five stratified folds on the 13,233 training events. Each independently searched 13 smoothing values using macro F1. Only the standardized arm fitted a scaler inside each fold. The historical test partition was excluded.

| Input representation | Mean CV accuracy | Mean CV macro F1 |
| --- | ---: | ---: |
| Raw | 0.731051 | 0.655966 |
| Standardized | 0.730824 | 0.655768 |
| Standardized minus raw | −0.000227 | −0.000198 |

Standardization lowered macro F1 slightly on three folds and tied on two. Neither arm met the predefined practical criterion of an absolute mean macro F1 difference of at least 0.005 with the same direction in at least four folds. We found no practically meaningful improvement and make no claim of statistical significance. These CV scores include smoothing selection. The standardized arm is experimental and excluded from the 14 saved configurations and winner ranking.

## Tuning results

The [tuning record](docs/tree-tuning-results.md) preserves the available original search summaries and top ten candidates. Bundled tuned tree sidecars contain fixed-configuration CV for their recorded winners. Original candidate results remain available for SVM, XGBoost, and tuned Gaussian NB. Future searches can export every candidate and per-fold result using **Download full search results** in the tuning panel. Saving a model from a live search also includes that full export in its metadata.

Additional academic materials in the local submission workspace include `docs/gaussian-nb-scaling-experiment.md`, `docs/final-scientific-methodology.md`, `docs/final-model-results.md`, `docs/release-compliance-audit.md` and `docs/final-submission-checklist.md`. These files and the development tests are outside the audited commit. The full development test suite includes model fitting and is unnecessary for saved-model reproduction.

## Feature importance and limitations

The primary chart uses macro-F1 permutation importance for every supported model. It shuffles one measurement at a time on the same 5,672 historical test events, with 30 repeats and seed 42. The model receives inputs in its verified order. SVM keeps its fitted scaling pipeline, and seven-feature NB models rank only their fitted features. The chart reports the mean decrease in macro F1 and its population SD across the 30 repeats. A negative mean means shuffling improved the score on average. Separately, XGBoost Gain reports shares of average training-loss reduction and tree impurity importance reports shares of sample-weighted impurity reduction. Those native split-based shares use a different scale. The [verified diagnostic snapshot](docs/permutation-importance.json) loads instantly when the dataset, artifact, and protocol match. Otherwise, the page can calculate the same diagnostic on demand. Tuned XGBoost's largest mean decreases are `fConc` (0.183422), `fAlpha` (0.170937), and `fWidth` (0.148239). The approved configuration was selected by training CV. Its training CV macro F1 is 0.864839 ± 0.006857 and its historical test macro F1 is 0.865007.

The historical test partition has already been examined. Its metrics and post-training permutation rankings are descriptive benchmarks. Training CV determines model selection and eligibility for activation. Historical rankings provide no new external validation and were not used to retune or choose a model. Correlated measurements can share importance, and simulated events may differ from real observations.

## Team workflow

Coordinate changes to shared files such as `app.py` and `project_pages.py`. Use separate task branches, review `git status` and the intended diff, and document checks in a pull request. Keep environments, credentials and runtime files private. Review source and deployment changes separately because Community Cloud follows `development/rigorous-ml-app` in the deployment repository.
