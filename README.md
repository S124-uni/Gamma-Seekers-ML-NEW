# Gamma Seekers

Gamma Seekers is a university machine learning project about distinguishing gamma-ray events from hadron events. It uses the [MAGIC Gamma Telescope dataset](https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope), which contains 19,020 simulated events described by 10 features.

The current Streamlit application includes a homepage, a shared sidebar, and five development pages for Dataset Exploration, Model Training, Model Comparison, Feature Importance, and Prediction. The app currently runs without a local dataset or trained models.

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point, shared sidebar, and page registration. |
| `project_pages.py` | Shared page metadata and development placeholder. |
| `views/` | One Python file for each of the six pages. |
| `assets/` | Homepage and sidebar styling. |
| `.streamlit/config.toml` | Shared Pink & Lavender theme. |
| `data/` | Dataset files added in later phases. |
| `notebooks/` | Research and exploration notebooks. |
| `models/` | Future model implementation code. |
| `saved_models/` | Future trained model artifacts. |
| `utils/` | Reusable project utilities added as needed. |
| `requirements.txt` | Pinned direct application dependency. |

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

## Git workflow for three team members

Use `main` as the shared branch for reviewed changes. When the GitHub repository is available, each contributor should clone it and create a short-lived branch from an up-to-date `main`.

1. Agree on ownership before coding. For example, one teammate can own `feature/dataset-exploration`, another `feature/model-training`, and the third `feature/model-comparison`. Coordinate edits to shared files such as `app.py` and `project_pages.py`.
2. Start each task from the latest shared branch with `git switch main`, `git pull --ff-only`, and `git switch -c feature/<task>`.
3. Test the app locally, review `git status`, and commit the files related to your task. Keep local environments, secrets, and temporary files out of commits.
4. Push your feature branch and open a pull request into `main` when the team is ready to use GitHub. Describe the change and how you tested it. Have at least one of the other teammates review the pull request before merging.
5. If `main` advances during review, bring those changes into the feature branch and rerun the app. After merging, update your local `main` and delete the finished feature branch.
