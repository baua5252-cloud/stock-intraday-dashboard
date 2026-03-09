# Intraday Stock Dashboard

Streamlit dashboard for stock screening, statistical analysis, stock grouping, and intraday buy/sell timing suggestions.

## Run Locally

```powershell
& ".venv/Scripts/python.exe" -m streamlit run "dashboard_intraday.py" --server.port 8504
```

Open: `http://localhost:8504`

## Deploy Live Using GitHub + Streamlit Community Cloud

Note: Dynamic Streamlit apps cannot run on GitHub Pages. Use Streamlit Community Cloud connected to a GitHub repository.

### 1. Create a GitHub repository

1. Go to GitHub and create a new repository (for example: `stock-intraday-dashboard`).
2. Do not add README/license from GitHub UI (this project already has one).

### 2. Push this project to GitHub

Run these commands from this folder:

```powershell
git init
git add .
git commit -m "Initial intraday dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/stock-intraday-dashboard.git
git push -u origin main
```

### 3. Deploy on Streamlit Cloud

1. Open: https://share.streamlit.io/
2. Sign in with GitHub.
3. Click `New app`.
4. Select:
   - Repository: `stock-intraday-dashboard`
   - Branch: `main`
   - Main file path: `dashboard_intraday.py`
5. Click `Deploy`.

After deployment, Streamlit gives you a public live URL.

## Files Needed for Deployment

- `dashboard_intraday.py` (main app)
- `requirements.txt` (Python dependencies)
- `.streamlit/config.toml` (app/server settings)
- `.gitignore`

## Data

Keep your CSV files in the repository root (same folder as `dashboard_intraday.py`) or update the `Data Folder` input in the sidebar.
