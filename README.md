# Bunawan Flood Incident & Community Vulnerability Dashboard

A Streamlit prototype for the research project:

**Flood Incident Analysis and Community Vulnerability Clustering Using Spatial Data Mining and an Interactive Decision Support Dashboard for Selected Barangays in Bunawan, Agusan del Sur**

## Features
- Barangay population overview
- Documented flood incident entries
- CSV upload and download
- Missing-data coverage table
- Optional spatial map when verified latitude/longitude are provided
- K-Means clustering using user-selected, validated numeric indicators
- Downloadable clustering results

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy using GitHub + Streamlit Community Cloud

1. Create a new GitHub repository (for example `bunawan-flood-dashboard`).
2. Upload all files and folders in this project.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select your repository and branch.
5. Set the main file path to `app.py`.
6. Deploy.

## CSV format

The included starter CSV has one row per barangay. It includes population and a documented-source incident-entry field, with other fields left blank for verification or data collection.

Important: blank cells mean unknown/not yet supplied, not zero. Do not treat missing incident records as proof that no flood occurred.

Useful columns to complete from official sources:
- `households`
- `affected_households`
- `affected_population`
- `flood_duration_hours`
- `maximum_water_depth_m`
- `flood_susceptibility_class`
- `latitude`, `longitude`
- `elderly_population`, `children_population`, `pwd_population`
- `evacuation_center_count`, `evacuation_accessibility`

For clustering, choose at least two validated numeric indicators in the app. Select indicators whose higher values consistently indicate higher vulnerability. The app's cluster names are relative groups, not official Low/Moderate/High hazard ratings.

## Data integrity note

This is an academic decision-support prototype, not an official government warning system. Verify all data with the LGU/MDRRMO, PSA, NDRRMC, and relevant geospatial agencies before using it in findings or policy recommendations.
