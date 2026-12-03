import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Bunawan Flood & Vulnerability Dashboard",
    page_icon="🌊",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "bunawan_flood_vulnerability_starter_dataset.csv"

st.title("🌊 Flood Incident Analysis & Community Vulnerability")
st.caption("Selected Barangays in Bunawan, Agusan del Sur | Research decision-support prototype")

with st.sidebar:
    st.header("Data controls")
    uploaded = st.file_uploader("Upload your completed barangay CSV", type=["csv"])
    st.caption("If no file is uploaded, the app uses the included starter dataset.")
    st.divider()
    st.markdown("**Research reminder**")
    st.info(
        "Blank values mean information has not been verified or supplied. "
        "They are not automatically treated as zero."
    )

@st.cache_data
def load_default():
    return pd.read_csv(DATA_PATH)

try:
    df = pd.read_csv(uploaded) if uploaded is not None else load_default()
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

required = {"barangay_name"}
if not required.issubset(df.columns):
    st.error("Your CSV must contain a 'barangay_name' column.")
    st.stop()

df["barangay_name"] = df["barangay_name"].astype(str)
df = df.drop_duplicates(subset=["barangay_name"]).copy()

def numeric_col(name):
    if name in df.columns:
        df[name] = pd.to_numeric(df[name], errors="coerce")

for col in df.columns:
    if col not in ["barangay_name", "barangay_id", "documented_flood_date",
                   "documented_incident_type", "incident_source_note",
                   "additional_source_or_validation_notes",
                   "flood_susceptibility_class", "cluster_label",
                   "evacuation_accessibility"]:
        numeric_col(col)

pop_col = "population_2020" if "population_2020" in df.columns else None
incident_col = "documented_flood_reports_in_reviewed_source" if "documented_flood_reports_in_reviewed_source" in df.columns else None

# Summary metrics
n_barangays = df["barangay_name"].nunique()
total_pop = df[pop_col].sum(min_count=1) if pop_col else np.nan
documented = df[incident_col].notna().sum() if incident_col else 0

m1, m2, m3 = st.columns(3)
m1.metric("Barangays in dataset", f"{n_barangays}")
m2.metric("Population (2020, where available)", f"{total_pop:,.0f}" if pd.notna(total_pop) else "Not available")
m3.metric("Barangays with documented report entries", f"{documented}")

st.divider()
tab_overview, tab_incidents, tab_cluster, tab_data = st.tabs(
    ["📊 Overview", "🌧️ Flood incidents", "🧩 Vulnerability clustering", "🗂️ Dataset"]
)

with tab_overview:
    left, right = st.columns(2)
    with left:
        st.subheader("Population by barangay")
        if pop_col and df[pop_col].notna().any():
            chart = df.dropna(subset=[pop_col]).sort_values(pop_col, ascending=False)
            fig = px.bar(chart, x="barangay_name", y=pop_col,
                         labels={"barangay_name": "Barangay", pop_col: "Population"},
                         title="2020 Census population")
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No population values are available in this file.")
    with right:
        st.subheader("Spatial view")
        lat_col = "latitude" if "latitude" in df.columns else None
        lon_col = "longitude" if "longitude" in df.columns else None
        if lat_col and lon_col:
            mapdf = df.dropna(subset=[lat_col, lon_col]).copy()
            if not mapdf.empty:
                mapdf[lat_col] = pd.to_numeric(mapdf[lat_col], errors="coerce")
                mapdf[lon_col] = pd.to_numeric(mapdf[lon_col], errors="coerce")
                mapdf = mapdf.dropna(subset=[lat_col, lon_col])
                if not mapdf.empty:
                    figmap = px.scatter_mapbox(
                        mapdf, lat=lat_col, lon=lon_col, hover_name="barangay_name",
                        zoom=10, height=430
                    )
                    figmap.update_layout(mapbox_style="open-street-map",
                                         margin={"r":0,"t":0,"l":0,"b":0})
                    st.plotly_chart(figmap, use_container_width=True)
                else:
                    st.warning("Latitude/longitude columns exist but contain no valid coordinates.")
            else:
                st.warning("Add verified latitude and longitude values to display the barangay map.")
        else:
            st.warning("Add 'latitude' and 'longitude' columns with verified coordinates to enable the spatial map.")
            st.markdown("Suggested source: official barangay boundary/centroid GIS data from the LGU or NAMRIA.")

    st.subheader("Research data coverage")
    coverage = pd.DataFrame({
        "Field": df.columns,
        "Non-missing records": [int(df[c].notna().sum()) for c in df.columns],
        "Missing records": [int(df[c].isna().sum()) for c in df.columns],
    })
    st.dataframe(coverage, use_container_width=True, hide_index=True)

with tab_incidents:
    st.subheader("Documented flood incident entries")
    if incident_col:
        known = df.dropna(subset=[incident_col]).copy()
        if not known.empty:
            st.warning(
                "This chart shows entries in the reviewed source only. "
                "It is not a complete count of all floods in each barangay."
            )
            fig = px.bar(
                known, x="barangay_name", y=incident_col,
                hover_data=[c for c in ["documented_flood_date", "documented_incident_type", "incident_source_note"] if c in known.columns],
                labels={"barangay_name":"Barangay", incident_col:"Documented report entries"},
                title="Barangays with documented entries in the included source"
            )
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)
            show_cols = [c for c in ["barangay_name", incident_col, "documented_flood_date",
                                     "documented_incident_type", "incident_source_note"] if c in df.columns]
            st.dataframe(known[show_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No verified incident entries are populated in this dataset.")
    else:
        st.info("The expected documented incident column is not present in the uploaded CSV.")

with tab_cluster:
    st.subheader("K-Means community vulnerability clustering")
    st.write(
        "Select validated numeric indicators. The app standardizes the selected variables, "
        "runs K-Means, and orders clusters by their mean standardized indicator value. "
        "Use indicators where higher values consistently represent greater vulnerability."
    )
    numeric_candidates = [
        c for c in df.select_dtypes(include=np.number).columns
        if df[c].notna().sum() >= 3 and df[c].nunique(dropna=True) > 1
    ]
    # Do not automatically use the report-entry field because blanks are not known zeros.
    numeric_candidates = [c for c in numeric_candidates if c != incident_col]
    selected = st.multiselect(
        "Clustering indicators (choose at least two validated fields)",
        options=numeric_candidates,
        default=[]
    )
    k = st.slider("Number of clusters (K)", min_value=2, max_value=5, value=3)
    if selected:
        work = df[["barangay_name"] + selected].copy()
        work[selected] = work[selected].apply(pd.to_numeric, errors="coerce")
        # Require at least two observed selected indicators for a barangay.
        valid_rows = work[selected].notna().sum(axis=1) >= 2
        work = work.loc[valid_rows].copy()
        if len(selected) < 2:
            st.warning("Select at least two indicators.")
        elif len(work) < k:
            st.warning(f"Need at least {k} barangays with two or more observed selected indicators. Currently: {len(work)}.")
        else:
            imputer = SimpleImputer(strategy="median")
            X = imputer.fit_transform(work[selected])
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            model = KMeans(n_clusters=k, random_state=42, n_init=20)
            raw = model.fit_predict(Xs)
            work["raw_cluster"] = raw
            # Higher mean standardized feature value is treated as higher vulnerability.
            # This interpretation is appropriate only when selected indicators are risk-oriented.
            centers = pd.DataFrame(model.cluster_centers_, columns=selected)
            centers["risk_index"] = centers.mean(axis=1)
            order = centers["risk_index"].sort_values().index.tolist()
            label_map = {cluster: f"Cluster {rank+1}" for rank, cluster in enumerate(order)}
            work["cluster_label"] = work["raw_cluster"].map(label_map)
            work["mean_standardized_indicator"] = [centers.loc[c, "risk_index"] for c in work["raw_cluster"]]
            st.success("Clustering completed. Cluster 1 is the lowest average standardized indicator group; the final cluster is the highest.")
            st.caption("These are relative exploratory groups, not official hazard classifications or validated risk levels.")
            st.dataframe(work[["barangay_name"] + selected + ["cluster_label"]].sort_values("cluster_label"),
                         use_container_width=True, hide_index=True)
            fig = px.scatter(
                work, x=selected[0], y=selected[1], color="cluster_label",
                hover_name="barangay_name", title="Barangay clusters using first two selected indicators"
            )
            st.plotly_chart(fig, use_container_width=True)
            out = work[["barangay_name"] + selected + ["cluster_label"]]
            st.download_button(
                "Download clustering results CSV",
                data=out.to_csv(index=False).encode("utf-8-sig"),
                file_name="bunawan_kmeans_clustering_results.csv",
                mime="text/csv"
            )
    else:
        st.info("No clustering has been run. Complete the dataset with at least two validated numeric vulnerability indicators, then select them above.")

with tab_data:
    st.subheader("Current dataset")
    st.dataframe(df, use_container_width=True, hide_index=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download current dataset as CSV",
        data=csv_bytes,
        file_name="bunawan_flood_vulnerability_dataset.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Prototype for academic research. Validate all incident records, population figures, "
    "coordinates, hazard classes, and vulnerability indicators with authoritative sources before drawing conclusions."
)
