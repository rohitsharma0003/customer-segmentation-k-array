from __future__ import annotations

import math
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data.data_loader import load_mall_customers, DataLoadingError
from src.features.preprocessing import preprocess_for_clustering
from src.models.prediction import predict_customer_segment, PredictionError
from src.utils.config import CONFIG, resolve_path
from src.utils.logger import get_logger

logger = get_logger("customer-segmentation-app")


def _how_to_read(title: str, bullets: list[str]) -> None:
    """Render a plain-language explainer for non-technical users."""
    with st.expander(f"How to read: {title}", expanded=False):
        for b in bullets:
            st.markdown(f"- {b}")


def _section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="glass"><div class="card-title">{title}</div><div class="kpi" style="font-size:18px">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )


def _dark_css() -> str:
    return """
    <style>
    :root {
      --bg: #071226;
      --panel: rgba(255,255,255,0.06);
      --panel2: rgba(255,255,255,0.08);
      --border: rgba(255,255,255,0.12);
      --text: rgba(255,255,255,0.92);
      --muted: rgba(255,255,255,0.64);
      --accent: #6ae4ff;
      --accent2: #8b5cf6;
      --good: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
    }
    body {
      background: radial-gradient(1200px circle at 20% -10%, rgba(139,92,246,0.35), transparent 40%),
                  radial-gradient(900px circle at 80% 0%, rgba(106,228,255,0.25), transparent 45%),
                  var(--bg) !important;
      color: var(--text);
    }
    /* Glassmorphism cards */
    .glass {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 14px 16px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.25);
      backdrop-filter: blur(10px);
    }
    .card-title {
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }
    .kpi {
      font-size: 26px;
      font-weight: 700;
      margin-top: 2px;
      line-height: 1.2;
    }
    .subtitle {
      color: var(--muted);
      font-size: 14px;
      margin-top: -4px;
    }
    /* Streamlit tweaks - avoid aggressive selectors */
    .stApp { background: var(--bg); }
    h1, h2, h3 { color: var(--text); }
    </style>
    """


@st.cache_data(show_spinner=False)
def load_dataset_cached() -> pd.DataFrame:
    return load_mall_customers()


@st.cache_resource(show_spinner=False)
def load_model_artifacts() -> tuple[Any, Any, Any, dict[str, Any]]:
    models_root = resolve_path(CONFIG.models_dir)
    kmeans = joblib.load(models_root / "kmeans_model.pkl")
    scaler = joblib.load(models_root / "scaler.pkl")
    pca = joblib.load(models_root / "pca_model.pkl")
    metadata = joblib.load(models_root / "model_metadata.pkl")
    return kmeans, scaler, pca, metadata


def _prepare_scaled_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    prep = preprocess_for_clustering(df, scaler=None)
    return prep.cleaned_df, prep.X_scaled


def _get_feature_ui_labels() -> dict[str, str]:
    return {
        "Age": "Age",
        "Annual Income (k$)": "Annual Income",
        "Spending Score (1-100)": "Spending Score",
    }


def _plotly_layout(title: str) -> dict[str, Any]:
    return dict(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "rgba(255,255,255,0.9)"},
        xaxis={"gridcolor": "rgba(255,255,255,0.08)", "zerolinecolor": "rgba(255,255,255,0.15)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.08)", "zerolinecolor": "rgba(255,255,255,0.15)"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
    )


def _kmeans_labels_for_ui(df: pd.DataFrame) -> pd.DataFrame:
    kmeans, scaler, _pca, metadata = load_model_artifacts()
    # scale using loaded scaler to keep exact training scale
    clustering_features = list(metadata.get("feature_order", CONFIG.clustering_features_raw))
    X = df.loc[:, clustering_features].to_numpy(dtype=float)
    X_scaled = scaler.transform(X)
    labels = kmeans.predict(X_scaled).astype(int)
    out = df.copy()
    out["cluster_id"] = labels
    return out


def _segment_name_mapping(metadata: dict[str, Any]) -> dict[int, str]:
    mapping = metadata.get("cluster_id_to_segment_name", {})
    return {int(k): str(v) for k, v in mapping.items()}


def page_home() -> None:
    st.markdown(
        '<div class="glass">'
        '<div class="card-title">AI-Powered Customer Segmentation</div>'
        '<div class="kpi">Discover meaningful customer groups using Machine Learning and retail analytics.</div>'
        '<div class="subtitle">Modern K-Means clustering, interactive analytics, dynamic segment naming, and a customer predictor.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    _how_to_read(
        "Getting started",
        [
            "Use Customer Analytics to see distributions across age, income, and spending score.",
            "Use Customer Segments to explore the groups the model found.",
            "Use Model Analysis if you want to understand how K-Means quality is evaluated (Elbow + Silhouette).",
            "Use Customer Predictor to enter a new customer and see the analytical segment label.",
        ],
    )

    st.write("")

    cols = st.columns(4, gap="large")
    feature_cards = [
        ("Customer Segmentation", "Group customers using K-Means clustering."),
        ("Retail Analytics", "Explore demographic and spending patterns."),
        ("Segment Insights", "Understand characteristics of each customer group."),
        ("Customer Predictor", "Identify the segment for a new customer profile."),
    ]
    for i, (title, desc) in enumerate(feature_cards):
        with cols[i]:
            st.markdown(
                f"""
                <div class="glass">
                  <div class="card-title">{title}</div>
                  <div style="font-size:14px;color:rgba(255,255,255,0.75);line-height:1.5">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    cta = st.button("Explore Customer Segments", use_container_width=True)
    if cta:
        st.session_state["__nav__"] = "Customer Segments"
        st.rerun()

    st.write("")
    st.markdown(
        """
        <div class="glass">
          <div class="card-title">Project Overview</div>
          <div style="color:rgba(255,255,255,0.78);line-height:1.6">
            This system analyzes customer age, annual income, and spending score to discover naturally occurring customer groups
            using K-Means Clustering.
          </div>
          <div style="margin-top:10px;color:rgba(255,255,255,0.8)">
            <b>ML Workflow</b><br/>
            Mall Customer Dataset → Data Validation → Data Preprocessing → Feature Scaling → K-Means Clustering → Cluster Evaluation → Customer Profiling → Business Insights
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_customer_analytics() -> None:
    st.markdown('<div class="glass"><div class="card-title">Customer Analytics</div><div class="kpi">Retail overview & feature distributions</div></div>', unsafe_allow_html=True)

    _how_to_read(
        "Customer Analytics",
        [
            "KPIs summarize the dataset (counts + average values).",
            "Distributions show how age, income, and spending are spread across customers.",
            "Relationships compare spending vs income and spending vs age, and by gender."
        ],
    )

    try:
        df_raw = load_dataset_cached()
    except DataLoadingError as e:
        st.error(str(e))
        return
    except Exception:
        st.error("Failed to load dataset. Check logs for technical details.")
        return

    # Clean/scale for KPI counts uses cleaned df
    try:
        df_clean, _ = _prepare_scaled_features(df_raw)
    except Exception:
        st.error("Failed to preprocess dataset for analytics.")
        logger.exception("Preprocess failed in Customer Analytics")
        return

    # Normalize gender for analytics (already title-cased in loader, but be safe)
    df_clean["Gender"] = df_clean["Gender"].astype(str).str.strip().str.title()

    total_customers = len(df_clean)
    avg_age = df_clean["Age"].mean()
    avg_income = df_clean["Annual Income (k$)"].mean()
    avg_spending = df_clean["Spending Score (1-100)"].mean()

    gender_counts = df_clean["Gender"].value_counts()
    male_count = int(gender_counts.get("Male", 0))
    female_count = int(gender_counts.get("Female", 0))

    kpi_cols = st.columns(6)
    kpi_values = [
        ("Total Customers", f"{total_customers:,}"),
        ("Average Customer Age", f"{avg_age:.1f}"),
        ("Average Annual Income", f"{avg_income:.1f} k$"),
        ("Average Spending Score", f"{avg_spending:.1f}"),
        ("Male Customers", f"{male_count:,}"),
        ("Female Customers", f"{female_count:,}"),
    ]
    for i, (label, val) in enumerate(kpi_values):
        with kpi_cols[i]:
            st.markdown(
                f"""
                <div class="glass">
                  <div class="card-title">{label}</div>
                  <div class="kpi">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    c1, c2, c3 = st.columns(3)
    with c1:
        fig = px.histogram(df_clean, x="Age", nbins=20, title="Age Distribution")
        fig.update_layout(_plotly_layout("Age Distribution"))
        fig.update_traces(marker_color="rgba(106,228,255,0.8)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(df_clean, x="Annual Income (k$)", nbins=20, title="Annual Income Distribution")
        fig.update_layout(_plotly_layout("Annual Income Distribution"))
        fig.update_traces(marker_color="rgba(139,92,246,0.8)")
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        fig = px.histogram(df_clean, x="Spending Score (1-100)", nbins=20, title="Spending Score Distribution")
        fig.update_layout(_plotly_layout("Spending Score Distribution"))
        fig.update_traces(marker_color="rgba(34,197,94,0.8)")
        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    # Scatter plots
    s1, s2 = st.columns(2)
    with s1:
        fig = px.scatter(
            df_clean,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Gender",
            title="Annual Income vs Spending Score",
            opacity=0.85,
        )
        fig.update_layout(_plotly_layout("Annual Income vs Spending Score"))
        fig.update_traces(marker={"size": 7})
        st.plotly_chart(fig, use_container_width=True)
    with s2:
        fig = px.scatter(
            df_clean,
            x="Age",
            y="Spending Score (1-100)",
            color="Gender",
            title="Age vs Spending Score",
            opacity=0.85,
        )
        fig.update_layout(_plotly_layout("Age vs Spending Score"))
        fig.update_traces(marker={"size": 7})
        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    g1, g2 = st.columns(2)
    with g1:
        gender_dist = df_clean["Gender"].value_counts()
        fig = px.pie(
            values=gender_dist.values,
            names=gender_dist.index,
            title="Gender Distribution",
            hole=0.55,
        )
        fig.update_layout(_plotly_layout("Gender Distribution"))
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        corr_df = df_clean[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].corr(numeric_only=True)
        fig = go.Figure(
            data=go.Heatmap(
                z=corr_df.values,
                x=corr_df.columns,
                y=corr_df.columns,
                colorscale="Viridis",
                showscale=True,
            )
        )
        fig.update_layout(_plotly_layout("Feature Correlation Heatmap"))
        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    b1, b2 = st.columns(2)
    with b1:
        fig = px.box(df_clean, x="Gender", y="Annual Income (k$)", points="all", title="Income by Gender")
        fig.update_layout(_plotly_layout("Income by Gender"))
        st.plotly_chart(fig, use_container_width=True)
    with b2:
        fig = px.box(df_clean, x="Gender", y="Spending Score (1-100)", points="all", title="Spending Score by Gender")
        fig.update_layout(_plotly_layout("Spending Score by Gender"))
        st.plotly_chart(fig, use_container_width=True)


def page_customer_segments() -> None:
    st.markdown('<div class="glass"><div class="card-title">Customer Segments</div><div class="kpi">K-Means cluster visualization & centroids</div></div>', unsafe_allow_html=True)

    _how_to_read(
        "Customer Segments",
        [
            "Each color is a customer segment (a group of similar customers).",
            "The scatter charts show how customers differ by income and spending score, or age and spending score.",
            "The charts are based only on: Age, Annual Income, Spending Score.",
            "Segment names are analytical labels based on cluster averages (not guaranteed behavior).",
        ],
    )

    try:
        df_raw = load_dataset_cached()
        df_scaled = preprocess_for_clustering(df_raw, scaler=None).cleaned_df
    except DataLoadingError as e:
        st.error(str(e))
        return
    except Exception:
        st.error("Failed to preprocess dataset for segments.")
        logger.exception("segment page preprocess failed")
        return

    try:
        _kmeans, _scaler, _pca, metadata = load_model_artifacts()
        label_df = _kmeans_labels_for_ui(df_scaled)
        mapping = _segment_name_mapping(metadata)
    except Exception:
        st.error("Model artifacts not found. Run training first using: python scripts/run_training.py")
        logger.exception("model load failed")
        return

    # stable segment display names
    label_df["segment_name"] = label_df["cluster_id"].map(lambda cid: mapping.get(int(cid), f"Segment {cid}"))

    c1, c2, c3 = st.columns(3)
    with c1:
        # Main visualization: Annual Income vs Spending Score by cluster
        fig = px.scatter(
            label_df,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="segment_name",
            title="Annual Income vs Spending Score (by Segment)",
            hover_data=["Age", "Gender", "segment_name", "cluster_id"],
            opacity=0.88,
        )
        fig.update_layout(_plotly_layout("Annual Income vs Spending Score (by Segment)"))
        fig.update_traces(marker={"size": 7})
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(
            label_df,
            x="Age",
            y="Spending Score (1-100)",
            color="segment_name",
            title="Age vs Spending Score (by Segment)",
            hover_data=["Annual Income (k$)", "Gender", "segment_name", "cluster_id"],
            opacity=0.88,
        )
        fig.update_layout(_plotly_layout("Age vs Spending Score (by Segment)"))
        fig.update_traces(marker={"size": 7})
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        fig = px.scatter(
            label_df,
            x="Age",
            y="Annual Income (k$)",
            color="segment_name",
            title="Age vs Annual Income (by Segment)",
            hover_data=["Spending Score (1-100)", "Gender", "segment_name", "cluster_id"],
            opacity=0.88,
        )
        fig.update_layout(_plotly_layout("Age vs Annual Income (by Segment)"))
        fig.update_traces(marker={"size": 7})
        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    # 3D visualization
    fig3d = px.scatter_3d(
        label_df,
        x="Age",
        y="Annual Income (k$)",
        z="Spending Score (1-100)",
        color="segment_name",
        title="3D Customer Cluster Visualization",
        hover_data=["Gender", "cluster_id"],
    )
    fig3d.update_layout(_plotly_layout("3D Customer Cluster Visualization"))
    st.plotly_chart(fig3d, use_container_width=True)

    st.write("")

    # Cluster size distribution
    counts = label_df["cluster_id"].value_counts().sort_index()
    cluster_labels = [mapping.get(int(cid), f"Segment {cid}") for cid in counts.index.tolist()]
    size_dist = pd.DataFrame({"cluster_id": counts.index, "segment_name": cluster_labels, "count": counts.values})
    size_dist["percentage"] = (size_dist["count"] / len(label_df) * 100.0).round(2)

    c4, c5 = st.columns(2)
    with c4:
        fig = px.bar(
            size_dist,
            x="segment_name",
            y="count",
            title="Cluster Size Distribution",
            color="count",
            color_continuous_scale="Blues",
        )
        fig.update_layout(_plotly_layout("Cluster Size Distribution"))
        fig.update_traces(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c5:
        fig = px.pie(
            size_dist,
            names="segment_name",
            values="percentage",
            title="Cluster Percentage Distribution",
            hole=0.55,
        )
        fig.update_layout(_plotly_layout("Cluster Percentage Distribution"))
        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    # Parallel coordinates plot
    # Plotly parallel_coordinates 'line.color' must be numeric or valid color values.
    # We color by numeric cluster_id, while keeping the segment_name available for hover via custom_data.
    pc_df = label_df.copy()
    pc_df = pc_df.rename(
        columns={
            "Annual Income (k$)": "Annual Income",
            "Spending Score (1-100)": "Spending Score",
            "Age": "Age",
        }
    )

    fig = px.parallel_coordinates(
        pc_df,
        color="cluster_id",
        color_continuous_scale="Viridis",
        dimensions=["Age", "Annual Income", "Spending Score"],
        title="Parallel Coordinates Plot (Segment Comparison)",
    )
    fig.update_layout(_plotly_layout("Parallel Coordinates Plot (Segment Comparison)"))
    st.plotly_chart(fig, use_container_width=True)


def page_model_analysis() -> None:
    st.markdown('<div class="glass"><div class="card-title">Model Analysis</div><div class="kpi">Elbow, silhouette, PCA visualization & centroids</div></div>', unsafe_allow_html=True)

    _how_to_read(
        "Model Analysis",
        [
            "Elbow chart helps compare clustering quality for different numbers of segments (K).",
            "Silhouette score is another quality check for how well segments are separated.",
            "PCA visualization is used only to make a 2D view—it does not replace K-Means.",
            "Centroids show the typical values for each cluster in the original feature scale.",
        ],
    )

    try:
        df_raw = load_dataset_cached()
        prep = preprocess_for_clustering(df_raw, scaler=None)
        df_clean = prep.cleaned_df
        X_scaled = prep.X_scaled
        kmeans, scaler, pca, metadata = load_model_artifacts()
        mapping = _segment_name_mapping(metadata)
    except DataLoadingError as e:
        st.error(str(e))
        return
    except FileNotFoundError:
        st.error("Model artifacts not found. Run training first: python scripts/run_training.py")
        return
    except Exception:
        st.error("Failed to load model artifacts or preprocess dataset.")
        logger.exception("model analysis failed")
        return

    # Elbow + silhouette: Recompute on the fly for visualization using loaded preprocessing (scaled features)
    from src.models.evaluation import compute_elbow, compute_silhouette_scores

    elbow = compute_elbow(X_scaled, selected_k=int(metadata.get("number_of_clusters", CONFIG.default_k)))
    silhouette = compute_silhouette_scores(X_scaled, k_min=CONFIG.k_min, k_max=CONFIG.k_max)

    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=elbow.ks, y=elbow.inertias, mode="lines+markers", name="Inertia"))
        # highlight selected k
        selected_k = elbow.selected_k
        if selected_k in elbow.ks:
            idx = elbow.ks.index(selected_k)
            fig.add_trace(
                go.Scatter(
                    x=[selected_k],
                    y=[elbow.inertias[idx]],
                    mode="markers",
                    marker={"size": 14, "color": "rgba(106,228,255,0.95)"},
                    name=f"Selected K={selected_k}",
                )
            )
        fig.update_layout(
            title={"text": "Elbow Method (Inertia)", "x": 0.02, "xanchor": "left"},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "rgba(255,255,255,0.9)"},
            xaxis={"title": "Number of Clusters (K)", "gridcolor": "rgba(255,255,255,0.08)"},
            yaxis={"title": "Inertia (Within-Cluster Sum of Squares)", "gridcolor": "rgba(255,255,255,0.08)"},
            margin={"l": 40, "r": 20, "t": 60, "b": 40},
            legend={"orientation": "h"},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Elbow Method compares clustering error for different K. "
            "The 'elbow' where improvements begin to slow can help identify a suitable number of groups (not a guarantee)."
        )

    with c2:
        # Silhouette comparison chart
        fig = go.Figure()
        fig.add_trace(go.Bar(x=silhouette.ks, y=silhouette.silhouette_scores, name="Silhouette Score"))
        fig.update_layout(
            title={"text": "Silhouette Score Comparison", "x": 0.02, "xanchor": "left"},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "rgba(255,255,255,0.9)"},
            xaxis={"title": "K", "gridcolor": "rgba(255,255,255,0.08)"},
            yaxis={"title": "Silhouette Score", "gridcolor": "rgba(255,255,255,0.08)"},
            margin={"l": 40, "r": 20, "t": 60, "b": 40},
        )
        st.plotly_chart(fig, use_container_width=True)

        selected_k = int(metadata.get("number_of_clusters", CONFIG.default_k))
        selected_sil = float(metadata.get("silhouette_score") or (silhouette.valid_pairs.get(selected_k, float("nan"))))
        st.caption(
            f"Silhouette Score measures how well customers fit within their assigned cluster vs other clusters. "
            f"Selected K={selected_k}: {selected_sil if not math.isnan(selected_sil) else 'N/A'}."
        )

    st.write("")

    # PCA 2D visualization (for display only)
    try:
        labels = kmeans.predict(X_scaled).astype(int)
        X_pca = pca.transform(X_scaled)
        plot_df = df_clean.copy()
        plot_df["pca1"] = X_pca[:, 0]
        plot_df["pca2"] = X_pca[:, 1]
        plot_df["segment_name"] = [mapping.get(int(cid), f"Segment {cid}") for cid in labels]
        fig = px.scatter(
            plot_df, x="pca1", y="pca2", color="segment_name",
            title="PCA 2D Visualization (Visualization Only)",
            hover_data=["Age", "Annual Income (k$)", "Spending Score (1-100)"],
        )
        fig.update_layout(_plotly_layout("PCA 2D Visualization (Visualization Only)"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("PCA is used only for dimensionality reduction and visualization. K-Means clustering is performed on the scaled clustering features.")
    except Exception:
        st.error("PCA visualization failed.")

    st.write("")

    # Centroid table (original feature scale)
    try:
        cluster_profile_stats = pd.DataFrame(metadata.get("cluster_profile_statistics", []))
        st.subheader("Cluster Profile Table")
        st.dataframe(cluster_profile_stats, use_container_width=True)

        # Centroids - we recompute centroids in original scale for display
        centroids_scaled = kmeans.cluster_centers_
        centroids_original = scaler.inverse_transform(centroids_scaled)
        centroids_df = pd.DataFrame(centroids_original, columns=list(metadata.get("feature_order", CONFIG.clustering_features_raw)))
        centroids_df.insert(0, "cluster_id", np.arange(len(centroids_df), dtype=int))

        centroids_df["segment_name"] = centroids_df["cluster_id"].map(lambda cid: mapping.get(int(cid), f"Segment {cid}"))
        st.subheader("Cluster Centroid Table (Original Scale)")
        st.dataframe(centroids_df, use_container_width=True)

    except Exception:
        st.error("Failed to render centroid/profile tables.")
        logger.exception("centroid/profile rendering failed")


def page_customer_predictor() -> None:
    st.markdown('<div class="glass"><div class="card-title">Customer Segment Predictor</div><div class="kpi">Predict an analytical segment for a new customer</div></div>', unsafe_allow_html=True)

    _how_to_read(
        "Customer Predictor",
        [
            "Enter Age, Annual Income, and Spending Score.",
            "The app assigns the customer to the closest segment found by K-Means.",
            "The label is an analytical interpretation of the segment’s typical values.",
        ],
    )

    st.write("Use age, annual income, and spending score. Segment labels are derived from cluster characteristics (not guaranteed behavior).")

    age = st.number_input("Age", min_value=0.01, value=25.0, step=1.0)
    income = st.number_input("Annual Income", min_value=0.0, value=60.0, step=1.0)
    spending = st.number_input("Spending Score", min_value=1.0, max_value=100.0, value=75.0, step=1.0)

    if st.button("Identify Customer Segment", use_container_width=True):
        try:
            res = predict_customer_segment(age=float(age), income=float(income), spending_score=float(spending))
            st.markdown(
                f"""
                <div class="glass">
                  <div class="card-title">CUSTOMER SEGMENT</div>
                  <div class="kpi">{res.segment_name}</div>
                  <div style="color:rgba(255,255,255,0.75);margin-top:6px">
                    <b>Cluster ID:</b> {res.cluster_id}
                  </div>
                  <div style="margin-top:10px;color:rgba(255,255,255,0.75);line-height:1.6">
                    <b>Age:</b> {res.input_summary['Age']}<br/>
                    <b>Annual Income:</b> {res.input_summary['Annual Income']}<br/>
                    <b>Spending Score:</b> {res.input_summary['Spending Score']}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                "Customer segmentation is generated using K-Means clustering based on age, annual income, and spending score. "
                "Segment labels are analytical interpretations of cluster characteristics."
            )

        except (PredictionError, FileNotFoundError) as e:
            st.error(str(e))
        except Exception:
            st.error("Prediction failed due to an unexpected error. Check logs for details.")
            logger.exception("prediction failed")


def page_business_insights() -> None:
    st.markdown('<div class="glass"><div class="card-title">Business Insights</div><div class="kpi">Strategy suggestions from cluster statistics</div></div>', unsafe_allow_html=True)

    _how_to_read(
        "Business Insights",
        [
            "Insights are derived from each segment’s average age, income, and spending score.",
            "Recommendations are analytical suggestions (not proven customer behavior).",
            "Use these as starting points for marketing experiments and campaigns.",
        ],
    )

    try:
        _kmeans, _scaler, _pca, metadata = load_model_artifacts()
    except Exception:
        st.error("Model artifacts not found. Run training first: python scripts/run_training.py")
        return

    mapping = _segment_name_mapping(metadata)
    profiles = pd.DataFrame(metadata.get("cluster_profile_statistics", []))

    if profiles.empty:
        st.warning("No cluster profile statistics found in metadata.")
        return

    overall = {
        "avg_income": float(profiles["avg_income"].mean()),
        "avg_spending": float(profiles["avg_spending"].mean()),
        "avg_age": float(profiles["avg_age"].mean()),
    }

    def interpret(row: pd.Series) -> str:
        avg_income = float(row["avg_income"])
        avg_spending = float(row["avg_spending"])
        avg_age = float(row["avg_age"])

        # Analytical interpretation (based on cluster stats only)
        if avg_income >= overall["avg_income"] and avg_spending >= overall["avg_spending"]:
            return "High-value customers with strong purchasing engagement."
        if avg_income >= overall["avg_income"] and avg_spending < overall["avg_spending"]:
            return "Financially capable customers with relatively low current spending engagement."
        if avg_income < overall["avg_income"] and avg_spending >= overall["avg_spending"]:
            return "Highly active shoppers despite lower average income."
        if avg_income < overall["avg_income"] and avg_spending < overall["avg_spending"]:
            return "Price-sensitive customers with lower purchasing engagement."

        if avg_age <= profiles["avg_age"].median() and avg_spending >= overall["avg_spending"]:
            return "Younger customers showing stronger spending behavior."
        return "Balanced mainstream customers with moderate purchasing behavior."

    def strategies(row: pd.Series) -> list[str]:
        name = mapping.get(int(row["cluster_id"]), "")
        if "Premium" in name or "High Spenders" in name:
            return ["Loyalty rewards", "Premium product recommendations", "Personalized promotions"]
        if "Careful" in name:
            return ["Premium bundles with targeted offers", "Upsell with controlled discounts", "Engagement campaigns"]
        if "Active" in name:
            return ["Discount campaigns", "Product bundles", "Retention programs"]
        if "Low Engagement" in name:
            return ["Re-engagement campaigns", "Budget-friendly offers", "Personalized nudges"]
        if "Young" in name:
            return ["Trend-based promotions", "App-first campaigns", "Limited-time bundles"]
        return ["Loyalty & retention programs", "Targeted promotions", "Segment-specific messaging"]

    for _, row in profiles.sort_values("cluster_id").iterrows():
        cid = int(row["cluster_id"])
        segment = mapping.get(cid, f"Segment {cid}")
        st.markdown(
            f"""
            <div class="glass" style="margin-bottom:14px">
              <div class="card-title">{segment}</div>
              <div style="color:rgba(255,255,255,0.85);line-height:1.6">
                <b>Customer Count:</b> {int(row['customer_count'])}<br/>
                <b>Customer Percentage:</b> {float(row['customer_percentage']):.2f}%<br/>
                <b>Average Age:</b> {float(row['avg_age']):.1f}<br/>
                <b>Average Income:</b> {float(row['avg_income']):.1f} k$<br/>
                <b>Average Spending Score:</b> {float(row['avg_spending']):.1f}<br/>
              </div>
              <div style="margin-top:10px;color:rgba(255,255,255,0.75)">
                <b>Interpretation:</b> {interpret(row)}
              </div>
              <div style="margin-top:10px;color:rgba(255,255,255,0.75)">
                <b>Strategy suggestions:</b>
                <ul>
                  {''.join([f"<li>{s}</li>" for s in strategies(row)])}
                </ul>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption("Recommendations are analytical suggestions based on age, annual income, and spending score. The dataset does not contain purchase frequency or product preferences.")


def page_about() -> None:
    st.markdown(
        """
        <div class="glass">
          <div class="card-title">About Project</div>
          <div class="kpi">AI-Powered Customer Segmentation & Retail Analytics System</div>
          <div class="subtitle">
            Develop a K-Means clustering model to group mall customers into meaningful segments based on customer characteristics.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _how_to_read(
        "About this system",
        [
            "This is an unsupervised ML system (no labels like “VIP” are used).",
            "K-Means groups customers using only: Age, Annual Income, Spending Score.",
            "PCA is only for visualization.",
            "Segment names are derived from cluster statistics (they can change if K changes).",
        ],
    )

    st.write("")

    st.markdown(
        """
        ## Problem Statement
        Retail businesses serve customers with different income levels, ages, and spending patterns.
        Treating every customer identically can make marketing analysis less effective.

        ## Objective
        Develop an **unsupervised K-Means clustering** model to group customers into meaningful segments based on age, annual income, and spending score.

        ## Machine Learning Algorithm: K-Means Clustering
        K-Means is an unsupervised Machine Learning algorithm that groups similar data points into clusters.

        K-Means attempts to minimize the within-cluster sum of squared distances:
        \[
          J = \sum \sum ||x_i - \mu_j||^2
        \]
        - \(x_i\) = customer data point  
        - \(\mu_j\) = cluster centroid  
        - \(K\) = number of customer clusters  

        ## Workflow
        Select K → Initialize Centroids → Assign Customers → Update Centroids → Repeat Until Stable

        ## PCA Note
        PCA is used only for dimensionality reduction and visualization. K-Means clustering is performed on the scaled clustering features.
        """
    )


def _navigation() -> str:
    if "__nav__" not in st.session_state:
        st.session_state["__nav__"] = "Home"

    options = [
        "Home",
        "Customer Analytics",
        "Customer Segments",
        "Model Analysis",
        "Customer Predictor",
        "Business Insights",
        "About Project",
    ]
    choice = st.sidebar.radio("CUSTOMER AI", options, index=options.index(st.session_state["__nav__"]))
    st.session_state["__nav__"] = choice
    return choice


def main() -> None:
    st.set_page_config(page_title="Customer AI - Segmentation Analytics", layout="wide")
    st.markdown(_dark_css(), unsafe_allow_html=True)

    st.sidebar.caption("Intelligent Retail Analytics")
    nav = _navigation()

    if nav == "Home":
        page_home()
    elif nav == "Customer Analytics":
        page_customer_analytics()
    elif nav == "Customer Segments":
        page_customer_segments()
    elif nav == "Model Analysis":
        page_model_analysis()
    elif nav == "Customer Predictor":
        page_customer_predictor()
    elif nav == "Business Insights":
        page_business_insights()
    elif nav == "About Project":
        page_about()


if __name__ == "__main__":
    main()
