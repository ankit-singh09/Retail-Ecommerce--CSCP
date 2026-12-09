"""Customer segmentation using StandardScaler and K-Means clustering."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = ["Recency_Log", "Frequency_Log", "Monetary_Log"]

SEGMENT_ACTION_MAP = {
    "Champions / VIP": (
        "Reward with exclusive early access, tiered loyalty perks, and referral incentives; "
        "avoid unnecessary discounting."
    ),
    "At-Risk High-Value": (
        "Trigger personalized win-back campaigns with time-bound vouchers and account "
        "check-ins before full churn."
    ),
    "Promising / Active": (
        "Nurture via product recommendations, bundle cross-sells, and free-shipping "
        "thresholds to raise order frequency."
    ),
    "Dormant / Lost": (
        "Limit paid acquisition spend; run low-cost automated seasonal re-engagement "
        "emails to test reactivation."
    ),
}


def evaluate_cluster_range(X_scaled, k_min=2, k_max=8, random_state=42):
    """Check Inertia, Silhouette Score, and Davies-Bouldin score for each k."""
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = km.fit_predict(X_scaled)
        rows.append({
            "k": k,
            "Inertia": round(float(km.inertia_), 2),
            "Silhouette_Score": round(float(silhouette_score(X_scaled, labels)), 4),
            "Davies_Bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
        })
    return pd.DataFrame(rows)


def _label_four_clusters(df_clusters):
    """Give business segment names to the 4 K-Means clusters."""
    stats = df_clusters.groupby("Cluster_ID").agg(
        Recency_Mean=("Recency_Days", "mean"),
        Monetary_Mean=("Monetary", "mean"),
    )

    names = {}
    champ_id = int(stats["Monetary_Mean"].idxmax())
    names[champ_id] = "Champions / VIP"

    rest = stats.drop(index=champ_id)
    dormant_id = int(rest["Recency_Mean"].idxmax())
    names[dormant_id] = "Dormant / Lost"

    rest = rest.drop(index=dormant_id)
    at_risk_id = int(rest["Recency_Mean"].idxmax())
    promising_id = int(rest.drop(index=at_risk_id).index[0])
    names[at_risk_id] = "At-Risk High-Value"
    names[promising_id] = "Promising / Active"
    return names


def fit_kmeans_segmentation(rfm_df, n_clusters=4, random_state=42):
    """Scale log RFM features, run K-Means, and return (segmented_df, eval_df, artifact)."""
    df_seg = rfm_df.copy()
    X = df_seg[CLUSTER_FEATURES].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    eval_df = evaluate_cluster_range(X_scaled, k_min=2, k_max=8, random_state=random_state)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    df_seg["Cluster_ID"] = kmeans.fit_predict(X_scaled)

    scaled_cols = [f"{col}_Scaled" for col in CLUSTER_FEATURES]
    scaled_df = pd.DataFrame(X_scaled, columns=scaled_cols, index=df_seg.index)
    df_seg = pd.concat([df_seg, scaled_df], axis=1)

    if n_clusters == 4:
        name_map = _label_four_clusters(df_seg)
    else:
        ranked = df_seg.groupby("Cluster_ID")["Monetary"].mean().sort_values(ascending=False)
        name_map = {cid: f"Segment_{i + 1}" for i, cid in enumerate(ranked.index)}

    df_seg["Customer_Segment"] = df_seg["Cluster_ID"].map(name_map)
    df_seg["Recommended_Action"] = df_seg["Customer_Segment"].map(
        lambda s: SEGMENT_ACTION_MAP.get(s, "Monitor engagement and retention.")
    )

    sil_val = eval_df.loc[eval_df["k"] == n_clusters, "Silhouette_Score"].iloc[0]
    artifact = {
        "scaler": scaler,
        "kmeans": kmeans,
        "feature_names": CLUSTER_FEATURES,
        "cluster_name_map": name_map,
        "silhouette_score": float(sil_val),
    }
    return df_seg, eval_df, artifact


def main():
    project_dir = Path(__file__).resolve().parents[2]
    rfm_in = project_dir / "data" / "processed" / "customer_rfm_features.csv"
    seg_out = project_dir / "data" / "processed" / "customer_segments.csv"
    model_out = project_dir / "models" / "kmeans_segmentation.pkl"

    rfm_df = pd.read_csv(rfm_in)
    df_seg, eval_df, artifact = fit_kmeans_segmentation(rfm_df, n_clusters=4)

    seg_out.parent.mkdir(parents=True, exist_ok=True)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    df_seg.to_csv(seg_out, index=False)
    joblib.dump(artifact, model_out)

    print("Cluster scores (k=2..8):")
    print(eval_df.to_string(index=False))
    print(f"\nSaved: {seg_out} ({df_seg.shape[0]:,} rows)")
    print(f"Saved: {model_out}")


if __name__ == "__main__":
    main()
