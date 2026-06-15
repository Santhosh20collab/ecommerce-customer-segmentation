"""
E-Commerce Customer Segmentation
Author: Santhosh S
Description: K-Means clustering on 10,000+ customers using RFM analysis + PCA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")

# ── 1. Generate E-Commerce Data ───────────────────────────────────────────────
def generate_ecommerce_data(n=10000, seed=42):
    """
    Generate synthetic e-commerce transaction data.
    Replace with: df = pd.read_csv('transactions.csv')
    Real dataset option: UCI Online Retail Dataset
    """
    np.random.seed(seed)
    today = pd.Timestamp("2024-01-01")

    # Customer segments (hidden — we'll discover them via clustering)
    segment_profiles = {
        "Champions":        dict(recency=(1,30),   freq=(20,50),  monetary=(5000,30000), n=int(n*0.12)),
        "Loyal":            dict(recency=(10,60),  freq=(10,25),  monetary=(2000,10000), n=int(n*0.18)),
        "At Risk":          dict(recency=(60,180), freq=(5,15),   monetary=(500,3000),   n=int(n*0.20)),
        "Lost":             dict(recency=(180,365),freq=(1,5),    monetary=(100,800),    n=int(n*0.25)),
        "New Customers":    dict(recency=(1,15),   freq=(1,3),    monetary=(200,2000),   n=int(n*0.15)),
        "Big Spenders":     dict(recency=(30,120), freq=(3,10),   monetary=(8000,50000), n=int(n*0.10)),
    }

    records = []
    cid = 1
    for seg, prof in segment_profiles.items():
        count = prof["n"]
        recency_days = np.random.randint(*prof["recency"], count)
        frequency    = np.random.randint(*prof["freq"],    count)
        monetary     = np.random.uniform(*prof["monetary"], count)
        for i in range(count):
            records.append({
                "customer_id":      f"C{cid:05d}",
                "last_purchase":    today - pd.Timedelta(days=int(recency_days[i])),
                "total_orders":     frequency[i],
                "total_spend":      round(monetary[i], 2),
                "avg_order_value":  round(monetary[i] / frequency[i], 2),
                "true_segment":     seg,
            })
            cid += 1

    # Fill remaining to reach n
    remaining = n - len(records)
    if remaining > 0:
        for i in range(remaining):
            rec = np.random.randint(1, 365)
            frq = np.random.randint(1, 30)
            mon = np.random.uniform(100, 20000)
            records.append({
                "customer_id":  f"C{cid:05d}",
                "last_purchase": today - pd.Timedelta(days=rec),
                "total_orders": frq,
                "total_spend":  round(mon, 2),
                "avg_order_value": round(mon / frq, 2),
                "true_segment": "Mixed",
            })
            cid += 1

    df = pd.DataFrame(records)
    df["snapshot_date"] = today
    return df


# ── 2. RFM Feature Engineering ────────────────────────────────────────────────
def compute_rfm(df):
    """Compute Recency, Frequency, Monetary features."""
    snapshot = df["snapshot_date"].max()
    rfm = df.copy()
    rfm["recency"]   = (snapshot - rfm["last_purchase"]).dt.days
    rfm["frequency"] = rfm["total_orders"]
    rfm["monetary"]  = rfm["total_spend"]

    rfm = rfm[["customer_id", "recency", "frequency", "monetary", "avg_order_value", "true_segment"]]

    print("\nRFM Summary Statistics:")
    print(rfm[["recency", "frequency", "monetary"]].describe().round(2))
    return rfm


# ── 3. Preprocessing ──────────────────────────────────────────────────────────
def preprocess_rfm(rfm):
    features = ["recency", "frequency", "monetary", "avg_order_value"]
    X = rfm[features].copy()

    # Log transform to reduce skew
    X["frequency"]       = np.log1p(X["frequency"])
    X["monetary"]        = np.log1p(X["monetary"])
    X["avg_order_value"] = np.log1p(X["avg_order_value"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, features, scaler


# ── 4. Optimal K via Elbow + Silhouette ───────────────────────────────────────
def find_optimal_k(X_scaled, k_range=range(2, 11)):
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_, sample_size=2000))
        print(f"  k={k}  Inertia={km.inertia_:,.0f}  Silhouette={silhouettes[-1]:.4f}")

    best_k = list(k_range)[np.argmax(silhouettes)]
    print(f"\n✓ Optimal k = {best_k} (highest silhouette score)")

    # Plot elbow & silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, "bo-", lw=2)
    axes[0].set_title("Elbow Method — Optimal K")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].axvline(best_k, color="red", ls="--", label=f"k={best_k}")
    axes[0].legend()

    axes[1].plot(list(k_range), silhouettes, "go-", lw=2)
    axes[1].set_title("Silhouette Score vs K")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].axvline(best_k, color="red", ls="--", label=f"k={best_k}")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("optimal_k.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: optimal_k.png")
    return best_k


# ── 5. K-Means Clustering ─────────────────────────────────────────────────────
def cluster(X_scaled, k):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    print(f"\nCluster sizes: {pd.Series(labels).value_counts().sort_index().to_dict()}")
    return km, labels


# ── 6. PCA for Visualization ──────────────────────────────────────────────────
def apply_pca(X_scaled):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    print(f"\nPCA explained variance: PC1={explained[0]:.2%}, PC2={explained[1]:.2%}, "
          f"Total={sum(explained):.2%}")
    return X_pca, pca


# ── 7. Segment Naming ─────────────────────────────────────────────────────────
def name_segments(rfm, labels, features):
    rfm = rfm.copy()
    rfm["cluster"] = labels

    cluster_summary = rfm.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
    print("\nCluster Profiles (mean RFM):")
    print(cluster_summary.round(1).to_string())

    # Auto-name based on RFM characteristics
    def label_cluster(row):
        if row["recency"] < 30 and row["frequency"] > 15:
            return "🏆 Champions"
        elif row["recency"] < 60 and row["monetary"] > 8000:
            return "💎 Big Spenders"
        elif row["recency"] < 60 and row["frequency"] > 8:
            return "💚 Loyal Customers"
        elif row["recency"] > 150:
            return "😴 Lost Customers"
        elif row["recency"] > 80:
            return "⚠️ At Risk"
        else:
            return "🆕 New Customers"

    segment_names = cluster_summary.apply(label_cluster, axis=1).to_dict()
    rfm["segment_name"] = rfm["cluster"].map(segment_names)
    return rfm, cluster_summary, segment_names


# ── 8. Visualizations ─────────────────────────────────────────────────────────
def plot_segments(rfm, X_pca, cluster_summary, segment_names, k):
    COLORS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"][:k]

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("E-Commerce Customer Segmentation — RFM + K-Means", fontsize=16, fontweight="bold")

    # Plot 1: PCA Scatter
    for i, (cid, name) in enumerate(segment_names.items()):
        mask = rfm["cluster"] == cid
        axes[0, 0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                           c=COLORS[i], label=name, alpha=0.6, s=15, edgecolors="none")
    axes[0, 0].set_title("Customer Segments (PCA 2D)")
    axes[0, 0].set_xlabel("Principal Component 1")
    axes[0, 0].set_ylabel("Principal Component 2")
    axes[0, 0].legend(fontsize=7, markerscale=2)

    # Plot 2: Segment sizes
    seg_counts = rfm["segment_name"].value_counts()
    axes[0, 1].bar(range(len(seg_counts)), seg_counts.values, color=COLORS[:len(seg_counts)], alpha=0.85)
    axes[0, 1].set_xticks(range(len(seg_counts)))
    axes[0, 1].set_xticklabels(seg_counts.index, rotation=20, ha="right", fontsize=8)
    axes[0, 1].set_title("Customers per Segment")
    axes[0, 1].set_ylabel("Count")

    # Plot 3: Revenue by segment
    rev_by_seg = rfm.groupby("segment_name")["monetary"].sum().sort_values(ascending=True)
    axes[0, 2].barh(rev_by_seg.index, rev_by_seg.values / 1e6, color="#2196F3", alpha=0.85)
    axes[0, 2].set_title("Total Revenue by Segment (₹M)")
    axes[0, 2].set_xlabel("Revenue (₹M)")

    # Plot 4: RFM box plots — Recency
    sns.boxplot(data=rfm, x="segment_name", y="recency", palette=COLORS[:k], ax=axes[1, 0])
    axes[1, 0].set_title("Recency by Segment (days since last purchase)")
    axes[1, 0].tick_params(axis="x", rotation=20)
    axes[1, 0].set_xlabel("")

    # Plot 5: Frequency distribution
    sns.boxplot(data=rfm, x="segment_name", y="frequency", palette=COLORS[:k], ax=axes[1, 1])
    axes[1, 1].set_title("Frequency by Segment (# orders)")
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].set_xlabel("")

    # Plot 6: Average order value
    avg_aov = rfm.groupby("segment_name")["avg_order_value"].mean().sort_values(ascending=False)
    axes[1, 2].bar(range(len(avg_aov)), avg_aov.values, color=COLORS[:len(avg_aov)], alpha=0.85)
    axes[1, 2].set_xticks(range(len(avg_aov)))
    axes[1, 2].set_xticklabels(avg_aov.index, rotation=20, ha="right", fontsize=8)
    axes[1, 2].set_title("Avg Order Value by Segment (₹)")
    axes[1, 2].set_ylabel("Avg Order Value (₹)")

    plt.tight_layout()
    plt.savefig("customer_segments.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: customer_segments.png")


# ── 9. Business Recommendations ───────────────────────────────────────────────
def business_recommendations(rfm):
    print("\n" + "=" * 60)
    print("  BUSINESS RECOMMENDATIONS BY SEGMENT")
    print("=" * 60)
    recs = {
        "🏆 Champions":      "Reward with loyalty points & early access to new products.",
        "💎 Big Spenders":   "Offer premium memberships & exclusive deals.",
        "💚 Loyal Customers":"Send personalized thank-you offers & referral bonuses.",
        "🆕 New Customers":  "Onboard with welcome discount & product education.",
        "⚠️ At Risk":        "Re-engage with win-back campaigns & special discounts.",
        "😴 Lost Customers": "Last-chance email with steep discount or survey.",
    }
    summary = rfm.groupby("segment_name").agg(
        customers=("customer_id", "count"),
        avg_recency=("recency", "mean"),
        avg_orders=("frequency", "mean"),
        avg_spend=("monetary", "mean"),
    ).round(1)

    for seg, rec in recs.items():
        if seg in summary.index:
            row = summary.loc[seg]
            print(f"\n  {seg}")
            print(f"    Customers : {int(row['customers']):,}")
            print(f"    Avg Spend : ₹{row['avg_spend']:,.0f}")
            print(f"    Strategy  : {rec}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  E-Commerce Customer Segmentation (RFM + K-Means)")
    print("=" * 55)

    print("\n[1/7] Generating e-commerce data (10,000+ customers)...")
    df = generate_ecommerce_data()
    print(f"      Customers: {len(df):,}")

    print("\n[2/7] Computing RFM features...")
    rfm = compute_rfm(df)

    print("\n[3/7] Preprocessing (log transform + scaling)...")
    X_scaled, features, scaler = preprocess_rfm(rfm)

    print("\n[4/7] Finding optimal number of clusters...")
    best_k = find_optimal_k(X_scaled)

    print(f"\n[5/7] Applying K-Means (k={best_k})...")
    km, labels = cluster(X_scaled, best_k)

    print("\n[6/7] PCA dimensionality reduction...")
    X_pca, pca = apply_pca(X_scaled)

    rfm, cluster_summary, segment_names = name_segments(rfm, labels, features)

    print("\n[7/7] Generating visualizations...")
    plot_segments(rfm, X_pca, cluster_summary, segment_names, best_k)

    business_recommendations(rfm)

    # Save segmented data
    rfm[["customer_id", "recency", "frequency", "monetary", "avg_order_value", "segment_name"]]\
        .to_csv("customer_segments.csv", index=False)
    print("\n✓ Saved: customer_segments.csv")
    print("✓ Segmentation complete!")
