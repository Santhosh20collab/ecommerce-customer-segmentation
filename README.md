# 🛒 E-Commerce Customer Segmentation

K-Means clustering on **10,000+ customers** using **RFM (Recency, Frequency, Monetary)** analysis with **PCA dimensionality reduction** to identify distinct customer segments and enable targeted marketing strategies.

## 📌 Project Overview

Customer segmentation is vital for e-commerce businesses to personalize marketing efforts. This project builds an unsupervised ML pipeline that discovers natural customer groupings from transaction behavior and translates them into actionable business recommendations.

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core programming |
| Pandas & NumPy | Data manipulation & feature engineering |
| Scikit-learn | K-Means clustering, PCA, StandardScaler |
| Matplotlib & Seaborn | Segment visualizations |

## 🎯 Customer Segments Discovered

| Segment | Description | Strategy |
|---------|-------------|----------|
| 🏆 Champions | High frequency, recent, high spend | Reward & retain |
| 💎 Big Spenders | Low frequency but very high spend | Premium membership |
| 💚 Loyal Customers | Consistent buyers, moderate spend | Referral bonuses |
| 🆕 New Customers | Recent first-timers | Welcome offers |
| ⚠️ At Risk | Haven't purchased in a while | Win-back campaigns |
| 😴 Lost Customers | Long inactive | Last-chance discounts |

## 📁 Project Structure

```
ecommerce-customer-segmentation/
│
├── segmentation.py         # Main RFM + K-Means pipeline
├── optimal_k.png           # Elbow + Silhouette plots (auto-generated)
├── customer_segments.png   # Segment visualizations (auto-generated)
├── customer_segments.csv   # Segmented customer data (auto-generated)
├── requirements.txt        # Dependencies
└── README.md
```

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/Santhosh20collab/ecommerce-customer-segmentation.git
cd ecommerce-customer-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run segmentation
python segmentation.py
```

## 🔍 ML Pipeline

1. **Data Generation** — 10,000+ synthetic e-commerce customer records
2. **RFM Feature Engineering** — Recency, Frequency, Monetary value computation
3. **Preprocessing** — Log transformation (reduce skew) + StandardScaler
4. **Optimal K** — Elbow method + Silhouette score to find best number of clusters
5. **K-Means Clustering** — Segment customers into behavioral groups
6. **PCA** — 2D visualization of clusters with variance explanation
7. **Segment Naming** — Auto-label clusters based on RFM profile
8. **Business Recommendations** — Actionable strategy per segment

## 📊 Key Outputs

- **6 customer segments** with distinct RFM profiles
- **PCA 2D scatter** showing cluster separation
- **Revenue distribution** by segment
- **Elbow + Silhouette** plots for K selection
- **customer_segments.csv** — ready for CRM import

## 👤 Author

**Santhosh S**  
B.Tech CSE (Cyber Security) | Bharath Institute of Higher Education and Research  
[LinkedIn](https://www.linkedin.com/in/santhosh-s-4b6450302) | [GitHub](https://github.com/Santhosh20collab)
