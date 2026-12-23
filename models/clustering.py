
import pandas as pd
import os
import joblib

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.decomposition import TruncatedSVD

# 1. Membaca dataset
DATASET_PATH = "dataset/fashion_clean.csv"

df = pd.read_csv(DATASET_PATH)

print("===== K-MEANS CLUSTERING =====")
print("Jumlah produk:", len(df))

# 2. Menentukan fitur clustering
features = [
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "usage"
]

X = df[features].fillna("Unknown").astype(str)

# 3. Encoding fitur kategorikal
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), features)
    ]
)

# 4. Membuat pipeline K-Means
model = Pipeline([
    ("preprocessor", preprocessor),
    ("kmeans", KMeans(
        n_clusters=5,
        random_state=42,
        n_init=10
    ))
])

# 5. Melatih model
print("\nMelatih model K-Means...")

df["cluster"] = model.fit_predict(X)

# 6. Menampilkan hasil clustering
print("\n===== HASIL CLUSTERING =====")

print(df["cluster"].value_counts().sort_index())

# 7. Menampilkan contoh produk setiap cluster
print("\n===== CONTOH PRODUK =====")

for cluster_id in sorted(df["cluster"].unique()):
    print(f"\nCluster {cluster_id}:")

    sample = df[df["cluster"] == cluster_id]

    print(
        sample[
            ["productDisplayName", "gender", "articleType", "usage"]
        ].head(3).to_string(index=False)
    )

# 8. Menyimpan hasil
os.makedirs("models", exist_ok=True)

df.to_csv("dataset/fashion_clustered.csv", index=False)

joblib.dump(model, "models/kmeans_model.pkl")

print("\nModel berhasil disimpan!")
print("Dataset hasil clustering: dataset/fashion_clustered.csv")
print("Model: models/kmeans_model.pkl")
