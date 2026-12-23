
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==================================
# 1. MEMBACA DATASET
# ==================================

df = pd.read_parquet("dataset/fashion_clustered.parquet")

# ==================================
# 2. MENENTUKAN FITUR
# ==================================

features = [
    "productDisplayName",
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "usage"
]

df["combined_features"] = (
    df[features]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
)

# ==================================
# 3. TF-IDF
# ==================================

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(
    df["combined_features"]
)

# ==================================
# 4. SIMPAN MODEL
# ==================================

joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(tfidf_matrix, "models/tfidf_matrix.pkl")


# ==================================
# 5. FUNGSI REKOMENDASI
# ==================================

def recommend_products(product_name, top_n=5):

    # Cari produk berdasarkan nama
    product_indices = df[
        df["productDisplayName"].str.lower() == product_name.lower()
    ].index

    if len(product_indices) == 0:
        print("Produk tidak ditemukan!")
        return

    product_index = product_indices[0]

    # Hitung similarity hanya untuk satu produk
    similarity_scores = cosine_similarity(
        tfidf_matrix[product_index],
        tfidf_matrix
    ).flatten()

    # Urutkan skor tertinggi
    similar_indices = similarity_scores.argsort()[::-1]

    print("\nRekomendasi untuk:", product_name)
    print("=" * 60)

    # Menghindari produk duplikat
    count = 0
    seen_products = set()

    for index in similar_indices:

        if index == product_index:
            continue

        product = df.iloc[index]
        product_name_result = product["productDisplayName"]

        # Hindari nama produk yang sama
        if product_name_result in seen_products:
            continue

        seen_products.add(product_name_result)

        print("Nama Produk:", product_name_result)
        print("Kategori:", product["articleType"])
        print("Warna:", product["baseColour"])
        print("Gender:", product["gender"])
        print("Similarity:", round(similarity_scores[index], 4))
        print("-" * 60)

        count += 1

        if count == top_n:
            break

# ==================================
# 6. UJI COBA
# ==================================

if __name__ == "__main__":

    recommend_products(
        "Turtle Check Men Navy Blue Shirt",
        top_n=5
    )

    print("\nModel berhasil disimpan!")
