
import pandas as pd

# Lokasi dataset
DATASET_PATH = "dataset/train-00000-of-00002-6cff4c59f91661c3.parquet"

# Membaca dataset
df = pd.read_parquet(DATASET_PATH)

print("===== DATA PREPROCESSING =====")

# 1. Informasi awal
print("\nJumlah data awal:", len(df))

# 2. Menghapus data duplikat berdasarkan ID
df = df.drop_duplicates(subset="id")

print("Setelah menghapus duplikat:", len(df))

# 3. Memeriksa missing value
df = df.dropna()

print("Setelah menghapus missing value:", len(df))

# 4. Membersihkan teks
text_columns = [
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "usage",
    "productDisplayName"
]

for column in text_columns:
    df[column] = df[column].str.strip()

# 5. Memilih kategori produk fashion
selected_categories = [
    "Apparel",
    "Accessories",
    "Footwear"
]

df = df[
    df["masterCategory"].isin(selected_categories)
].copy()

# 6. Memeriksa hasil preprocessing
print("\n===== HASIL PREPROCESSING =====")

print("Jumlah produk akhir:", len(df))

print("\nDistribusi kategori:")
print(df["masterCategory"].value_counts())

print("\nDistribusi gender:")
print(df["gender"].value_counts())

# 7. Menyimpan hasil
OUTPUT_PATH = "dataset/fashion_clean.csv"

df.to_csv(OUTPUT_PATH, index=False)

print("\nDataset berhasil disimpan!")
print("Lokasi:", OUTPUT_PATH)
