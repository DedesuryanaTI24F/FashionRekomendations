
import pandas as pd
import matplotlib.pyplot as plt
import os

# Lokasi dataset
DATASET_PATH = "dataset/train-00000-of-00002-6cff4c59f91661c3.parquet"

# Membaca dataset
df = pd.read_parquet(DATASET_PATH)

print("===== EXPLORATORY DATA ANALYSIS =====")

# 1. Informasi dataset
print("\n1. Informasi Dataset")
print("Jumlah produk:", len(df))
print("Jumlah kolom:", len(df.columns))

# 2. Memeriksa missing value
print("\n2. Missing Values")
print(df.isnull().sum())

# 3. Jumlah produk berdasarkan gender
print("\n3. Distribusi Gender")
print(df["gender"].value_counts())

# 4. Kategori produk
print("\n4. Distribusi Kategori")
print(df["masterCategory"].value_counts())

# 5. Warna produk
print("\n5. Distribusi Warna")
print(df["baseColour"].value_counts().head(10))

# 6. Jenis penggunaan produk
print("\n6. Distribusi Usage")
print(df["usage"].value_counts())

# 7. Visualisasi gender
plt.figure(figsize=(8, 5))
df["gender"].value_counts().plot(
    kind="bar",
    title="Distribusi Produk Berdasarkan Gender"
)
plt.xlabel("Gender")
plt.ylabel("Jumlah Produk")
plt.tight_layout()
plt.savefig("dataset/distribusi_gender.png")
plt.show()

print("\nEDA berhasil dijalankan!")
