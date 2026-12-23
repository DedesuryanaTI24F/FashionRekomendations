
import pandas as pd
import os

# Lokasi dataset
DATASET_PATH = "dataset/train-00000-of-00002-6cff4c59f91661c3.parquet"

print("===================================")
print("   FASHION DATASET CHECKER")
print("===================================")

# Periksa apakah file tersedia
if not os.path.exists(DATASET_PATH):
    print("ERROR: Dataset tidak ditemukan!")
    print("Periksa kembali lokasi file dataset.")
    exit()

# Membaca dataset Parquet
print("\nMembaca dataset...")

df = pd.read_parquet(DATASET_PATH)

# Informasi dataset
print("\n=== INFORMASI DATASET ===")
print("Jumlah baris:", df.shape[0])
print("Jumlah kolom:", df.shape[1])

# Nama kolom
print("\n=== NAMA KOLOM ===")
print(df.columns.tolist())

# Lima data pertama
print("\n=== 5 DATA PERTAMA ===")
print(df.head().to_string())

# Informasi tipe data
print("\n=== TIPE DATA ===")
print(df.dtypes)

print("\n===================================")
print("   DATASET BERHASIL DIBACA!")
print("===================================")
