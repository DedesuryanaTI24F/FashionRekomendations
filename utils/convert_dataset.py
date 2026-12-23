
import pandas as pd

print("Membaca dataset...")

df = pd.read_csv(
    "dataset/fashion_clustered.csv",
    low_memory=False
)

print("Jumlah produk:", len(df))

print("Mengubah CSV menjadi Parquet...")

df.to_parquet(
    "dataset/fashion_clustered.parquet",
    index=False,
    compression="snappy"
)

print("Berhasil!")
print("File tersimpan: dataset/fashion_clustered.parquet")
