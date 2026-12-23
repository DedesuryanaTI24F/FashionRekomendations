
import pandas as pd

df = pd.read_parquet("dataset/fashion_clustered.parquet")

print("Kolom dataset:")
print(df.columns.tolist())

print("\nInformasi kolom image:")
if "image" in df.columns:
    print("Tipe data:", type(df["image"].iloc[0]))
    print("Contoh data:", df["image"].iloc[0])
else:
    print("Kolom image tidak ditemukan!")
