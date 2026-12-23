
import pandas as pd
import ast
from PIL import Image
from io import BytesIO

# Membaca dataset
df = pd.read_parquet("dataset/fashion_clustered.parquet")

# Mengambil gambar produk pertama
image_data = ast.literal_eval(df.loc[0, "image"])

# Mengubah bytes menjadi gambar
image_bytes = image_data["bytes"]
image = Image.open(BytesIO(image_bytes))

# Menampilkan informasi gambar
print("Nama produk:", df.loc[0, "productDisplayName"])
print("Format gambar:", image.format)
print("Ukuran gambar:", image.size)

# Membuka gambar
image.show()
