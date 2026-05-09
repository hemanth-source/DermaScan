import os
import pandas as pd

csv = "data/HAM10000_metadata.csv"
img_dir = "data/images"

df = pd.read_csv(csv)

missing = []
for img in df["image_id"]:
    if not os.path.exists(f"{img_dir}/{img}.jpg"):
        missing.append(img)

print(f"Total missing: {len(missing)}")
if missing:
    print(missing[:50])
