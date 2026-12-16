
from pathlib import Path
import io

import pandas as pd
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports" / "sifting_truth_full_image_audit"
    / "enriched_duplicate_records.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "sifting_truth_full_image_audit"
    / "largest_duplicate_group_images"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_GROUPS = ["DUP_015", "DUP_047", "DUP_095", "DUP_036"]

df = pd.read_csv(INPUT)

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 FACTLY2.0 Research Audit"
})

tiles = []

for group_id in TARGET_GROUPS:

    group = df[df["group_id"] == group_id]

    if group.empty:
        print(f"{group_id}: not found")
        continue

    row = group.iloc[0]
    url = row["Image_link"]

    print(f"\nDownloading {group_id}: {url}")

    try:
        response = session.get(url, timeout=(10, 25))
        response.raise_for_status()

        image = Image.open(io.BytesIO(response.content))
        image.load()
        image = image.convert("RGB")

        image_path = OUTPUT_DIR / f"{group_id}.jpg"
        image.save(image_path, quality=95)

        image.thumbnail((480, 270))

        tile = Image.new("RGB", (520, 340), "white")
        tile.paste(image, ((520 - image.width) // 2, 15))

        draw = ImageDraw.Draw(tile)
        draw.text((15, 295), f"{group_id} | Copies: {len(group)}", fill="black")
        draw.text((15, 315), f"Size: {Image.open(image_path).size}", fill="black")

        tiles.append(tile)

        print(f"Saved: {image_path}")

    except Exception as exc:
        print(f"FAILED {group_id}: {exc}")

if tiles:
    sheet = Image.new("RGB", (1040, 680), "#dddddd")

    for index, tile in enumerate(tiles):
        x = (index % 2) * 520
        y = (index // 2) * 340
        sheet.paste(tile, (x, y))

    output_path = OUTPUT_DIR / "largest_duplicate_groups_contact_sheet.jpg"
    sheet.save(output_path, quality=95)

    print(f"\nContact sheet saved: {output_path}")

session.close()
print("\nVisual inspection preparation completed.")
