
import pandas as pd

CSV_PATH = (
    r"D:\Factly-2.0\datasets\external\sifting_truth\DATASET.csv"
)

DUPLICATE_URLS = [
    "https://imagesvs.oneindia.com/hi/img/2024/02/bjpflagnewpic-1-1707662758.jpg",
    "https://imagesvs.oneindia.com/hi/img/2024/03/bjpflagnewpic-1-1711811270.jpg",

    "https://imagesvs.oneindia.com/hi/img/2024/02/pmmodikatar2-1707525135.jpg",
    "https://imagesvs.oneindia.com/hi/img/2024/01/pmmodikatar2-1706317556.jpg",

    "https://imagesvs.oneindia.com/hi/img/2024/03/breaking-news-12003-1710815498.jpg",
    "https://imagesvs.oneindia.com/hi/img/2024/03/breaking-news-12003-1710902871.jpg",

    "https://imagesvs.oneindia.com/hi/img/2024/02/dailypoliticalupdate-1706875260.jpg",
    "https://imagesvs.oneindia.com/hi/img/2024/04/dailypoliticalupdate-1712665513.jpg",
]

df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

matches = df[df["Image_link"].isin(DUPLICATE_URLS)].copy()

columns = [
    "Title",
    "Article_url",
    "Results",
    "Category",
    "News_description",
    "Image_link"
]

print("Matching records:", len(matches))

for url in DUPLICATE_URLS:

    group = matches[matches["Image_link"] == url]

    print("\n" + "=" * 90)
    print("IMAGE:", url)
    print("=" * 90)

    if group.empty:
        print("No matching record found.")
        continue

    for _, row in group.iterrows():

        for col in columns:
            print(f"\n{col}:")
            print(row[col])

        print("\n" + "-" * 70)

output_path = (
    r"D:\Factly-2.0\reports"
    r"\sifting_truth_300_image_audit"
    r"\duplicate_article_inspection.csv"
)

matches[columns].to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nInspection saved to:", output_path)
