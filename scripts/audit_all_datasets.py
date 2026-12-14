from pathlib import Path

root = Path("datasets/raw")

for folder in sorted(root.iterdir()):
    if not folder.is_dir():
        continue

    print(f"\n{'='*65}")
    print(f"DATASET: {folder.name.upper()}")
    print(f"{'='*65}")

    files = [p for p in folder.rglob("*") if p.is_file()]

    print("Total files:", len(files))

    for p in files[:15]:
        print(f"{p.relative_to(folder)}  |  {p.stat().st_size:,} bytes")

    if len(files) > 15:
        print(f"... and {len(files)-15} more files")
