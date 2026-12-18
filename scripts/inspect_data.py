from __future__ import annotations

import argparse
from pathlib import Path
from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect local or cached C2DB STEM dataset.")
    parser.add_argument("--dataset-id", type=str, default="knc6/microscopygpt-c2db-stem")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/hf_cache"))
    parser.add_argument("--local-dir", type=Path, default=Path("data/microscopygpt-c2db-stem"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = str(args.local_dir) if args.local_dir.exists() else args.dataset_id
    ds = load_dataset(source, cache_dir=str(args.cache_dir))

    print("Splits:", list(ds.keys()))
    for split_name, split_ds in ds.items():
        print(f"\n=== {split_name}: {len(split_ds)} rows ===")
        print("Columns:", split_ds.column_names)
        if len(split_ds) > 0:
            row = split_ds[0]
            for col, val in row.items():
                if hasattr(val, "size"):
                    print(f"  {col}: PIL image size={val.size}, mode={val.mode}")
                else:
                    snippet = str(val).replace("\n", " // ")
                    print(f"  {col}: {snippet[:300]}{'...' if len(snippet) > 300 else ''}")


if __name__ == "__main__":
    main()