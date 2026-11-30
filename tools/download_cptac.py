import argparse
import os

import pandas as pd
from tcia_utils import pathdb

'''
pip install tcia_utils
'''

COLLECTIONS = ["CPTAC-CM", "CPTAC-LSCC", "CPTAC-LUAD", "CPTAC-UCEC"]


def main():
    parser = argparse.ArgumentParser(description="Download CPTAC slides from TCIA PathDB")
    parser.add_argument("--csv", required=True, help="CSV with 'Slide' column")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--collections", nargs="+", default=COLLECTIONS, help="Collections to search")
    parser.add_argument("--max_workers", type=int, default=4, help="Download threads")
    args = parser.parse_args()

    wanted = set(pd.read_csv(args.csv)["Slide"].astype(str))
    found = set()

    for collection in args.collections:
        images = pathdb.getImages(query=collection, format="df")
        selected = images[images["imageId"].astype(str).isin(wanted)].copy()
        print(f"{collection}: matched {len(selected)}")
        if selected.empty:
            continue

        found.update(selected["imageId"].astype(str))
        save_dir = os.path.join(args.out_dir, collection)
        os.makedirs(save_dir, exist_ok=True)
        pathdb.downloadImages(selected, path=save_dir, max_workers=args.max_workers)

    missing = sorted(wanted - found)
    print(f"Requested: {len(wanted)}, Found: {len(found)}, Missing: {len(missing)}")
    for x in missing:
        print(x)


if __name__ == "__main__":
    main()
