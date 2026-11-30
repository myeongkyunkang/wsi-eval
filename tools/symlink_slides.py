import argparse
import csv
import os


def read_slide_ids(csv_path):
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        return [row["Slide"] for row in csv.DictReader(f)]


def find_links(slide_ids, slide_dir, ext):
    """Return (source path, link name) per slide; source is None if not found."""
    # <Slide><ext> anywhere under slide_dir
    found = {os.path.splitext(fname)[0]: os.path.join(root, fname)
             for root, _, files in os.walk(slide_dir) for fname in files if fname.endswith(ext)}
    return [(found.get(slide_id), slide_id + ext) for slide_id in slide_ids]


def make_symlinks(links, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for src, name in links:
        dst = os.path.join(out_dir, name)
        if not (src and os.path.exists(src)):
            print("missing:", src or name)
        elif not os.path.lexists(dst):
            os.symlink(os.path.abspath(src), dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Symlink SlideBench slides into one flat directory.")
    parser.add_argument("--csv", required=True, help="SlideBench-VQA question CSV with a Slide column.")
    parser.add_argument("--slide_dir", required=True, help="Directory containing the original slides.")
    parser.add_argument("--out_dir", required=True, help="Directory to create the symlinks in.")
    parser.add_argument("--ext", required=True, help="Slide file extension, e.g. .svs")
    args = parser.parse_args()

    slide_ids = read_slide_ids(args.csv)
    make_symlinks(find_links(slide_ids, args.slide_dir, args.ext), args.out_dir)
