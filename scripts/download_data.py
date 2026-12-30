"""Convert the verified UCI HAR archive into ordered CSV feature vectors."""
import argparse
import csv
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def convert(source, output):
    if hashlib.sha256(source).hexdigest() != SHA:
        raise ValueError("UCI archive checksum changed; review the source before conversion")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(source)) as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
        prefix = "UCI HAR Dataset/"
        def lines(path):
            return inner.read(prefix + path).decode().splitlines()
        features = [row.split(maxsplit=1)[1] for row in lines("features.txt")]
        labels = dict(row.split() for row in lines("activity_labels.txt"))
        for split in ("train", "test"):
            x = lines(f"{split}/X_{split}.txt")
            g = lines(f"{split}/subject_{split}.txt")
            y = lines(f"{split}/y_{split}.txt")
            with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(features + ["subject", "Activity"])
                for a,b,c in zip(x,g,y,strict=True):
                    writer.writerow(a.split()+[b.strip(),labels[c.strip()]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Existing official ZIP")
    parser.add_argument("--output", default="data")
    parser.add_argument("--save-archive", type=Path, help="Optionally retain the verified ZIP for sensor replay")
    args = parser.parse_args()
    if args.archive:
        raw = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            raw = response.read(100_000_001)
        if len(raw) > 100_000_000:
            raise ValueError("Unexpected archive size")
    convert(raw, args.output)
    if args.save_archive:
        args.save_archive.parent.mkdir(parents=True, exist_ok=True)
        args.save_archive.write_bytes(raw)
