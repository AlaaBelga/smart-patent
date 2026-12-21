"""Fetch the four needed columns from one row group of the pinned holdout shard."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from subprocess import check_output

import pyarrow.parquet as pq

from benchmarks.ipc_ranking import COLUMNS, EXTRA_DATASET, EXTRA_REVISION, TEST_ROW_GROUP, TEST_SHARD

URL = f"https://huggingface.co/datasets/{EXTRA_DATASET}/resolve/{EXTRA_REVISION}/{TEST_SHARD}"
RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def fetch(header):
    # A distinct URL avoids a cached redirect signed for another byte range.
    result = check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "120",
        "--max-filesize", str(32 * 1024 * 1024), "--range", header,
        "--write-out", "\n%{response_code} %header{content-range}", f"{URL}?download=true&range={header}",
    ])
    data, _, trailer = result.rpartition(b"\n")
    status, _, actual = trailer.decode().strip().partition(" ")
    match = RANGE.fullmatch(actual)
    if status != "206" or match is None:
        raise OSError(f"range request refused: {header}")
    start, end, size = map(int, match.groups())
    expected = f"{start}-{end}"
    if header.startswith("-") and end == size - 1:
        expected = f"-{end - start + 1}"
    if header != expected or len(data) != end - start + 1:
        raise OSError(f"unexpected or incomplete Content-Range: {actual}")
    return start, size, data


def download(destination, row_group=TEST_ROW_GROUP):
    start, size, footer = fetch("-1048576")
    with TemporaryDirectory(dir=destination.parent) as directory:
        sparse = Path(directory) / "source.parquet"
        with sparse.open("wb") as stream:
            stream.write(b"PAR1")
            stream.seek(start)
            stream.write(footer)
        with pq.ParquetFile(sparse) as source:
            group = source.metadata.row_group(row_group)
            ranges = []
            for i in range(group.num_columns):
                column = group.column(i)
                if column.path_in_schema.split(".")[0] in COLUMNS:
                    low = column.dictionary_page_offset or column.data_page_offset
                    high = low + column.total_compressed_size - 1
                    if ranges and low <= ranges[-1][1] + 1024:
                        ranges[-1] = (ranges[-1][0], max(ranges[-1][1], high))
                    else:
                        ranges.append((low, high))
        with ThreadPoolExecutor(max_workers=4) as pool, sparse.open("r+b") as stream:
            for offset, total, data in pool.map(fetch, (f"{low}-{high}" for low, high in ranges)):
                if total != size:
                    raise OSError("shard size changed")
                stream.seek(offset)
                stream.write(data)
        with pq.ParquetFile(sparse) as source:
            table = source.read_row_group(row_group, columns=COLUMNS)
        projected = Path(directory) / "projected.parquet"
        pq.write_table(table, projected)
        projected.replace(destination)
    print(f"Saved {table.num_rows:,} public rows from pinned row group {row_group}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--row-group", type=int, default=TEST_ROW_GROUP)
    args = parser.parse_args()
    download(args.output, args.row_group)


if __name__ == "__main__":
    main()
