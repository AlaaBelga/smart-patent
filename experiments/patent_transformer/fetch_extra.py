"""Read only the relevant Parquet column chunks from a pinned Google Patents snapshot."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import pyarrow.parquet as pq
import run

URL = "https://huggingface.co/datasets/labofsahil/patents-publications-dataset/resolve/4b67cee3bc34ec78f7d2173c227b6c827d038f20/patents-publications-000000000000.parquet"
cache = Path("extra")
cache.mkdir(exist_ok=True)
source = cache / "source.partial"
if not source.exists():
    response = requests.get(URL, headers={"Range":"bytes=-1048576"}, timeout=120)
    response.raise_for_status()
    size = int(response.headers["Content-Range"].split("/")[-1])
    with source.open("wb") as stream:
        stream.write(b"PAR1")
        stream.seek(size-len(response.content))
        stream.write(response.content)
file = pq.ParquetFile(source)


def fetch(task):
    index, start, end = task
    marker = cache / f"{index}-{start}.done"
    if marker.exists():
        return
    for attempt in range(3):
        try:
            response = requests.get(URL, headers={"Range":f"bytes={start}-{end-1}"}, timeout=180)
            response.raise_for_status()
            assert response.headers["Content-Range"].startswith(f"bytes {start}-{end-1}/")
            assert len(response.content) == end-start
            with source.open("r+b") as stream:
                stream.seek(start)
                stream.write(response.content)
            marker.touch()
            return
        except (requests.RequestException, AssertionError, KeyError):
            if attempt == 2:
                raise


def tasks(index):
    group = file.metadata.row_group(index)
    for left,right in [(0,15),(28,31),(51,54)]:
        first, last = group.column(left), group.column(right)
        start = first.dictionary_page_offset or first.data_page_offset
        end = (last.dictionary_page_offset or last.data_page_offset) + last.total_compressed_size
        yield index, start, end


with ThreadPoolExecutor(6) as pool:
    for index in range(0, 12, 2):
        list(pool.map(fetch, [task for i in (index,index+1) for task in tasks(i)]))
        for i in (index,index+1):
            table = file.read_row_group(i, columns=run.COLUMNS)
            pq.write_table(table, cache / f"{i}.parquet")
            print(i, table.num_rows, flush=True)
