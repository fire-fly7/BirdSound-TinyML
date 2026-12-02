"""Read only initial tar headers to plan selective, pinned BirdSet acquisition."""
import concurrent.futures
import json
from pathlib import Path
import tarfile
import requests
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/"src/row_dataset/BirdSet_SSW_train_v1"


def main():
    inventory=json.loads((RAW/"source_inventory.json").read_text(encoding="utf-8"))
    lookup={Path(r["filepath"]).name:i for i,r in enumerate(pq.read_table(RAW/"SSW_metadata_train.parquet").to_pylist())}
    shards=[f for f in inventory["files"] if "/SSW_train_shard_" in f["path"]]
    def probe(file):
        url=f"https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/{inventory['revision']}/{file['path']}"
        try:
            with requests.get(url,headers={"Range":"bytes=0-262143"},stream=True,timeout=(15,45)) as response:
                if response.status_code not in (200,206):return dict(path=file["path"],error=f"HTTP {response.status_code}")
                with tarfile.open(fileobj=response.raw,mode="r|gz") as archive:
                    for item in archive:
                        name=Path(item.name).name
                        if name in lookup:
                            return dict(path=file["path"],size=file["size"],first_member=name,first_metadata_index=lookup[name])
                        if item.offset>5000000:break
        except Exception as exc:
            return dict(path=file["path"],error=type(exc).__name__)
        return dict(path=file["path"],error="no known initial member")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(probe,shards))
    (RAW/"shard_probe.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results))


if __name__=="__main__":main()
