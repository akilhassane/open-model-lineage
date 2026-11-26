"""Crawl the full public model listing of the Hugging Face Hub.

One JSON line per model: id, author, createdAt, lastModified, downloads (30 days),
downloadsAllTime, likes, pipeline_tag, library_name, gated, tags.
Resumable: the next-page cursor is saved after every page.
Usage: python 01_crawl_hub.py <outdir>
"""
import gzip, json, os, sys, time
import requests

OUT = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs(OUT, exist_ok=True)
CUR = os.path.join(OUT, "cursor.txt")
FIELDS = ["author", "createdAt", "lastModified", "downloads", "downloadsAllTime",
          "likes", "pipeline_tag", "library_name", "gated", "tags"]
BASE = "https://huggingface.co/api/models?limit=1000&" + "&".join(f"expand[]={f}" for f in FIELDS)

s = requests.Session()
s.headers["User-Agent"] = "hub-lineage-census/1.0 (research crawler)"
url = open(CUR).read().strip() if os.path.exists(CUR) else BASE
part = len([f for f in os.listdir(OUT) if f.startswith("models_")])
n_total = 0
while url:
    for attempt in range(12):
        try:
            r = s.get(url, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(300, 10 * (attempt + 1))); continue
            r.raise_for_status(); break
        except requests.RequestException:
            time.sleep(min(300, 10 * (attempt + 1)))
    else:
        print("giving up at", url, flush=True); sys.exit(1)
    rows = r.json()
    with gzip.open(os.path.join(OUT, f"models_{part:05d}.jsonl.gz"), "wt", encoding="utf-8") as f:
        for m in rows:
            m.pop("_id", None)
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    part += 1; n_total += len(rows)
    nxt = r.links.get("next", {}).get("url")
    for _ in range(30):  # the file can be briefly locked by a scanner on Windows
        try:
            with open(CUR, "w") as f:
                f.write(nxt or "")
            break
        except PermissionError:
            time.sleep(1)
    if part % 20 == 0:
        print(time.strftime("%H:%M:%S"), "pages", part, "models this run", n_total, flush=True)
    url = nxt
print("DONE", part, "pages", flush=True)
open(os.path.join(OUT, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
