#!/usr/bin/env python3
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

BASE = "https://jpsearch.go.jp/api/item/scroll/jps-cross"
RAW_PATH = "gyokuyoshu_raw.jsonl"
OUT_PATH = "gyokuyoshu.json"
TAG_RE = re.compile(r"^\s*［([^］]+)］\s*(.+?)\s*$")


def parse_tagged(values):
    result = {}
    for v in values or []:
        m = TAG_RE.match(v)
        if m:
            result.setdefault(m.group(1), []).append(m.group(2))
        else:
            result.setdefault("_other", []).append(v.strip())
    return result


def fetch_raw():
    params = {"f-db": "nij04", "keyword": "玉葉和歌集"}
    count = 0
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        while True:
            url = f"{BASE}?{urllib.parse.urlencode(params)}"
            with urllib.request.urlopen(url, timeout=30) as res:
                data = json.loads(res.read().decode("utf-8"))
            for item in data.get("list", []):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1
            scroll_id = data.get("scrollId")
            if not scroll_id:
                break
            params = {"scrollId": scroll_id}
            time.sleep(1)
    print(f"raw fetched: {count}")


def normalize():
    poems = []
    with open(RAW_PATH, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            fes = (
                item.get("nij04-NihuRoot", {})
                .get("nihuDC", {})
                .get("FesData", {})
            )
            subj = parse_tagged(fes.get("Subject-s"))
            if "玉葉和歌集" not in subj.get("書名", []):
                continue

            title = parse_tagged(fes.get("Title-s"))
            creator = parse_tagged(fes.get("Creator-s"))
            desc = parse_tagged(fes.get("Description-s"))
            rel = parse_tagged(fes.get("Relation-s"))

            waka_raw = " ".join(title.get("和歌原表記", []))
            num_raw = (rel.get("歌番号") or [""])[0]
            m = re.match(r"(\d+)", num_raw)
            num_int = int(m.group(1)) if m else None

            extra_desc = {k: v for k, v in desc.items() if k != "詞書原表記"}

            poems.append({
                "id": item.get("id"),
                "number": num_int,
                "number_raw": num_raw,
                "volume": (subj.get("巻名") or [""])[0],
                "category": (subj.get("部立") or [""])[0],
                "author": " / ".join(creator.get("和歌作者原表記", [])),
                "kotobagaki": "\n".join(desc.get("詞書原表記", [])),
                "waka_raw": waka_raw,
                "waka_display": waka_raw.replace("／", " "),
                "notes": extra_desc or None,
                "source_url": f"https://jpsearch.go.jp/item/{item.get('id')}",
            })

    poems.sort(key=lambda x: (x["number"] is None, x["number"] or 0, x["number_raw"]))

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(poems, f, ensure_ascii=False, indent=2)

    nums = [p["number"] for p in poems if p["number"] is not None]
    dups = [n for n, c in Counter(nums).items() if c > 1]
    missing = sorted(set(range(1, max(nums) + 1)) - set(nums)) if nums else []

    print(f"filtered (玉葉和歌集): {len(poems)}")
    print(f"number range: {min(nums) if nums else None} .. {max(nums) if nums else None}")
    print(f"duplicates: {len(dups)} {dups[:10]}")
    print(f"missing: {len(missing)} {missing[:10]}")
    print("categories:", dict(Counter(p["category"] for p in poems)))


if __name__ == "__main__":
    fetch_raw()
    normalize()
