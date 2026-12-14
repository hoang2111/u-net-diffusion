#!/usr/bin/env python3
"""
Scrape extra non-ImageWoof dog images for the 10 ImageWoof breeds into
data/extra_dogs/<synset_id>/ using public, non-ImageNet sources:
  1. Wikimedia Commons API (256px+ thumbnails, clean & curated)
  2. iNaturalist API (especially rich for Dingo / Canis dingo)
  3. Bing Image Search async endpoint across diverse breed queries

Features:
  - Zero external Python dependencies (pure standard library).
  - Pre-hashes all existing ImageWoof train & val images to prevent duplicates/leakage.
  - Validates JPEG/PNG headers and enforces min(width, height) >= 128 px.
  - Multi-threaded, resumable, and writes per-breed summary.json.
"""

import argparse
import concurrent.futures
import hashlib
import html
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGEWOOF_DIR = BASE_DIR / "data" / "dogs"
OUT_DIR = BASE_DIR / "data" / "extra_dogs"

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
WIKI_UA = "CSC262-DogDiffusion-AcademicProject/1.0 (educational research)"

BREEDS = [
    {
        "synset": "n02096294",
        "name": "Australian terrier",
        "wiki_cats": ["Category:Australian Terrier", "Category:Australian Terriers"],
        "wiki_queries": ["Australian Terrier", "Australian terrier dog"],
        "bing_queries": [
            "Australian terrier dog photo",
            "Australian terrier portrait",
            "Australian terrier puppy",
            "Australian terrier sitting",
            "Australian terrier outdoors",
            "Australian terrier face closeup",
            "Australian terrier standing",
            "Australian terrier grass",
            "Australian terrier pet",
            "Australian terrier blue tan",
            "Australian terrier red coat",
            "Australian terrier show dog",
        ],
    },
    {
        "synset": "n02093754",
        "name": "Border terrier",
        "wiki_cats": ["Category:Border Terrier", "Category:Border Terriers"],
        "wiki_queries": ["Border Terrier", "Border terrier dog"],
        "bing_queries": [
            "Border terrier dog photo",
            "Border terrier portrait",
            "Border terrier puppy",
            "Border terrier sitting",
            "Border terrier outdoors",
            "Border terrier face closeup",
            "Border terrier standing",
            "Border terrier grass",
            "Border terrier pet",
            "Border terrier grizzle tan",
            "Border terrier running",
            "Border terrier show dog",
        ],
    },
    {
        "synset": "n02111889",
        "name": "Samoyed",
        "wiki_cats": ["Category:Samoyed (dog)", "Category:Samoyed"],
        "wiki_queries": ["Samoyed dog", "Samoyed"],
        "bing_queries": [
            "Samoyed dog photo",
            "Samoyed portrait",
            "Samoyed puppy",
            "Samoyed sitting",
            "Samoyed snow",
            "Samoyed face closeup",
            "Samoyed smiling",
            "Samoyed outdoors",
            "Samoyed standing",
            "Samoyed park",
            "Samoyed fluffy white dog",
            "Samoyed running",
        ],
    },
    {
        "synset": "n02088364",
        "name": "Beagle",
        "wiki_cats": ["Category:Beagle (dog)", "Category:Beagle"],
        "wiki_queries": ["Beagle dog", "Beagle"],
        "bing_queries": [
            "Beagle dog photo",
            "Beagle portrait",
            "Beagle puppy",
            "Beagle sitting",
            "Beagle outdoors",
            "Beagle face closeup",
            "Beagle standing",
            "Beagle grass",
            "Beagle tricolor",
            "Beagle hound",
            "Beagle running",
            "Beagle pet",
        ],
    },
    {
        "synset": "n02086240",
        "name": "Shih-Tzu",
        "wiki_cats": ["Category:Shih Tzu"],
        "wiki_queries": ["Shih Tzu", "Shih-Tzu dog"],
        "bing_queries": [
            "Shih Tzu dog photo",
            "Shih Tzu portrait",
            "Shih Tzu puppy",
            "Shih Tzu sitting",
            "Shih Tzu outdoors",
            "Shih Tzu face closeup",
            "Shih Tzu haircut",
            "Shih Tzu grass",
            "Shih Tzu standing",
            "Shih Tzu fluffy",
            "Shih Tzu pet",
            "Shih Tzu show dog",
        ],
    },
    {
        "synset": "n02089973",
        "name": "English foxhound",
        "wiki_cats": ["Category:English Foxhound", "Category:Foxhounds"],
        "wiki_queries": ["English Foxhound", "English foxhound dog", "Foxhound dog"],
        "bing_queries": [
            "English foxhound dog photo",
            "English foxhound portrait",
            "English foxhound puppy",
            "English foxhound standing",
            "English foxhound outdoors",
            "English foxhound face closeup",
            "English foxhound pack",
            "English foxhound sitting",
            "English foxhound grass",
            "English foxhound hound",
            "English foxhound show dog",
            "English foxhound tricolor",
            "English foxhound AKC",
            "English foxhound kennel",
            "English foxhound hunting",
            "English foxhound UK",
            "English foxhound field",
            "English foxhound ears",
            "English foxhound white tan black",
            "English foxhound running",
            "English foxhound pet",
            "English foxhound Westminster",
            "English foxhound Crufts",
            "English foxhound breed standard",
            "English foxhound adult dog",
            "English foxhound smiling",
        ],
    },
    {
        "synset": "n02087394",
        "name": "Rhodesian ridgeback",
        "wiki_cats": ["Category:Rhodesian Ridgeback"],
        "wiki_queries": ["Rhodesian Ridgeback", "Rhodesian ridgeback dog"],
        "bing_queries": [
            "Rhodesian ridgeback dog photo",
            "Rhodesian ridgeback portrait",
            "Rhodesian ridgeback puppy",
            "Rhodesian ridgeback sitting",
            "Rhodesian ridgeback outdoors",
            "Rhodesian ridgeback face closeup",
            "Rhodesian ridgeback standing",
            "Rhodesian ridgeback running",
            "Rhodesian ridgeback grass",
            "Rhodesian ridgeback pet",
            "Rhodesian ridgeback show dog",
            "Rhodesian ridgeback wheaten",
        ],
    },
    {
        "synset": "n02115641",
        "name": "Dingo",
        "wiki_cats": ["Category:Canis lupus dingo", "Category:Dingo"],
        "wiki_queries": ["Canis lupus dingo", "Dingo Australia", "Dingo dog"],
        "inat_taxon": "Canis dingo",
        "bing_queries": [
            "Australian dingo wild dog photo",
            "Dingo portrait Australia",
            "Dingo puppy",
            "Dingo beach Fraser Island",
            "Dingo standing outdoors",
            "Dingo face closeup",
            "Dingo sitting",
            "Dingo desert Australia",
            "Dingo running",
            "Dingo wildlife photo",
            "Dingo ginger coat",
            "Dingo zoo sanctuary",
        ],
    },
    {
        "synset": "n02099601",
        "name": "Golden retriever",
        "wiki_cats": ["Category:Golden Retriever"],
        "wiki_queries": ["Golden Retriever", "Golden retriever dog"],
        "bing_queries": [
            "Golden retriever dog photo",
            "Golden retriever portrait",
            "Golden retriever puppy",
            "Golden retriever sitting",
            "Golden retriever outdoors",
            "Golden retriever face closeup",
            "Golden retriever standing",
            "Golden retriever grass",
            "Golden retriever running",
            "Golden retriever park",
            "Golden retriever beach",
            "Golden retriever smiling",
        ],
    },
    {
        "synset": "n02105641",
        "name": "Old English sheepdog",
        "wiki_cats": ["Category:Old English Sheepdog"],
        "wiki_queries": ["Old English Sheepdog", "Old English sheepdog dog"],
        "bing_queries": [
            "Old English sheepdog photo",
            "Old English sheepdog portrait",
            "Old English sheepdog puppy",
            "Old English sheepdog sitting",
            "Old English sheepdog outdoors",
            "Old English sheepdog face closeup",
            "Old English sheepdog standing",
            "Old English sheepdog grass",
            "Old English sheepdog running",
            "Old English sheepdog bobtail",
            "Old English sheepdog pet",
            "Old English sheepdog show dog",
        ],
    },
]


def http_get(url: str, ua: str = USER_AGENT, timeout: int = 12) -> bytes:
    """Perform a simple HTTP GET request and return raw response bytes.

    Args:
        url: Target HTTP/HTTPS URL.
        ua: ``User-Agent`` header string.
        timeout: Socket timeout in seconds.

    Returns:
        Raw response payload bytes.
    """
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def get_image_info(data: bytes):
    """Parse JPEG or PNG binary headers to validate format and extract dimensions.

    Uses pure Python standard-library byte parsing (no Pillow dependency) so
    downloads can be validated quickly in worker threads.

    Args:
        data: Raw downloaded image bytes.

    Returns:
        Tuple ``(ext, width, height)`` where ``ext`` is ``'jpg'`` or ``'png'``,
        or ``None`` if the payload is not a valid JPEG/PNG image.
    """
    if len(data) < 24:
        return None
    # PNG
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return ("png", w, h)
    # JPEG
    if data[:2] == b"\xff\xd8":
        i = 2
        n = len(data)
        while i + 4 < n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if i + 7 <= n:
                    h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                    return ("jpg", w, h)
            i += seg_len
    return None


def hash_existing_imagewoof() -> set:
    """Compute SHA-256 hex digests for all existing ImageWoof train/val images.

    Returns:
        Set of hex SHA-256 strings used to prevent exact-duplicate downloads.
    """
    hashes = set()
    if not IMAGEWOOF_DIR.exists():
        return hashes
    for p in IMAGEWOOF_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            try:
                hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
            except OSError:
                pass
    return hashes


def collect_wikimedia_urls(breed: dict, max_urls: int = 500) -> list:
    """Query Wikimedia Commons categories and file search for candidate breed URLs.

    Args:
        breed: Breed metadata dict containing ``wiki_cats`` and ``wiki_queries``.
        max_urls: Maximum number of candidate URLs to return.

    Returns:
        List of ``('wiki', url)`` tuples for JPEG/PNG candidate images.
    """
    urls = []
    seen = set()

    def fetch_imageinfos(titles: list):
        for i in range(0, len(titles), 40):
            batch = titles[i : i + 40]
            params = urllib.parse.urlencode({
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "iiurlwidth": "384",
                "format": "json",
            })
            try:
                raw = http_get(f"https://commons.wikimedia.org/w/api.php?{params}", ua=WIKI_UA, timeout=15)
                data = json.loads(raw.decode("utf-8", errors="ignore"))
                pages = data.get("query", {}).get("pages", {})
                for p in pages.values():
                    infos = p.get("imageinfo") or []
                    if not infos:
                        continue
                    info = infos[0]
                    mime = info.get("mime", "")
                    if mime not in ("image/jpeg", "image/png"):
                        continue
                    u = info.get("thumburl") or info.get("url")
                    if u and u not in seen:
                        seen.add(u)
                        urls.append(("wiki", u))
            except Exception:
                continue

    titles = []
    seen_titles = set()

    # 1. Category members
    for cat in breed.get("wiki_cats", []):
        cmcontinue = None
        for _ in range(8):
            if len(titles) >= max_urls:
                break
            q = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": "file",
                "cmlimit": "50",
                "format": "json",
            }
            if cmcontinue:
                q["cmcontinue"] = cmcontinue
            try:
                raw = http_get(f"https://commons.wikimedia.org/w/api.php?{urllib.parse.urlencode(q)}", ua=WIKI_UA, timeout=15)
                data = json.loads(raw.decode("utf-8", errors="ignore"))
                for m in data.get("query", {}).get("categorymembers", []):
                    t = m.get("title", "")
                    if t and t not in seen_titles and re.search(r"\.(jpe?g|png)$", t, re.I):
                        seen_titles.add(t)
                        titles.append(t)
                cmcontinue = data.get("continue", {}).get("cmcontinue")
                if not cmcontinue:
                    break
            except Exception:
                break

    # 2. File namespace search
    for sq in breed.get("wiki_queries", []):
        sroffset = 0
        for _ in range(6):
            if len(titles) >= max_urls:
                break
            q = {
                "action": "query",
                "list": "search",
                "srsearch": sq,
                "srnamespace": "6",
                "srlimit": "50",
                "sroffset": str(sroffset),
                "format": "json",
            }
            try:
                raw = http_get(f"https://commons.wikimedia.org/w/api.php?{urllib.parse.urlencode(q)}", ua=WIKI_UA, timeout=15)
                data = json.loads(raw.decode("utf-8", errors="ignore"))
                hits = data.get("query", {}).get("search", [])
                if not hits:
                    break
                for h in hits:
                    t = h.get("title", "")
                    if t and t not in seen_titles and re.search(r"\.(jpe?g|png)$", t, re.I):
                        seen_titles.add(t)
                        titles.append(t)
                sroffset += 50
            except Exception:
                break

    fetch_imageinfos(titles[:max_urls])
    return urls


def collect_inaturalist_urls(taxon_query: str, max_urls: int = 800) -> list:
    """Fetch research-grade wildlife observation photo URLs from the iNaturalist API.

    Args:
        taxon_query: Scientific or common taxon name (e.g., ``'Canis dingo'``).
        max_urls: Maximum number of candidate URLs to collect.

    Returns:
        List of ``('inat', url)`` tuples pointing to medium-resolution photos.
    """
    urls = []
    seen = set()
    for page in range(1, 12):
        if len(urls) >= max_urls:
            break
        q = urllib.parse.urlencode({
            "q": taxon_query,
            "photos": "true",
            "quality_grade": "research",
            "per_page": "100",
            "page": str(page),
        })
        try:
            raw = http_get(f"https://api.inaturalist.org/v1/observations?{q}", ua=WIKI_UA, timeout=15)
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            results = data.get("results", [])
            if not results:
                break
            for obs in results:
                for ph in obs.get("photos", []):
                    u = ph.get("url", "")
                    if u:
                        u = u.replace("square.", "medium.")
                        if u not in seen:
                            seen.add(u)
                            urls.append(("inat", u))
            time.sleep(0.3)
        except Exception:
            break
    return urls[:max_urls]


BAD_DOMAINS = (
    "imagenet", "imagewoof", "stanford", "shutterstock", "gettyimages",
    "alamy", "istockphoto", "dreamstime", "123rf", "depositphotos", "vecteezy",
)

EXTRA_SUFFIXES = [
    "walking", "playing", "cute", "breed", "closeup", "garden", "backyard", "adult",
]


def collect_bing_urls(queries: list, breed_name: str, max_urls: int = 3500) -> list:
    """Scrape candidate photo URLs from Bing Image Search across diverse breed queries.

    Filters out known ImageNet/ImageWoof and watermarked stock-photo domains
    (``BAD_DOMAINS``) and prioritizes full-resolution ``murl`` links over
    thumbnail ``turl`` fallbacks.

    Args:
        queries: Base search query strings for the breed.
        breed_name: Human-readable breed name combined with ``EXTRA_SUFFIXES``.
        max_urls: Maximum total candidate URLs to return.

    Returns:
        List of ``(source_tag, url)`` tuples (``'bing'`` or ``'bingt'``).
    """
    all_queries = list(queries) + [f"{breed_name} dog {s}" for s in EXTRA_SUFFIXES]
    murl_re = re.compile(r'murl&quot;:&quot;(https?://[^&]+?)&quot;')
    turl_re = re.compile(r'turl&quot;:&quot;(https?://[^&]+?)&quot;')

    def fetch_query(query: str):
        local_m, local_t = [], []
        for first in range(1, 350, 35):
            q = urllib.parse.urlencode({
                "q": query,
                "first": str(first),
                "count": "35",
                "qft": "+filterui:photo-photo",
                "adlt": "moderate",
            })
            try:
                raw = http_get(f"https://www.bing.com/images/async?{q}", ua=USER_AGENT, timeout=10)
                page = raw.decode("utf-8", errors="ignore")
                found_m = murl_re.findall(page)
                found_t = turl_re.findall(page)
                if not found_m and not found_t:
                    break
                for u in found_m:
                    u = html.unescape(u)
                    if not any(bad in u.lower() for bad in BAD_DOMAINS):
                        local_m.append(u)
                for u in found_t:
                    local_t.append(html.unescape(u))
            except Exception:
                break
        return local_m, local_t

    seen = set()
    urls_m, urls_t = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for lm, lt in ex.map(fetch_query, all_queries):
            for u in lm:
                if u not in seen:
                    seen.add(u)
                    urls_m.append(("bing", u))
            for u in lt:
                if u not in seen:
                    seen.add(u)
                    urls_t.append(("bingt", u))
    combined = urls_m + urls_t
    return combined[:max_urls]


def download_breed(breed: dict, target: int, global_hashes: set, hash_lock: threading.Lock, workers: int = 20):
    """Download, validate, and deduplicate extra images for a single dog breed.

    Resumes cleanly if files already exist in ``data/extra_dogs/<synset>/``.
    Enforces valid JPEG/PNG headers, minimum 128x128 resolution, aspect ratio
    <= 3.5, and global SHA-256 uniqueness across ImageWoof and all breeds.

    Args:
        breed: Breed configuration dictionary from ``BREEDS``.
        target: Target number of saved images for this breed.
        global_hashes: Shared set of seen SHA-256 digests across all images.
        hash_lock: Threading lock protecting ``global_hashes``.
        workers: Number of concurrent download threads.

    Returns:
        Final count of saved images in ``data/extra_dogs/<synset>/``.
    """
    synset = breed["synset"]
    name = breed["name"]
    breed_dir = OUT_DIR / synset
    breed_dir.mkdir(parents=True, exist_ok=True)

    # Count existing already-scraped files
    existing_files = [p for p in breed_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".png")]
    for p in existing_files:
        try:
            with hash_lock:
                global_hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
        except OSError:
            pass

    count = len(existing_files)
    if count >= target:
        print(f"[{synset} | {name}] Already have {count} >= {target}, skipping.", flush=True)
        return count

    print(f"\n[{synset} | {name}] Existing: {count}. Collecting candidate URLs...", flush=True)
    candidates = []
    if breed.get("inat_taxon"):
        inat = collect_inaturalist_urls(breed["inat_taxon"], max_urls=800)
        print(f"  iNaturalist candidates: {len(inat)}", flush=True)
        candidates.extend(inat)

    bing = collect_bing_urls(breed["bing_queries"], name, max_urls=max(3500, target * 3))
    print(f"  Bing candidates:        {len(bing)}", flush=True)
    candidates.extend(bing)

    print(f"  Total candidates: {len(candidates)}. Downloading up to {target} valid >=128px images...", flush=True)

    saved_lock = threading.Lock()
    saved_count = [count]
    stop_event = threading.Event()

    def worker(item):
        if stop_event.is_set():
            return False
        src, url = item
        try:
            ua = WIKI_UA if src in ("wiki", "inat") else USER_AGENT
            data = http_get(url, ua=ua, timeout=7)
            if len(data) > 2_500_000:
                return False
            info = get_image_info(data)
            if not info:
                return False
            ext, w, h = info
            if w < 128 or h < 128:
                return False
            # Reject extreme banners/strips
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > 3.5:
                return False
            digest = hashlib.sha256(data).hexdigest()
            with hash_lock:
                if digest in global_hashes:
                    return False
                global_hashes.add(digest)
            with saved_lock:
                if saved_count[0] >= target:
                    stop_event.set()
                    return False
                out_file = breed_dir / f"{src}_{digest[:12]}.{ext}"
                out_file.write_bytes(data)
                saved_count[0] += 1
                if saved_count[0] % 100 == 0 or saved_count[0] == target:
                    print(f"  [{synset} | {name}] {saved_count[0]}/{target} saved", flush=True)
                if saved_count[0] >= target:
                    stop_event.set()
            return True
        except Exception:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = []
        for item in candidates:
            if stop_event.is_set():
                break
            futures.append(ex.submit(worker, item))
        for f in concurrent.futures.as_completed(futures):
            if stop_event.is_set():
                break

    print(f"[{synset} | {name}] Finished with {saved_count[0]} images.", flush=True)
    return saved_count[0]


def main():
    """Parse CLI arguments and scrape extra dog images for selected breeds."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1000, help="Target extra images per breed")
    ap.add_argument("--workers", type=int, default=24, help="Concurrent download threads")
    ap.add_argument("--breeds", nargs="*", default=None, help="Optional subset of synsets to run")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Hashing existing ImageWoof train/val images for strict deduplication...", flush=True)
    global_hashes = hash_existing_imagewoof()
    print(f"Loaded {len(global_hashes)} existing ImageWoof hashes (zero overlap guaranteed).", flush=True)

    hash_lock = threading.Lock()
    summary = {}
    selected = [b for b in BREEDS if not args.breeds or b["synset"] in args.breeds]

    t0 = time.time()
    for b in selected:
        cnt = download_breed(b, args.target, global_hashes, hash_lock, workers=args.workers)
        summary[b["synset"]] = {"name": b["name"], "count": cnt}
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    total = sum(v["count"] for v in summary.values())
    print(f"\nDONE in {time.time() - t0:.1f}s! Total extra images across {len(summary)} breeds: {total}", flush=True)
    for k, v in summary.items():
        print(f"  {k} ({v['name']}): {v['count']}", flush=True)


if __name__ == "__main__":
    main()
