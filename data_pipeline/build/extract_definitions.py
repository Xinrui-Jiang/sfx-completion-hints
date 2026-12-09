#!/usr/bin/env python3
"""Extract the game definition files of every hero and convert them to JSON.
Reads one game archive per hero from SFX_WAD_DIR, the name hash lists from SFX_HASHES_DIR and the hero list.
Writes ROOT/bins/<Hero>/ with one JSON file per definition file and an index.json, plus ROOT/bins/_summary.json.
Usage: python extract_definitions.py [Hero ...]"""
import os, sys, io, json, time, re, hashlib, traceback, collections
from multiprocessing import Pool
HASHES_DIR = os.environ.get("SFX_HASHES_DIR", "hashes")
os.environ["CDTB_HASHES_DIR"] = HASHES_DIR
from cdtb.hashes import HashFile
from cdtb.wad import Wad
from cdtb.binfile import BinFile
from cdtb.storage import PatchVersion
from cdtb.tools import json_dump

ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
WAD_DIR = os.environ.get("SFX_WAD_DIR", "game_archives")
HERO_LIST = os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))
OUT = f"{ROOT}/bins"
HEROES = [l.strip() for l in open(HERO_LIST) if l.strip()]
BTYPE = PatchVersion(os.environ.get("SFX_GAME_VERSION", "16.18")).as_int()   # The game version selects the format of the definition files.
HASHES = None

def safe_name(path):
    base = os.path.basename(path)
    if len(base) > 120:
        base = base[:110] + "__" + hashlib.md5(path.encode()).hexdigest()[:8]
    return base

def do_hero(hero):
    t0 = time.time()
    wp = f"{WAD_DIR}/{hero}.wad.client"
    rec = {"hero": hero, "wad": wp, "ok": False, "bins": [], "n_bin_total": 0, "n_unhashed_bin_like": 0, "errors": []}
    if not os.path.isfile(wp):
        rec["errors"].append("wad missing"); return rec
    try:
        wad = Wad(wp, hashes=HASHES)
    except Exception as e:
        rec["errors"].append(f"wad parse: {e!r}"); return rec
    odir = f"{OUT}/{hero}"; os.makedirs(odir, exist_ok=True)
    keep = [wf for wf in wad.files if wf.path and wf.path.startswith("data/characters/") and wf.path.endswith(".bin")]
    rec["n_bin_total"] = len(keep)
    rec["n_unhashed"] = sum(1 for wf in wad.files if not wf.path)
    types_all = collections.Counter()
    with open(wp, "rb") as fwad:
        for wf in keep:
            ent = {"path": wf.path, "json": None, "size": wf.size, "n_entries": 0, "types": {}, "error": None}
            try:
                data = wad.read_file_data(fwad, wf)
                if data is None: raise RuntimeError("read_file_data returned None")
                bf = BinFile(io.BytesIO(data), btype_version=BTYPE)
                ser = bf.to_serializable()
                rel = os.path.dirname(wf.path)[len("data/characters/"):]  # Folder below data/characters, for example maokai/skins.
                subdir = f"{odir}/{rel}"; os.makedirs(subdir, exist_ok=True)
                jf = f"{subdir}/{safe_name(wf.path)}.json"
                with open(jf, "w") as fh: json.dump(ser, fh, ensure_ascii=False, default=str)
                tc = collections.Counter(v.get("__type", "?") for k, v in ser.items() if isinstance(v, dict) and not k.startswith("__"))
                ent.update(json=os.path.relpath(jf, odir), n_entries=sum(tc.values()), types=dict(tc))
                types_all.update(tc)
            except Exception as e:
                ent["error"] = f"{e!r}"; rec["errors"].append(f"{wf.path}: {e!r}")
            rec["bins"].append(ent)
    rec["types_total"] = dict(types_all)
    rec["ok"] = len(rec["bins"]) > 0 and all(b["error"] is None for b in rec["bins"])
    rec["n_ok"] = sum(1 for b in rec["bins"] if b["error"] is None)
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(f"{odir}/index.json", "w"), ensure_ascii=False, indent=1)
    return {k: v for k, v in rec.items() if k != "bins"}

def warm_up(heroes):
    """Parse one definition file before the worker processes start. The workers then share the loaded hash tables."""
    for hero in heroes:
        wp = f"{WAD_DIR}/{hero}.wad.client"
        if not os.path.isfile(wp): continue
        wad = Wad(wp, hashes=HASHES)
        for wf in wad.files:
            if wf.path and wf.path.startswith("data/characters/") and wf.path.endswith(".bin"):
                with open(wp, "rb") as fwad: data = wad.read_file_data(fwad, wf)
                json.dumps(BinFile(io.BytesIO(data), btype_version=BTYPE).to_serializable(), default=str); return

if __name__ == "__main__":
    heroes = sys.argv[1:] or HEROES
    print("loading hashes.game.txt ...", flush=True); t0 = time.time()
    HASHES = HashFile(f"{HASHES_DIR}/hashes.game.txt").load()
    print(f"{len(HASHES)} hashes {time.time()-t0:.0f}s", flush=True)
    warm_up(heroes)
    res = []
    with Pool(int(os.environ.get("NPROC", "12"))) as pool:
        for i, r in enumerate(pool.imap_unordered(do_hero, heroes), 1):
            res.append(r); print(f"  {i}/{len(heroes)} {r['hero']} ok={r['ok']} bins={r.get('n_ok')}/{r['n_bin_total']} unhashed_files={r.get('n_unhashed')} {r.get('seconds')}s err={r['errors'][:2]}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    summ = {"n_heroes": len(heroes), "n_ok": sum(1 for r in res if r["ok"]), "failed": [r for r in res if not r["ok"]],
            "n_bins": sum(r.get("n_ok", 0) for r in res), "n_bin_errors": sum(len(r["errors"]) for r in res),
            "heroes": sorted(res, key=lambda r: r["hero"]), "seconds": round(time.time() - t0)}
    if len(heroes) == len(HEROES):
        json.dump(summ, open(f"{OUT}/_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "heroes"}, ensure_ascii=False)[:3000], flush=True)
    sys.exit(0 if summ["n_ok"] == len(heroes) else 1)
