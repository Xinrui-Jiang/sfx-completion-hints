#!/usr/bin/env python3
"""Download the game archive of every hero with the CommunityDragon Toolbox.
Reads the hero list. Writes the archives under SFX_CDN_DIR and prints the folder that holds them.
Set SFX_WAD_DIR to that folder before you run extract_definitions.py. Archives that are already there are skipped."""
import json, os, sys, time, logging
from multiprocessing.pool import ThreadPool
from cdtb.patcher import PatcherStorage, PatcherRelease
logging.basicConfig(level=logging.WARNING)
STORAGE = os.environ.get("SFX_CDN_DIR", "cdn")
HEROES = [l.strip() for l in open(os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))) if l.strip()]
# The game release that the paper uses. The two addresses are its file lists on the content server of the game.
RELEASE_ID = 1789149363
RELEASE = {"client_patch_url": "https://lol.secure.dyn.riotcdn.net/channels/public/releases/592A10D0AD816D95.manifest",
           "game_patch_url": "https://lol.secure.dyn.riotcdn.net/channels/public/releases/CFA83BCC222FBF5A.manifest"}

storage = PatcherStorage(STORAGE, "live")
release_dir = f"{storage.base_release_path()}/{RELEASE_ID}"
if not os.path.isfile(f"{release_dir}/release.json"):   # The toolbox reads the release from this file.
    os.makedirs(release_dir, exist_ok=True)
    with open(f"{release_dir}/release.json", "w") as fh: json.dump(RELEASE, fh)
release = PatcherRelease(storage, RELEASE_ID)
elem = release.element("game")
print("release", release.version, "game version", elem.patch_version(), flush=True)
wanted = {f"DATA/FINAL/Champions/{h}.wad.client": h for h in HEROES}
files = [f for f in elem.manif.filter_files(langs=True) if not f.link and f.name in wanted]
missing = sorted(set(HEROES) - {wanted[f.name] for f in files})
todo = [f for f in files if not elem.is_extracted_file(f)]
print("archives", len(files), "to download", len(todo), "not in the release", missing, "total GiB", round(sum(f.size for f in files) / 2**30, 2), flush=True)
bids = sorted({c.bundle.bundle_id for f in todo for c in f.chunks})
t0 = time.time()
def dl(b):
    for attempt in range(4):
        try:
            storage.download_bundle(b); return
        except Exception as e:
            print("retry", b, attempt, e, flush=True); time.sleep(3)
ThreadPool(int(os.environ.get("NPROC", "12"))).map(dl, bids, 1)
failed = []
for f in sorted(todo, key=lambda f: f.name):
    try: elem.extract_file(f)
    except Exception as e:
        failed.append(wanted[f.name]); print("failed", f.name, e, flush=True)
print(f"done in {time.time() - t0:.0f} s; archives are in {release_dir}/files/DATA/FINAL/Champions", flush=True)
if missing or failed: sys.exit(f"{len(missing)} archives are not in the release and {len(failed)} archives failed")
