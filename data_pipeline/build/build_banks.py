#!/usr/bin/env python3
"""Turn the sound-effect banks of every character into one JSON file per skin.
The script takes the bank files out of the game archive, reads the event structure of each bank with wwiser,
and renders every playable event to a wav file with wwiser and vgmstream.
Reads the game archives, the name hash lists, the definition files in ROOT/bins and the hero list.
Writes ROOT/banks/<Hero>/<char>__<skin>.json, the wav files in ROOT/wav/<Hero>/<char>__<skin>/ and ROOT/banks/_summary.json.
Usage: python build_banks.py [Hero ...]
Set WWISER to the path of wwiser.pyz and VGMSTREAM to the path of vgmstream-cli. Run extract_definitions.py first."""
import os, re, sys, json, glob, struct, subprocess, time, collections, shutil
from math import gcd
from multiprocessing import Pool
import soundfile as sf
from scipy.signal import resample_poly
HASHES_DIR = os.environ.get("SFX_HASHES_DIR", "hashes")
os.environ["CDTB_HASHES_DIR"] = HASHES_DIR
from cdtb.hashes import HashFile  # noqa: E402
from cdtb.wad import Wad  # noqa: E402
from xxhash import xxh64_intdigest  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wwdump import events_from_dump, fnv1_32  # noqa: E402

ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
WAD_DIR = os.environ.get("SFX_WAD_DIR", "game_archives")
HERO_LIST = os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))
WWISER = os.environ.get("WWISER", "wwiser.pyz")
VGM = os.environ.get("VGMSTREAM", "vgmstream-cli")
BINS, BANKS, WAVS, WORK = f"{ROOT}/bins", f"{ROOT}/banks", f"{ROOT}/wav", f"{ROOT}/_work"
SFX = "assets/sounds/wwise2016/sfx"
SR = 44100
HASHES = None


def candidate_paths(chars):
    """List the bank paths that the naming rule of the game allows for the given character folders. It resolves archive entries whose names are not in the hash list."""
    out = []
    for c in chars:
        for n in range(200):
            sk = "base" if n == 0 else f"skin{n:02d}"
            for stem in (f"{c}_{sk}_sfx", f"{c}_{sk}_sfx_outofgame"):
                for suf in ("_events.bnk", "_audio.bnk", "_audio.wpk"):
                    out.append(f"{SFX}/characters/{c}/skins/{sk}/{stem}{suf}")
    return out


def extract_banks(hero):
    """Copy the sound-effect bank files of one character from its archive to the work folder. Return that folder."""
    dst = f"{WORK}/{hero}/files"
    wad_path = f"{WAD_DIR}/{hero}.wad.client"
    wad = Wad(wad_path, hashes=HASHES)
    chars = {hero.lower()}
    idx = f"{BINS}/{hero}/index.json"
    if os.path.isfile(idx):
        for b in json.load(open(idx))["bins"]:
            m = re.match(r"data/characters/([^/]+)/", b["path"])
            if m: chars.add(m.group(1).lower())
    unnamed = {wf.path_hash: wf for wf in wad.files if not wf.path}
    if unnamed:
        for cp in candidate_paths(sorted(chars)):
            h = xxh64_intdigest(cp)
            if h in unnamed: unnamed[h].path = cp
    with open(wad_path, "rb") as fwad:
        for wf in wad.files:
            p = (wf.path or "").lower()
            if not (p.startswith("assets/sounds/") and "/sfx/" in p and p.endswith((".bnk", ".wpk"))): continue
            data = wad.read_file_data(fwad, wf)
            if data is None: continue
            op = f"{dst}/{wf.path}"; os.makedirs(os.path.dirname(op), exist_ok=True)
            with open(op, "wb") as fo: fo.write(data)
    return dst


def unpack_wpk(wpk, outdir):
    """Write the audio streams of one .wpk package as separate files."""
    b = open(wpk, "rb").read()
    magic, _, cnt = struct.unpack_from("<4sII", b, 0)
    assert magic == b"r3d2", wpk
    for o in struct.unpack_from(f"<{cnt}I", b, 12):
        if o == 0: continue
        off, size, nlen = struct.unpack_from("<III", b, o)
        name = b[o + 12:o + 12 + nlen * 2].decode("utf-16le")
        with open(f"{outdir}/{name}", "wb") as fo: fo.write(b[off:off + size])


def name_table(hero):
    """Map event ids to event names. The names come from the definition files of the character."""
    names = {}
    for f in glob.glob(f"{BINS}/{hero}/**/*.json", recursive=True):
        if f.endswith("index.json"): continue
        with open(f) as fh: txt = fh.read()
        for n in set(re.findall(r'"((?:Play|Stop|Pause|Resume|Mute|UnMute|SetSwitch|SetState)_[A-Za-z0-9_\-]+)"', txt)):
            names.setdefault(fnv1_32(n), n)
    return names


def txtp_event_id(path):
    with open(path, errors="replace") as fh:
        for ln in fh:
            m = re.search(r"#\s+CAkEvent\[\d+\]\s+(\d+)", ln)
            if m: return int(m.group(1))
    return None


def safe(s): return re.sub(r"[^A-Za-z0-9_\-\.]+", "_", s)


def render(tp, out_wav):
    """Render one playlist file to a 44.1 kHz wav file. Return its duration in seconds."""
    pr = subprocess.run([VGM, "-o", out_wav, os.path.basename(tp)], cwd=os.path.dirname(tp), capture_output=True, text=True, timeout=300)
    if pr.returncode != 0: raise RuntimeError((pr.stdout + pr.stderr).strip()[-200:])
    x, sr = sf.read(out_wav, dtype="float32", always_2d=True)
    if sr != SR:
        g = gcd(SR, sr); x = resample_poly(x, SR // g, sr // g, axis=0).astype("float32"); sf.write(out_wav, x, SR, subtype="PCM_16")
    return round(len(x) / SR, 6)


def do_bank(args):
    hero, files, ev_bnk, names = args
    rel = os.path.relpath(ev_bnk, f"{files}/{SFX}")
    m = re.match(r"characters/([^/]+)/skins/([^/]+)/([^/]+)_events\.bnk$", rel)
    if not m: return {"hero": hero, "bank": rel, "error": "unexpected path"}
    char, skin, stem = m.groups(); key = f"{char}__{skin}"
    wd = f"{WORK}/{hero}/{key}"; shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(f"{wd}/txtp", exist_ok=True); os.makedirs(f"{wd}/wem", exist_ok=True); os.symlink("../wem", f"{wd}/txtp/wem")
    try:
        # event structure of this bank
        subprocess.run([sys.executable, WWISER, "-d", "txt", "-dn", f"{wd}/dump", ev_bnk], cwd=wd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        evs = events_from_dump(f"{wd}/dump.txt")
        # the bank, its audio, and the base bank of the same character, which skin events can refer to
        dirs = [os.path.dirname(ev_bnk)]
        if skin != "base": dirs.append(f"{files}/{SFX}/characters/{char}/skins/base")
        for d in dirs:
            for b in glob.glob(f"{d}/*.bnk"):
                if not os.path.exists(f"{wd}/{os.path.basename(b)}"): os.symlink(os.path.abspath(b), f"{wd}/{os.path.basename(b)}")
            for w in glob.glob(f"{d}/*.wpk"): unpack_wpk(w, f"{wd}/wem")
        with open(f"{wd}/wwnames.txt", "w") as fh:
            for n in names.values(): fh.write(n + "\n")
        subprocess.run([sys.executable, WWISER, "-g", "-gd", "-go", "txtp"] + sorted(os.path.basename(b) for b in glob.glob(f"{wd}/*.bnk")), cwd=wd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    except Exception as e:
        return {"hero": hero, "bank": rel, "error": f"wwiser: {e!r}"}
    by_id = collections.defaultdict(list)
    for tp in sorted(glob.glob(f"{wd}/txtp/*.txtp")):
        eid = txtp_event_id(tp)
        if eid is not None: by_id[eid].append(tp)
    odir = os.path.abspath(f"{WAVS}/{hero}/{key}"); os.makedirs(odir, exist_ok=True)
    for eid, ev in evs.items():
        nm = names.get(eid); ev["name"] = nm
        ev.update(wav=None, duration_sec=None, event_name_render=nm, branches=[], wav_shared_from=None)
        tps = by_id.get(eid, []) if ev["has_play"] else []
        # the playlist without a switch branch in its name comes first and gives the main wav file
        tps.sort(key=lambda p: ("[" in os.path.basename(p) or "{s}" in os.path.basename(p), os.path.basename(p)))
        base = safe(nm) if nm else str(eid)
        for i, tp in enumerate(tps):
            stem_tp = re.sub(r"\s*\{[a-z]+\}", "", os.path.basename(tp)[:-5])
            tag = stem_tp[len(nm):].strip("_ ") if nm and stem_tp.lower().startswith(nm.lower()) else (stem_tp if i else "")
            out_wav = f"{odir}/{base}.wav" if i == 0 and ev["wav"] is None else f"{odir}/{base}__{safe(tag) or i}.wav"
            try: dur = render(tp, out_wav)
            except Exception:
                if os.path.isfile(out_wav): os.remove(out_wav)
                continue
            if ev["wav"] is None: ev.update(wav=out_wav, duration_sec=dur)
            else: ev["branches"].append({"wav": out_wav, "duration_sec": dur, "switch_tag": tag, "txtp": os.path.basename(tp)})
    # an event that plays exactly the same sources as a rendered event shares its wav file
    by_src = {}
    for eid, ev in evs.items():
        if ev["has_play"] and ev["wav"]: by_src.setdefault(tuple(sorted(ev["leaf_sources"])), eid)
    for eid, ev in evs.items():
        if ev["has_play"] and not ev["wav"] and ev["leaf_sources"]:
            src = by_src.get(tuple(sorted(ev["leaf_sources"])))
            if src is not None and src != eid:
                ev.update(wav=evs[src]["wav"], duration_sec=evs[src]["duration_sec"], branches=evs[src]["branches"], wav_shared_from=src)
    audio_bnk = ev_bnk.replace("_events.bnk", "_audio.bnk")
    rec = {"hero": hero, "char": char, "skin": skin, "bank_stem": stem, "events_bnk": rel, "audio_bnk": os.path.relpath(audio_bnk, f"{files}/{SFX}") if os.path.isfile(audio_bnk) else None,
           "n_events": len(evs), "n_play_events": sum(1 for e in evs.values() if e["has_play"]), "n_play_with_wav": sum(1 for e in evs.values() if e["has_play"] and e["wav"]),
           "events": {str(k): v for k, v in evs.items()}}
    os.makedirs(f"{BANKS}/{hero}", exist_ok=True)
    json.dump(rec, open(f"{BANKS}/{hero}/{key}.json", "w"), ensure_ascii=False)
    shutil.rmtree(wd, ignore_errors=True)
    return {"hero": hero, "key": key, "n_events": rec["n_events"], "n_play": rec["n_play_events"], "n_play_with_wav": rec["n_play_with_wav"]}


if __name__ == "__main__":
    all_heroes = [l.strip() for l in open(HERO_LIST) if l.strip()]
    heroes = sys.argv[1:] or all_heroes
    print("loading hashes.game.txt ...", flush=True)
    HASHES = HashFile(f"{HASHES_DIR}/hashes.game.txt").load()
    t0 = time.time(); jobs = []
    for h in heroes:
        files = extract_banks(h); names = name_table(h)
        for b in sorted(glob.glob(f"{files}/{SFX}/characters/*/skins/*/*_sfx_events.bnk")): jobs.append((h, files, b, names))
    print("banks", len(jobs), flush=True)
    res = []
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for i, r in enumerate(pool.imap_unordered(do_bank, jobs), 1):
            res.append(r)
            if i % 100 == 0: print(f"  {i}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    done = [r for r in res if "error" not in r]
    summ = {"n_banks": len(jobs), "n_done": len(done), "not_done": [r for r in res if "error" in r], "n_events": sum(r["n_events"] for r in done),
            "n_play": sum(r["n_play"] for r in done), "n_play_with_wav": sum(r["n_play_with_wav"] for r in done), "seconds": round(time.time() - t0)}
    if len(heroes) == len(all_heroes): json.dump(summ, open(f"{BANKS}/_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "not_done"}), flush=True)
    for h in heroes: shutil.rmtree(f"{WORK}/{h}", ignore_errors=True)
    sys.exit(1 if summ["not_done"] or not jobs else 0)
