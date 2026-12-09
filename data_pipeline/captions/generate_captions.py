#!/usr/bin/env python3
"""Write one sound-design description per sequence with Gemini.

For every sequence the model receives the splash image and the muted ability video of the base skin, the audio of
the base sequence, the splash image and the muted ability video of the new skin, and the official text of the
character, the ability and the skin. It never receives audio of the new skin. It answers with a JSON object. The
field prompt_line of that object is the sentence that training and inference use.

Reads the dataset folder SFX_DATASET_DIR and the asset folder SFX_SKIN_ASSETS. PROMPT.md describes both.
Writes SFX_DATASET_DIR/captions.jsonl with one line per sequence. A run that is started again keeps the lines that
are already there and only asks for the missing sequences.

Usage:
    python generate_captions.py --api_key_file gemini.key
    python generate_captions.py --dry_run --ids Aatrox__01_JusticarAatrox__ability_q
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET_DIR = Path(os.environ.get("SFX_DATASET_DIR", "dataset"))
ASSETS_DIR = Path(os.environ.get("SFX_SKIN_ASSETS", "skin_assets"))
MODEL = "gemini-3.1-pro-preview"
VIDEO_FPS = 2          # frame rate of the muted clips
VIDEO_HEIGHT = 360     # height of the muted clips in pixels
VIDEO_MAX_S = 8.0      # longest clip in seconds
TEMPERATURE = 0.3
MAX_TRIES = 3          # requests per sequence before it is reported as failed

SYSTEM = ("You are a senior game sound designer for League of Legends skins. You write concise, grounded sound-design briefs. "
          "You never invent physical events that are not visible in the provided video; you describe the character of sounds (material, tonality, brightness, weight, motion) and may use one short metaphor per slot. "
          "You only ever hear the BASE skin's audio; the NEW skin's audio is what you must design. Output strict JSON only.")
MATERIALS = ["metal", "wood", "stone/earth", "glass/crystal", "water/liquid", "fire/ember", "ice/frost", "wind/air", "electricity/plasma", "fabric/plush", "plastic/rubber", "organic/flesh", "arcane/magic-energy", "paper", "bells/chimes", "percussion/drums", "creature-vocal", "synthetic/digital", "steam/smoke", "plant/foliage", "explosive/gunpowder", "choir/vocal-chant", "insect/buzz", "bone/skeletal", "leather/hide", "ceramic/porcelain/jade"]
MOTIONS = ["rising", "falling", "steady", "pulsing", "spinning", "doppler", "impact-then-tail", "swell", "stutter/rattle", "one-shot", "sustained"]
RARITY_NOTE = {"standard": "Standard skin: usually a modest re-skin; sounds often change only in flavor, and several layers may stay close to the base.",
               "rare": "Rare skin: modest changes; expect a new flavor rather than a new palette.",
               "epic": "Epic skin: a new theme with new visual effects; the sound palette is usually re-designed, but the amount of change varies from skin to skin \u2014 judge from the visuals.",
               "legendary": "Legendary skin: typically a broad audio redesign with a strong new identity; still judge each slot from the visuals.",
               "mythic": "Mythic skin: typically a broad, polished redesign.", "ultimate": "Ultimate skin: typically the most extensive redesign.",
               "transcendent": "Transcendent skin: typically an extensive premium redesign.", "exalted": "Exalted skin: typically an extensive premium redesign."}
# Stage labels of the timelines and the words that the slot table shows for them.
STAGE_WORDS = {"cast": "cast", "projectile launch": "projectile launch", "projectile travel": "projectile travel", "hit": "hit", "landing": "landing", "explosion": "explosion",
               "buff start": "buff start", "buff end": "buff end", "loop": "sustained loop", "ending tail": "ending tail", "chase / aggro": "chase / aggro", "VFX": "VFX layer",
               "unknown phase": "unknown phase", "animation-frame cue": "animation-frame cue", "VFX appears": "VFX appears", "VFX sustained": "VFX sustained"}


# ---------------- inputs ----------------
def rarity_note(rarity):
    k = (rarity or "").strip().lower()
    for key, note in RARITY_NOTE.items():
        if key in k:
            return note
    return f"Skin rarity '{rarity or 'unknown'}': judge the amount of change from the visuals."


def is_empty(window):
    return str(window.get("is_empty")).lower() == "true"


def dataset_path(p):
    """Paths in the manifest are relative to the dataset folder. Absolute paths are used as they are."""
    return p if os.path.isabs(p) else str(DATASET_DIR / p)


_profiles = {}


def profile(hero):
    if hero not in _profiles:
        _profiles[hero] = json.load(open(ASSETS_DIR / hero / "champion_profile.json", encoding="utf-8"))
    return _profiles[hero]


def skin_of(hero, skin_dir):
    number = int(skin_dir.split("_")[0])
    return next((s for s in profile(hero)["skins"] if s.get("skin_no") == number), {})


def video_of(hero, skin_dir, ability):
    """The first video of the ability folder in name order, or None. Files that start with cropped_ are skipped."""
    d = ASSETS_DIR / hero / skin_dir / ability
    if not d.is_dir():
        return None
    files = sorted(str(d / f) for f in os.listdir(d) if f.endswith(".mp4") and not f.startswith("cropped_"))
    return files[0] if files else None


def slot_table(base_windows, skin_windows):
    """List the sounds that the description must cover, in the window order of the new skin.

    A window with a sound on the base skin gives a row with its time span in the base audio. A window that sounds
    only on the new skin gives a row marked as new. Windows that are silent on both skins give no row.
    """
    def base_row(w):
        return dict(slot_id=w.get("slot_id"), stage=w.get("stage"), start=float(w.get("start_s") or 0), dur=float(w.get("placed_duration_s") or w.get("window_len_s") or 0),
                    base_event=w.get("event_name"), new_in_skin=False)
    rows, used = [], set()
    for w in skin_windows:
        b = w.get("base_window_index")
        base = base_windows[int(b)] if (b is not None and str(b) != "None" and int(b) < len(base_windows)) else None
        if base is not None and not is_empty(base):
            used.add(int(b))
            rows.append(base_row(base))
        elif not is_empty(w):
            rows.append(dict(slot_id=w.get("slot_id"), stage=w.get("stage"), start=None, dur=float(w.get("placed_duration_s") or 0), base_event=w.get("event_name"), new_in_skin=True))
    for j, base in enumerate(base_windows):
        if j not in used and not is_empty(base):
            rows.append(base_row(base))
    return [dict(i=n + 1, **row) for n, row in enumerate(rows)]


def load_items(split=None):
    """One item per sequence of the dataset, with the text fields and the files that the request needs."""
    items = []
    for line in open(DATASET_DIR / "manifest_ability.jsonl"):
        r = json.loads(line)
        if split and r.get("split") != split:
            continue
        hero, skin_dir, ability = r["hero"], r["skin_dir"], r["ability"]
        base_audio = dataset_path(r["source"])
        slots = slot_table(json.load(open(dataset_path(r["source_timeline"])))["windows"], json.load(open(dataset_path(r["target_timeline"])))["windows"])
        if not slots:
            continue
        p, s = profile(hero), skin_of(hero, skin_dir)
        key = "passive" if ability == "passive" else ability.replace("ability_", "")
        ability_text = p["abilities"].get(key, {})
        items.append(dict(
            id=r["id"], hero=hero, skin_dir=skin_dir, ability=ability, split=r.get("split"),
            champion=p["champion"]["name"], title=p["champion"]["title"], lore=(p["champion"].get("lore") or "")[:600],
            skin_name=s.get("name", skin_dir), skin_line=", ".join(x.get("name", "") for x in (s.get("skin_lines") or [])), rarity=s.get("rarity_us", ""),
            story=(s.get("skin_story") or "")[:700], story_official=bool(s.get("skin_story_is_official")),
            ability_key=key, ability_name=ability_text.get("name", key), ability_desc=ability_text.get("description", ""),
            base_video=video_of(hero, "00_basedefault", ability), new_video=video_of(hero, skin_dir, ability),
            base_splash=str(ASSETS_DIR / hero / "00_basedefault" / "splash.jpg"), new_splash=str(ASSETS_DIR / hero / skin_dir / "splash.jpg"),
            base_audio=base_audio, slots=slots))
    return items


# ---------------- request text ----------------
def stage_words(stage):
    z = str(stage or "")
    zz = re.sub(r"^(animation-frame (?:cue|VFX)\u00b7)[^\u00b7]*", r"\1", z)   # the animation name inside the label is not a stage word
    out = [v for k, v in STAGE_WORDS.items() if k in zz]
    return " / ".join(dict.fromkeys(out)) if out else z


def text_hero(g):
    nxt = "Next: the base skin's muted gameplay clip of this ability." if g.get("base_video") else "No gameplay clip is available for the base skin."
    return f"BASE champion: {g['champion']} \u2014 {g['title']}. Lore (short): {g['lore'] or '(none)'}\nAbility ({g['ability_key'].upper()}): {g['ability_name']} \u2014 {g['ability_desc']}\nAttached above: the base skin's splash art. {nxt}"


def text_base_audio(g):
    slot_lines = "\n".join((f"  slot {s['i']}: {stage_words(s['stage'])} \u2014 NEW in this skin (no counterpart in the base audio)" if s.get("new_in_skin") else f"  slot {s['i']}: {stage_words(s['stage'])} \u2014 in the base audio from {s['start']:.2f}s to {s['start']+s['dur']:.2f}s") for s in g["slots"])
    return f"Next: ONE audio file = the base skin's complete sound for this ability, assembled slot by slot in trigger order (each slot in its own time window, short silence between windows). Slot time table:\n{slot_lines}"


def text_new_skin(g):
    return (f"NEW skin: {g['skin_name']} (skin line: {g['skin_line'] or 'none'}). Attached above: the new skin's splash art.\n"
            f"Official skin description{'' if g['story_official'] else ' (unofficial fallback)'}: {g['story'] or '(none)'}\n" + ("Next: the new skin's muted gameplay clip of the same ability. " if g.get("new_video") else "No gameplay clip is available for the new skin; rely on the splash art and the description. ") + "There is NO audio for the new skin.")


def text_task(g):
    return f"""Skin rarity: {g['rarity'] or 'unknown'}. {rarity_note(g['rarity'])}

Task. Reason in this order, then output JSON only:
1. From the new skin's splash art, name and official description: what theme does it push, compared with the base skin?
2. From the new skin's gameplay clip (if attached; otherwise from the splash art): which visual effects are new or changed versus the base (colors, particles, props, creatures, materials)? List only what is visible.
3. For each slot of the base sequence (same count, same order, same phase as the slot time table), describe how the NEW skin's sound should differ, using ONLY the fixed vocabularies below. The ability's function and timing stay the same; the material/theme changes.{" Slots marked NEW have no base sound: describe the new skin" + chr(39) + "s sound for them from the visuals and the ability" + chr(39) + "s function." if any(s_.get("new_in_skin") for s_ in g["slots"]) else ""}
Rules: never describe a physical event that is not visible in the new clip (no props falling, no bells, no animals unless they are on screen); do not restate the base sound; one short metaphor per slot at most; if a slot should stay close to the base, say so with keep = "most".

Fixed vocabularies. materials (pick 1-3): {', '.join(MATERIALS)}. tonality: tonal | noisy | mixed. brightness: dark | neutral | bright. weight: light | medium | heavy. motion (pick 1-2): {', '.join(MOTIONS)}. keep (how much of the base sound survives): most | some | little.

Output JSON with exactly these keys:
{{"theme": "<=25 words", "visual_new_effects": ["<=8 words each, max 5 items, only what is visible in the NEW clip"], "change_level": "subtle|moderate|drastic",
 "slots": [{{"slot": 1, "phase": "<copy from the slot time table>", "keep": "most|some|little", "materials": ["..."], "tonality": "...", "brightness": "...", "weight": "...", "motion": ["..."], "sounds_like": "<=12 words, one metaphor, no invented events", "evidence": "<=15 words: which visual or theme cue supports this"}}],
 "avoid": "<=12 words: what this skin's sound must NOT be", "prompt_line": "<=40 words, one plain sentence describing the whole ability's NEW sound"}}"""


def request_parts(g):
    """The parts of one request in order. Each part is a pair of a kind and either a text or a file path."""
    parts = [("image", g["base_splash"]), ("text", text_hero(g))]
    if g.get("base_video"):
        parts.append(("video", g["base_video"]))
    parts += [("text", text_base_audio(g)), ("audio", g["base_audio"]), ("image", g["new_splash"]), ("text", text_new_skin(g))]
    if g.get("new_video"):
        parts.append(("video", g["new_video"]))
    parts.append(("text", text_task(g)))
    return parts


# ---------------- request ----------------
def mute_video(src, tag, cache_dir):
    """Remove the audio track, cut the clip to 8 s and reduce its size and frame rate. The result is cached."""
    out = Path(cache_dir) / f"{tag}_{Path(src).stem}_mute.mp4"
    if not out.exists():
        tmp = out.with_name(f"{out.stem}.{os.getpid()}.{threading.get_ident()}.tmp.mp4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src, "-an", "-t", str(VIDEO_MAX_S), "-vf", f"scale=-2:{VIDEO_HEIGHT},fps={VIDEO_FPS}",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", str(tmp)], check=True)
        os.replace(tmp, out)
    return str(out)


def parse_json(text):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        parsed = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        try:
            parsed = json.loads(m.group(0)) if m else None
        except Exception:
            parsed = None
    if isinstance(parsed, list):   # the model sometimes wraps the object in a list
        parsed = next((x for x in parsed if isinstance(x, dict)), None)
    return parsed if isinstance(parsed, dict) else None


def is_valid(answer, n_slots):
    """An answer is kept when it describes every slot and holds the final sentence."""
    return bool(answer and isinstance(answer.get("slots"), list) and len(answer["slots"]) == n_slots and str(answer.get("prompt_line") or "").strip())


def ask(client, types, g, a):
    """Send one request. Return the parsed answer or None."""
    video_meta = types.VideoMetadata(fps=VIDEO_FPS)
    tag = f"{g['hero']}_{g['skin_dir']}_{g['ability']}"
    muted = {g.get("base_video"): f"base_{g['hero']}_{g['ability']}_h{VIDEO_HEIGHT}", g.get("new_video"): f"new_{tag}_h{VIDEO_HEIGHT}"}
    parts = []
    for kind, value in request_parts(g):
        if kind == "text":
            parts.append(types.Part.from_text(text=value))
        elif kind == "image":
            parts.append(types.Part.from_bytes(data=open(value, "rb").read(), mime_type="image/jpeg"))
        elif kind == "audio":
            parts.append(types.Part.from_bytes(data=open(value, "rb").read(), mime_type="audio/wav"))
        else:
            clip = mute_video(value, muted[value], a.cache_dir)
            parts.append(types.Part(inline_data=types.Blob(data=open(clip, "rb").read(), mime_type="video/mp4"), video_metadata=video_meta))
    config = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=TEMPERATURE, response_mime_type="application/json",
                                         media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW)
    waits = 0
    while True:
        try:
            r = client.models.generate_content(model=a.model, contents=[types.Content(role="user", parts=parts)], config=config)
            return parse_json(r.text or "")
        except Exception as ex:
            s = str(ex)
            busy = any(x in s for x in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "Connection")) or "timeout" in s.lower()
            waits += 1
            if not busy or waits > 200:
                raise
            time.sleep((20 if ("429" in s or "RESOURCE_EXHAUSTED" in s) else 10) * (0.7 + 0.6 * random.random()))


def main(a):
    items = load_items(a.split)
    if a.ids:
        wanted = set(a.ids.split(","))
        items = [g for g in items if g["id"] in wanted]
    out_path = DATASET_DIR / "captions.jsonl"
    done = {}
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r
    todo = [g for g in items if g["id"] not in done]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{len(items)} sequences, {len(items) - len([g for g in items if g['id'] not in done])} already described, {len(todo)} to request", flush=True)

    if a.dry_run:
        if todo:
            g = todo[0]
            for kind, value in request_parts(g):
                print(f"---- {kind}\n{value}")
        return 0

    from google import genai
    from google.genai import types
    key = open(a.api_key_file).read().strip() if a.api_key_file else os.environ.get("GEMINI_API_KEY", "")
    if not key:
        sys.exit("give --api_key_file or set GEMINI_API_KEY")
    client = genai.Client(api_key=key)
    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failed = []
    out = open(out_path, "a", encoding="utf-8")

    def work(g):
        answer, error = None, None
        for _ in range(MAX_TRIES):
            try:
                answer = ask(client, types, g, a)
            except Exception as ex:
                error = f"{type(ex).__name__} {str(ex)[:200]}"
                break
            if is_valid(answer, len(g["slots"])):
                break
            answer, error = None, "the answer does not cover every slot"
        with lock:
            if answer is None:
                failed.append(g["id"])
                print(f"failed {g['id']}: {error}", flush=True)
                return
            for row, slot in zip(answer["slots"], g["slots"]):
                row["slot_id"], row["stage"] = slot["slot_id"], slot["stage"]
            rec = dict(id=g["id"], split=g["split"], model=a.model, no_video=[k for k in ("base_video", "new_video") if not g.get(k)])
            rec.update({k: answer.get(k) for k in ("theme", "visual_new_effects", "change_level", "avoid", "prompt_line", "slots")})
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            done[g["id"]] = rec
            print(f"[{len(done)}/{len(items)}] {g['id']}", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(work, todo))
    out.close()
    missing = [g["id"] for g in items if g["id"] not in done]
    print(f"{len(done)} descriptions in {out_path}; {len(failed)} requests failed; {len(missing)} sequences have no description yet", flush=True)
    return 1 if missing else 0


FFMPEG = shutil.which("ffmpeg") or "ffmpeg"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api_key_file", default=None, help="text file with a Gemini API key; the variable GEMINI_API_KEY is read otherwise")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--workers", type=int, default=8, help="parallel requests")
    p.add_argument("--split", default=None, help="only this split")
    p.add_argument("--ids", default=None, help="only these sequence ids, separated by commas")
    p.add_argument("--limit", type=int, default=0, help="largest number of requests in this run")
    p.add_argument("--cache_dir", default="caption_cache", help="folder for the muted video clips")
    p.add_argument("--dry_run", action="store_true", help="print the first request and send nothing")
    sys.exit(main(p.parse_args()))
