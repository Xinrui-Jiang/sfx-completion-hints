#!/usr/bin/env python3
"""Build one audio sequence per skin and ability from the slot tables. Each slot gets its own window and windows do not overlap.
The base skin gives the window order. Sounds found only in a skin are inserted by stage rank. Windows are 0.2 s apart and loops are cut at 2 s.
Reads ROOT/slots, the source wav files named in the slot tables, the hero list and ROOT/splits.json.
Writes ROOT/audio/<Hero>/<skin_dir>/<ability>.wav with the sequence, <ability>.json with its timeline, and ROOT/audio/_summary.json.
Run it after build_splits.py and slot_windows.py."""
import os, re, sys, json, glob, time, collections, traceback, math
from multiprocessing import Pool
import numpy as np, soundfile as sf
ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
HERO_LIST = os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))
S, A = f"{ROOT}/slots", f"{ROOT}/audio"
AB5 = ["ability_q", "ability_w", "ability_e", "ability_r", "passive"]
HEROES = [l.strip() for l in open(HERO_LIST) if l.strip()]
SR = 44100; GAP = 0.2; GAP_N = int(round(GAP * SR)); LOOP_CAP = 2.0; LOOP_N = int(round(LOOP_CAP * SR)); FADE_N = 2205
SPLITS = json.load(open(f"{ROOT}/splits.json"))["skins"]
NOT_PLAYED = {"fallback duplicate (not played)"}
BRANCH_PRIORITY = ["default", "dirt", "ground", "normal", "stone", "rock", "grass", "brush", "bush", "water", "river", "wood", "metal", "sand", "mud", "snow", "ice", "lava", "concrete", "terrain", "wall"]
def branch_rank(v): v = (v or "").lower(); return (BRANCH_PRIORITY.index(v) if v in BRANCH_PRIORITY else len(BRANCH_PRIORITY), v)
RULES = ("non-overlapping layout: the skeleton is the base sounding slots ordered by stage rank then key; one default branch per exclusive group with priority default>dirt>ground>...; an event with alternative triggers keeps one window; a skeleton slot that is silent in the skin gives an empty window; "
         "skin-added slots are inserted by stage rank; every window of a merged slot plays; window length is window_len_s from slot_windows; sound is left-aligned; windows are 0.2 s apart; loops are cut at 2 s per slot; a sound longer than its window is cut; no length cap; no peak scaling")

import hashlib
_cache = {}
def load_wav(path):
    """Return the mono float32 samples, the source channel count and the sha256 of the source file."""
    if path in _cache: return _cache[path]
    raw = open(path, "rb").read(); h = hashlib.sha256(raw).hexdigest()
    x, sr = sf.read(path, dtype="float32", always_2d=True); ch = x.shape[1]; x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr)); x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype("float32")
    _cache[path] = (x, ch, h); return _cache[path]
MODEL_LIMIT_S = 5324800 / 44100.0     # The audio model accepts at most 5324800 samples.
def loop_reason(s, e):
    if s.get("persistent"): return "persistent_field"
    if e.get("loop"): return "event_loop_flag"
    if (e.get("duration_s") or 0) > LONG_S: return "long_gt8s"
    if s.get("loop_slot"): return "slot_level_from_other_skin"
    return "none"
def stage_confidence(s): return "low" if s.get("phase_source") in ("keyword", "unknown", None) else "high"

LONG_S = 8.0; MOVED = "replacement (moved to another resource key)"
def sounding(s): return bool(s.get("skin_event") and s["skin_event"].get("wav") and (s["skin_event"].get("duration_s") or 0) > 0) and s.get("relation") not in NOT_PLAYED
def loop_slot(s, e): return bool(s.get("loop_slot")) or bool(s.get("persistent") or e.get("loop") or ((e.get("duration_s") or 0) > LONG_S))

def choose_branches(slots):
    """Keep one default branch per exclusive group. The choice follows the material priority, so base and skin choose the same branch. Return a map from each excluded slot id to the chosen slot id."""
    groups = collections.defaultdict(list)
    for s in slots:
        if s.get("branch_group"): groups[s["branch_group"]].append(s)
    excl = {}
    for g, lst in groups.items():
        best = min(lst, key=lambda s: (branch_rank(s.get("branch_value")), s["key"]))
        for s in lst:
            if s is not best: excl[s["slot_id"]] = best["slot_id"]
    return excl

def base_skeleton(base_slots):
    excl = choose_branches(base_slots); placed = {}; skel = []
    for s in base_slots:                       # Slots are already sorted by stage rank and key.
        if not sounding(s) or s["slot_id"] in excl: continue
        eid = s["skin_event"]["id"]
        if eid in placed: continue
        placed[eid] = s["slot_id"]; skel.append(s)
    return skel, excl

def window_len_of(s, e=None):
    wl = s.get("window_len_s")
    if wl is None and e and e.get("duration_s") is not None:      # Fallback for a slot with no window entry.
        d = float(e["duration_s"]); wl = math.ceil((min(d, LOOP_CAP) if loop_slot(s, e) else d) * 1000) / 1000
    return wl

def layout(skin_slots, skel, is_base, tags=()):
    """Return the ordered windows and the slots that get no window. Each excluded slot comes with a reason."""
    by_id = {s["slot_id"]: s for s in skin_slots}
    excl = choose_branches(skin_slots)
    skel_ids = {b["slot_id"] for b in skel}
    # The skin can move a sound to another resource key. The sound then fills the window of the base slot and no window is inserted.
    moved_into = {}; merged_into = {}
    for s in skin_slots:
        if s.get("relation") == MOVED and s.get("moved_from_slot") in skel_ids and sounding(s) and s["slot_id"] not in excl: moved_into.setdefault(s["moved_from_slot"], s)
    # Some skeleton slots are missing from the skin table. The skin slot of the same ability that plays the same sound is found by name without the tag.
    # A match outside the skeleton fills the window as a moved sound. A match inside the skeleton plays again as a merged slot.
    if not is_base:
        by_rest = {}
        for s in skin_slots:
            if sounding(s):
                r = detag(s["skin_event"]["name"], tags)
                if r and r not in by_rest: by_rest[r] = s
        for b in skel:
            if b["slot_id"] in by_id or b["slot_id"] in moved_into: continue
            r = detag((b.get("skin_event") or {}).get("name"), tags); f = by_rest.get(r) if r else None
            if f is None: continue
            if f["slot_id"] in skel_ids: merged_into[b["slot_id"]] = f
            elif f["slot_id"] not in excl and f["slot_id"] not in {x["slot_id"] for x in moved_into.values()}: moved_into[b["slot_id"]] = f
    moved_ids = {s["slot_id"] for s in moved_into.values()}
    placed = {}                                   # Maps each event id to the window that first plays it.
    skel_w = []
    for bi, b in enumerate(skel):
        s = by_id.get(b["slot_id"]); w = {"slot": s if s else b, "own_slot": s is not None, "base_window_index": bi, "in_skeleton": True, "filled": False, "empty_why": None, "repeat_of_event": None, "filled_by": None}
        if (s is None or not sounding(s)) and b["slot_id"] in moved_into:
            m = moved_into[b["slot_id"]]; w["slot"] = m; w["own_slot"] = True; w["filled_by"] = m["slot_id"]; w["base_slot"] = b; w["fill_relation"] = MOVED if m.get("relation") != MOVED else None; s = m
        elif s is None and b["slot_id"] in merged_into:
            m = merged_into[b["slot_id"]]; w["slot"] = m; w["own_slot"] = True; w["filled_by"] = m["slot_id"]; w["base_slot"] = b; w["fill_relation"] = "merged (deduplicated within the ability)"; s = m
        if s and sounding(s):
            eid = s["skin_event"]["id"]
            w["filled"] = True
            if eid in placed: w["repeat_of_event"] = eid
            else: placed[eid] = ("skel", bi)
        else:
            if s is None: w["empty_why"] = "slot missing from the skin table"
            elif s.get("relation") in NOT_PLAYED: w["empty_why"] = s["relation"]
            elif s.get("skin_event") and not s["skin_event"].get("wav"): w["empty_why"] = "the skin event has no wav"
            else: w["empty_why"] = s.get("relation") or "silent"
        skel_w.append(w)
    excluded = []
    extra = []
    if not is_base:
        for s in skin_slots:
            if s["slot_id"] in skel_ids or s["slot_id"] in moved_ids: continue
            if not sounding(s):
                if s.get("relation") in NOT_PLAYED: excluded.append((s, "fallback duplicate (not played)"))
                elif s.get("skin_event") and not s["skin_event"].get("wav"): excluded.append((s, "not in the skeleton and has no wav"))
                else: excluded.append((s, f"not in the skeleton and silent ({s.get('relation')})"))
                continue
            if s["slot_id"] in excl: excluded.append((s, f"exclusive branch, the default is {excl[s['slot_id']]}")); continue
            eid = s["skin_event"]["id"]
            if eid in placed: excluded.append((s, "the same event already has a window")); continue
            placed[eid] = ("extra", len(extra)); extra.append(s)
    for s in skin_slots:                          # Branches left out of the skeleton and slots removed as duplicates are also recorded.
        if s["slot_id"] in skel_ids or s["slot_id"] in moved_ids or any(x[0] is s for x in excluded) or s in extra: continue
        if is_base:
            if s["slot_id"] in excl: excluded.append((s, f"exclusive branch, the default is {excl[s['slot_id']]}"))
            elif sounding(s): excluded.append((s, "the same event already has a window"))
            else: excluded.append((s, f"silent ({s.get('relation')})"))
    extra.sort(key=lambda s: (s["stage_rank"], s["key"]))
    out = []; j = 0
    for w in skel_w:
        while j < len(extra) and extra[j]["stage_rank"] < w["slot"]["stage_rank"]:
            out.append({"slot": extra[j], "own_slot": True, "base_window_index": None, "in_skeleton": False, "filled": True, "empty_why": None, "repeat_of_event": None}); j += 1
        out.append(w)
    for s in extra[j:]: out.append({"slot": s, "own_slot": True, "base_window_index": None, "in_skeleton": False, "filled": True, "empty_why": None, "repeat_of_event": None})
    return out, excluded

def detag(name, tags):
    """Strip the Play or Stop prefix and the tag from an event name. Return the rest in lowercase, or None when the name does not parse."""
    m = re.match(r"^(play|stop)_(sfx|vo)_(.+)$", (name or "").lower())
    if not m: return None
    r = m.group(3)
    for tg in sorted((t.lower() for t in tags), key=len, reverse=True):
        if r.startswith(tg + "_"): return r[len(tg) + 1:]
    return None

def build_one(args):
    hero, skin_dir, ability, slots, base_slots, ab_info, tags = args
    try:
        is_base = skin_dir == "00_basedefault"
        skel, base_excl = base_skeleton(base_slots)
        wins, excluded = layout(slots, skel, is_base, tags)
        t = 0; out_w = []; ev_first_win = {}
        for i, w in enumerate(wins):
            s = w["slot"]; ev = s.get("skin_event") if w["own_slot"] else None
            wl = window_len_of(w["base_slot"] if w.get("filled_by") else s, ev if w["filled"] else (w["slot"].get("skin_event") if not w["own_slot"] else None))   # A filled window uses the window length of the base slot key.
            if wl is None: wl = float(s.get("canonical_len_in_audio_s") or 0.0)
            wn = int(round(wl * SR))
            sid = w.get("base_slot", s)["slot_id"] if w.get("filled_by") else s["slot_id"]
            st = w.get("base_slot", s) if w.get("filled_by") else s      # A window filled from another resource key keeps the stage and key of the base slot.
            rec = {"index": i, "slot_id": sid, "key": st["key"], "filled_by_slot_id": w.get("filled_by"), "in_skeleton": w["in_skeleton"], "base_window_index": w["base_window_index"],
                   "stage": st["stage"], "stage_rank": st["stage_rank"], "stage_how": st.get("stage_how"), "phase_source": st.get("phase_source"), "source_kind": st["source"]["kind"],
                   "relation": (w.get("fill_relation") or (s.get("relation") if w["own_slot"] else "slot absent from skin table")), "ability_how": s.get("ability_how"), "primary_ability": s.get("primary_ability"),
                   "event_name": ev["name"] if (w["filled"] and ev) else None, "event_id": ev["id"] if (w["filled"] and ev) else None,
                   "base_event_name": ((s.get("base_event") or {}).get("name") if w["own_slot"] else (s.get("skin_event") or {}).get("name")),
                   "source_wav": ev["wav"] if (w["filled"] and ev) else None, "original_duration_s": ev.get("duration_s") if (w["filled"] and ev) else None,
                   "n_variants": ev.get("n_variants") if (w["filled"] and ev) else None, "variant_used": (1 if (w["filled"] and ev) else None),
                   "variant_note": ("random container with several alternative recordings, the first one is used" if (w["filled"] and ev and (ev.get("n_variants") or 1) > 1) else None),
                   "n_switch_branches_not_used": (len([b for b in (ev.get("switch_branches") or []) if b["wav"] != ev["wav"]]) if (w["filled"] and ev) else 0),
                   "branch_group": st.get("branch_group"), "branch_value": st.get("branch_value"), "loop_slot": bool(st.get("loop_slot")), "loop_reason": (loop_reason(st, ev) if (w["filled"] and ev) else None),
                   "alignment_key": sid, "stage_confidence": stage_confidence(st), "is_stop_event": bool(s["source"].get("stop_event")), "is_singleton_window": (st.get("n_skins_measured") == 1),
                   "variant_source_id": ((ev.get("variant_sources") or [None])[0] if (w["filled"] and ev) else None), "source_channels": None, "source_wav_sha256": None, "peak_abs": None, "truncation_reason": None, "fade_samples": 0,
                   "window_len_s": round(wl, 3), "window_rule": st.get("window_rule"), "start_s": round(t / SR, 6), "end_s": round((t + wn) / SR, 6), "start_sample": t, "window_samples": wn,
                   "is_empty": not w["filled"], "empty_why": w["empty_why"], "placed_duration_s": 0.0, "placed_samples": 0,
                   "truncated_loop": False, "truncated_to_window": False, "repeat_of": None, "unknown_order": st.get("phase_source") in ("keyword", "unknown")}
            if w["filled"] and w["repeat_of_event"] is not None: rec["repeat_of"] = ev_first_win.get(w["repeat_of_event"])
            if w["filled"] and ev and ev["id"] not in ev_first_win: ev_first_win[ev["id"]] = i
            out_w.append(rec); t += wn + GAP_N
        total = max(t - GAP_N, 0) if out_w else 0
        mix = np.zeros(max(total, 1), dtype="float32")
        for rec, w in zip(out_w, wins):
            if not w["filled"]: continue
            x, ch, h = load_wav(rec["source_wav"]); s = w["slot"]; ev = s["skin_event"]; sl = w.get("base_slot", s) if w.get("filled_by") else s
            rec["source_channels"] = int(ch); rec["source_wav_sha256"] = h
            if loop_slot(sl, ev) and len(x) > LOOP_N: x = x[:LOOP_N].copy(); rec["truncated_loop"] = True; rec["truncation_reason"] = "loop_cap_2s"
            if len(x) > rec["window_samples"]: x = x[:rec["window_samples"]].copy(); rec["truncated_to_window"] = True; rec["truncation_reason"] = (rec["truncation_reason"] + "+" if rec["truncation_reason"] else "") + "window_p95"
            if (rec["truncated_loop"] or rec["truncated_to_window"]) and len(x) > FADE_N: x[-FADE_N:] *= np.linspace(1, 0, FADE_N, dtype="float32"); rec["fade_samples"] = FADE_N
            i0 = rec["start_sample"]; mix[i0:i0 + len(x)] = x
            rec["placed_samples"] = int(len(x)); rec["placed_duration_s"] = round(len(x) / SR, 6); rec["peak_abs"] = round(float(np.abs(x).max()) if len(x) else 0.0, 4)
        odir = f"{A}/{hero}/{skin_dir}"; os.makedirs(odir, exist_ok=True)
        sf.write(f"{odir}/{ability}.wav", mix[:total] if total > 0 else mix, SR, subtype="PCM_16")
        n_filled = sum(1 for r in out_w if not r["is_empty"]); n_ins = sum(1 for r in out_w if not r["in_skeleton"])
        placed_total = sum(r["placed_samples"] for r in out_w)
        astatus = "aligned_with_insertions" if n_ins > 0 else ("aligned_with_empty" if n_filled < len(out_w) else "aligned")
        tl = {"hero": hero, "skin_dir": skin_dir, "ability": ability, "split": SPLITS.get(f"{hero}/{skin_dir}", {}).get("split"), "layout": "non-overlapping",
              "order_rule": "stage_rank_then_slot_key (the skeleton follows the base order; an inserted skin window goes before the first skeleton window with a larger stage rank)", "branch_policy": "one branch kept per exclusive group; material priority " + ">".join(BRANCH_PRIORITY) + ">others in alphabetical order; base and skin make the same choice", "mixdown": "multi-channel sources are averaged over channels; no peak scaling",
              "alignment_status": astatus, "occupancy": round(placed_total / total, 4) if total else 0.0, "placed_samples_total": int(placed_total), "over_model_limit": (total / SR) > MODEL_LIMIT_S, "model_limit_s": round(MODEL_LIMIT_S, 3),
              "sample_rate": SR, "channels": 1, "duration_s": round(total / SR, 6), "duration_samples": int(total), "gap_s": GAP, "gap_samples": GAP_N,
              "n_windows": len(out_w), "n_skeleton_windows": len(skel), "n_filled": n_filled, "n_empty": len(out_w) - n_filled, "n_inserted": n_ins,
              "layout_identical_to_base": (n_ins == 0), "n_truncated_loops": sum(1 for r in out_w if r["truncated_loop"]), "n_truncated_to_window": sum(1 for r in out_w if r["truncated_to_window"]),
              "n_repeat": sum(1 for r in out_w if r["repeat_of"] is not None), "n_excluded_slots": len(excluded), "n_unknown_order": sum(1 for r in out_w if r["unknown_order"] and not r["is_empty"]),
              "ability_timing": ab_info, "rules": RULES, "windows": out_w,
              "excluded_slots": [{"slot_id": s["slot_id"], "stage": s["stage"], "relation": s.get("relation"), "event_name": (s.get("skin_event") or {}).get("name"), "why": why} for s, why in excluded]}
        json.dump(tl, open(f"{odir}/{ability}.json", "w"), ensure_ascii=False, indent=1)
        return {"hero": hero, "skin_dir": skin_dir, "ability": ability, "ok": True, "n_windows": len(out_w), "n_filled": n_filled, "n_empty": len(out_w) - n_filled, "n_inserted": n_ins,
                "duration_s": tl["duration_s"], "n_trunc_loop": tl["n_truncated_loops"], "n_trunc_win": tl["n_truncated_to_window"], "n_repeat": tl["n_repeat"], "aligned": n_ins == 0, "occupancy": tl["occupancy"], "over": tl["over_model_limit"], "n_singleton": sum(1 for r in out_w if r["is_singleton_window"] and not r["is_empty"])}
    except Exception as e:
        return {"hero": hero, "skin_dir": skin_dir, "ability": ability, "ok": False, "error": f"{e!r} {traceback.format_exc()[-800:]}"}

def jobs_for_hero(hero):
    out = []
    base = json.load(open(f"{S}/{hero}/00_basedefault.json"))
    for f in sorted(glob.glob(f"{S}/{hero}/*.json")):
        if f.endswith("_hero.json"): continue
        d = json.load(open(f))
        if d.get("error"): continue
        for a in AB5:
            sl = d["abilities"][a]["slots"]
            if not any(sounding(s) for s in sl): continue
            ab = base["abilities"][a]
            out.append((hero, d["skin_dir"], a, sl, ab["slots"], {"root_spell": ab["root_spell"], "cast_time_s": ab["cast_time_s"], "total_time_s": ab["total_time_s"], "root_animation": ab.get("root_animation"), "missiles": ab["missiles"]}, d.get("tagEventList") or [hero]))
    return out

if __name__ == "__main__":
    heroes = sys.argv[1:] or HEROES
    t0 = time.time(); jobs = []
    for h in heroes: jobs += jobs_for_hero(h)
    print("sequences to build", len(jobs), flush=True)
    res = []
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for i, r in enumerate(pool.imap_unordered(build_one, jobs, chunksize=8), 1):
            res.append(r)
            if i % 500 == 0: print(f"  {i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    bad = [r for r in res if not r["ok"]]; ok = [r for r in res if r["ok"]]
    durs = sorted(r["duration_s"] for r in ok)
    def q(p): return round(durs[min(int(p * len(durs)), len(durs) - 1)], 2) if durs else None
    summ = {"n_sequences": len(res), "n_ok": len(ok), "n_errors": len(bad), "errors": bad[:50],
            "n_windows": sum(r["n_windows"] for r in ok), "n_filled": sum(r["n_filled"] for r in ok), "n_empty": sum(r["n_empty"] for r in ok), "n_inserted": sum(r["n_inserted"] for r in ok),
            "n_truncated_loops": sum(r["n_trunc_loop"] for r in ok), "n_truncated_to_window": sum(r["n_trunc_win"] for r in ok), "n_repeat": sum(r["n_repeat"] for r in ok),
            "n_layout_identical_to_base": sum(1 for r in ok if r["aligned"]), "total_audio_s": round(sum(durs), 1),
            "duration_quantiles_s": {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": q(1.0), "mean": round(sum(durs) / len(durs), 2) if durs else None},
            "n_over_model_limit": sum(1 for r in ok if r["over"]),
            "occupancy_mean": round(sum(r["occupancy"] for r in ok) / len(ok), 4) if ok else None, "occupancy_quantiles": (lambda L: {"p10": L[int(.1*len(L))], "p50": L[len(L)//2], "p90": L[int(.9*len(L))]})(sorted(r["occupancy"] for r in ok)) if ok else None,
            "n_singleton_windows_filled": sum(r["n_singleton"] for r in ok),
            "seconds": round(time.time() - t0)}
    os.makedirs(A, exist_ok=True)
    if len(heroes) == len(HEROES): json.dump(summ, open(f"{A}/_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False)[:2500], flush=True)
    sys.exit(1 if bad or not res else 0)
