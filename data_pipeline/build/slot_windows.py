#!/usr/bin/env python3
"""Compute one window length for every slot of every hero ability.
The length is the longest duration of the slot across all skins. A loop counts as 2 s at most. The 95th percentile replaces the maximum when the maximum is more than twice the median.
Reads ROOT/slots and the hero list.
Writes the window fields back into the slot tables, plus ROOT/slot_windows.jsonl and ROOT/slot_windows_summary.json.
Run it after build_slots.py and before build_audio.py."""
import os, re, sys, json, glob, math, collections, statistics
import numpy as np
ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
HERO_LIST = os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))
S = f"{ROOT}/slots"; LOOP_CAP = 2.0; RATIO = 2.0; PCT = 95
HEROES = [l.strip() for l in open(HERO_LIST) if l.strip()]
AB5 = ["ability_q", "ability_w", "ability_e", "ability_r", "passive"]
NOT_PLAYED = {"fallback duplicate (not played)"}
LONG_S = 8.0   # A sound longer than 8 s counts as a sustained sound and is capped at 2 s.
def is_loop(s, e): return bool(s.get("persistent") or e.get("loop") or ((e.get("duration_s") or 0) > LONG_S))
MOVED = "replacement (moved to another resource key)"
def key_slot_id(s): return (s.get("moved_from_slot") or s["slot_id"]) if s.get("relation") == MOVED and s.get("moved_from_slot") else s["slot_id"]
def ceil_ms(x): return math.ceil(x * 1000 - 1e-9) / 1000.0
def detag(name, tags):
    m = re.match(r"^(play|stop)_(sfx|vo)_(.+)$", (name or "").lower())
    if not m: return None
    r = m.group(3)
    for tg in sorted((t.lower() for t in tags), key=len, reverse=True):
        if r.startswith(tg + "_"): return r[len(tg) + 1:]
    return None
def sounding(s): return bool(s.get("skin_event") and s["skin_event"].get("wav") and (s["skin_event"].get("duration_s") or 0) > 0) and s.get("relation") not in NOT_PLAYED
files = {}; raw = collections.defaultdict(list); loop_any = collections.defaultdict(bool); n_name_fill = 0
for h in HEROES:
    if not os.path.isfile(f"{S}/{h}/00_basedefault.json"): sys.exit(f"no slot table for the base skin of {h} in {S}; run build_slots.py first")
    base = json.load(open(f"{S}/{h}/00_basedefault.json"))
    for f in sorted(glob.glob(f"{S}/{h}/*.json")):
        if f.endswith("_hero.json"): continue
        d = json.load(open(f))
        if d.get("error"): continue
        files[f] = d
        tags = d.get("tagEventList") or [h]
        for a, v in d["abilities"].items():
            for s in v["slots"]:
                e = s.get("skin_event")
                if not e or not e.get("wav") or e.get("duration_s") is None or s.get("relation") in NOT_PLAYED: continue
                k = (d["hero"], a, key_slot_id(s)); raw[k].append((d["skin_dir"], float(e["duration_s"]), is_loop(s, e)))   # A slot moved to another resource key counts under the base slot key.
                if is_loop(s, e): loop_any[k] = True
            # Some base slots are missing from the skin table. The skin slot of the same ability that plays the same sound is found by name without the tag. Its duration counts under the base slot key.
            if d["skin_no"] != 0 and a in base["abilities"]:
                have = {s["slot_id"] for s in v["slots"]}
                by_rest = {}
                for s in v["slots"]:
                    if sounding(s):
                        r = detag(s["skin_event"]["name"], tags)
                        if r and r not in by_rest: by_rest[r] = s
                for b in base["abilities"][a]["slots"]:
                    if b["slot_id"] in have or not sounding(b): continue
                    r = detag(b["skin_event"]["name"], tags); fs = by_rest.get(r) if r else None
                    if fs is None: continue
                    e = fs["skin_event"]; k = (d["hero"], a, b["slot_id"]); raw[k].append((d["skin_dir"], float(e["duration_s"]), is_loop(fs, e))); n_name_fill += 1
                    if is_loop(fs, e): loop_any[k] = True
# The loop decision is made per slot. If the slot is a loop in any skin, every skin is capped at 2 s in this slot.
stats = collections.defaultdict(list); n_loop_slot_keys = 0; n_forced = 0
for k, lst in raw.items():
    ls = loop_any[k]; n_loop_slot_keys += ls
    for sd, dur, il in lst:
        stats[k].append((sd, dur, min(dur, LOOP_CAP) if ls else dur)); n_forced += (ls and not il and dur > LOOP_CAP)
win = {}
for k, lst in stats.items():
    durs = [x[1] for x in lst]; dia = [x[2] for x in lst]
    med = statistics.median(durs); med_ia = float(np.median(dia)); mx_ia = max(dia)
    rule = "max"; wl = mx_ia; p95 = float(np.percentile(dia, PCT))
    if med_ia > 0 and mx_ia > RATIO * med_ia: rule = "p95"; wl = p95
    wl = ceil_ms(wl)
    n_over = sum(1 for x in dia if x > wl + 1e-6)
    win[k] = {"hero": k[0], "ability": k[1], "slot_id": k[2],
              "window_len_s": round(wl, 3), "window_rule": rule, "loop_slot": bool(loop_any[k]), "quantile_method": "numpy.percentile(linear)", "ratio_rule": f"max>{RATIO}x median -> p{PCT}",
              "is_singleton": len(lst) == 1, "p95_len_in_audio_s": round(p95, 3), "n_over_window": n_over,
              "canonical_len_s": round(max(durs), 3), "median_len_s": round(med, 3), "min_len_s": round(min(durs), 3),
              "max_over_median": round(max(durs) / med, 3) if med > 0 else None, "median_len_in_audio_s": round(med_ia, 3), "max_over_median_in_audio": round(mx_ia / med_ia, 3) if med_ia > 0 else None,
              "n_skins_measured": len(lst), "n_distinct_durations": len(set(round(x, 3) for x in durs)),
              "canonical_len_in_audio_s": round(mx_ia, 3), "base_len_s": next((round(x[1], 3) for x in lst if x[0] == "00_basedefault"), None),
              "longest_skin": max(lst, key=lambda x: x[2])[0], "skins_over_window": [x[0] for x in lst if x[2] > wl + 1e-6]}
FIELDS = ("window_len_s", "window_rule", "loop_slot", "canonical_len_s", "n_skins_measured", "median_len_s", "max_over_median", "canonical_len_in_audio_s")
n_written = 0
for f, d in files.items():
    for a, v in d["abilities"].items():
        for s in v["slots"]:
            w = win.get((d["hero"], a, key_slot_id(s)))
            for fld in FIELDS: s[fld] = w[fld] if w else None
    json.dump(d, open(f, "w"), ensure_ascii=False, indent=1); n_written += 1
with open(f"{ROOT}/slot_windows.jsonl", "w") as fh:
    for k in sorted(win): fh.write(json.dumps(win[k], ensure_ascii=False) + "\n")
w5 = [w for k, w in win.items() if k[1] in AB5]
def hist(vals, edges):
    c = collections.Counter()
    for v in vals:
        for lo, hi in zip(edges, edges[1:] + [1e9]):
            if lo <= v < hi: c[f"[{lo},{hi if hi < 1e9 else '\u221e'})"] += 1; break
    return {k: c[k] for k in sorted(c, key=lambda x: float(x.split(",")[0][1:]))}
summ = {"n_slot_keys": len(win), "n_slot_keys_ability5": len(w5), "files_written": n_written, "rule": f"window = max of durations after the loop cap; if max > {RATIO} x median then p{PCT}; rounded up to 1 ms",
        "n_p95_ability5": sum(1 for w in w5 if w["window_rule"] == "p95"), "n_singleton_ability5": sum(1 for w in w5 if w["is_singleton"]),
        "n_loop_slot_keys": n_loop_slot_keys, "n_segments_capped_by_slot_level_loop_rule": n_forced, "n_name_matched_fills_counted_under_base_key": n_name_fill, "n_over_window_segments_ability5": sum(w["n_over_window"] for w in w5),
        "n_measured_segments_ability5": sum(w["n_skins_measured"] for w in w5),
        "window_len_hist_ability5": hist([w["window_len_s"] for w in w5], [0, 0.5, 1, 2, 3, 4, 6, 8, 12, 30]),
        "canonical_len_hist_ability5": hist([w["canonical_len_s"] for w in w5], [0, 0.5, 1, 2, 3, 4, 6, 8, 12, 30]),
        "max_over_median_hist_ability5": hist([w["max_over_median"] for w in w5 if w["max_over_median"] is not None], [1, 1.2, 1.5, 2, 3, 5]),
        "n_skins_measured_hist_ability5": hist([w["n_skins_measured"] for w in w5], [1, 2, 3, 5, 10, 20, 40]),
        "median_window_len_ability5": round(statistics.median([w["window_len_s"] for w in w5]), 3),
        "share_window_gt_3s_ability5": round(sum(1 for w in w5 if w["window_len_s"] > 3) / len(w5), 4)}
json.dump(summ, open(f"{ROOT}/slot_windows_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False, indent=1))
