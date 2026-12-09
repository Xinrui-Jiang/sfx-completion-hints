#!/usr/bin/env python3
"""Export the final dataset folder. It holds the skin sequences that build_manifests.py keeps and their base sequences.
Reads ROOT/audio, ROOT/slots, the manifests and split files in ROOT, and the skin asset folder with the videos and splash images.
Writes one folder per sequence with sequence.wav, timeline.json, the slot wav files, meta.json and video.mp4 when the skin has a video of the ability.
Also writes manifest_ability.jsonl, manifest_slot_pairs.jsonl, the split files, slot_windows.jsonl, _excluded.jsonl, incomplete_skins.jsonl and _stats.json.
Every path in the manifests is relative to the dataset folder, and slot_wav in a timeline is relative to the folder of the sequence.
A window whose sound is silent from start to end becomes an empty window. A sequence is left out when every sounding window equals the base window byte for byte, or when no window sounds on both skins."""
import os, re, sys, json, glob, shutil, hashlib, collections, time
from multiprocessing import Pool
import numpy as np, soundfile as sf
ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
DN = os.environ.get("SFX_DATASET_DIR", "dataset")
ASSETS = os.environ.get("SFX_SKIN_ASSETS", "skin_assets")
AB5 = ["ability_q", "ability_w", "ability_e", "ability_r", "passive"]
KEY = {"ability_q": "q", "ability_w": "w", "ability_e": "e", "ability_r": "r", "passive": "passive"}
SR = 44100
NOT_PLAYED = {"fallback duplicate (not played)"}
def sanitize(sid): return sid.replace(":", "__").replace("/", "_")
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def snd(s): return bool(s.get("skin_event") and s["skin_event"].get("wav")) and s.get("relation") not in NOT_PLAYED

ma_all = [json.loads(l) for l in open(f"{ROOT}/manifest_ability.jsonl")]
ma_te = [json.loads(l) for l in open(f"{ROOT}/manifest_ability_train_eval.jsonl")]
inc = [m for m in ma_te if m["split"] in ("train", "val", "test")]
inc_ids = {m["id"] for m in inc}
base_needed = sorted({(m["hero"], m["ability"]) for m in inc})
skins_inc = sorted({(m["hero"], m["skin_dir"]) for m in inc})
SPJ = json.load(open(f"{ROOT}/splits.json")); SPLITS = SPJ["skins"]
HSPL = json.load(open(f"{ROOT}/splits_by_hero.json"))
print("included sequences", len(inc), "skins", len(skins_inc), "base abilities", len(base_needed), flush=True)

def pick_video(hero, sd, ab):
    d = f"{ASSETS}/{hero}/{sd}/{ab}"
    if not os.path.isdir(d): return None, []
    mp4 = sorted(f for f in os.listdir(d) if f.endswith(".mp4"))
    if not mp4: return None, []
    crop = [f for f in mp4 if f.startswith("cropped_")]; raw = [f for f in mp4 if not f.startswith("cropped_")]
    def score(f): return (0 if re.search(rf"_{KEY[ab]}_ability\.mp4$", f) or f.endswith(f"_{KEY[ab]}.mp4") else 1, len(f))
    pool = crop or raw
    return f"{d}/{sorted(pool, key=score)[0]}", [f"{d}/{f}" for f in mp4]

def mark_same_as_base(tl, btl):
    """Set same_as_base on every window of a skin timeline. It is true when the window holds the same bytes as the base window of the same slot."""
    base_sha = {w["slot_id"]: w.get("slot_wav_sha256") for w in btl["windows"] if not w["is_empty"]}
    for w in tl["windows"]:
        w["same_as_base"] = bool(not w["is_empty"] and base_sha.get(w["slot_id"]) and base_sha[w["slot_id"]] == w.get("slot_wav_sha256"))
    tl["n_same_as_base"] = sum(1 for w in tl["windows"] if w["same_as_base"])

def drop_reason(tl, btl):
    """Return why a skin sequence is left out, or None when it is kept."""
    filled = [w for w in tl["windows"] if not w["is_empty"]]; bw = btl["windows"]
    if filled and all(w["same_as_base"] for w in filled): return "all_same_as_base"
    if not any(w["base_window_index"] is not None and not bw[w["base_window_index"]]["is_empty"] for w in filled): return "no_paired_window"
    return None

def export_one(job):
    hero, sd, ab = job
    try:
        src = f"{ROOT}/audio/{hero}/{sd}/{ab}.wav"; tl = json.load(open(src[:-4] + ".json"))
        dst = f"{DN}/{hero}/{sd}/{ab}"; os.makedirs(f"{dst}/slots", exist_ok=True)
        shutil.copyfile(src, f"{dst}/sequence.wav")
        x, sr = sf.read(src, dtype="float32", always_2d=False)
        assert sr == SR and len(x) == tl["duration_samples"], (len(x), tl["duration_samples"])
        n_slot = 0
        for w in tl["windows"]:
            if w.get("source_wav"): w["source_wav"] = os.path.relpath(w["source_wav"], ROOT)
            if w["is_empty"]: w["slot_wav"] = None; continue
            name = f"{w['index']:02d}_{sanitize(w['slot_id'])}.wav"
            seg = x[w["start_sample"]: w["start_sample"] + w["placed_samples"]]
            if not np.any(seg):   # The source file is silent from start to end, so the window counts as empty.
                w.update(is_empty=True, empty_why="silent audio", silent_source=True, placed_duration_s=0.0, placed_samples=0, slot_wav=None); continue
            sf.write(f"{dst}/slots/{name}", seg, SR, subtype="PCM_16"); w["slot_wav"] = f"slots/{name}"; w["slot_wav_sha256"] = sha(f"{dst}/slots/{name}"); n_slot += 1
        vid, _ = pick_video(hero, sd, ab)
        if os.path.lexists(f"{dst}/video.mp4"): os.unlink(f"{dst}/video.mp4")
        if vid: shutil.copyfile(vid, f"{dst}/video.mp4")
        n_ins = tl["n_inserted"]; placed = sum(w["placed_samples"] for w in tl["windows"])
        tl["n_filled"] = sum(1 for w in tl["windows"] if not w["is_empty"]); tl["n_empty"] = tl["n_windows"] - tl["n_filled"]
        tl["alignment_status"] = "aligned_with_insertions" if n_ins > 0 else ("aligned_with_empty" if tl["n_filled"] < tl["n_windows"] else "aligned")
        tl["placed_samples_total"] = int(placed); tl["occupancy"] = round(placed / tl["duration_samples"], 4) if tl["duration_samples"] else 0.0
        tl["sequence_wav"] = "sequence.wav"
        tl["note"] = "non-overlapping layout: each slot has one fixed window of length window_len_s; the sound is left-aligned in its window; windows are 0.2 s apart; slot_wav is the segment placed in the window; an empty window has is_empty=true and no file; n_variants>1 means the bank holds several alternative recordings and the first one is used"
        json.dump(tl, open(f"{dst}/timeline.json", "w"), ensure_ascii=False, indent=1)
        is_base = sd == "00_basedefault"
        sp = SPLITS.get(f"{hero}/{sd}", {})
        meta = {"hero": hero, "skin_dir": sd, "skin_no": int(sd.split("_")[0]), "ability": ab, "is_base": is_base, "split": sp.get("split"), "hero_split": HSPL["heroes"][hero]["split"],
                "sequence": {"path": "sequence.wav", "duration_s": tl["duration_s"], "duration_samples": tl["duration_samples"], "sample_rate": SR, "channels": 1, "sha256": sha(f"{dst}/sequence.wav")},
                "base_sequence": None if is_base else f"{hero}/00_basedefault/{ab}/sequence.wav", "base_timeline": None if is_base else f"{hero}/00_basedefault/{ab}/timeline.json",
                "n_windows": tl["n_windows"], "n_skeleton_windows": tl["n_skeleton_windows"], "n_filled": tl["n_filled"], "n_empty": tl["n_empty"], "n_inserted": tl["n_inserted"], "layout_identical_to_base": tl["layout_identical_to_base"],
                "n_slot_wavs": n_slot, "spell_names": None, "root_spell": tl["ability_timing"].get("root_spell"), "cast_time_s": tl["ability_timing"].get("cast_time_s"),
                "relations": dict(collections.Counter(w["relation"] for w in tl["windows"])),
                "has_video": vid is not None, "video": "video.mp4" if vid else None}
        json.dump(meta, open(f"{dst}/meta.json", "w"), ensure_ascii=False, indent=1)
        return {"ok": True, "hero": hero, "skin_dir": sd, "ability": ab, "n_slot": n_slot, "has_video": vid is not None, "sha": meta["sequence"]["sha256"], "duration_s": tl["duration_s"], "n_windows": tl["n_windows"], "n_filled": tl["n_filled"], "n_empty": tl["n_empty"], "alignment_status": tl["alignment_status"], "occupancy": tl["occupancy"]}
    except Exception as e:
        import traceback; return {"ok": False, "hero": hero, "skin_dir": sd, "ability": ab, "error": f"{e!r} {traceback.format_exc()[-600:]}"}

if __name__ == "__main__":
    t0 = time.time(); os.makedirs(DN, exist_ok=True)
    jobs = [(m["hero"], m["skin_dir"], m["ability"]) for m in inc] + [(h, "00_basedefault", a) for h, a in base_needed]
    for hero, sd in skins_inc + sorted({(h, "00_basedefault") for h, _ in base_needed}):
        os.makedirs(f"{DN}/{hero}/{sd}", exist_ok=True)
        srcj = f"{ASSETS}/{hero}/{sd}/splash.jpg"; dstj = f"{DN}/{hero}/{sd}/splash.jpg"
        if os.path.lexists(dstj): os.unlink(dstj)
        if os.path.isfile(srcj): shutil.copyfile(srcj, dstj)
    res = []
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for i, r in enumerate(pool.imap_unordered(export_one, jobs, chunksize=8), 1):
            res.append(r)
            if i % 1000 == 0: print(f"  {i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    bad = [r for r in res if not r["ok"]]; ok = {(r["hero"], r["skin_dir"], r["ability"]): r for r in res if r["ok"]}
    print("exported", len(ok), "errors", len(bad), bad[:3], flush=True)
    if bad: sys.exit(f"{len(bad)} sequences failed to export")
    # ---------------- mark the windows that equal the base window, and leave out sequences with nothing to learn from
    dropped = {}
    for m in inc:
        d = f"{DN}/{m['hero']}/{m['skin_dir']}/{m['ability']}"; tl = json.load(open(f"{d}/timeline.json")); btl = json.load(open(f"{DN}/{m['hero']}/00_basedefault/{m['ability']}/timeline.json"))
        mark_same_as_base(tl, btl); why = drop_reason(tl, btl)
        if why: dropped[m["id"]] = why; shutil.rmtree(d); del ok[(m["hero"], m["skin_dir"], m["ability"])]; continue
        json.dump(tl, open(f"{d}/timeline.json", "w"), ensure_ascii=False, indent=1)
        meta = json.load(open(f"{d}/meta.json")); meta["n_same_as_base"] = tl["n_same_as_base"]; json.dump(meta, open(f"{d}/meta.json", "w"), ensure_ascii=False, indent=1)
        ok[(m["hero"], m["skin_dir"], m["ability"])]["n_same_as_base"] = tl["n_same_as_base"]
    inc = [m for m in inc if m["id"] not in dropped]; inc_ids = {m["id"] for m in inc}; skins_inc = sorted({(m["hero"], m["skin_dir"]) for m in inc})
    print("left out after export", dict(collections.Counter(dropped.values())), "kept", len(inc), flush=True)
    # ---------------- top-level manifests. Paths point into the exported dataset.
    with open(f"{DN}/manifest_ability.jsonl", "w") as fh:
        for m in inc:
            k = (m["hero"], m["skin_dir"], m["ability"]); r = ok[k]; rb = ok[(m["hero"], "00_basedefault", m["ability"])]
            row = {"id": m["id"], "hero": m["hero"], "skin_dir": m["skin_dir"], "ability": m["ability"], "split": m["split"], "hero_split": m["hero_split"],
                   "target": f"{m['hero']}/{m['skin_dir']}/{m['ability']}/sequence.wav", "source": f"{m['hero']}/00_basedefault/{m['ability']}/sequence.wav",
                   "target_timeline": f"{m['hero']}/{m['skin_dir']}/{m['ability']}/timeline.json", "source_timeline": f"{m['hero']}/00_basedefault/{m['ability']}/timeline.json",
                   "target_meta": f"{m['hero']}/{m['skin_dir']}/{m['ability']}/meta.json", "splash": f"{m['hero']}/{m['skin_dir']}/splash.jpg", "video": (f"{m['hero']}/{m['skin_dir']}/{m['ability']}/video.mp4" if r["has_video"] else None),
                   "tgt_dur": m["duration_s"], "src_dur": m["base_duration_s"], "n_windows": m["n_windows"], "n_skeleton_windows": m["n_skeleton_windows"], "n_filled": r["n_filled"], "n_empty": r["n_empty"], "n_inserted": m["n_inserted"],
                   "layout_identical_to_base": m["layout_identical_to_base"], "alignment_status": r["alignment_status"], "occupancy": r["occupancy"], "source_occupancy": rb["occupancy"], "n_same_as_base": r["n_same_as_base"], "n_replaced": m["n_replaced"], "n_added": m["n_added"], "n_inherited": m["n_inherited"], "n_silent": m["n_silent"],
                   "n_truncated_loops": m["n_truncated_loops"], "n_truncated_to_window": m["n_truncated_to_window"], "n_unknown_order": m["n_unknown_order"],
                   "target_sha256": r["sha"], "source_sha256": rb["sha"], "root_spell": m["root_spell"], "cast_time_s": m["cast_time_s"]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Slot pairs come only from included sequences. Paths point to the exported slot wav files.
    n_pairs = 0; c_pair_split = collections.Counter(); c_pair_rel = collections.Counter()
    TLC = {}
    def tlw(hero, sd, ab):
        k = (hero, sd, ab)
        if k not in TLC: TLC[k] = {w["slot_id"]: w for w in json.load(open(f"{DN}/{hero}/{sd}/{ab}/timeline.json"))["windows"]}
        return TLC[k]
    with open(f"{DN}/manifest_slot_pairs.jsonl", "w") as fh:
        for l in open(f"{ROOT}/manifest_slot_pairs_train_eval.jsonl"):
            p = json.loads(l)
            if f"{p['hero']}__{p['skin_dir']}__{p['ability']}" not in inc_ids: continue
            sw = tlw(p["hero"], p["skin_dir"], p["ability"]).get(p["slot_id"]); bw = tlw(p["hero"], "00_basedefault", p["ability"]).get(p["slot_id"])
            if not sw or not bw or sw["is_empty"] or bw["is_empty"] or not sw.get("slot_wav") or not bw.get("slot_wav"): continue   # The slot has no window in the sequence, so there is no pair.
            row = {"id": p["id"], "hero": p["hero"], "skin_dir": p["skin_dir"], "ability": p["ability"], "split": p["split"], "hero_split": p["hero_split"], "slot_id": p["slot_id"],
                   "stage": p["stage"], "stage_rank": p["stage_rank"], "phase_source": p["phase_source"], "source_kind": p["source_kind"], "relation": p["relation"],
                   "base_event": p["base_event"], "skin_event": p["skin_event"], "base_n_variants": p["base_n_variants"], "skin_n_variants": p["skin_n_variants"],
                   "source": f"{p['hero']}/00_basedefault/{p['ability']}/{bw['slot_wav']}", "target": f"{p['hero']}/{p['skin_dir']}/{p['ability']}/{sw['slot_wav']}",
                   "src_dur": bw["placed_duration_s"], "tgt_dur": sw["placed_duration_s"], "src_original_dur": p["base_dur"], "tgt_original_dur": p["skin_dur"],
                   "window_len_s": p["window_len_s"], "window_rule": p["window_rule"], "loop_slot": p["loop_slot"], "base_window_index": bw["index"], "skin_window_index": sw["index"],
                   "src_truncated": bool(bw["truncated_loop"] or bw["truncated_to_window"]), "tgt_truncated": bool(sw["truncated_loop"] or sw["truncated_to_window"]),
                   "splash": f"{p['hero']}/{p['skin_dir']}/splash.jpg"}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); n_pairs += 1; c_pair_split[p["split"]] += 1; c_pair_rel[p["relation"]] += 1
    # splits
    sk = {}
    for hero, sd in skins_inc: sk[f"{hero}/{sd}"] = dict(SPLITS[f"{hero}/{sd}"])
    for hero, _ in base_needed: sk[f"{hero}/00_basedefault"] = dict(SPLITS[f"{hero}/00_basedefault"])
    cnt = collections.Counter(v["split"] for v in sk.values())
    json.dump({"note": "skin-level split; skins that share an audio bank are in the same split; only the included skins and base skins are listed; the hero-level split is in splits_by_hero.json", "counts": dict(cnt), "skins": sk}, open(f"{DN}/splits.json", "w"), ensure_ascii=False, indent=1)
    shutil.copyfile(f"{ROOT}/splits_by_hero.json", f"{DN}/splits_by_hero.json"); shutil.copyfile(f"{ROOT}/slot_windows.jsonl", f"{DN}/slot_windows.jsonl")
    with open(f"{DN}/manifest_truncated_windows.jsonl", "w") as fh:   # Only truncated windows of included sequences are kept.
        for l in open(f"{ROOT}/manifest_truncated_windows.jsonl"):
            r = json.loads(l)
            if (r["hero"], r["skin_dir"], r["ability"]) in ok: fh.write(l)
    # ---------------- _excluded.jsonl and completeness
    slots = {}
    for hero, sd in set(skins_inc) | {(m["hero"], m["skin_dir"]) for m in ma_all} | {(h, "00_basedefault") for h, _ in skins_inc}:
        slots[(hero, sd)] = json.load(open(f"{ROOT}/slots/{hero}/{sd}.json"))
    ex = []
    reason_text = {"all_same_as_base": "every sounding window equals the base window byte for byte", "no_paired_window": "no window sounds on both the skin and the base skin", "identity": "identity: the skin sequence equals the base sequence byte for byte", "dup_with_train": "duplicate: a val or test target equals a training target or input byte for byte", "mostly_inherited": "whole skin excluded: at least 50% of the sounding slots in the five abilities reuse the base sound",
                 "dup_within_split": "duplicate: the same split has a byte-identical sequence, the one with the smallest id is kept", "no_split": "the skin is in no split", "over_model_limit": "the sequence is longer than the audio model accepts"}
    byskin = collections.defaultdict(list)
    for m in ma_all: byskin[(m["hero"], m["skin_dir"])].append(m)
    # Skins excluded as a whole and skins without a split.
    skins_all = sorted(byskin)
    skin_status = {}
    for k in skins_all:
        rows = byskin[k]
        if all(r["mostly_inherited"] for r in rows): skin_status[k] = "mostly_inherited"
        elif all(r["no_split"] for r in rows): skin_status[k] = "no_split"
        elif k in set(skins_inc): skin_status[k] = "included"
        else: skin_status[k] = "all_sequences_excluded"
    for k, st in skin_status.items():
        if st == "included": continue
        rows = byskin[k]
        ex.append({"kind": "skin", "hero": k[0], "skin_dir": k[1], "split": rows[0]["split"], "reason": st, "reason_text": reason_text.get(st, "all sequences of this skin are excluded, see the sequence rows"),
                   "inherited_ratio": rows[0].get("skin_inherited_ratio"), "n_sequences": len(rows), "abilities": [r["ability"] for r in rows]})
    for m in ma_all:
        if m["excluded_reason"]:
            ex.append({"kind": "sequence", "id": m["id"], "hero": m["hero"], "skin_dir": m["skin_dir"], "ability": m["ability"], "split": m["split"], "reasons": m["excluded_reason"],
                       "reasons_text": [reason_text[x] for x in m["excluded_reason"]], "dup_of": m.get("dup_of"), "skin_status": skin_status[(m["hero"], m["skin_dir"])]})
        elif m["id"] in dropped:
            ex.append({"kind": "sequence", "id": m["id"], "hero": m["hero"], "skin_dir": m["skin_dir"], "ability": m["ability"], "split": m["split"], "reasons": [dropped[m["id"]]],
                       "reasons_text": [reason_text[dropped[m["id"]]]], "skin_status": skin_status[(m["hero"], m["skin_dir"])]})
    for l in open(f"{ROOT}/manifest_unpaired.jsonl"):
        u = json.loads(l); ex.append({"kind": "sequence", "id": u["id"], "hero": u["hero"], "skin_dir": u["skin_dir"], "ability": u["ability"], "split": u["split"], "reasons": ["base_silent"], "reasons_text": ["the base skin is silent for this ability, so there is no pair"], "skin_status": skin_status.get((u["hero"], u["skin_dir"]))})
    # Completeness covers every included skin and the five abilities.
    inc_set = {(m["hero"], m["skin_dir"], m["ability"]) for m in inc}
    ma_idx = {m["id"]: m for m in ma_all}
    unp = {json.loads(l)["id"] for l in open(f"{ROOT}/manifest_unpaired.jsonl")}
    comp_rows = []; miss_c = collections.Counter(); n_full = 0
    for hero, sd in skins_inc:
        d = slots[(hero, sd)]; b = slots[(hero, "00_basedefault")]
        st = {}
        for a in AB5:
            if (hero, sd, a) in inc_set: st[a] = "included"; continue
            mid = f"{hero}__{sd}__{a}"
            if mid in dropped: st[a] = "excluded:" + dropped[mid]; continue
            if mid in ma_idx: st[a] = "excluded:" + "+".join(ma_idx[mid]["excluded_reason"]); continue
            if mid in unp: st[a] = "base_silent"; continue
            bs = b["abilities"][a]["slots"]; ss = d["abilities"][a]["slots"]
            if not any(snd(s) for s in bs): st[a] = "base_silent"
            elif not any(snd(s) for s in ss):
                rels = collections.Counter(s.get("relation") for s in ss)
                st[a] = "dangling" if rels.get("dangling silent", 0) >= rels.get("silent in skin", 0) and rels.get("dangling silent", 0) > 0 else "skin_silent"
            else: st[a] = "not_in_manifest"
        n_inc = sum(1 for v in st.values() if v == "included")
        if n_inc == 5: n_full += 1
        for a, v in st.items():
            if v != "included": miss_c[v.split(":")[0]] += 1
        comp_rows.append({"hero": hero, "skin_dir": sd, "split": SPLITS[f"{hero}/{sd}"]["split"], "n_included": n_inc, "status": st})
    with open(f"{DN}/incomplete_skins.jsonl", "w") as fh:
        for r in comp_rows:
            if r["n_included"] < 5: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{DN}/_excluded.jsonl", "w") as fh:
        for r in ex: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    # ---------------- _stats.json
    seq_ok = [r for k, r in ok.items() if k[1] != "00_basedefault"]; base_ok = [r for k, r in ok.items() if k[1] == "00_basedefault"]
    stats = {"n_skins": len(skins_inc), "n_skins_by_split": dict(collections.Counter(SPLITS[f"{h}/{s}"]["split"] for h, s in skins_inc)), "n_heroes": len({h for h, _ in skins_inc}),
             "n_sequences": len(seq_ok), "n_sequences_by_split": dict(collections.Counter(m["split"] for m in inc)), "n_sequences_by_ability": dict(collections.Counter(m["ability"] for m in inc)),
             "n_base_sequences": len(base_ok), "n_slot_wavs": sum(r["n_slot"] for r in ok.values()), "n_windows_total": sum(r["n_windows"] for r in ok.values()), "n_empty_windows_skin": sum(r["n_empty"] for r in seq_ok),
             "n_pairs": n_pairs, "n_pairs_by_split": dict(c_pair_split), "n_pairs_by_relation": dict(c_pair_rel), "n_same_as_base_windows": sum(r.get("n_same_as_base", 0) for r in seq_ok),
             "occupancy": (lambda L: {"mean": round(sum(L) / len(L), 4), "p10": L[int(.1*len(L))], "p50": L[len(L)//2], "p90": L[int(.9*len(L))]})(sorted(r["occupancy"] for r in seq_ok)),
             "alignment_status": dict(collections.Counter(r["alignment_status"] for r in seq_ok)),
             "n_with_video": sum(1 for r in seq_ok if r["has_video"]),
             "total_audio_s": round(sum(r["duration_s"] for r in ok.values()), 1), "n_layout_identical_to_base": sum(1 for m in inc if m["layout_identical_to_base"]),
             "duration_quantiles_s": (lambda L: {"p50": L[len(L)//2], "p90": L[int(.9*len(L))], "p99": L[int(.99*len(L))], "max": L[-1]})(sorted(r["duration_s"] for r in seq_ok)),
             "excluded": dict(collections.Counter(r["kind"] + ":" + (r.get("reason") or "+".join(r.get("reasons", []))) for r in ex)),
             "n_excluded_skins": sum(1 for r in ex if r["kind"] == "skin"), "n_excluded_sequences": sum(1 for r in ex if r["kind"] == "sequence"),
             "completeness": {"n_skins": len(comp_rows), "n_full5": n_full, "share_full5": round(n_full / len(comp_rows), 4), "n_included_hist": dict(collections.Counter(r["n_included"] for r in comp_rows)), "missing_by_reason": dict(miss_c)},
             "errors": bad, "seconds": round(time.time() - t0)}
    json.dump(stats, open(f"{DN}/_stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False)[:2500], flush=True)
