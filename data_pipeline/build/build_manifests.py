#!/usr/bin/env python3
"""List the sequences and the slot pairs, and mark the ones that the dataset leaves out.
A sequence is left out when it equals the base sequence byte for byte, when a validation or test target equals a training file, when the skin reuses the base sound in at least half of its sounding slots, when the same split already holds the same target, when the skin has no split, or when the sequence is longer than the audio model accepts.
Reads ROOT/slots, ROOT/audio, ROOT/splits.json and the hero list.
Writes ROOT/manifest_ability.jsonl with every sequence, manifest_ability_train_eval.jsonl with the sequences that are kept, manifest_slot_pairs.jsonl and manifest_slot_pairs_train_eval.jsonl, manifest_skin_added.jsonl, manifest_unpaired.jsonl, manifest_not_played.jsonl, manifest_truncated_windows.jsonl, splits_by_hero.json and manifest_summary.json.
Run it after build_audio.py and before export_dataset.py."""
import os, sys, json, glob, hashlib, collections, random
from multiprocessing import Pool
ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
HERO_LIST = os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))
S, A = f"{ROOT}/slots", f"{ROOT}/audio"
AB5 = ["ability_q", "ability_w", "ability_e", "ability_r", "passive"]
HEROES = [l.strip() for l in open(HERO_LIST) if l.strip()]
SPJ = json.load(open(f"{ROOT}/splits.json")); SPLITS = SPJ["skins"]
PAIR_REL = {"replacement", "merged", "split", "merged+split", "replacement (moved to another resource key)"}
NOT_PLAYED = {"fallback duplicate (not played)"}
INHERIT = {"inherited from base", "inherited from base (refers to another base name)"}

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def md5(p, _c={}):
    if p in _c: return _c[p]
    h = hashlib.md5(open(p, "rb").read()).hexdigest() if p and os.path.isfile(p) else None
    _c[p] = h; return h

skins = {}
for hero in HEROES:
    for f in sorted(glob.glob(f"{S}/{hero}/*.json")):
        if f.endswith("_hero.json"): continue
        d = json.load(open(f))
        if d.get("error"): continue
        skins[(hero, d["skin_dir"])] = d
def snd(s): return bool(s.get("skin_event") and s["skin_event"].get("wav")) and s.get("relation") not in NOT_PLAYED

seq_wavs = sorted(glob.glob(f"{A}/*/*/*.wav"))
if not skins or not seq_wavs: sys.exit(f"no slot tables in {S} or no sequences in {A}; run build_slots.py and build_audio.py first")
with Pool(int(os.environ.get("NPROC", "16"))) as pool: shas = pool.map(sha, seq_wavs, chunksize=32)
SHA = dict(zip(seq_wavs, shas))
print("sha256 of", len(SHA), "sequence wavs", flush=True)
def content_hash(tl):
    """Hash of the list of slot ids and source file hashes of all windows. It does not depend on the layout."""
    return hashlib.sha256(json.dumps([(w["slot_id"], w.get("source_wav_sha256")) for w in tl["windows"]]).encode()).hexdigest()
TL = {}
def tl_of(wav):
    if wav not in TL: TL[wav] = json.load(open(wav[:-4] + ".json"))
    return TL[wav]

# ---------------- hero-level split
random.seed(20260911)
nskin = collections.Counter(); nval = collections.Counter(); ntest = collections.Counter()
for k, v in SPLITS.items():
    if v["split"] == "base": continue
    nskin[v["hero"]] += 1; nval[v["hero"]] += v["split"] == "val"; ntest[v["hero"]] += v["split"] == "test"
n_target = round(len(HEROES) * 0.08)
order = sorted(HEROES, key=lambda h: (-(nval[h] + ntest[h]), -nskin[h], random.random()))
hero_split = {}; c = collections.Counter()
for h in order:
    if nskin[h] == 0: hero_split[h] = "train"; c["train"] += 1; continue
    pref = "val" if nval[h] > ntest[h] else "test" if ntest[h] > nval[h] else random.choice(["val", "test"])
    other = "test" if pref == "val" else "val"
    if c[pref] < n_target: hero_split[h] = pref; c[pref] += 1
    elif c[other] < n_target and (nval[h] + ntest[h]) > 0: hero_split[h] = other; c[other] += 1
    else: hero_split[h] = "train"; c["train"] += 1
compat = collections.Counter()
for k, v in SPLITS.items():
    if v["split"] in ("train", "val", "test"): compat[(v["split"], hero_split[v["hero"]])] += 1
json.dump({"note": "hero-level split: a hero goes to one split with its base skin and all its skins; val and test each take about 8% of the heroes, and heroes with many val or test skins in the skin-level split are preferred; seed 20260911; the skin-level split is in splits.json",
           "n_heroes": dict(c), "n_target_val_test": n_target, "compat_skin_split_vs_hero_split": {f"{a}->{b}": v for (a, b), v in sorted(compat.items())},
           "heroes": {h: {"split": hero_split[h], "n_skins": nskin[h], "n_val_skins_skinlevel": nval[h], "n_test_skins_skinlevel": ntest[h]} for h in HEROES}},
          open(f"{ROOT}/splits_by_hero.json", "w"), ensure_ascii=False, indent=1)
print("hero split", dict(c), flush=True)

# ---------------- skins that mostly reuse the base sound
mostly_inh = {}
for (hero, sd), d in skins.items():
    if d["skin_no"] == 0: continue
    tot = inh = 0
    for a in AB5:
        for s_ in d["abilities"][a]["slots"]:
            if snd(s_): tot += 1; inh += s_.get("relation") in INHERIT
    if tot > 0 and inh / tot >= 0.5: mostly_inh[(hero, sd)] = (inh, tot)
print("mostly_inherited skins", len(mostly_inh), flush=True)

# ---------------- manifest_ability, all sequences
recs = []; unpaired = []; not_played = []
for (hero, sd), d in sorted(skins.items()):
    if d["skin_no"] == 0: continue
    split = SPLITS.get(f"{hero}/{sd}", {}).get("split")
    for a in AB5:
        sl = d["abilities"][a]["slots"]
        skin_wav = f"{A}/{hero}/{sd}/{a}.wav"; base_wav = f"{A}/{hero}/00_basedefault/{a}.wav"
        has_skin = os.path.isfile(skin_wav); has_base = os.path.isfile(base_wav)
        tl = tl_of(skin_wav) if has_skin else None; btl = tl_of(base_wav) if has_base else None
        widx = {w["slot_id"]: w["index"] for w in tl["windows"]} if tl else {}
        bidx = {w["slot_id"]: w["index"] for w in btl["windows"]} if btl else {}
        smap = []
        for s in sl:
            be, se = s.get("base_event"), s.get("skin_event")
            smap.append({"slot_id": s["slot_id"], "stage": s["stage"], "stage_rank": s["stage_rank"], "phase_source": s.get("phase_source"), "source_kind": s["source"]["kind"], "relation": s.get("relation"),
                         "base_event": be["name"] if be else None, "base_wav": be["wav"] if be else None, "base_dur": be.get("duration_s") if be else None, "base_n_variants": be.get("n_variants") if be else None,
                         "skin_event": se["name"] if se else None, "skin_wav": se["wav"] if se else None, "skin_dur": se.get("duration_s") if se else None, "skin_n_variants": se.get("n_variants") if se else None,
                         "window_len_s": s.get("window_len_s"), "window_rule": s.get("window_rule"), "loop_slot": s.get("loop_slot"), "canonical_len_s": s.get("canonical_len_s"), "n_skins_measured": s.get("n_skins_measured"), "max_over_median": s.get("max_over_median"),
                         "skin_window_index": widx.get(s["slot_id"]), "base_window_index": bidx.get(s["slot_id"]), "primary_ability": s.get("primary_ability")})
            if s.get("relation") in NOT_PLAYED:
                not_played.append({"id": f"{hero}__{sd}__{a}__{s['slot_id']}", "hero": hero, "skin_dir": sd, "ability": a, "split": split, "slot_id": s["slot_id"], "skin_event": se["name"] if se else None, "skin_wav": se["wav"] if se else None, "why": s.get("fallback_dup_why")})
        rc = collections.Counter(x["relation"] for x in smap)
        if has_skin and has_base:
            rec = {"id": f"{hero}__{sd}__{a}", "hero": hero, "skin_dir": sd, "ability": a, "split": split, "hero_split": hero_split[hero],
                   "skin_audio": skin_wav, "skin_timeline": skin_wav[:-4] + ".json", "base_audio": base_wav, "base_timeline": base_wav[:-4] + ".json",
                   "target_sha256": SHA[skin_wav], "input_sha256": SHA[base_wav], "is_identity": SHA[skin_wav] == SHA[base_wav], "dup_with_train": False, "dup_within_split": False, "dup_of": None, "no_split": split not in ("train", "val", "test"),
                   "mostly_inherited": (hero, sd) in mostly_inh, "skin_inherited_ratio": (round(mostly_inh[(hero, sd)][0] / mostly_inh[(hero, sd)][1], 3) if (hero, sd) in mostly_inh else None), "excluded_reason": [],
                   "duration_s": tl["duration_s"], "base_duration_s": btl["duration_s"], "n_windows": tl["n_windows"], "n_skeleton_windows": tl["n_skeleton_windows"], "n_filled": tl["n_filled"], "n_empty": tl["n_empty"], "n_inserted": tl["n_inserted"],
                   "layout_identical_to_base": tl["layout_identical_to_base"], "alignment_status": tl["alignment_status"], "occupancy": tl["occupancy"], "base_occupancy": btl["occupancy"], "over_model_limit": tl["over_model_limit"] or btl["over_model_limit"],
                   "content_hash": content_hash(tl), "base_content_hash": content_hash(btl), "is_identity_content": content_hash(tl) == content_hash(btl),
                   "n_truncated_loops": tl["n_truncated_loops"], "n_truncated_to_window": tl["n_truncated_to_window"], "n_repeat": tl["n_repeat"], "n_unknown_order": tl["n_unknown_order"],
                   "spell_names": d["abilities"][a]["spell_names"], "root_spell": d["abilities"][a]["root_spell"], "cast_time_s": d["abilities"][a]["cast_time_s"],
                   "n_slots": len(smap), "n_replaced": sum(rc[k] for k in PAIR_REL), "n_added": rc["added by skin"], "n_inherited": sum(rc[k] for k in INHERIT),
                   "n_silent": rc["dangling silent"] + rc["dangling silent (base and skin both silent)"] + rc["silent in skin"], "n_not_played": sum(rc[k] for k in NOT_PLAYED), "slot_map": smap}
            recs.append(rec)
        elif has_skin and not has_base:
            unpaired.append({"id": f"{hero}__{sd}__{a}", "hero": hero, "skin_dir": sd, "ability": a, "split": split, "skin_audio": skin_wav, "skin_timeline": skin_wav[:-4] + ".json",
                             "why": "the base skin has no sounding slot for this ability, so there is no pair; the skin sequence stays under audio/", "n_skin_sounding_slots": sum(1 for s in sl if snd(s)),
                             "skin_events": [s["skin_event"]["name"] for s in sl if snd(s)][:12]})
train_sha = set()
for r in recs:
    if r["split"] == "train": train_sha.add(r["target_sha256"]); train_sha.add(r["input_sha256"])
for r in recs:
    if r["split"] != "train" and r["target_sha256"] in train_sha: r["dup_with_train"] = True
# Byte-identical targets inside one split: only the one with the smallest id is kept. Sequences that are already left out for another reason do not count.
seen_sha = {}
for r in sorted(recs, key=lambda r: r["id"]):
    if r["is_identity"] or r["dup_with_train"] or r["mostly_inherited"] or r["no_split"]: continue
    k = (r["split"], r["target_sha256"])
    if k in seen_sha: r["dup_within_split"] = True; r["dup_of"] = seen_sha[k]
    else: seen_sha[k] = r["id"]
fa = open(f"{ROOT}/manifest_ability.jsonl", "w"); fa2 = open(f"{ROOT}/manifest_ability_train_eval.jsonl", "w")
c_all = collections.Counter(); c_clean = collections.Counter(); c_ex = collections.defaultdict(collections.Counter); seq_by_ab = collections.Counter(); n_aligned = 0
for r in recs:
    if r["is_identity"]: r["excluded_reason"].append("identity")
    if r["dup_with_train"]: r["excluded_reason"].append("dup_with_train")
    if r["mostly_inherited"]: r["excluded_reason"].append("mostly_inherited")
    if r["dup_within_split"]: r["excluded_reason"].append("dup_within_split")
    if r["no_split"]: r["excluded_reason"].append("no_split")
    if r["over_model_limit"]: r["excluded_reason"].append("over_model_limit")
    fa.write(json.dumps(r, ensure_ascii=False) + "\n"); c_all[r["split"]] += 1; seq_by_ab[r["ability"]] += 1
    for x in r["excluded_reason"]: c_ex[x][r["split"]] += 1
    if not r["excluded_reason"]:
        rr = dict(r); rr.pop("slot_map"); fa2.write(json.dumps(rr, ensure_ascii=False) + "\n"); c_clean[r["split"]] += 1; n_aligned += r["layout_identical_to_base"]
fa.close(); fa2.close()
with open(f"{ROOT}/manifest_unpaired.jsonl", "w") as fh:
    for u in unpaired: fh.write(json.dumps(u, ensure_ascii=False) + "\n")
with open(f"{ROOT}/manifest_not_played.jsonl", "w") as fh:
    for u in not_played: fh.write(json.dumps(u, ensure_ascii=False) + "\n")
print("ability", dict(c_all), "excluded", {k: dict(v) for k, v in c_ex.items()}, "clean", dict(c_clean), "aligned", n_aligned, "unpaired", len(unpaired), "not_played", len(not_played), flush=True)
seq_excluded = {r["id"] for r in recs if r["excluded_reason"]}
n_ident_mismatch = sum(1 for r in recs if r["is_identity"] != r["is_identity_content"])
print("identity byte vs content mismatch", n_ident_mismatch, flush=True)
# Windows whose sound was cut.
n_tr = 0
with open(f"{ROOT}/manifest_truncated_windows.jsonl", "w") as fh:
    for f in sorted(glob.glob(f"{A}/*/*/*.json")):
        if "/_summary" in f: continue
        t = json.load(open(f))
        for w in t["windows"]:
            if w["truncated_loop"] or w["truncated_to_window"]:
                fh.write(json.dumps({"hero": t["hero"], "skin_dir": t["skin_dir"], "ability": t["ability"], "split": t["split"], "window_index": w["index"], "slot_id": w["slot_id"], "event_name": w["event_name"],
                                     "original_duration_s": w["original_duration_s"], "placed_duration_s": w["placed_duration_s"], "window_len_s": w["window_len_s"], "window_rule": w["window_rule"],
                                     "truncation_reason": w["truncation_reason"], "loop_reason": w["loop_reason"], "sequence_excluded": f"{t['hero']}__{t['skin_dir']}__{t['ability']}" in seq_excluded}, ensure_ascii=False) + "\n"); n_tr += 1
print("truncated windows", n_tr, flush=True)

# ---------------- manifest_slot_pairs
fp = open(f"{ROOT}/manifest_slot_pairs.jsonl", "w"); fp2 = open(f"{ROOT}/manifest_slot_pairs_train_eval.jsonl", "w"); fs = open(f"{ROOT}/manifest_skin_added.jsonl", "w")
n_pair = n_ident = n_dup_row = n_pair_clean = n_added = n_added_dup = n_pair_nowav = 0
rel_c = collections.Counter(); pair_split = collections.Counter(); kind_c = collections.Counter(); pairs_by_ab = collections.Counter(); clean_split = collections.Counter()
train_pair_sha = set(); pair_rows = []
for (hero, sd), d in sorted(skins.items()):
    if d["skin_no"] == 0: continue
    split = SPLITS.get(f"{hero}/{sd}", {}).get("split")
    for a in AB5:
        seen_combo = {}; seen_added_ev = {}
        skin_wav = f"{A}/{hero}/{sd}/{a}.wav"; base_wav = f"{A}/{hero}/00_basedefault/{a}.wav"
        widx = {w["slot_id"]: w for w in tl_of(skin_wav)["windows"]} if os.path.isfile(skin_wav) else {}
        bidx = {w["slot_id"]: w for w in tl_of(base_wav)["windows"]} if os.path.isfile(base_wav) else {}
        for s in d["abilities"][a]["slots"]:
            be, se = s.get("base_event"), s.get("skin_event"); rel = s.get("relation")
            if rel in PAIR_REL and be and se and be.get("wav") and se.get("wav"):
                ident = md5(be["wav"]) == md5(se["wav"])
                combo = (be["name"], se["name"]); dup_of = seen_combo.get(combo)
                sw = widx.get(s["slot_id"]); bw = bidx.get(s["slot_id"])
                rec = {"id": f"{hero}__{sd}__{a}__{s['slot_id']}", "hero": hero, "skin_dir": sd, "ability": a, "split": split, "hero_split": hero_split[hero],
                       "slot_id": s["slot_id"], "stage": s["stage"], "stage_rank": s["stage_rank"], "source_kind": s["source"]["kind"], "relation": rel,
                       "base_event": be["name"], "base_wav": be["wav"], "base_dur": be["duration_s"], "base_n_variants": be["n_variants"],
                       "skin_event": se["name"], "skin_wav": se["wav"], "skin_dur": se["duration_s"], "skin_n_variants": se["n_variants"],
                       "loop_or_persistent": bool(s.get("persistent") or se.get("loop")), "loop_slot": s.get("loop_slot"), "branch_group": s.get("branch_group"),
                       "identical_wav": ident, "is_identical_pair": ident, "dup_pair_of": dup_of, "dup_with_train": False, "mostly_inherited": (hero, sd) in mostly_inh,
                       "sequence_excluded": f"{hero}__{sd}__{a}" in seq_excluded, "excluded_reason": [],
                       "window_len_s": s.get("window_len_s"), "window_rule": s.get("window_rule"), "canonical_len_s": s.get("canonical_len_s"), "n_skins_measured": s.get("n_skins_measured"), "max_over_median": s.get("max_over_median"), "canonical_len_in_audio_s": s.get("canonical_len_in_audio_s"),
                       "skin_window_index": sw["index"] if sw else None, "base_window_index": bw["index"] if bw else None,
                       "skin_placed_duration_s": sw["placed_duration_s"] if sw else None, "base_placed_duration_s": bw["placed_duration_s"] if bw else None,
                       "skin_in_sequence": bool(sw and not sw["is_empty"]), "base_in_sequence": bool(bw and not bw["is_empty"]),
                       "phase_source": s.get("phase_source"), "relation_detail": s.get("relation_detail"), "ability_how": s.get("ability_how"), "primary_ability": s.get("primary_ability")}
                if dup_of is None: seen_combo[combo] = rec["id"]
                pair_rows.append(rec)
                if split == "train": train_pair_sha.add(md5(se["wav"])); train_pair_sha.add(md5(be["wav"]))
            elif rel in PAIR_REL: n_pair_nowav += 1
            if rel == "added by skin" and se and se.get("wav"):
                dup_ev = seen_added_ev.get(se["id"]); sw = widx.get(s["slot_id"])
                fs.write(json.dumps({"id": f"{hero}__{sd}__{a}__{s['slot_id']}", "hero": hero, "skin_dir": sd, "ability": a, "split": split, "hero_split": hero_split[hero],
                                     "slot_id": s["slot_id"], "stage": s["stage"], "stage_rank": s["stage_rank"], "source_kind": s["source"]["kind"], "skin_event": se["name"],
                                     "skin_wav": se["wav"], "skin_dur": se["duration_s"], "skin_n_variants": se["n_variants"], "dup_event_of": dup_ev, "skin_window_index": sw["index"] if sw else None,
                                     "sequence_excluded": f"{hero}__{sd}__{a}" in seq_excluded}, ensure_ascii=False) + "\n")
                n_added += 1; n_added_dup += dup_ev is not None
                if dup_ev is None: seen_added_ev[se["id"]] = f"{hero}__{sd}__{a}__{s['slot_id']}"
n_pair_minh = n_pair_seqex = 0
for rec in pair_rows:
    if rec["split"] != "train" and md5(rec["skin_wav"]) in train_pair_sha: rec["dup_with_train"] = True
    if rec["is_identical_pair"]: rec["excluded_reason"].append("identical_pair")
    if rec["dup_pair_of"] is not None: rec["excluded_reason"].append("dup_pair_row")
    if rec["dup_with_train"]: rec["excluded_reason"].append("dup_with_train")
    if rec["mostly_inherited"]: rec["excluded_reason"].append("mostly_inherited"); n_pair_minh += 1
    if rec["sequence_excluded"]: rec["excluded_reason"].append("sequence_excluded"); n_pair_seqex += 1
    fp.write(json.dumps(rec, ensure_ascii=False) + "\n"); n_pair += 1; rel_c[rec["relation"]] += 1; pair_split[rec["split"]] += 1; pairs_by_ab[rec["ability"]] += 1; kind_c[rec["source_kind"]] += 1
    n_ident += rec["is_identical_pair"]; n_dup_row += rec["dup_pair_of"] is not None
    if not rec["excluded_reason"]:
        fp2.write(json.dumps(rec, ensure_ascii=False) + "\n"); n_pair_clean += 1; clean_split[rec["split"]] += 1
fp.close(); fp2.close(); fs.close()
n_dup_train_pairs = sum(1 for r in pair_rows if r["dup_with_train"])
n_base_seq = sum(1 for h in HEROES for a in AB5 if os.path.isfile(f"{A}/{h}/00_basedefault/{a}.wav"))
au = json.load(open(f"{A}/_summary.json")) if os.path.isfile(f"{A}/_summary.json") else {}
summ = {"ability_all": dict(c_all), "ability_excluded_by_reason": {k: dict(v) for k, v in c_ex.items()}, "ability_train_eval": dict(c_clean), "ability_train_eval_layout_identical_to_base": n_aligned,
        "identity_byte_vs_content_mismatch": n_ident_mismatch, "truncated_windows_rows": n_tr, "ability_train_eval_alignment_status": dict(collections.Counter(r["alignment_status"] for r in recs if not r["excluded_reason"])),
        "unpaired": len(unpaired), "not_played": len(not_played), "mostly_inherited_skins": len(mostly_inh), "mostly_inherited_skins_by_split": dict(collections.Counter(SPLITS.get(f"{h}/{sd}", {}).get("split") for (h, sd) in mostly_inh)),
        "pairs_all": n_pair, "pairs_identical": n_ident, "pairs_dup_rows": n_dup_row, "pairs_dup_with_train": n_dup_train_pairs, "pairs_mostly_inherited": n_pair_minh, "pairs_sequence_excluded": n_pair_seqex,
        "pairs_train_eval": n_pair_clean, "pairs_train_eval_split": dict(clean_split), "pairs_split": dict(pair_split), "pairs_rel": dict(rel_c), "pairs_kind": dict(kind_c),
        "pairs_nowav": n_pair_nowav, "added": n_added, "added_dup_event_rows": n_added_dup, "hero_split": dict(c), "n_base_sequences": n_base_seq, "audio_summary": au}
json.dump(summ, open(f"{ROOT}/manifest_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False)[:3000], flush=True)
