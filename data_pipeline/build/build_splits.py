#!/usr/bin/env python3
"""Write the skin-level split.
skins.csv gives the split of every skin in the paper. Skins that load the same audio bank or play the same skin audio file form a group, and a group goes to one split.
Reads ROOT/slots, skins.csv and the hero list. Writes ROOT/splits.json.
Run it after build_slots.py."""
import os, re, sys, json, glob, csv, collections
ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
HERO_LIST = os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))
SKIN_LIST = os.environ.get("SFX_SKIN_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "skins.csv"))
S = f"{ROOT}/slots"
AB5 = ["ability_q", "ability_w", "ability_e", "ability_r", "passive"]
HEROES = [l.strip() for l in open(HERO_LIST) if l.strip()]

skins = {}
for h in HEROES:
    for f in glob.glob(f"{S}/{h}/*.json"):
        if f.endswith("_hero.json"): continue
        d = json.load(open(f)); skins[(h, d["skin_dir"])] = d
if not skins: sys.exit(f"no slot tables in {S}; run build_slots.py first")
print("loaded", len(skins), flush=True)

sp = {}
for r in csv.DictReader(open(SKIN_LIST)):
    if r["split"] in ("train", "val", "test"): sp[(r["hero"], r["skin_dir"])] = r["split"]
own = {}
for (h, sd), d in skins.items(): own[(h, f"skin{d['skin_no']:02d}" if d["skin_no"] else "base")] = sd
parent = {}
def find(x):
    while parent.get(x, x) != x: x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
owners = collections.defaultdict(set)
wav_owner = {}
for (h, sd), d in skins.items():   # Two skins whose sounding slots use the same wav of a skin bank go to one group.
    if d["skin_no"] == 0: continue
    for a in AB5:
        for s in d["abilities"][a]["slots"]:
            e = s.get("skin_event")
            if e and e.get("wav") and not (e.get("bank") or "").endswith("__base"):
                o = wav_owner.get((h, e["wav"]))
                if o and o != sd: union((h, sd), (h, o))
                else: wav_owner[(h, e["wav"])] = sd
for (h, sd), d in skins.items():   # A skin that loads the bank of another skin goes to the group of that skin.
    if d["skin_no"] == 0: continue
    for u in d["bank_units"]:
        if u["vo"]: continue
        for k in u["bank_keys"]:
            m = re.match(r"^(.+?)__(skin\d+)$", k)
            if m and m.group(2) != f"skin{d['skin_no']:02d}" and (h, m.group(2)) in own:
                o = own[(h, m.group(2))]; union((h, sd), (h, o)); owners[find((h, sd))].add((h, o))
groups = collections.defaultdict(set)
for (h, sd) in list(skins):
    if skins[(h, sd)]["skin_no"] == 0: continue
    r = find((h, sd))
    if r != (h, sd) or any(find(x) == (h, sd) for x in skins if x != (h, sd)): groups[r].add((h, sd))
splits = {}; cnt = collections.Counter(); unassigned = []; moved = []
group_split = {}
for r, members in groups.items():
    ow = [m for m in members if m in {o for os_ in owners.values() for o in os_}] or sorted(members, key=lambda x: skins[x]["skin_no"])
    votes = collections.Counter(sp.get(m, "unassigned") for m in ow)
    best = sorted(votes.items(), key=lambda kv: (-kv[1], min(skins[m]["skin_no"] for m in ow if sp.get(m, "unassigned") == kv[0])))[0][0]
    for m in members: group_split[m] = (best, sorted(f"{x[1]}" for x in members), sorted(f"{x[1]}" for x in ow))
for (h, sd), d in sorted(skins.items()):
    if d["skin_no"] == 0: splits[f"{h}/{sd}"] = {"hero": h, "skin_dir": sd, "split": "base", "source": "base skin, shared by all splits as the input"}; cnt["base"] += 1; continue
    s = sp.get((h, sd))
    if (h, sd) in group_split:
        gs, mem, ow = group_split[(h, sd)]
        rec = {"hero": h, "skin_dir": sd, "split": gs, "source": f"group of skins that share audio: members {mem}, split taken from {ow}", "listed_split": s or "unassigned", "shared_audio_group": mem}
        if s != gs: moved.append((h, sd, s, gs))
        splits[f"{h}/{sd}"] = rec; cnt[gs] += 1; continue
    if s: splits[f"{h}/{sd}"] = {"hero": h, "skin_dir": sd, "split": s, "source": "skins.csv"}; cnt[s] += 1
    else: splits[f"{h}/{sd}"] = {"hero": h, "skin_dir": sd, "split": "unassigned", "source": "no split in skins.csv"}; cnt["unassigned"] += 1; unassigned.append(f"{h}/{sd}")
json.dump({"note": "skin-level split from skins.csv; skins that share audio go to one split; base skins are marked base; skins without a split are marked unassigned; the hero-level split is in splits_by_hero.json",
           "counts": dict(cnt), "moved_by_group": [{"hero": h, "skin_dir": sd, "from": a, "to": b} for h, sd, a, b in moved], "skins": splits}, open(f"{ROOT}/splits.json", "w"), ensure_ascii=False, indent=1)
print("splits", dict(cnt), "groups", len(groups), "moved by a group", len(moved), "unassigned", len(unassigned), flush=True)
