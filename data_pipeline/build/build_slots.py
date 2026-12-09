#!/usr/bin/env python3
"""Build one slot table per skin. A slot pairs a sound event of the base skin with the matching event of the skin.
Each slot records the relation between the two events, the stage and the ability.
Reads the definition files in ROOT/bins, the event lists in ROOT/banks, the hero list and the skin list skins.csv.
Writes ROOT/slots/<Hero>/<skin_dir>.json, one _hero.json per hero and _summary.json."""
import os, re, sys, json, glob, csv, time, collections, traceback
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spell_patterns import INTERNAL_SPELL_PATTERNS
from hashing import fnv1_32

ROOT = os.environ.get("SFX_BUILD_ROOT", "build_out")
HERO_LIST = os.environ.get("SFX_HERO_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes.txt"))
BINS, BANKS, OUT = f"{ROOT}/bins", f"{ROOT}/banks", f"{ROOT}/slots"
SKIN_LIST = os.environ.get("SFX_SKIN_LIST", os.path.join(os.path.dirname(os.path.abspath(__file__)), "skins.csv"))
SKIN_DIRS = collections.defaultdict(list)   # The skin folders of every hero. A folder name is the skin number followed by the skin name.
for _r in csv.DictReader(open(SKIN_LIST)): SKIN_DIRS[_r["hero"]].append(_r["skin_dir"])
HEROES = [l.strip() for l in open(HERO_LIST) if l.strip()]
ANIM_FPS = 30.0   # Animation frame numbers are converted to seconds at 30 frames per second.

NAME_TABLE = {}
KEY2DIR = {"Q": "ability_q", "W": "ability_w", "E": "ability_e", "R": "ability_r", "P": "passive",
           "BA": "basic_attack", "CRIT": "crit", "OTHER": "other"}
ABILITY_DIRS = ["ability_q", "ability_w", "ability_e", "ability_r", "passive", "basic_attack", "crit", "other"]
AB5 = ABILITY_DIRS[:5]

# Each event name suffix maps to a stage label and a sort rank. Loop, tick, aggro and alert stages sort after the hit.
QUALIFIERS = {"self", "other", "selfonly", "enemy", "ally", "minion", "all", "player", "champion", "lua", "monster", "tower",
              "structure", "normal", "empowered", "large", "medium", "small", "big", "tiny", "hitchamp"}
STAGE_SUFFIX = [
    ("onmissilelaunchend", ("projectile end", 2.6)), ("onmissilecast", ("projectile launch", 1.0)), ("missilecast", ("projectile launch", 1.0)),
    ("onhitlocation", ("hit", 2.0)), ("hitlocation", ("hit", 2.0)), ("oncastself", ("cast", 0.0)), ("oncastother", ("cast", 0.0)),
    ("onexpireself", ("end", 3.0)), ("onexpireenemy", ("end", 3.0)), ("onexpire", ("end", 3.0)), ("expire", ("end", 3.0)),
    ("onbuffupdate", ("buff period", 2.6)), ("buffonupdateaction", ("buff period", 2.6)), ("buffonactivate", ("buff start", 2.5)),
    ("onrecast", ("recast", 0.7)), ("recast", ("recast", 0.7)), ("windup", ("windup", 0.0)), ("fullcharge", ("charge full", 0.4)), ("onmissilelaunch", ("projectile launch", 1.0)), ("missilelaunch", ("projectile launch", 1.0)),
    ("onbuffdeactivate", ("buff end", 3.0)), ("buffdeactivate", ("buff end", 3.0)),
    ("onbuffactivate", ("buff start", 2.5)), ("buffactivate", ("buff start", 2.5)), ("onbuffcast", ("buff start", 2.5)), ("buffcast", ("buff start", 2.5)),
    ("onchannelend", ("channel end", 0.9)), ("onchannel", ("channel", 0.5)), ("channel", ("channel", 0.5)),
    ("oncastend", ("cast end", 0.8)), ("oncast", ("cast", 0.0)), ("cast", ("cast", 0.0)),
    ("onhit", ("hit", 2.0)), ("hit", ("hit", 2.0)),
    ("onmissilehit", ("hit", 2.0)), ("explosion", ("explosion", 2.1)), ("explode", ("explosion", 2.1)), ("explo", ("explosion", 2.1)),
    ("landing", ("landing", 2.0)), ("land", ("landing", 2.0)), ("impact", ("hit", 2.0)),
    ("tick", ("sustained tick", 2.6)), ("aggro", ("chase / aggro", 2.7)), ("alert", ("chase / aggro", 2.7)),
    ("loop", ("loop", 2.6)), ("start", ("start", 0.0)), ("end", ("end", 3.0)), ("stop", ("end", 3.0)),
    ("ondeath", ("death moment", 3.0)), ("death", ("death", 3.0)), ("spawn", ("spawn", 0.2)), ("idle", ("idle", 2.6)),
    ("leadin", ("recall lead-in", 0.0)), ("winddown", ("wind-down", 3.0)), ("swap", ("swap", 0.0)),
]
STAGE_WORDS = {  # Each keyword in a resource key maps to a stage. Loop, idle, tick and aggro stages sort after the hit.
    "cast": ("cast", 0.0), "cas": ("cast", 0.0), "charge": ("charge", 0.3), "channel": ("channel", 0.5),
    "mis": ("projectile travel", 1.5), "missile": ("projectile travel", 1.5), "proj": ("projectile travel", 1.5), "beam": ("projectile travel", 1.5),
    "hit": ("hit", 2.0), "tar": ("hit", 2.0), "impact": ("hit", 2.0), "explo": ("explosion", 2.1), "explosion": ("explosion", 2.1),
    "land": ("landing", 2.0), "landing": ("landing", 2.0), "ground": ("landing", 2.0),
    "buff": ("buff", 2.5), "aura": ("sustained", 2.6), "loop": ("loop", 2.6), "idle": ("idle", 2.6), "tick": ("sustained tick", 2.6),
    "aggro": ("chase / aggro", 2.7), "alert": ("chase / aggro", 2.7), "miss": ("no-hit", 2.0),
    "death": ("vanish", 3.0), "end": ("end", 3.0), "expire": ("end", 3.0), "deactivate": ("end", 3.0),
    "activate": ("activate", 2.5), "trap": ("deploy", 2.4), "spawn": ("spawn", 0.2), "ready": ("ready", 0.1),
}
MATERIALS = {"dirt", "water", "brush", "grass", "stone", "rock", "snow", "wood", "metal", "sand", "mud", "ice", "lava", "concrete",
             "default", "ground", "river", "terrain", "wall", "bush"}
KNOWN_ROLE_WORDS = ("missile", "mis", "root", "hit", "cast", "buff", "attack", "sound", "tar", "cas", "explo", "land", "wrapper",
                    "self", "pass", "charge", "zone", "shield", "dash", "beam", "wall", "slam", "spin", "trap", "mark", "aura",
                    "empower", "enemy", "ally", "child", "tick", "cloud", "wave", "bounce", "pull", "knock", "stun", "slow",
                    "heal", "loop", "activ", "deactiv", "channel", "recast", "ready", "end", "start", "big", "small", "tiny",
                    "hold", "fire", "shot", "return", "spawn", "grab", "leap", "jump", "swap", "toggle", "form", "stance")
ROLE_ALT = "|".join(KNOWN_ROLE_WORDS)
# A word in EXCL_HARD always excludes a name. A word in EXCL_SOFT excludes a name that has no ability marker.
EXCL_HARD = {"emote", "homeguard", "respawn", "champselect", "championselect", "death3d", "dance3d", "joke3d", "laugh3d", "taunt3d",
             "recall3d", "idle3d", "spawn3d", "respawn3d", "homeguard3d"}
EXCL_SOFT = {"recall", "dance", "joke", "laugh", "taunt", "death", "idle", "footstep", "footsteps", "movement", "respawn"}
SUB_KEYS = {"Passive": "P", "PASSIVE": "P", "BasicAttack": "BA", "Crit": "CRIT"}

def log(*a): print(*a, flush=True)

def name_tokens(s):
    """Split a name into lowercase words at underscores and case boundaries."""
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s or "")
    s2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s2)
    return [t for t in re.split(r"[_\s\-\.]+", s2.lower()) if t]

def excl_words(s):
    toks = set(name_tokens(s)) | set(t for t in re.split(r"[_\s\-\.]+", (s or "").lower()) if t)
    hard = [t for t in toks if t in EXCL_HARD or (t.endswith("3d") and len(t) > 2)]
    soft = [t for t in toks if t in EXCL_SOFT]
    return hard, soft

# ---------------------------------------------------------------- load bins
def load_hero_bins(hero):
    idx = json.load(open(f"{BINS}/{hero}/index.json"))
    entries, origin, linked_of = {}, {}, {}
    per_bin = {}
    for b in idx["bins"]:
        if b["error"] or not b["json"]: continue
        d = json.load(open(f"{BINS}/{hero}/{b['json']}"))
        linked_of[b["path"]] = d.get("__linked", [])
        per_bin[b["path"]] = d
        for k, v in d.items():
            if k.startswith("__") or not isinstance(v, dict): continue
            if k in entries and entries[k] is not v:
                origin.setdefault(k + "#dup", []).append(b["path"])
            entries[k] = v; origin[k] = b["path"]
    return idx, entries, origin, per_bin

def etype(v): return v.get("__type") if isinstance(v, dict) else None

def find_char_record(entries, char):
    cands = [(k, v) for k, v in entries.items() if etype(v) == "CharacterRecord"]
    for k, v in cands:
        if k.lower().startswith(f"characters/{char}/") and v.get("spellNames"): return k, v, cands
    for k, v in cands:
        if v.get("spellNames") and len(v["spellNames"]) >= 4: return k, v, cands
    return (cands[0] if cands else (None, None)) + (cands,)

# ---------------------------------------------------------------- name -> key
def hero_key_marker(token, hero, char):
    """Find a hero name followed by an ability key letter or by Passive. Without an underscore the key letter must be uppercase. The marker must end at a word boundary."""
    for h in sorted({hero.lower(), char.lower()}, key=len, reverse=True):
        m = re.match(rf"^{re.escape(h)}(?:_(?-i:[qwerpQWERP])|(?-i:[QWERP]))(?=$|_|\d|(?-i:[A-Z])|{ROLE_ALT})", token, re.I)
        if m:
            return m.group(0)[-1].upper()
        if re.match(rf"^{re.escape(h)}_?passive(?=$|_|\d|(?-i:[A-Z])|{ROLE_ALT})", token, re.I): return "P"
    return None

def classify(token, hero, char, spell_key):
    """Map a name to a key, a basis string and a flag for strong evidence. Strong evidence is an internal spell name, a known pattern, a hero key marker, or a basic attack or crit name."""
    if not token: return "OTHER", "no name", False
    hard, soft = excl_words(token)
    if hard: return "OTHER", f"exclusion word {hard[0]}", True
    t = token.lower()
    best = None
    for n, k in spell_key.items():
        if t == n or (t.startswith(n) and (len(t) == len(n) or not t[len(n)].isalpha())):
            if best is None or len(n) > len(best[0]): best = (n, k)
    if best: return best[1], "internal spell name", True
    pats = dict(INTERNAL_SPELL_PATTERNS.get(hero) or {})
    for k, v in (EXTRA_PATTERNS.get(hero) or {}).items(): pats[k] = list(pats.get(k, [])) + v
    hits = set()
    for k, plist in pats.items():
        k = SUB_KEYS.get(k, k)
        if k not in KEY2DIR: continue
        for p in plist:
            if re.search(p, token, re.I): hits.add(k)
    if len(hits) == 1: return hits.pop(), "known pattern", True
    k = hero_key_marker(token, hero, char)
    if k: return k, "<Hero><key> marker", True
    for n, k in sorted(spell_key.items(), key=lambda x: -len(x[0])):   # A known spell name can also match as a prefix. This check runs after the patterns and markers.
        if len(n) >= 6 and t.startswith(n): return k, "internal spell name (prefix)", True
    if re.search(r"basicattack|critattack|rangedattack|autoattack|attack\d|_ba_|_ba\d|^ba\d", t):
        return ("CRIT" if "crit" in t else "BA"), "basic attack or crit name", True
    if soft: return "OTHER", f"exclusion word {soft[0]}, no ability marker", False
    # The name shares a prefix with a known spell name, and the rest of that spell name is only digits.
    minlen = max(len(hero), len(char)) + 4
    best = None
    for n, k in spell_key.items():
        i = 0
        while i < min(len(t), len(n)) and t[i] == n[i]: i += 1
        if i >= minlen and n[i:].isdigit() and (best is None or i > best[0]): best = (i, k)
    if best: return best[1], "shares a prefix with a spell name", False
    m = re.search(r"(?:^|_)([qwerp])\d?(?:_|$)", token, re.I)
    if m: return m.group(1).upper(), "key letter between underscores", False
    m = re.match(r"^(?-i:[QWERP])(?=(?-i:[A-Z])[a-z])", token)
    if m: return m.group(0).upper(), "starts with a key letter", False
    if re.search(r"crit", t): return "CRIT", "contains crit", False
    if re.search(r"passive", t): return "P", "contains passive", False
    return "OTHER", "unclassified", False

def key_by_name_heuristic(token, hero, char, spell_key):
    return classify(token, hero, char, spell_key)[0]

# ---------------------------------------------------------------- spell -> key
def build_spell_map(entries, char, hero, char_rec, all_char_records=()):
    spell_key, notes, spell_info = {}, [], {}
    abilities = {}
    for k, v in entries.items():
        if etype(v) == "AbilityObject": abilities[k] = v
    def add(name, key, how):
        if not name: return
        n = name.split("/")[-1].lower()
        if n in ("basespell",): return
        if n in spell_key and spell_key[n] != key:
            notes.append(f"spell name conflict {name}: {spell_key[n]} vs {key} ({how})"); return
        spell_key[n] = key
    spell_paths = char_rec.get("spells") or []
    spell_names = char_rec.get("spellNames") or []
    if len(spell_names) != 4: notes.append(f"spellNames has {len(spell_names)} entries: {spell_names}")
    def ability_of(spath):
        for ak, av in abilities.items():
            if spath == av.get("mRootSpell") or spath in (av.get("mChildSpells") or []): return ak, av
        return None, None
    used_abilities = set()
    for i, sp in enumerate(spell_paths[:4]):
        key = "QWER"[i]
        add(sp, key, "spellNames"); add(spell_names[i] if i < len(spell_names) else None, key, "spellNames")
        ak, av = ability_of(sp)
        if av:
            used_abilities.add(ak); add(av.get("mName"), key, "AbilityObject")
            for c in av.get("mChildSpells") or []: add(c, key, "AbilityObject.mChildSpells")
            add(av.get("mRootSpell"), key, "AbilityObject.mRootSpell")
    plua = char_rec.get("passiveLuaName")
    if plua: add(plua, "P", "passiveLuaName")
    for ak, av in abilities.items():
        if ak in used_abilities: continue
        nm = (av.get("mName") or ak.split("/")[-1])
        if av.get("mType") == 3 or "passive" in nm.lower():
            used_abilities.add(ak); add(nm, "P", "AbilityObject(passive)")
            for c in av.get("mChildSpells") or []: add(c, "P", "AbilityObject(passive).mChildSpells")
            add(av.get("mRootSpell"), "P", "AbilityObject(passive).mRootSpell")
    for ak, av in abilities.items():
        if ak not in used_abilities:
            nm = (av.get("mName") or ak.split("/")[-1])
            m = re.search(r"([QWER])Ability$", nm)
            if m:
                key = m.group(1); used_abilities.add(ak); add(nm, key, "AbilityObject name ends with <key>Ability")
                for c in av.get("mChildSpells") or []: add(c, key, "AbilityObject(<key>Ability).mChildSpells")
                add(av.get("mRootSpell"), key, "AbilityObject(<key>Ability).mRootSpell")
                notes.append(f"form or sub-unit AbilityObject assigned to {key} by name: {nm}")
            else:
                notes.append(f"AbilityObject not assigned to Q, W, E, R or passive: {nm} (child spells {[c.split('/')[-1] for c in av.get('mChildSpells') or []]})")
    for ck2, cr2 in all_char_records:
        if cr2 is char_rec: continue
        cname = ck2.split("/")[1].lower() if "/" in ck2 else ""
        sn = cr2.get("spellNames") or []
        if len(sn) == 4 and all(x and x.split("/")[-1] != "BaseSpell" for x in sn) and cname.startswith(hero.lower()):
            for i, spn in enumerate(sn): add(spn, "QWER"[i], f"form {ck2} spellNames")
            notes.append(f"the 4 spells of form unit {cname} are mapped to Q, W, E, R in order: {[x.split('/')[-1] for x in sn]}")
    # Basic attacks and crits are registered after the spells. An attack name with a key marker goes to that key.
    def add_attack(name, default_key, how):
        if not name: return
        n = name.split("/")[-1]
        k = hero_key_marker(n, hero, char)
        if k: add(n, k, f"{how} (attack name has a {k} marker)"); notes.append(f"attack {n} assigned to {k} by its name marker ({how})")
        else: add(n, default_key, how)
    recs = [(None, char_rec)] + [(ck2, cr2) for ck2, cr2 in all_char_records if cr2 is not char_rec]
    for ck2, cr in recs:
        tagn = "" if ck2 is None else f"[{ck2.split('/')[1] if '/' in ck2 else ck2}]"
        ba = cr.get("basicAttack") or {}
        add_attack(ba.get("mAttackName") or (f"{char}basicattack" if ck2 is None else None), "BA", "basicAttack" + tagn)
        for a in cr.get("extraAttacks") or []: add_attack(a.get("mAttackName"), "BA", "extraAttacks" + tagn)
        for a in cr.get("critAttacks") or []: add_attack(a.get("mAttackName"), "CRIT", "critAttacks" + tagn)
    add(f"{char}basicattack", "BA", "default"); add(f"{char}critattack", "CRIT", "default")
    unmapped = []
    for sp in char_rec.get("extraSpells") or []:
        n = sp.split("/")[-1]
        if n.lower() in spell_key or n == "BaseSpell": continue
        key, how, strong = classify(n, hero, char, spell_key)
        if key and key not in ("OTHER",): add(n, key, f"extraSpells+{how}")
        else: unmapped.append(n)
    if unmapped: notes.append(f"extraSpells unclassified: {unmapped}")
    clip_key = {}
    for k, v in entries.items():
        if etype(v) != "SpellObject": continue
        n = (v.get("mScriptName") or v.get("ObjectName") or k.split("/")[-1])
        sp = v.get("mSpell") or {}
        key = spell_key.get(n.lower())
        if key is None:
            key, how, strong = classify(n, hero, char, spell_key)
            if key and key != "OTHER": spell_key[n.lower()] = key
            else: key = None
        info = {"name": n, "path": k, "key": key, "cast_time_s": sp.get("spellCastTime"), "total_time_s": sp.get("spellTotalTime"),
                "cast_frame": sp.get("castFrame"), "animation": sp.get("mAnimationName") or None,
                "channel_duration_s": (sp.get("mChannelDuration") or [None])[0] if isinstance(sp.get("mChannelDuration"), list) else sp.get("mChannelDuration"),
                "cast_range": (sp.get("castRange") or [None])[0] if isinstance(sp.get("castRange"), list) else sp.get("castRange"),
                "missile_speed": sp.get("missileSpeed"), "effect_keys": {}, "missile": None}
        for fk, fv in sp.items():
            if isinstance(fv, str) and re.search(r"Effect(Key|Name)$", fk) and fv and not fv.lower().endswith(".troy"):
                info["effect_keys"][fk] = fv
        ms = sp.get("mMissileSpec")
        if isinstance(ms, dict):
            mv = ms.get("movementComponent") or {}
            mt = {"type": mv.get("__type"), "travel_time_s": mv.get("mTravelTime"), "speed": mv.get("mSpeed") or mv.get("mMaxSpeed") or mv.get("mInitialSpeed"),
                  "behaviors": [b.get("__type") for b in ms.get("behaviors") or [] if isinstance(b, dict)]}
            if mt["travel_time_s"] is None and mt["speed"] and info["cast_range"]:
                try: mt["travel_time_s"] = round(float(info["cast_range"]) / float(mt["speed"]), 3); mt["travel_time_method"] = "castRange/speed"
                except Exception: pass
            elif mt["travel_time_s"] is not None: mt["travel_time_method"] = "mTravelTime"
            info["missile"] = mt
        if info["animation"] and key: clip_key.setdefault(info["animation"].lower(), key)
        spell_info[n] = info
    return spell_key, notes, spell_info, clip_key

# ---------------------------------------------------------------- name parsing
PREFIXES = ("Play_sfx_{tag}_", "Play_{tag}_", "Play_mus_{tag}_", "Stop_sfx_{tag}_", "Stop_{tag}_")   # Stop prefixes are included. Every template has an underscore after the tag so that names split at the right place.
PLAIN = ("Play_sfx_", "Play_", "Stop_sfx_", "Stop_")
def parse_event_name(name, tags):
    for tag in sorted(tags, key=len, reverse=True):
        for pre in PREFIXES:
            p = pre.format(tag=tag)
            if name.lower().startswith(p.lower()):
                return pre, tag, name[len(p):]
    for pre in PLAIN:
        if name.lower().startswith(pre.lower()): return pre, None, name[len(pre):]
    return None, None, name

def split_stage(rest):
    quals = []
    r = rest.lower().rstrip("_")
    while True:
        m = re.search(r"_([a-z]+|\d{1,2})$", r)
        if m and (m.group(1) in QUALIFIERS or m.group(1).isdigit()):
            quals.insert(0, m.group(1)); r = r[:m.start()]; rest = rest[:m.start()]
        else: break
    for suf, st in STAGE_SUFFIX:
        if r.endswith("_" + suf):
            tok = rest[:len(rest) - len(suf) - 1]
            if suf == "loop":   # A loop attached to another stage sorts just after that stage.
                tok2, suf2, st2 = split_stage(tok)
                if suf2 and st2[1] < 2.0: return tok2, f"{suf2}_loop", (st2[0] + "loop", round(st2[1] + 0.05, 2))
            return tok, suf, st
    for suf, st in STAGE_SUFFIX:
        m = re.search(rf"_({suf})(_[a-z0-9]+|\d+)$", r)
        if m:
            return rest[:m.start()], m.group(1), st
    return rest, None, ("unknown phase", 9.0)

def stage_from_words(s):
    toks = name_tokens(s)
    best = None
    for t in toks:
        for w, st in STAGE_WORDS.items():
            if t == w or t.startswith(w) and len(t) <= len(w) + 3:
                best = st
    return best or ("VFX", 1.5)

def vfx_stage(rk, sname, bname, field):
    """Return the stage, rank and basis of an effect slot. The sound event name suffix has priority over resource key words. A persistent field with no stage word sorts after the hit."""
    label = "VFX appears" if field == "onCreate" else "VFX sustained"
    words = stage_from_words(rk)
    rk_l = rk.lower()
    is_mis = any(re.search(rf"(^|_){w}", rk_l) for w in ("mis", "missile", "proj", "beam"))
    for nm in (sname, bname):
        if not nm: continue
        pre, tg, rest = parse_event_name(nm, [])
        tok, suf, st = split_stage(rest)
        if suf and suf != "cast":
            if suf in ("loop", "buffactivate", "onbuffactivate", "buffcast", "onbuffcast") and is_mis and field == "persistent":
                return f"{label}\u00b7projectile travel", 1.5, "resource key has a missile word and the field is persistent"
            tt = set(name_tokens(tok)) | set(name_tokens(rk))
            if tt & {"aggro", "alert"}: return f"{label}\u00b7chase / aggro", 2.7, f"sound name or resource key contains aggro (suffix _{suf})"
            if "tick" in tt: return f"{label}\u00b7sustained tick", 2.6, f"sound name or resource key contains tick (suffix _{suf})"
            return f"{label}\u00b7{st[0]}", st[1], f"sound event name suffix _{suf}"
        if suf == "cast":
            if words[1] >= 2.0: return f"{label}\u00b7{words[0]}", words[1], "resource key word (sound name has the generic _cast suffix)"
            return f"{label}\u00b7cast", 0.0, "sound event name suffix _cast"
    if words[0] != "VFX": return f"{label}\u00b7{words[0]}", words[1], "resource key word"
    if field == "persistent": return f"{label}\u00b7sustained", 2.6, "sustained (persistent) field, no explicit stage, sorted by default into the hit aftermath"
    return f"{label}\u00b7VFX", 1.5, "no explicit stage"

def branch_group_of(text):
    toks = re.split(r"[_]", text)
    if toks and toks[-1].lower() in MATERIALS:
        return "_".join(toks[:-1]), toks[-1].lower()
    return None, None

# ---------------------------------------------------------------- skin parsing
def skin_props(entries, char, n):
    k = f"Characters/{char}/Skins/Skin{n}"
    for kk, v in entries.items():
        if kk.lower() == k.lower() and etype(v) == "SkinCharacterDataProperties": return kk, v
    return None, None

def bank_key_from_path(p):
    m = re.search(r"sfx/characters/([^/]+)/skins/([^/]+)/([^/]+)_events\.bnk$", p.lower())
    if not m: return None
    return f"{m.group(1)}__{m.group(2)}"

def load_banks_for(hero, sk):
    loaded, units, missing = {}, [], []
    for bu in (sk.get("skinAudioProperties") or {}).get("bankUnits") or []:
        paths = bu.get("bankPath") or []
        is_vo = bu.get("voiceOver") or any("/vo/" in p.lower() for p in paths) or "_vo" in (bu.get("name") or "").lower()
        keys = sorted({bank_key_from_path(p) for p in paths if p.lower().endswith("_events.bnk")} - {None})
        rec = {"name": bu.get("name"), "vo": bool(is_vo), "bank_keys": keys, "n_listed_events": len(bu.get("events") or []), "loaded": []}
        if not is_vo:
            for k in keys:
                f = f"{BANKS}/{hero}/{k}.json"
                if os.path.isfile(f):
                    d = json.load(open(f))
                    for eid, ev in d["events"].items():
                        eid = int(eid)
                        nm = (ev.get("name") or "").lower()
                        if nm.startswith("play_vo_") or nm.startswith("stop_vo_") or "_vo_" in nm:
                            rec["n_vo_events_excluded"] = rec.get("n_vo_events_excluded", 0) + 1; continue
                        loaded.setdefault(eid, (k, ev))
                    rec["loaded"].append(k)
                else: missing.append(k)
        units.append(rec)
    return loaded, units, missing

def anim_sounds(entries, sk):
    """Collect the sounds in animation frame events. Hashed animation names get a readable name from the animation file path."""
    gpath = (sk.get("skinAnimationProperties") or {}).get("animationGraphData")
    out = []
    g = entries.get(gpath) if gpath else None
    if not g:
        for k, v in entries.items():
            if gpath and k.lower() == gpath.lower(): g = v; break
    pfx = {}   # Particle events in animation frames. Each lowercase resource key maps to the clip and frame that start the effect.
    if not g: return out, gpath, False, pfx
    for clip, cv in (g.get("mClipDataMap") or {}).items():
        if not isinstance(cv, dict): continue
        sem = None
        fp = ((cv.get("mAnimationResourceData") or {}).get("mAnimationFilePath") or "")
        if fp: sem = os.path.basename(fp).rsplit(".", 1)[0]
        for ek, ev in (cv.get("mEventDataMap") or {}).items():
            if not isinstance(ev, dict): continue
            if ev.get("mSoundName"):
                out.append({"clip": clip, "clip_semantic": sem, "event_key": ek, "sound": ev["mSoundName"], "loop": bool(ev.get("mIsLoop")),
                            "frame": ev.get("mStartFrame", ev.get("mFrame")), "time": ev.get("mTime"), "type": ev.get("__type")})
            if ev.get("mEffectKey"):
                rk = ev["mEffectKey"].lower(); cast = bool(re.search(r"(?:^|_)spell\d", (sem or clip).lower()))
                rec = {"clip": clip, "clip_semantic": sem, "event_key": ek, "frame": ev.get("mStartFrame", ev.get("mFrame")), "is_cast_clip": cast}
                if rk not in pfx or (cast and not pfx[rk]["is_cast_clip"]): pfx[rk] = rec
    return out, gpath, True, pfx

def anim_clip_key(clip, sem, clip_key, hero, char):
    """Map an animation name to a key. Spell<n> names are checked first, then the spell table, then basic attack, crit and passive words."""
    for s in (clip, sem):
        if not s or s.startswith("{"): continue
        s_l = s.lower()
        if s_l in clip_key and not re.search(r"(?:^|_)spell\d", s_l): return clip_key[s_l], "animation name found in the spell table"
        m = re.search(r"(?:^|_)spell(\d)", s_l)
        if m and m.group(1) in "1234": return "QWER"[int(m.group(1)) - 1], f"animation name Spell{m.group(1)}" + (" (file name)" if s is sem else "")
        if s_l in clip_key: return clip_key[s_l], "animation name found in the spell table"
    for s in (clip, sem):
        if not s or s.startswith("{"): continue
        s_l = s.lower()
        hard, soft = excl_words(s_l)
        if hard or soft: return "OTHER", f"animation name contains {(hard or soft)[0]}"
        if re.search(r"(^|_)(attack|crit)", s_l): return ("CRIT" if "crit" in s_l else "BA"), "animation name contains attack or crit"
        if "passive" in s_l: return "P", "animation name contains passive"
    return "OTHER", "animation name unclassified"

def vfx_sounds_of(entries, vpath):
    v = entries.get(vpath)
    if v is None:
        for k, vv in entries.items():
            if k.lower() == vpath.lower(): v = vv; break
    if not isinstance(v, dict): return None
    return {"path": vpath, "particleName": v.get("particleName"), "onCreate": v.get("soundOnCreateDefault"), "persistent": v.get("soundPersistentDefault"), "exists": True}

def resolve_name(name, tags, prefix_tpl, rest, loaded, families=None, tag_used=None):
    """Look up an event in the loaded banks by swapping tags, starting from the end of the tag list. A prefix with no tag slot is also tried with each tag inserted."""
    cands = []
    fam = tags
    if families and tag_used:
        for f in families:
            if any(t.lower() == tag_used.lower() for t in f): fam = f; break
    if prefix_tpl and "{tag}" in prefix_tpl:
        for tag in reversed(fam): cands.append((prefix_tpl.format(tag=tag) + rest, tag))
    elif prefix_tpl and rest:
        for tag in reversed(fam): cands.append((prefix_tpl + tag + "_" + rest, tag))
    cands.append((name, None))
    seen = set()
    for nm, tag in cands:
        h = fnv1_32(nm)
        if h in seen: continue
        seen.add(h)
        if h in loaded:
            bk, ev = loaded[h]; return h, ev, bk, tag, nm
    return None

def subunit_of_tag(tag, families, main_tags, sub_fams):
    if not tag: return None
    if any(t.lower() == tag.lower() for t in main_tags): return None
    for cn, tl in sub_fams.items():
        if any(t.lower() == tag.lower() for t in tl): return cn
    return None

def ev_brief(eid, ev, bk, name_hint=None):
    if ev is None: return None
    return {"name": ev.get("name") or name_hint, "id": eid, "bank": bk, "wav": ev.get("wav"), "duration_s": ev.get("duration_sec"),
            "n_variants": ev.get("n_variants"), "variant_sources": ev.get("leaf_sources"), "loop": ev.get("loop"),
            "containers": ev.get("containers"), "wav_shared_from": ev.get("wav_shared_from"), "has_play": ev.get("has_play"),
            "initial_delay_s": ev.get("initial_delay_s"), "n_switch_branches": len(ev.get("branches") or []),
            "switch_branches": [{"wav": b["wav"], "duration_s": b["duration_sec"], "switch_tag": b["switch_tag"]} for b in (ev.get("branches") or [])],
            "switches": ev.get("switches")}

def bin_name_table(hero):
    names = set()
    for f in glob.glob(f"{BINS}/{hero}/**/*.json", recursive=True):
        if f.endswith("index.json"): continue
        with open(f) as fh: txt = fh.read()
        names.update(re.findall(r'"((?:Play|Stop|Pause|Resume|Mute|UnMute)_[A-Za-z0-9_\-]+)"', txt))
    return {fnv1_32(n): n for n in names}

# Each pet or sub-unit maps to the ability that owns it. The table applies when the event name alone gives no ability.
SUBUNIT_KEY = {"annietibbers": "R", "heimertyellow": "Q", "heimertblue": "Q", "zyrathornplant": "Q", "zyragraspingplant": "E", "zyrapassive": "P",
               "maokaisproutling": "E", "shacobox": "W", "malzaharvoidling": "W", "teemomushroom": "R", "jhintrap": "E", "caitlyntrap": "W",
               "azirsoldier": "W", "iverndaisy": "R", "yorickbigghoul": "R", "yorickghoulmelee": "P", "yorickwghoul": "W", "yorickwinvisible": "W",
               "nunusnowball": "W", "apheliosturret": "Q", "nidaleespear": "Q", "monkeykingclone": "W", "monkeykingflying": "R",
               "fiddlestickseffigy": "P", "kindredwolf": "P", "kindredjunglebountyminion": "P", "quinnvalor": "R", "viegosoul": "P",
               "naafiripackmate": "P", "auroraspirits": "P", "zoeorbs": "P", "elisespiderling": "W", "belvethvoidling": "R", "belvethspore": "R",
               "syndraorbs": "Q", "leblancclone": "R", "threshlantern": "W", "gangplankbarrel": "E", "reksaitunnel": "E", "lulupix": "P",
               "bardchime": "P", "bardhealthshrine": "W", "swaindemonform": "R", "fizzshark": "R", "fizzbait": "R", "kledmount": "P", "kledrider": "P",
               "oriannaball": "P", "oriannanoball": "P", "trundlewall": "E", "zacrebirthbloblet": "P", "illaoiminion": "P", "illaoitentacle": "P",
               "kogmawdead": "P", "cassiopeia_death": "OTHER", "nasusult": "R", "aniviaegg": "P", "shyvanadragon": "R"}
EXTRA_PATTERNS = {"Ashe": {"Q": ["FrostArrow", "FrostShot"]}, "Vayne": {"R": ["UltAttack"]}, "Xerath": {"P": ["ManaAttack"]},
                  "Gnar": {"Q": ["BigQ"], "W": ["BigW"], "E": ["BigE"], "BA": ["BigAttack"], "CRIT": ["BigCrit"]},
                  "Vladimir": {"Q": ["Transfusion"], "E": ["TidesOfBlood"], "W": ["Sanguine"], "R": ["Hemoplague"]},
                  "Nunu": {"BA": ["StructureAttack"]}, "Elise": {"OTHER": ["SpiderRecall", "HumanRecall"]},
                  "Kalista": {"P": ["PAltar"], "W": ["WAltar"]}, "Khazix": {"P": ["Hunt"]}, "Rakan": {"P": ["FeatherDance"]}}

# ---------------------------------------------------------------- main flow per hero
def build_hero(hero):
    try:
        return _build_hero(hero)
    except Exception as e:
        return {"hero": hero, "ok": False, "skins": [], "notes": [], "errors": [f"{e!r}\n{traceback.format_exc()[-1200:]}"]}

def _build_hero(hero):
    t0 = time.time()
    res = {"hero": hero, "ok": False, "skins": [], "notes": [], "errors": []}
    try:
        idx, entries, origin, per_bin = load_hero_bins(hero)
    except Exception as e:
        res["errors"].append(f"could not load the definition files: {e!r}"); return res
    char = hero.lower()
    if not os.path.isfile(f"{BINS}/{hero}/{char}/{char}.bin.json"):
        cands = [b["path"] for b in idx["bins"] if re.match(r"data/characters/([^/]+)/\1\.bin$", b["path"])]
        res["notes"].append(f"main file data/characters/{char}/{char}.bin not found, candidates {cands}")
        if cands: char = cands[0].split("/")[2]
    NAME_TABLE[hero] = bin_name_table(hero)
    ck, char_rec, all_cr = find_char_record(entries, char)
    if not char_rec:
        res["errors"].append("CharacterRecord not found"); return res
    res["char"] = char; res["character_record"] = ck
    if len(all_cr) > 1: res["notes"].append(f"the archive has {len(all_cr)} CharacterRecord entries: {[k for k, _ in all_cr]}")
    spell_key, notes, spell_info, clip_key = build_spell_map(entries, char, hero, char_rec, all_cr)
    res["notes"] += notes
    reskey_key = {}
    for n, info in spell_info.items():
        for fk, fv in info["effect_keys"].items():
            if info["key"]: reskey_key.setdefault(fv.lower(), (info["key"], n, fk))
    skin_dirs = sorted(d for d in SKIN_DIRS.get(hero, []) if re.match(r"^\d+_", d))
    if "00_basedefault" not in skin_dirs:
        res["errors"].append("the skin list has no 00_basedefault row for this hero"); return res
    hero_out = {"hero": hero, "char": char, "character_record": ck, "spell_key": spell_key, "spells": spell_info,
                "clip_key": clip_key, "notes": res["notes"], "skin_dirs": skin_dirs}
    os.makedirs(f"{OUT}/{hero}", exist_ok=True)
    ctx = dict(hero=hero, char=char, entries=entries, spell_key=spell_key, spell_info=spell_info, clip_key=clip_key, reskey_key=reskey_key)
    base = analyze_skin(ctx, "00_basedefault", 0, None)
    if base.get("error"):
        res["errors"].append("base skin failed: " + base["error"]); json.dump(hero_out, open(f"{OUT}/{hero}/_hero.json", "w"), ensure_ascii=False, indent=1); return res
    dump_skin(base, f"{OUT}/{hero}/00_basedefault.json")
    res["skins"].append(summarize_skin(base))
    for sd in skin_dirs:
        if sd == "00_basedefault": continue
        n = int(sd.split("_")[0])
        try:
            sk = analyze_skin(ctx, sd, n, base)
        except Exception as e:
            sk = {"hero": hero, "skin_dir": sd, "skin_no": n, "error": f"{e!r}\n{traceback.format_exc()[-800:]}"}
        dump_skin(sk, f"{OUT}/{hero}/{sd}.json")
        res["skins"].append(summarize_skin(sk))
    hero_out["seconds"] = round(time.time() - t0, 1)
    json.dump(hero_out, open(f"{OUT}/{hero}/_hero.json", "w"), ensure_ascii=False, indent=1)
    res["ok"] = True; res["seconds"] = hero_out["seconds"]
    return res

def dump_skin(d, path):
    """Write one slot table to disk. Internal cache fields are left out."""
    o = {k: v for k, v in d.items() if not k.startswith("_") and k != "slots"}
    json.dump(o, open(path, "w"), ensure_ascii=False, indent=1)

def summarize_skin(sk):
    if sk.get("error"): return {"skin_dir": sk["skin_dir"], "error": sk["error"][:300]}
    st = sk["stats"]
    return {"skin_dir": sk["skin_dir"], **{k: st[k] for k in st}}

def analyze_skin(ctx, skin_dir, n, base):
    hero, char, entries, spell_key, spell_info, clip_key, reskey_key = (ctx[k] for k in ("hero", "char", "entries", "spell_key", "spell_info", "clip_key", "reskey_key"))
    out = {"hero": hero, "skin_dir": skin_dir, "skin_no": n, "char": char, "error": None, "notes": []}
    kpath, sk = skin_props(entries, char, n)
    if not sk:
        out["error"] = f"Characters/{char}/Skins/Skin{n} not found in the skin definition files"; return out
    sap = sk.get("skinAudioProperties") or {}
    tags = list(sap.get("tagEventList") or [])
    out["tagEventList_original"] = list(tags)
    if not tags:
        out["notes"].append("tagEventList is empty, [<char>] is used"); tags = [char]
    # The hero name is added when the tag list does not contain it. It goes first in the list, so it is tried last. Event names of the base skin can then be split.
    if not any(t.lower() == char.lower() for t in tags) and not any(t.lower() == hero.lower() for t in tags):
        tags = [char] + tags; out["notes"].append(f"tagEventList has no hero name, {char} is added for parsing")
    out["skin_entry"] = kpath; out["tagEventList"] = tags
    families = [list(tags)]; sub_tags = {}
    for ck2, val2 in entries.items():
        m = re.match(r"Characters/([^/]+)/Skins/Skin(\d+)$", ck2)
        if not m or etype(val2) != "SkinCharacterDataProperties": continue
        cn = m.group(1)
        if cn.lower() == char.lower(): continue
        tl = (val2.get("skinAudioProperties") or {}).get("tagEventList") or []
        if not tl: continue
        num = int(m.group(2))
        cur = sub_tags.get(cn.lower())
        if num == n or (cur is None) or (cur[0] != n and num == 0):
            if cur is None or num == n or cur[0] not in (n,): sub_tags[cn.lower()] = (num, tl)
    for cn, (num, tl) in sub_tags.items():
        families.append(list(tl))
    out["subunit_tag_families"] = {cn: tl for cn, (num, tl) in sub_tags.items()}
    tags_all = [t for fam in families for t in fam]
    tag_index = {t.lower(): i for i, t in enumerate(tags)}
    loaded, units, missing_banks = load_banks_for(hero, sk)
    nt = NAME_TABLE.get(hero) or {}
    n_named_from_bin = 0
    for eid, (bk, ev) in loaded.items():
        if not ev.get("name") and eid in nt:
            ev["name"] = nt[eid]; ev["name_source"] = "bin"; n_named_from_bin += 1
    out["n_named_from_bin"] = n_named_from_bin
    out["bank_units"] = units; out["missing_bank_files"] = missing_banks
    out["base_bank_loaded"] = any(k.endswith("__base") for u in units for k in u["loaded"])
    rr_path = sk.get("mResourceResolver"); rr = entries.get(rr_path) or {}
    rmap = {k: v for k, v in (rr.get("resourceMap") or {}).items()}
    own_keys = {k.lower() for k in rmap}
    out["resource_resolver"] = rr_path; out["n_resource_keys"] = len(rmap)
    base_rmap = base["_rmap"] if base else rmap
    vfx_by_key = {}; own_nosound = {}
    for rk, vp in rmap.items():
        vs = vfx_sounds_of(entries, vp)
        if vs and (vs["onCreate"] or vs["persistent"]): vfx_by_key[rk.lower()] = {**vs, "resource_key": rk, "via": "own"}
        elif vs: own_nosound[rk.lower()] = {**vs, "resource_key": rk}
    if base:
        for rk, vp in base_rmap.items():
            if rk.lower() in vfx_by_key or rk in rmap: continue
            vs = vfx_sounds_of(entries, vp)
            if vs and (vs["onCreate"] or vs["persistent"]): vfx_by_key[rk.lower()] = {**vs, "resource_key": rk, "via": "base_resolver_fallback"}
    asounds, gpath, gfound, anim_pfx = anim_sounds(entries, sk)
    out["animation_graph"] = gpath; out["animation_graph_found"] = gfound
    if base:
        for k_, v_ in (base.get("_anim_pfx") or {}).items(): anim_pfx.setdefault(k_, v_)
    FIELD_PHASE = {"missile": ("projectile launch", 1.0, "projectile travel", 1.5), "hit": ("hit", 2.0, "hit", 2.0), "after": ("hit aftermath", 2.2, "hit aftermath", 2.2)}
    def phase_from_ref(ref, fld):
        f = ref[2].lower()
        for w, (n1, r1, n2, r2) in FIELD_PHASE.items():
            if w in f: return (n1, r1) if fld == "onCreate" else (n2, r2)
        return None
    slots = []
    consumed = set()                         # Ids of all skin events used by a slot. Events outside this set become skin-added slots.
    covered = collections.defaultdict(set)   # For each ability, the skin event ids that already have a slot.
    def add_slot(s):
        s["slot_id"] = f"{s['source']['kind']}:{s['key']}"
        slots.append(s)
        ev = s.get("skin_event")
        if ev: consumed.add(ev["id"]); covered[s["ability"]].add(ev["id"])
        for a2 in s.get("also_abilities") or []:
            if ev: covered[a2].add(ev["id"])
    def sound_key(nm):
        """Map a sound event name to a key, a basis string and a flag for strong evidence."""
        if not nm: return None, None, False
        pre, tg, rest = parse_event_name(nm, tags_all)
        tok, suf, st = split_stage(rest)
        return classify(tok, hero, char, spell_key)
    # ---- effect slots
    keys = set(vfx_by_key)
    if base: keys |= set(base["_vfx_by_key"])
    FIELDNAME = {"onCreate": "soundOnCreateDefault", "persistent": "soundPersistentDefault"}
    for rk in sorted(keys):
        mine = vfx_by_key.get(rk); theirs = base["_vfx_by_key"].get(rk) if base else mine
        sf = {f for f in ("onCreate", "persistent") if mine and mine.get(f)}
        bf = {f for f in ("onCreate", "persistent") if theirs and theirs.get(f)}
        pairs = []
        for f in ("onCreate", "persistent"):
            if f in sf and f in bf: pairs.append((f, f, f))
        rest_s = [f for f in ("onCreate", "persistent") if f in sf and not any(p[1] == f for p in pairs)]
        rest_b = [f for f in ("onCreate", "persistent") if f in bf and not any(p[2] == f for p in pairs)]
        while rest_s and rest_b:
            pairs.append((rest_b[0], rest_s[0], rest_b[0])); rest_s.pop(0); rest_b.pop(0)
        for f in rest_s: pairs.append((f, f, None))
        for f in rest_b: pairs.append((f, None, f))
        for label, sfield, bfield in pairs:
            sname = mine.get(sfield) if (mine and sfield) else None
            bname = theirs.get(bfield) if (theirs and bfield) else None
            if not sname and not bname: continue
            rkey = (mine or theirs).get("resource_key") or rk
            # Ability priority is a strong marker in the sound event name, then a spell table reference, then the resource key name. An exclusion word in the resource key gives OTHER unless the sound name has a strong marker.
            k_snd, how_snd, strong_snd = sound_key(sname or bname)
            k_rk, how_rk, strong_rk = classify(rkey, hero, char, spell_key)
            rk_hard, rk_soft = excl_words(rkey)
            ref = reskey_key.get(rk)
            also = []
            if rk_hard or (rk_soft and not (strong_snd and k_snd not in ("OTHER",))):
                key, how = "OTHER", f"resource key contains exclusion word {(rk_hard or rk_soft)[0]}"
            elif strong_snd and k_snd != "OTHER":
                key, how = k_snd, f"sound event name ({how_snd})"
                if ref and ref[0] != key: also.append((KEY2DIR[ref[0]], f"spell table reference {ref[1]}.{ref[2]}"))
                if rk_soft: how += f"; resource key contains {rk_soft[0]} but the sound name has an ability marker"
            elif ref: key, how = ref[0], f"spell {ref[1]}.{ref[2]}"
            elif strong_rk and k_rk != "OTHER": key, how = k_rk, f"resource key name ({how_rk})"
            elif k_snd and k_snd != "OTHER": key, how = k_snd, f"sound event name (weak: {how_snd})"
            elif k_rk != "OTHER": key, how = k_rk, f"resource key name (weak: {how_rk})"
            else: key, how = "OTHER", "unclassified"
            fld = sfield or bfield
            kw_name, kw_rank, kw_how = vfx_stage(rkey, sname, bname, fld)
            label = "VFX appears" if fld == "onCreate" else "VFX sustained"
            # When the skin and base fields differ, the slot key uses the base field label. The slot id then matches the base slot.
            key_label = ("VFX appears" if bfield == "onCreate" else "VFX sustained") if (base and sfield and bfield and sfield != bfield) else label
            pref = anim_pfx.get(rk); ph = phase_from_ref(ref, fld) if ref else None
            anim_ref = None; frame_s = None
            if ph:
                st_name, st_rank = f"{label}\u00b7{ph[0]}", ph[1]; st_how = f"spell table reference {ref[1]}.{ref[2]}"; phase_source = "spell_field_ref"
            elif pref:
                st_name, st_rank = f"animation-frame VFX\u00b7{pref['clip_semantic'] or pref['clip']}", 0.5; st_how = f"particle event at frame {pref.get('frame')} of animation {pref['clip']} starts this effect"; phase_source = "animation_clip"
                anim_ref = pref
            else:
                st_name, st_rank, st_how = kw_name, kw_rank, kw_how
                phase_source = "unknown" if kw_how in ("no explicit stage", "sustained (persistent) field, no explicit stage, sorted by default into the hit aftermath") else "keyword"
            stage_conflict = bool(ph and kw_how not in ("no explicit stage", "sustained (persistent) field, no explicit stage, sorted by default into the hit aftermath") and abs(kw_rank - st_rank) >= 0.9)
            res_s = None
            if sname:
                pre, tg, rest = parse_event_name(sname, tags_all)
                res_s = resolve_name(sname, tags, pre, rest, loaded, families, tg)
            bg, mat = branch_group_of(rkey)
            via = mine["via"] if mine else ("the skin effect has no sound field" if rk in own_nosound else ("no effect resolved for this key in the skin" if rk in own_keys else "the skin has no such resource key"))
            s = {"key": f"{rk}:{key_label}", "ability": KEY2DIR[key], "ability_how": how, "also_abilities": [a for a, _ in also], "also_abilities_how": [h for _, h in also],
                 "stage": st_name, "stage_rank": st_rank, "stage_how": st_how, "phase_source": phase_source,
                 "stage_keyword": {"stage": kw_name, "rank": kw_rank, "how": kw_how}, "stage_conflict": stage_conflict,
                 "source": {"kind": "vfx", "resource_key": rkey, "anim_ref": anim_ref, "is_cast_clip": (anim_ref or {}).get("is_cast_clip"), "clip": (anim_ref or {}).get("clip"), "frame": (anim_ref or {}).get("frame"), "frame_fps_assumed": ANIM_FPS if anim_ref else None,
                            "field": FIELDNAME.get(sfield) if sfield else None, "base_field": FIELDNAME.get(bfield) if bfield else None,
                            "field_changed": bool(sfield and bfield and sfield != bfield),
                            "vfx_path": mine["path"] if mine else (own_nosound[rk]["path"] if rk in own_nosound else None), "vfx_particle": mine["particleName"] if mine else None,
                            "vfx_via": via, "sound_field_value": sname,
                            "base_vfx_path": theirs["path"] if theirs else None, "base_sound_field_value": bname},
                 "persistent": (sfield or bfield) == "persistent", "branch_group": bg, "branch_value": mat,
                 "skin_event": ev_brief(res_s[0], res_s[1], res_s[2], res_s[4]) if res_s else None,
                 "skin_event_tag": res_s[3] if res_s else None, "skin_event_name_tried": sname}
            if base and not sname and bname: s["skin_silent_here"] = True     # The skin has no sound for this effect, so the slot is silent here.
            add_slot(s)
    # ---- animation slots. Pairing uses the event key, then the sound name without its tag, then the role and nearest frame.
    def detag(nm):
        pre, tg, rest = parse_event_name(nm, tags_all); return (rest or nm).lower()
    def role(nm): return "vo" if (nm or "").lower().startswith(("play_vo_", "stop_vo_")) or "_vo_" in (nm or "").lower() else "sfx"
    byclip_b = collections.defaultdict(list); byclip_m = collections.defaultdict(list)
    for a in (base["_asounds"] if base else asounds): byclip_b[a["clip"]].append(a)
    for a in asounds: byclip_m[a["clip"]].append(a)
    for clip in sorted(set(byclip_b) | set(byclip_m), key=str.lower):
        B = list(byclip_b.get(clip, [])); M = list(byclip_m.get(clip, []))
        pairs = []
        if base is None:
            pairs = [(a, a) for a in M]
        else:
            usedM = set()
            for b in B:   # Pass 1. Same event key.
                for j, a in enumerate(M):
                    if j in usedM: continue
                    if a["event_key"] == b["event_key"]: pairs.append((a, b)); usedM.add(j); break
            pb = {id(b) for a, b in pairs}
            for b in B:   # Pass 2. Same sound name after the tag is removed.
                if id(b) in pb: continue
                for j, a in enumerate(M):
                    if j in usedM: continue
                    if detag(a["sound"]) == detag(b["sound"]): pairs.append((a, b)); usedM.add(j); pb.add(id(b)); break
            for b in B:   # Pass 3. Same role and nearest frame number.
                if id(b) in pb: continue
                bestj = None
                for j, a in enumerate(M):
                    if j in usedM or role(a["sound"]) != role(b["sound"]): continue
                    dist = abs((a.get("frame") or 0) - (b.get("frame") or 0))
                    if bestj is None or dist < bestj[0]: bestj = (dist, j)
                if bestj is not None: pairs.append((M[bestj[1]], b)); usedM.add(bestj[1]); pb.add(id(b))
            for b in B:
                if id(b) not in pb: pairs.append((None, b))
            for j, a in enumerate(M):
                if j not in usedM: pairs.append((a, None))
        for a, b in pairs:
            sem = (a or b).get("clip_semantic")
            snd = (a or b)["sound"]
            k_snd, how_snd, strong_snd = sound_key(snd)
            if strong_snd and k_snd != "OTHER": key, how = k_snd, f"sound event name ({how_snd})"
            elif strong_snd and k_snd == "OTHER": key, how = "OTHER", f"sound event name ({how_snd})"
            else:
                key, how = anim_clip_key(clip, sem, clip_key, hero, char)
                if key == "OTHER" and k_snd and k_snd != "OTHER" and not (excl_words(snd)[0] or excl_words(snd)[1]): key, how = k_snd, f"sound event name (weak: {how_snd})"
            res_s = None
            if a:
                pre, tg, rest = parse_event_name(a["sound"], tags_all)
                res_s = resolve_name(a["sound"], tags, pre, rest, loaded, families, tg)
            ek = (b["event_key"] if b else f"added:{a['event_key']}")
            is_cast_clip = bool(re.search(r"(?:^|_)spell\d", (sem or clip).lower()))
            s = {"key": f"{clip}:{ek}", "ability": KEY2DIR[key], "ability_how": how, "also_abilities": [], "also_abilities_how": [],
                 "stage": f"animation-frame cue\u00b7{sem or clip}", "stage_rank": 0.5, "stage_how": "animation frame event, start is frame number / 30 s when a frame number exists", "phase_source": "animation_clip",
                 "source": {"kind": "anim", "clip": clip, "clip_semantic": sem, "is_cast_clip": is_cast_clip, "event_key": a["event_key"] if a else None, "base_event_key": b["event_key"] if b else None,
                            "sound_field_value": a["sound"] if a else None,
                            "base_sound_field_value": b["sound"] if b else None, "loop_flag": a["loop"] if a else None, "frame": a.get("frame") if a else (b.get("frame") if b else None), "base_frame": b.get("frame") if b else None,
                            "frame_fps_assumed": ANIM_FPS},
                 "persistent": bool(a["loop"]) if a else False, "branch_group": None, "branch_value": None,
                 "skin_event": ev_brief(res_s[0], res_s[1], res_s[2], res_s[4]) if res_s else None,
                 "skin_event_tag": res_s[3] if res_s else None, "skin_event_name_tried": a["sound"] if a else None}
            if base and a is None: s["skin_silent_here"] = True; s["skin_silent_why"] = "the skin animation has no such sound event"
            if base and b is None: s["relation"] = "added by skin"
            add_slot(s)
    # ---- naming-convention slots. These cover all Play events of the base skin and Stop events that contain a Play action. Each event gets one slot per ability.
    conv_keys = {}
    if base:
        for s in base["slots"]:
            if s["source"]["kind"] in ("conv", "name") and not s["slot_id"].split(":", 1)[1].startswith("added:"): conv_keys[s["key"]] = s
    else:
        for eid, (bk, ev) in sorted(loaded.items()):
            if not ev.get("has_play"): continue
            nm = ev.get("name")
            if nm and nm.lower().startswith("stop_") and not ev.get("wav"): continue
            if not nm:
                conv_keys[f"id:{eid}"] = {"key": f"id:{eid}", "_name": None, "_pre": None, "_rest": None, "_bk": bk, "_tag": None}; continue
            pre, tg, rest = parse_event_name(nm, tags_all)
            ck_ = (("stop:" if nm.lower().startswith("stop_") else "") + (rest.lower() if rest else nm.lower()))
            conv_keys[ck_] = {"key": ck_, "_name": nm, "_pre": pre, "_rest": rest, "_bk": bk, "_tag": tg}
    n_conv_dedup = 0
    for ckey, cs in conv_keys.items():
        if base:
            nm, pre, rest, tg0 = cs["source"]["base_name"], cs["source"]["prefix_template"], cs["source"]["rest"], cs["source"].get("base_tag")
        else:
            nm, pre, rest, tg0 = cs["_name"], cs["_pre"], cs["_rest"], cs["_tag"]
        if nm is None:
            eid = int(ckey.split(":")[1]); hit = loaded.get(eid)
            res_s = (eid, hit[1], hit[0], None, None) if hit else None
            tok, suf, st = None, None, ("unknown phase", 9.0); key, how = "OTHER", "unnamed event"; is_stop = False
        else:
            res_s = resolve_name(nm, tags, pre, rest, loaded, families, tg0)
            tok, suf, st = split_stage(rest)
            key, how, strong = classify(tok, hero, char, spell_key)
            how = ("naming convention, internal spell name" if how.startswith("internal spell name") else f"name heuristic ({how})")
            is_stop = nm.lower().startswith("stop_")
            if is_stop: st = ("ending tail (Stop event with a Play action)", 3.0); suf = suf or "stop"
            if key == "OTHER" and tg0 and tg0.lower() != tags[0].lower() and strong is False and not excl_words(tok or "")[0] and not excl_words(tok or "")[1] \
               and not re.search(r"basicattack|critattack|rangedattack", (tok or "").lower()):
                sub = subunit_of_tag(tg0, families, tags, out.get("subunit_tag_families") or {})
                if sub and SUBUNIT_KEY.get(sub): key, how = SUBUNIT_KEY[sub], f"ability that owns sub-unit {sub}"
        kind = "conv" if suf else "name"
        ab = KEY2DIR[key]
        if res_s and res_s[0] in covered[ab]:
            n_conv_dedup += 1; consumed.add(res_s[0]); continue   # An effect or animation slot of the same ability already uses this event, so no new slot is made.
        s = {"key": ckey, "ability": ab, "ability_how": how, "also_abilities": [], "also_abilities_how": [], "stage": st[0], "stage_rank": st[1], "stage_how": "event name suffix",
             "phase_source": ("naming_convention" if suf and suf not in ("stop",) and st[1] < 9.0 else ("naming_convention" if is_stop else "unknown")),
             "source": {"kind": kind, "base_name": nm, "prefix_template": pre, "rest": rest, "spell_token": tok, "stage_suffix": suf, "base_tag": tg0, "stop_event": is_stop,
                        "subunit": (subunit_of_tag(tg0, families, tags, out.get("subunit_tag_families") or {}) if tg0 else None),
                        "client_reference": "none, the stage comes from the event name suffix"},
             "persistent": False, "branch_group": None, "branch_value": None,
             "skin_event": ev_brief(res_s[0], res_s[1], res_s[2], res_s[4]) if res_s else None,
             "skin_event_tag": res_s[3] if res_s else None, "skin_event_name_tried": (pre.format(tag=tags[-1]) + rest) if (pre and rest is not None and "{tag}" in pre) else nm}
        if s["source"]["kind"] == "conv" and tok:
            bg, mat = branch_group_of(rest)
            s["branch_group"], s["branch_value"] = bg, mat
        if s["skin_event"] and s["skin_event"].get("loop"): s["persistent"] = True
        add_slot(s)
    out["n_conv_dedup_same_ability"] = n_conv_dedup
    # ---- skin-added slots. These are playable events in the skin banks that no slot uses. Fallback duplicates are marked.
    added = []
    if base:
        resolved_rest_tag = {}   # Maps each rest name to the tag index of the resolved slot. A larger index has higher priority.
        for s in slots:
            if s.get("skin_event") and s.get("skin_event_tag"):
                pre, tg, rest = parse_event_name(s["skin_event"]["name"], tags_all)
                if rest: resolved_rest_tag[rest.lower()] = max(resolved_rest_tag.get(rest.lower(), -1), tag_index.get(tg.lower(), -1) if tg else -1)
        cand = []
        for eid, (bk, ev) in sorted(loaded.items()):
            if not ev.get("has_play") or eid in consumed or bk.endswith("__base"): continue
            nm = ev.get("name")
            if nm and nm.lower().startswith("stop_") and not ev.get("wav"): continue
            cand.append((eid, bk, ev, nm))
        best_tag_for_rest = {}
        for eid, bk, ev, nm in cand:
            if nm:
                pre, tg, rest = parse_event_name(nm, tags_all)
                if rest and tg and tg.lower() in tag_index:
                    best_tag_for_rest[rest.lower()] = max(best_tag_for_rest.get(rest.lower(), -1), tag_index[tg.lower()])
        for eid, bk, ev, nm in cand:
            fallback_dup = None
            if nm:
                pre, tg, rest = parse_event_name(nm, tags_all)
                tok, suf, st = split_stage(rest)
                key, how, strong = classify(tok, hero, char, spell_key)
                how = ("naming convention, internal spell name" if how.startswith("internal spell name") else f"name heuristic ({how})")
                if nm.lower().startswith("stop_"): st = ("ending tail (Stop event with a Play action)", 3.0); suf = suf or "stop"
                if key == "OTHER" and tg and tg.lower() not in [t.lower() for t in tags] and not excl_words(tok or "")[0] and not excl_words(tok or "")[1]:
                    sub = subunit_of_tag(tg, families, tags, out.get("subunit_tag_families") or {})
                    if sub and SUBUNIT_KEY.get(sub): key, how = SUBUNIT_KEY[sub], f"ability that owns sub-unit {sub}"
                ti = tag_index.get(tg.lower(), -1) if tg else -1
                if rest and tg and ti >= 0:
                    if resolved_rest_tag.get(rest.lower(), -1) > ti: fallback_dup = f"a later tag ({tags[resolved_rest_tag[rest.lower()]]}) already resolves the same rest name, so this event never plays"
                    elif best_tag_for_rest.get(rest.lower(), -1) > ti: fallback_dup = f"a skin event with a later tag ({tags[best_tag_for_rest[rest.lower()]]}) has the same rest name, so this event never plays"
            else:
                pre, rest, tok, suf, st, key, how, tg = None, None, None, None, ("unknown phase", 9.0), "OTHER", "unnamed event", None
            s = {"key": f"added:{(('stop:' if (nm or '').lower().startswith('stop_') else '') + rest.lower()) if rest else eid}", "ability": KEY2DIR[key], "ability_how": how, "also_abilities": [], "also_abilities_how": [],
                 "stage": st[0], "stage_rank": st[1], "stage_how": "event name suffix", "phase_source": ("naming_convention" if (suf and st[1] < 9.0) else "unknown"),
                 "source": {"kind": "conv" if suf else "name", "base_name": None, "prefix_template": pre, "rest": rest, "spell_token": tok, "stage_suffix": suf, "base_tag": tg, "stop_event": bool(nm and nm.lower().startswith("stop_")),
                            "subunit": (subunit_of_tag(tg, families, tags, out.get("subunit_tag_families") or {}) if tg else None),
                            "client_reference": "none, the event is in the skin bank with no matching base name and no reference in the definition files"},
                 "persistent": bool(ev.get("loop")), "branch_group": None, "branch_value": None,
                 "skin_event": ev_brief(eid, ev, bk, nm), "skin_event_tag": tg, "skin_event_name_tried": nm, "relation": "added by skin"}
            if fallback_dup: s["relation"] = "fallback duplicate (not played)"; s["fallback_dup_why"] = fallback_dup
            add_slot(s); added.append(s["slot_id"])
    # ---- relations
    if base:
        base_by_slot = {s["slot_id"]: s for s in base["slots"]}
        for s in slots:
            if s.get("relation") in ("added by skin", "fallback duplicate (not played)"):
                s["base_event"] = None; continue
            b = base_by_slot.get(s["slot_id"])
            s["base_event"] = b["skin_event"] if b else None
            B = s["base_event"]["id"] if s["base_event"] else None
            S = s["skin_event"]["id"] if s["skin_event"] else None
            if b is None: s["relation"] = "added by skin"; added.append(s["slot_id"])
            elif B is None and S is None: s["relation"] = "dangling silent (base and skin both silent)"
            elif S is None: s["relation"] = "silent in skin" if s.get("skin_silent_here") else "dangling silent"
            elif B is None: s["relation"] = "base dangling, skin sounding"
            elif S == B: s["relation"] = "inherited from base"
            elif s["skin_event"].get("bank", "").endswith("__base"): s["relation"] = "inherited from base (refers to another base name)"
            else: s["relation"] = "replacement"
        # The skin can move a sound to another resource key or name. Within an ability, a skin-added slot and a silent slot with the same rest name are paired as a replacement.
        silent_by_rest = collections.defaultdict(list)
        for s in slots:
            if s.get("relation") in ("silent in skin", "dangling silent") and s.get("base_event") and s["base_event"].get("name"):
                pre, tg, rest = parse_event_name(s["base_event"]["name"], tags_all)
                if rest: silent_by_rest[(s["ability"], rest.lower())].append(s)
        for s in slots:
            if s.get("relation") != "added by skin" or not s.get("skin_event") or not s["skin_event"].get("name"): continue
            pre, tg, rest = parse_event_name(s["skin_event"]["name"], tags_all)
            if not rest: continue
            lst = silent_by_rest.get((s["ability"], rest.lower()))
            if lst:
                b = lst[0]
                s["base_event"] = b["base_event"]; s["relation"] = "replacement (moved to another resource key)"; s["moved_from_slot"] = b["slot_id"]
                b["moved_to_slot"] = s["slot_id"]
        byS, byB = collections.defaultdict(set), collections.defaultdict(set)
        for s in slots:
            if s.get("relation") in ("replacement", "replacement (moved to another resource key)"):
                byS[s["skin_event"]["id"]].add(s["base_event"]["id"]); byB[s["base_event"]["id"]].add(s["skin_event"]["id"])
        for s in slots:
            if s.get("relation") not in ("replacement", "replacement (moved to another resource key)"): continue
            merged = len(byS[s["skin_event"]["id"]]) > 1; split = len(byB[s["base_event"]["id"]]) > 1
            if merged and split: s["relation"] = "merged+split"
            elif merged: s["relation"] = "merged"
            elif split: s["relation"] = "split"
            s["relation_detail"] = {"base_events_sharing_skin_event": sorted(byS[s["skin_event"]["id"]]), "skin_events_from_same_base": sorted(byB[s["base_event"]["id"]])}
    else:
        for s in slots:
            s["base_event"] = s["skin_event"]; s["relation"] = "base"
    for s in slots:
        s["timing"] = slot_timing(s, spell_info, spell_key)
    slots.sort(key=lambda s: (ABILITY_DIRS.index(s["ability"]), s["stage_rank"], s["key"]))
    by_ab = {a: [] for a in ABILITY_DIRS}
    for s in slots:
        by_ab[s["ability"]].append(s)
        for a2, h2 in zip(s.get("also_abilities") or [], s.get("also_abilities_how") or []):   # The slot is copied to each additional ability.
            if a2 == s["ability"]: continue
            c = dict(s); c["ability"] = a2; c["ability_how"] = f"also assigned ({h2}); primary ability {s['ability']}"; c["primary_ability"] = s["ability"]; c["also_abilities"] = []
            by_ab[a2].append(c)
    for a in ABILITY_DIRS: by_ab[a].sort(key=lambda s: (s["stage_rank"], s["key"]))
    out["abilities"] = {}
    for a in ABILITY_DIRS:
        akey = [k for k, v in KEY2DIR.items() if v == a][0]
        sp_names = sorted(n for n, k in spell_key.items() if k == akey)
        root = None
        for n, info in spell_info.items():
            if info["key"] == akey and info["cast_time_s"] is not None and info["animation"]:
                root = info; break
        out["abilities"][a] = {"spell_names": sp_names, "root_spell": root["name"] if root else None,
                               "cast_time_s": root["cast_time_s"] if root else None, "total_time_s": root["total_time_s"] if root else None,
                               "root_animation": root["animation"] if root else None,
                               "missiles": {n: info["missile"] for n, info in spell_info.items() if info["key"] == akey and info["missile"]},
                               "n_slots": len(by_ab[a]), "slots": by_ab[a]}
    rel = collections.Counter(s.get("relation") for s in slots)
    out["stats"] = {"n_slots": len(slots), "n_slots_ability5": sum(len(by_ab[a]) for a in AB5),
                    "relations": dict(rel), "n_loaded_play_events": sum(1 for e in loaded.values() if e[1].get("has_play")),
                    "n_consumed": len(consumed), "n_skin_added": len(added), "n_dangling": sum(1 for s in slots if s["skin_event"] is None),
                    "n_vfx_slots": sum(1 for s in slots if s["source"]["kind"] == "vfx"), "n_anim_slots": sum(1 for s in slots if s["source"]["kind"] == "anim"),
                    "n_conv_slots": sum(1 for s in slots if s["source"]["kind"] == "conv"), "n_name_slots": sum(1 for s in slots if s["source"]["kind"] == "name"),
                    "n_also_copies": sum(len(s.get("also_abilities") or []) for s in slots), "n_conv_dedup_same_ability": n_conv_dedup,
                    "n_other": len(by_ab["other"]), "base_bank_loaded": out["base_bank_loaded"], "missing_bank_files": missing_banks}
    out["slots"] = slots
    out["_rmap"] = rmap; out["_vfx_by_key"] = vfx_by_key; out["_asounds"] = asounds; out["_anim_pfx"] = anim_pfx
    return out

def slot_timing(s, spell_info, spell_key):
    t = {}
    tok = None
    if s["source"]["kind"] in ("conv", "name"): tok = (s["source"].get("spell_token") or "")
    elif s["source"]["kind"] == "vfx": tok = s["source"].get("resource_key") or ""
    info = spell_info.get(tok) or next((v for k, v in spell_info.items() if k.lower() == (tok or "").lower()), None)
    if s["source"]["kind"] == "vfx":
        rk = (s["source"].get("resource_key") or "").lower()
        for n, v in spell_info.items():
            if any(fv.lower() == rk for fv in v["effect_keys"].values()): info = v; break
    if info:
        t["spell"] = info["name"]
        if info["cast_time_s"] is not None: t["cast_time_s"] = info["cast_time_s"]
        if info["missile"] and info["missile"].get("travel_time_s") is not None: t["missile_travel_s"] = info["missile"]["travel_time_s"]
    if s["source"]["kind"] in ("anim", "vfx") and s["source"].get("frame") is not None:
        t["anim_frame"] = s["source"]["frame"]; t["anim_frame_s"] = round(float(s["source"]["frame"]) / ANIM_FPS, 3); t["anim_is_cast_clip"] = s["source"].get("is_cast_clip")
    return t

if __name__ == "__main__":
    heroes = sys.argv[1:] or HEROES
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); res = []
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for i, r in enumerate(pool.imap_unordered(build_hero, heroes), 1):
            res.append(r)
            log(f"  {i}/{len(heroes)} {r['hero']} ok={r['ok']} skins={len(r['skins'])} err={r['errors'][:1]} notes={len(r['notes'])} {r.get('seconds')}s")
    summ = {"n_heroes": len(heroes), "n_ok": sum(1 for r in res if r["ok"]), "failed": [r for r in res if not r["ok"]],
            "heroes": sorted(res, key=lambda r: r["hero"]), "seconds": round(time.time() - t0)}
    if len(heroes) == len(HEROES): json.dump(summ, open(f"{OUT}/_summary.json", "w"), ensure_ascii=False, indent=1)
    else: json.dump(summ, open(f"{OUT}/_summary_partial.json", "w"), ensure_ascii=False, indent=1)
    log(json.dumps({k: v for k, v in summ.items() if k != "heroes"}, ensure_ascii=False)[:2000])
    sys.exit(0 if summ["n_ok"] == len(heroes) else 1)
