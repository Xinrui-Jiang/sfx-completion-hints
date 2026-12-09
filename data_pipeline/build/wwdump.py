#!/usr/bin/env python3
"""Parser for the text dump that wwiser writes for a sound bank.
events_from_dump returns one record per event with its actions, the containers and sound sources that it plays,
the number of random variants, a loop flag and the initial delay in seconds.
An event loops when one of its sounds has an infinite loop count or when its container repeats forever."""
import re, collections
from hashing import fnv1_32  # noqa: F401

OBJ_RE = re.compile(r"^\s+obj\s+(CAk\w+)\[(\d+)\]\s*$")

def parse_dump(path):
    items = []
    cur = None
    with open(path, errors="replace") as fh:
        for ln in fh:
            m = OBJ_RE.match(ln)
            if m and ln.startswith(" " * 19) and not ln.startswith(" " * 20):
                cur = {"type": m.group(1), "lines": []}
                items.append(cur); continue
            if cur is not None:
                cur["lines"].append(ln.rstrip("\n"))
    byid = {}
    for it in items:
        L = it["lines"]
        it["id"] = None
        it["fields"] = collections.defaultdict(list)
        # generic field capture
        for l in L:
            m = re.search(r"\b(u8|u16|u32|s32|f32|uni|tid|sid|var)\s+(\w+)\s*=\s*(.+)$", l)
            if m:
                it["fields"][m.group(2)].append(m.group(3).strip())
        if it["fields"].get("ulID"):
            it["id"] = int(it["fields"]["ulID"][0].split()[0])
            byid[it["id"]] = it
        # prop bundles: pID/pValue pairs (for Loop / InitialDelay)
        props = {}
        pid = None
        for l in L:
            m = re.search(r"\bpID\s*=\s*0x[0-9A-Fa-f]+\s*\[(\w+)\]", l)
            if m: pid = m.group(1); continue
            m = re.search(r"\bpValue\s*=\s*(-?[\d.]+)", l)
            if m and pid is not None:
                props.setdefault(pid, float(m.group(1))); pid = None
        it["props"] = props
    return items, byid

def first_int(it, name, default=None):
    v = it["fields"].get(name)
    if not v: return default
    try: return int(v[0].split()[0])
    except ValueError: return default

def flatten(byid, oid, depth=0, seen=None):
    """Follow one object down to its sounds. Return the leaf sources, the container types, the loop flag, the number of variants of the top random container and the switch information."""
    seen = seen or set()
    if oid in seen or depth > 12: return [], [], False, 1, []
    seen.add(oid)
    it = byid.get(oid)
    if not it: return [], ["missing"], False, 1, []
    t = it["type"]
    if t == "CAkSound":
        src = first_int(it, "sourceID")
        loop = it["props"].get("Loop")
        return [src] if src is not None else [], ["Sound"], (loop == 0.0), 1, []
    if t in ("CAkRanSeqCntr", "CAkLayerCntr", "CAkSwitchCntr", "CAkMusicSwitchCntr", "CAkMusicRanSeqCntr", "CAkMusicSegment"):
        kids = [int(x.split()[0]) for x in it["fields"].get("ulChildID", [])]
        leafs, ctypes, loop, sw = [], [t.replace("CAk", "").replace("Cntr", "")], False, []
        if t == "CAkRanSeqCntr":
            lc = first_int(it, "sLoopCount", 1)
            if lc == 0: loop = True
            mode = " ".join(it["fields"].get("eMode", [""])[:1])
            ctypes[0] = "RanSeq:" + ("Sequence" if "Sequence" in mode else "Random")
        if t == "CAkSwitchCntr":
            gid = first_int(it, "ulGroupID"); dflt = first_int(it, "ulDefaultSwitch")
            sw.append({"group": gid, "default": dflt, "n_switches": first_int(it, "ulNumSwitchGroups", 0)})
        for k in kids:
            l2, c2, lp2, _, sw2 = flatten(byid, k, depth + 1, seen)
            leafs += l2; ctypes += c2; loop = loop or lp2; sw += sw2
        n_var = len(kids) if t == "CAkRanSeqCntr" else 1
        return leafs, ctypes, loop, n_var, sw
    return [], [t], False, 1, []

def events_from_dump(path):
    items, byid = parse_dump(path)
    out = {}
    for ev in items:
        if ev["type"] != "CAkEvent" or ev["id"] is None: continue
        acts = []
        leaf, ctypes, loop, nvar, sw = [], [], False, 1, []
        delay = None
        for a in ev["fields"].get("ulActionID", []):
            aid = int(a.split()[0]); act = byid.get(aid)
            if not act:
                acts.append({"type": "missing", "target": None}); continue
            atype = (act["fields"].get("ulActionType", ["?"])[0])
            m = re.search(r"\[(\w+)\]", atype); atype = m.group(1) if m else atype
            tgt = first_int(act, "idExt")
            acts.append({"type": atype, "target": tgt, "target_type": byid[tgt]["type"] if tgt in byid else None})
            if atype == "Play" and tgt is not None:
                l2, c2, lp2, nv2, sw2 = flatten(byid, tgt)
                leaf += l2; ctypes += c2; loop = loop or lp2; nvar = max(nvar, nv2); sw += sw2
                tobj = byid.get(tgt)
                if tobj and "InitialDelay" in tobj["props"]: delay = tobj["props"]["InitialDelay"]
                if "Delay" in act["props"]: delay = (delay or 0) + act["props"]["Delay"] / 1000.0
        out[ev["id"]] = {"id": ev["id"], "actions": acts, "leaf_sources": leaf, "containers": ctypes,
                         "n_variants": nvar, "loop": loop, "switches": sw, "initial_delay_s": delay,
                         "has_play": any(a["type"] == "Play" for a in acts)}
    return out
