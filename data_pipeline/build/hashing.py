#!/usr/bin/env python3
"""Hash function for sound event names.
It maps an event name to the 32-bit id that the audio banks use.
This module reads no files and writes no files."""

def fnv1_32(s: str) -> int:
    h = 2166136261
    for b in s.lower().encode("utf-8"):
        h = (h * 16777619) & 0xFFFFFFFF
        h ^= b
    return h
