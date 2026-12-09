# Sound-design descriptions

`generate_captions.py` asks Gemini for one description per sequence. A sequence is the set of sounds that one ability plays on one skin. The model hears the base skin and sees both skins. It never hears the new skin, and the same request is used for the training, validation and test splits.

## What the script reads

The script reads two folders.

`SFX_DATASET_DIR` is the dataset that `data_pipeline/build/export_dataset.py` writes. The script takes the list of sequences from `manifest_ability.jsonl`, and for each sequence it takes the audio file of the base sequence and the two timelines.

`SFX_SKIN_ASSETS` holds the pictures, the videos and the official text. It has one folder per character and one subfolder per skin. The subfolder of the base skin is called `00_basedefault`, and the other subfolders start with the skin number, as in `07_BloodMoonAatrox`.

| File | Content |
|---|---|
| `<Character>/champion_profile.json` | The official text of the character, its abilities and its skins. |
| `<Character>/<skin>/splash.jpg` | The promotional artwork of the skin. |
| `<Character>/<skin>/<ability>/*.mp4` | A gameplay clip of the ability on this skin. The ability folders are `ability_q`, `ability_w`, `ability_e`, `ability_r` and `passive`. |

`champion_profile.json` has three parts. `champion` holds `name`, `title` and `lore`. `abilities` holds one entry for each of `q`, `w`, `e`, `r` and `passive`, with `name` and `description`. `skins` is a list with one entry per skin, with `skin_no`, `name`, `skin_lines`, `rarity_us`, `skin_story` and `skin_story_is_official`.

A sequence without a video is still described. The request then says that no clip is available, and the model works from the artwork and the text.

## The request

The parts of a request come in this order.

1. The promotional artwork of the base skin, known as its splash art.
2. The name, the title and the first 600 characters of the lore of the character, followed by the name and the official description of the ability.
3. The muted clip of the ability on the base skin. Every clip is cut to 8 seconds and reduced to 2 frames per second and a height of 360 pixels.
4. The slot table. Each slot is one sound of the ability, and the table lists its stage, such as cast or hit, and its time span in the base audio. A slot that sounds only on the new skin is marked as new.
5. The audio of the base sequence as one file.
6. The splash art of the new skin.
7. The name of the new skin, the themed series that it belongs to and its official description.
8. The muted clip of the ability on the new skin.
9. The rarity of the skin with a short note on how much a skin of this rarity usually changes, followed by the task.

The task asks the model to reason in three steps. It first names the theme of the new skin, then lists the visual effects that are new in the clip, and finally describes every slot with words from fixed lists. The model may only describe what is visible in the clip, and it may use one short comparison per slot.

## Fixed word lists

- materials, one to three per slot: metal, wood, stone/earth, glass/crystal, water/liquid, fire/ember, ice/frost, wind/air, electricity/plasma, fabric/plush, plastic/rubber, organic/flesh, arcane/magic-energy, paper, bells/chimes, percussion/drums, creature-vocal, synthetic/digital, steam/smoke, plant/foliage, explosive/gunpowder, choir/vocal-chant, insect/buzz, bone/skeletal, leather/hide, ceramic/porcelain/jade
- tonality: tonal, noisy or mixed
- brightness: dark, neutral or bright
- weight: light, medium or heavy
- motion, one or two per slot: rising, falling, steady, pulsing, spinning, doppler, impact-then-tail, swell, stutter/rattle, one-shot, sustained
- keep, which says how much of the base sound survives: most, some or little

## The answer

The model answers with one JSON object.

| Field | Content |
|---|---|
| `theme` | The theme of the new skin in at most 25 words. |
| `visual_new_effects` | At most five visual effects that are new in the clip. |
| `change_level` | `subtle`, `moderate` or `drastic`. |
| `slots` | One entry per slot with `keep`, `materials`, `tonality`, `brightness`, `weight`, `motion`, a short comparison in `sounds_like` and the visual cue behind it in `evidence`. |
| `avoid` | What the sound of this skin must not be. |
| `prompt_line` | One plain sentence of at most 40 words that describes the new sound of the whole ability. |

The script writes these fields to `captions.jsonl` in the dataset folder, one line per sequence, together with the sequence `id`.

## Use in training

The model for sound-effect completion reads only `prompt_line`. Its text prompt is the fixed header `TrackType: SFX. Game ability sound effects.` followed by this sentence. The other fields guide the reasoning of Gemini and are kept for inspection.
