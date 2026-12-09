# Building the sequences

These scripts build the dataset from the game files as described in Section 3.1 of the paper. The game files are not part of this repository, and `download_archives.py` fetches them from the content server of the game.

## What you need

The scripts use three tools. The CommunityDragon Toolbox reads the game archives and the definition files, and it installs with `pip install cdtb`. [wwiser](https://github.com/bnnm/wwiser) reads the audio banks, and [vgmstream](https://github.com/vgmstream/vgmstream) renders their sounds to wav files. Download `wwiser.pyz` and the `vgmstream-cli` program from the two project pages.

You also supply two folders.

The first folder holds the name hash lists of CommunityDragon. The Toolbox downloads them with its `fetch-hashes` command, and they are also published in the `hashes/lol` folder of the [Data repository](https://github.com/CommunityDragon/Data). The scripts read `hashes.game.txt` and the four files whose names start with `hashes.bin`.

The second folder holds the pictures and videos of the skins. It has one folder per character and one subfolder per skin, with the same names as in `skins.csv`. Each skin subfolder contains `splash.jpg`, which is the promotional artwork of the skin, and one folder per ability that holds a gameplay clip in mp4 format. The ability folders are `ability_q`, `ability_w`, `ability_e`, `ability_r` and `passive`. `export_dataset.py` copies these files into the dataset. The caption script reads them from this folder together with `champion_profile.json`, a file with the official text of each character that `../captions/PROMPT.md` describes.

Two lists in this folder fix the content of the dataset. `heroes.txt` names the 173 characters. `skins.csv` names every skin of these characters and gives the split of each skin in the paper.

## Steps

Run the scripts in this order.

1. `download_archives.py` downloads the game archive of every character. By default it fetches the release of game version 16.18. It prints the folder that holds the archives, and `SFX_WAD_DIR` must point to this folder in the next steps.
2. `extract_definitions.py` reads the archives and converts the definition files of every character to JSON.
3. `build_banks.py` takes the sound-effect banks out of the archives and renders every sound event to a wav file. It writes one JSON file per skin that lists the events of that skin.
4. `build_slots.py` builds one table per skin. Each row of the table, which we call a slot, pairs one sound event of the base skin with the matching sound event of the skin.
5. `build_splits.py` writes the split of every skin. Skins that share audio files always go to the same split.
6. `slot_windows.py` gives every slot a fixed length in seconds. We call this span a window.
7. `build_audio.py` places the sound of every slot in its window. It writes one audio file and one timeline per skin and ability.
8. `build_manifests.py` lists the sequences and marks the ones that the dataset leaves out, such as a sequence that equals the base sequence.
9. `export_dataset.py` writes the final dataset folder with the sequences, the timelines, the manifests and the split files.

After these steps, `../captions/generate_captions.py` writes the text descriptions into the dataset folder.

Every script stops with an error message and a non-zero exit status when an input is missing or a character fails. Steps 2, 3, 4 and 7 accept character names as arguments, which is useful for a first test on one character.

Three small files support the scripts. `spell_patterns.py` lists name patterns that link a sound event to an ability. `hashing.py` holds the hash function that the audio engine uses for event names, and `wwdump.py` parses the text that wwiser writes for a bank.

## Settings

Each script reads its folders from environment variables.

| Variable | Meaning | Default |
|---|---|---|
| `SFX_BUILD_ROOT` | The working folder. Steps 2 to 9 read from it and write to it. | `build_out` |
| `SFX_CDN_DIR` | The folder where `download_archives.py` stores its downloads. | `cdn` |
| `SFX_WAD_DIR` | The folder with the game archives. `download_archives.py` prints it. | `game_archives` |
| `SFX_HASHES_DIR` | The folder with the name hash lists. | `hashes` |
| `SFX_GAME_VERSION` | The game version of the archives. It selects the format of the definition files. | `16.18` |
| `WWISER` | The path of `wwiser.pyz`. | `wwiser.pyz` |
| `VGMSTREAM` | The path of the `vgmstream-cli` program. | `vgmstream-cli` |
| `SFX_SKIN_ASSETS` | The folder with the pictures and videos of the skins. | `skin_assets` |
| `SFX_DATASET_DIR` | The dataset folder. `export_dataset.py` writes it, and the caption, training and inference scripts read it. | `dataset` |
| `SFX_HERO_LIST` | A text file with one character name per line. | `heroes.txt` in this folder |
| `SFX_SKIN_LIST` | A table with the columns `hero`, `skin_dir` and `split`. | `skins.csv` in this folder |
| `NPROC` | The number of parallel worker processes. | 12 or 16 |

## The dataset folder

`manifest_ability.jsonl` has one line per sequence. A sequence is the set of sounds that one ability plays on one skin. The fields `target` and `source` give the audio files of the skin sequence and of the base sequence, and `target_timeline` and `source_timeline` give their timelines. All paths in the manifests are relative to the dataset folder, so the folder can be moved.

Each sequence has its own folder `<Character>/<skin>/<ability>/`. It holds `sequence.wav`, `timeline.json`, `meta.json` and the folder `slots` with one wav file per sound. The timeline lists the windows of the sequence in order. For every window it gives the start, the length, the index of the matching window of the base sequence and the file of the sound in `slot_wav`. A window without a sound has `is_empty` set, and `same_as_base` marks a sound that equals the base sound byte for byte.
