# Game Sound-Effect Completion with Event-Level Transformation Hints

This repository contains the code for the paper *Game Sound-Effect Completion with Event-Level Transformation Hints* ([arXiv 2609.39044](https://arxiv.org/abs/2609.39044)). It holds the model, the pipeline that builds the dataset from the game files, and the scripts that run the audio editors we compare with.

## What the model does

In a game such as League of Legends, every character has several abilities, and each ability plays a short sequence of sounds, one for each game event such as the cast or the hit. Each character also has several cosmetic variants called skins, and each skin comes with its own set of sounds.

A sound designer who works on a new skin starts from the sounds of the default skin, which we call the base skin. A multimodal language model looks at the art and the gameplay video of the new skin and writes one sentence that describes how the ability should sound. The designer may also finish some of the sounds of the ability by hand. Our model then generates the remaining sounds of that ability from the base sounds, the sentence and the finished sounds.

For each sound that the model generates, the designer can also set a number between 0 and 1, which we call the hint. A hint close to 0 asks the model to stay close to the base sound, and a hint close to 1 asks for a sound that is very different from it.

## How it works

We start from Stable Audio 3 medium-base and fine-tune it through its inpainting input, which we use to carry both the base sequence and the hint of every sound. This input has two parts.

The first part is a reference waveform. It holds the whole base sequence, then a gap of 0.2 seconds, then the timeline of the new skin. The sounds that the designer has already finished are placed on this timeline, and the places that the model must fill are left silent.

The second part is a mask with one value per frame. The value is +1 where audio is given and 0 in the gap. For each sound that the model must generate, the mask value is the negative of the hint of that sound.

During training we compute the hint from the real sounds. We embed the new sound and the base sound with BEATs, take the cosine distance between the two embeddings, and use the percentile of this distance among all training pairs as the hint.

## Repository layout

| Path | Content |
|---|---|
| `sfxfill/data.py` | Loads the sequences and builds the reference waveform, the mask and the training samples |
| `sfxfill/model.py` | Loads Stable Audio 3 and defines the training step |
| `sfxfill/train.py` | Training script |
| `sfxfill/infer.py` | Inference script |
| `sfxfill/evaluate.py` | Computes the metrics of the paper |
| `sfxfill/build_hints.py` | Computes the hints from BEATs embeddings |
| `sfxfill/hints.json`, `sfxfill/hints_q3.json` | The hints used in the paper, as continuous values and rounded to three levels |
| `data_pipeline/build/` | Scripts that build the dataset from the game files |
| `data_pipeline/captions/` | The script and the prompt that produce the one-sentence descriptions |
| `baselines/` | Scripts that run the compared audio editors on the same inputs |

## Setup

The code runs on Python 3.11. Clone [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3) and install it as its README describes. We use commit `124e8a7` of that repository. Then install the remaining packages and set two environment variables.

```bash
pip install -r requirements.txt
export STABLE_AUDIO_3_DIR=/path/to/stable-audio-3
export SFX_DATASET_DIR=/path/to/dataset
```

`STABLE_AUDIO_3_DIR` is the folder of the Stable Audio 3 repository, and `SFX_DATASET_DIR` is the dataset folder that the next section builds.

## Getting the game data

The game assets belong to Riot Games, so this repository does not include them. The scripts in `data_pipeline/build/` download the game archives from the content servers of the game and build the dataset from them. They rely on three community tools. The [CommunityDragon Toolbox](https://github.com/CommunityDragon/CDTB) reads the game archives and the definition files, [wwiser](https://github.com/bnnm/wwiser) reads the audio banks, and [vgmstream](https://github.com/vgmstream/vgmstream) renders their sounds to wav files.

```bash
pip install -r data_pipeline/requirements.txt
cd data_pipeline/build
export SFX_BUILD_ROOT=/path/to/work SFX_HASHES_DIR=/path/to/hashes SFX_SKIN_ASSETS=/path/to/skin_assets
export WWISER=/path/to/wwiser.pyz VGMSTREAM=/path/to/vgmstream-cli

python download_archives.py
export SFX_WAD_DIR=/the/folder/that/the/download/prints
python extract_definitions.py
python build_banks.py
python build_slots.py
python build_splits.py
python slot_windows.py
python build_audio.py
python build_manifests.py
python export_dataset.py
python ../captions/generate_captions.py --api_key_file /path/to/gemini.key
```

The first three scripts download the archive of each of the 173 characters, convert the definition files to JSON, and render every sound event of every skin to a wav file. The next six pair the sound events of each skin with those of the base skin, give every event a time window, assemble one sequence per ability, and write the dataset folder with the splits of the paper. The last script asks Gemini for the one-sentence descriptions and reads the artwork and the gameplay clips of the skins from `SFX_SKIN_ASSETS`.

`data_pipeline/build/README.md` explains every step, the environment variables and the folders that you supply, and `data_pipeline/captions/PROMPT.md` documents the request that Gemini receives.

The files `sfxfill/hints.json` and `sfxfill/hints_q3.json` hold the hints of the dataset in the paper. For a dataset that you build yourself, compute the hints with `build_hints.py` and the [BEATs](https://github.com/microsoft/unilm/tree/master/beats) code and checkpoint.

```bash
cd sfxfill
python build_hints.py --beats_dir /path/to/beats --beats_ckpt /path/to/BEATs_iter3_plus_AS2M.pt \
    --out hints.json --three_level_out hints_q3.json
```

## Training

```bash
cd sfxfill
python train.py --save_dir runs/sfxfill
```

The defaults are the settings of the paper. Training uses 4 GPUs with one sequence per GPU and 3 accumulation steps, so each update uses 12 samples, and it stops after 40,000 updates. Every sequence gives one training sample for each number of finished sounds, starting from zero, and the text is replaced by an empty string in 20% of the samples.

## Inference

```bash
python infer.py --ckpt runs/sfxfill/<checkpoint>.ckpt --split test --k 2 --out_dir gen/test_k2
```

The option `--k` is the number of finished sounds that the model receives. By default the script reads the hints from `hints.json`, takes 25 Euler steps and uses a text guidance strength of 2. Two options change where the hints come from.

- `--hints hints_q3.json` reads the three-level hints.
- `--const_hint 0.5` gives the same hint to every sound, and any value from 0 to 1 can be used.

For every sequence the script writes each generated sound to its own file and also the full timeline of the new skin, which keeps the original audio of the finished sounds.

## Evaluation

```bash
python evaluate.py --arms ours=gen/test_k2 --out eval/test_k2.txt
```

The script compares each generated sound with the real sound of the new skin. It reports the log-mel distance, the MFCC distance, the loudness difference, the CLAP similarity and the onset F1 score, and it adds a row for the result of copying the base sound.

## Baselines

The compared editors work on one sound at a time. `baselines/prep_inputs.py` writes their inputs, which are the base sound of every sound that our model generates and the description of its sequence. Each script in `baselines/drivers/` then runs one editor on these inputs with the settings of the paper.

| Editor | Script | Code |
|---|---|---|
| Stable Audio 3 audio-to-audio | `sa3_run.py --model medium --noise 0.5` or `--noise 0.7` | `STABLE_AUDIO_3_DIR` |
| SAO-Instruct | `sao_run.py` | `BASELINES_DIR/sao-instruct` |
| ZETA | `zeta_run.py` | `BASELINES_DIR/AudioEditingCode` |
| DirectAudioEdit | `daedit_run.py` | `BASELINES_DIR/DirectAudioEdit` |
| SmartDJ | `smartdj_run.py` | `BASELINES_DIR/SmartDJ` |
| MelodyFlow | `melodyflow_run.py` | audiocraft with MelodyFlow |

Each editor needs its own code and Python environment. Set `BASELINES_DIR` to the folder that holds the code of the editors, and start a driver from inside the folder of its editor.

```bash
cd baselines
python prep_inputs.py --windows ../sfxfill/gen/test_k2 --split test

export BASELINES_DIR=/path/to/editors
cd $BASELINES_DIR/sao-instruct
python /path/to/baselines/drivers/sao_run.py --out /path/to/baselines/out/sao

cd /path/to/sfxfill
python evaluate.py --arms ours=gen/test_k2 sao=../baselines/out/sao --windows gen/test_k2 --out eval/compare.txt
```

The outputs of the editors use the same file names as ours, so `evaluate.py` scores them in the same way.

## Acknowledgements

This work would not be possible without the tools of the game-data community. We thank the [CommunityDragon](https://www.communitydragon.org/) project for the CDTB toolbox and the hash lists, and the authors of [wwiser](https://github.com/bnnm/wwiser) and [vgmstream](https://github.com/vgmstream/vgmstream) for the tools that read the audio banks. Our model builds on [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3) by Stability AI.

This project was created with assets that belong to Riot Games. Riot Games does not endorse or sponsor this project.

## Citation

```bibtex
@article{jiang2026sfxcompletion,
  title   = {Game Sound-Effect Completion with Event-Level Transformation Hints},
  author  = {Jiang, Xinrui and Yu, Heng},
  journal = {arXiv preprint arXiv:2609.39044},
  year    = {2026}
}
```
