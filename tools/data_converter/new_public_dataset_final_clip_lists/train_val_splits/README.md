# Train / val splits of the final clip lists (2026-11-10)

`<dataset>_train_<n>_clips.txt` and `<dataset>_val_<n>_clips.txt` split the final clip list `../<dataset>_<n>_clips.txt`.
`<dataset>_full_<n>_clips.txt` is that final list (train and val together, in its order), one clip per line like the
split files. CADC is the exception: CADC-clear is merged into it (below).
For every dataset, each pair covers its final list exactly, with no clip twice. The splits are by clip: a clip is
never cut between train and val.
In Argoverse 2, aiMotive and TruckDrive no parent recording has clips in both splits. In CADC, KITTI-360, PandaSet and
Lyft, which follow the authors', benchmark or community split, parents do.

**CADC and CADC-clear form one dataset.**
- `cadc_full_89_clips.txt` is `../cadc_74_clips.txt` followed by `../cadc_clear_15_clips.txt`.
- `cadc_train_61` and `cadc_val_13` split the 74 CADC clips (the authors' split, snowy weather).
- `cadc_clear_val_15_clips.txt` is a standalone val variant (clear weather): all 15 CADC-clear clips, equal to
  `../cadc_clear_15_clips.txt`. Their release (CADC+) is a val set.
- So the full list is train 61 + val 13 + clear val 15.

**The rule:**
1. Where the dataset or its devkit defines a train/val split, it is used. KITTI-360's split is defined on windows of
   the drives, so each segment goes to the side holding most of its frames.
2. Where the dataset has no official split but the literature uses a community split, that split is used, so that
   results compare with published numbers: PandaSet (OpenPCDet) and Lyft (mmdetection3d). A community test part goes
   to val.

| Dataset | Split | Train | Val | Val share | Parent unit (groups) |
|---|---|---|---|---|---|
| Argoverse 2 | **official** (raw `sensor/train`, `sensor/val`) | 700 | 148 | 17.5 % | log (848) |
| aiMotive | **official** (`train/`, `val/` folders), 1 clip moved | 117 | 14 | 10.7 % | recording `<date>-<time>@<car>` (42) |
| TruckDrive | **official** (devkit `metainfo.json`) | 54 | 46 | 46.0 % | batch (9) |
| CADC (full 89) | **official** for the 74 CADC clips (the authors' OpenPCDet lists) | 61 | 13 | 17.6 % of 74 | recording day (3), 2 in both |
| ↳ CADC-clear | standalone val variant (CADC+ val release) | – | 15 | – | recording day (3) |
| KITTI-360 | **official** 3D-box benchmark windows, per segment | 262 | 69 | 20.8 % | drive (9), all 9 in both |
| PandaSet | **community** (OpenPCDet; its test goes to val) | 60 | 42 | 41.2 % | recording session (3), all 3 in both |
| Lyft | **community** (mmdetection3d) | 150 | 30 | 16.7 % | vehicle-day (76), 19 in both |

`split_provenance.json` lists every clip with its split and parent group, and the method per dataset.

## Per dataset

### Argoverse 2: official

- The Argoverse 2 sensor dataset ships `train` (700 logs), `val` (150) and `test` (150, unlabelled).
- Of the final 848 logs, 700 are train and 148 val. The two dropped logs, `15ec0778…` and `77574006…`, are both val.
- Each log is its own parent. The logs' timestamps are anonymised to a common epoch, so drives cannot be traced across
  logs.
- Both splits cover all 6 cities:

  | City | Train | Val |
  |---|---|---|
  | PIT | 247 | 51 |
  | MIA | 254 | 47 |
  | DTW | 75 | 21 |
  | WDC | 87 | 18 |
  | PAO | 12 | 7 |
  | ATX | 25 | 4 |

### aiMotive: official, one clip moved

- The release is organised as `train/<category>/<clip>` (151 clips) and `val/<category>/<clip>` (25). Of the final 131,
  118 are train and 13 val.
- **One clip moved.** Recording `20210728-063719@Yoda` had 9 val clips (`00.08.00`–`00.10.15`, continuous) and 1 train
  clip (`00.18.30`). That train clip moved to val, so no recording has clips on both sides.
- **Result:** 117 train clips from 38 recordings, 14 val clips from 4 recordings.
- **Note:**
  - The official val share is only 10.7 %, and 10 of the 14 val clips come from that one recording.
  - Val holds 10 urban, 2 night and 2 rain clips, and no highway.
  - Train holds 51 urban, 42 highway and 24 night clips, and no rain: the final list has no train rain clip.

### TruckDrive: official

- The devkit's `metainfo.json` defines the split. `validation_scenes` holds batches 28, 35, 36, 41 and 42 (plus
  `scene_8_3`). The final scenes are otherwise in `sequentially_labelled_training_scenes`.
- **Val (46):** batch 28 (8), 35 (15), 36 (4), 41 (7), 42 (12).
- **Train (54):** batch 37 (1), 38 (19), 40 (5), 44 (29).
- The split is by whole batch (recording campaign), so no batch is on both sides.
- **Note:** the official split gives 46 % val on these 100 scenes.
  - To get about 80 / 20 instead, val could keep only batches 41 + 42 (19 scenes). Those are both 5 Hz-label batches;
    batches 28–40 are labelled at 10 Hz.

### CADC: the authors' split

- **The split.** The CADC authors' OpenPCDet fork (`mpitropov/OpenPCDet`, branch `cadc_support`) ships
  `data/cadc/ImageSets/train.txt` (5,600 frames) and `val.txt` (1,400), used by its `cadc_dataset.yaml` (train on train,
  evaluate on val).
  - The lists are per frame (`2018_03_06 0002 0000000043`), but every sequence is wholly on one side: 61 train, 14 val.
  - The 14 val sequences are exactly the 14 snowy drives of the CADC+ val release (Segments.ai `public-cadc-val`,
    downloaded under `raw/cadc_raw/cadc/val`). So the authors use the same val set there.
- **On the final 74: 61 train, 13 val (17.6 %).** The val sequence `2018_03_07_0004` is not in the final list (its
  boxes sit 0.43 m below the road in the source).
- **Val sequences:** `2018_03_06_0001`, `0008`, `0016`, and `2019_02_27_0009`, `0016`, `0028`, `0033`, `0040`, `0043`,
  `0054`, `0060`, `0065`, `0076`.
- **Note: val is not separate from train.** CADC's sequences are snippets of drives on three days, and the split puts
  two of the days on both sides: `2018_03_06` 9 train / 3 val, `2019_02_27` 47 / 10. `2018_03_07` (5) is all train.
- **CADC-clear** (15 clear-weather drives of 2018, CADC+ val release) is merged into the dataset's full list
  (`cadc_full_89`) and kept out of train and the snowy val. It is the standalone val variant `cadc_clear_val_15`.

### KITTI-360: official 3D-box benchmark split, per segment

- **The split.** The 3D bounding-box benchmark (scripts' `evaluation/semantic_3d/README.md`) uses the train/val split
  shipped with "Accumulated Point Cloud for Train & Val": `data_3d_semantics/train/2013_05_28_drive_train.txt`
  (239 windows) and `..._val.txt` (61 windows) over the 9 labelled drives. The test windows (42, drives `0008` and
  `0018`) are unlabelled.
  - A window is a frame range of about 200 m of driving (86–675 frames, median 232). Consecutive windows overlap by about
    10 m.
  - Every drive has val windows, between train windows.
- **Per frame in the literature.** SeaBird (monocular 3D detection, KITTI-360 Val) applies it per frame: a frame inside
  a val window is val (also where a val window overlaps a train window), every other frame is train. That gives
  48,648 / 12,408 frames; its frame lists agree with the windows exactly.
- **Per segment here.** Each segment (about 20 s, 192 frames) goes wholly to one side: to val when at least half of its
  frames are val frames by that rule.
  - 248 segments lie wholly in train windows and 50 wholly in val windows.
  - 33 straddle a train/val boundary: 19 go to val, 14 to train. That puts 1,546 of the 63,700 frames (2.4 %) on the
    other side from the per-frame split.
  - `split_provenance.json` gives each segment's share of val frames (`val_window_share`). The 50 segments with share 1
    are the strict subset.
- **Result: 262 train, 69 val (20.8 %).**

  | Drive | Train | Val |
  |---|---|---|
  | `0000` | 40 | 15 |
  | `0002` | 44 | 10 |
  | `0003` | 4 | 1 |
  | `0004` | 35 | 7 |
  | `0005` | 26 | 7 |
  | `0006` | 36 | 9 |
  | `0007` | 10 | 3 |
  | `0009` | 56 | 13 |
  | `0010` | 11 | 4 |
- **Note: val is not separate from train.** Every drive has segments on both sides, and 31 train/val switches fall
  between back-to-back segments, with no gap. A split by drive (val = drives `0000` and `0007`, 263 / 68, which share
  no 30 m map cell with another drive) would keep them apart, but would not match the benchmark.
- **Segment frame ranges** come from the converter's segment plan (`kitti360_segments.tsv`). Each segment ID is
  `<drive>_<first frame>`.

### PandaSet: community split (OpenPCDet), its test goes to val

- **No official split.** Neither the devkit nor py123d defines one.
- **The split.** OpenPCDet's `tools/cfgs/dataset_configs/pandaset_dataset.yaml` defines 61 train / 20 val / 22 test
  sequences, "randomly chosen". OpenPCDet trains on train and evaluates on val; its test sequences are labelled too.
  - On the final 102 sequences it gives 60 / 20 / 22. `040`, which the final list drops, is in its train.
  - Its test sequences go to val: **60 train, 42 val (41.2 %)**.
  - `split_provenance.json` keeps each sequence's OpenPCDet part (`openpcdet_split`). Its val alone (20 sequences) is
    the subset used for published OpenPCDet numbers.
- **Recording structure.** The 102 sequences (8 s each) were recorded on one day, as snippets taken every few minutes
  along three drive sessions. Being random, the split puts every session on both sides:

  | Session | Sequences | Train | Val |
  |---|---|---|---|
  | San Francisco, morning | 47 | 27 | 20 |
  | San Francisco, about 2 h later | 20 | 9 | 11 |
  | Peninsula (El Camino), evening | 35 | 24 | 11 |
- **Note: val is not separate from train.**
  - 34 of the 42 val sequences start less than 2 min from a train sequence.
  - 24 start or end within 100 m of one (start and end GPS points only).
  - The second San Francisco session also re-drives the first one's streets: 18 of its 20 sequences come within 100 m
    of a first-session sequence.

### Lyft: community split (mmdetection3d)

- **No official val split.** The Lyft Level 5 perception set has 180 labelled train scenes and 218 unlabelled test
  scenes.
- **The split.** mmdetection3d's `data/lyft/train.txt` (150) and `val.txt` (30). Its docs say "Lyft does not have an
  official split for training and validation set, so we provide a split considering the number of objects from
  different categories in different scenes". All 180 final scenes are in it: **150 train, 30 val (16.7 %)**.
- **Per vehicle:**

  | Vehicle | Val / scenes |
  |---|---|
  | a004 | 7 / 42 |
  | a005 | 0 / 1 |
  | a006 | 1 / 3 |
  | a007 | 3 / 26 |
  | a008 | 1 / 5 |
  | a009 | 0 / 9 |
  | a011 | 11 / 51 |
  | a012 | 0 / 2 |
  | a015 | 2 / 6 |
  | a017 | 0 / 3 |
  | a101 | 4 / 20 |
  | a102 | 1 / 12 |

  a101 and a102 are the vehicles with the two extra front LiDARs.
- **Note: val is not separate from train.**
  - Parent groups: scenes of one vehicle (`host-aXXX` in the name) that start less than 12 hours after the previous
    scene form one group, a vehicle-day (76 groups).
  - The split puts 19 of them, holding 79 scenes, on both sides.
  - Of the 30 val scenes, this many have a train scene of the same vehicle within:

    | Time | Val scenes |
    |---|---|
    | 1 min (closest 25 s) | 4 |
    | 10 min | 8 |
    | 1 h | 16 |
    | 12 h | 23 |

## Reproducing

- **Script:** `tmp_scripts/make_train_val_splits.py` in the converter repo (git-ignored).
- **Inputs, read-only:**
  - from ORD: `tmp_outputs/split_facts.txt` and `split_facts2.txt`, holding the Argoverse 2 split folders, PandaSet
    times and GPS, and KITTI-360 poses; `split_facts_k360win.txt`, the KITTI-360 window lists;
  - the KITTI-360 segment plan: `tmp_outputs/measure2/kitti360_segments.tsv`;
  - the devkit `metainfo.json` audit: `tmp_outputs/truckdrive_split_audit_rows.json`;
  - the aiMotive release paths, from the raw-data surveys;
  - the mmdetection3d Lyft lists (`data/lyft/{train,val}.txt`, identical to upstream `master`). The OpenPCDet PandaSet
    lists and the 14 CADC val sequences are written into the script.
