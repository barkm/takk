# sign_data

The sign data, independent of any model: the common landmark format (`landmarks.py`), the one fixed
MediaPipe extraction every video dataset goes through (`extraction.py`, the Tasks API
HolisticLandmarker on the CPU), label matching (`labels.py`), and one adapter per dataset in
`datasets/`. Each adapter converts its dataset into a landmark store in `data/processed/<dataset>/`:
a landmark array per clip plus metadata (dataset, sign, signer).

## Datasets

| Dataset | Format | Signs | Signers | Clips | License |
|---|---|---|---|---|---|
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | Video | 2,731 | 52 | ~83k | Non-commercial |
| [MM-WLAuslan](https://uq-cvlab.github.io/MM-WLAuslan-Dataset/) (Auslan) | Video (4 cameras) | 3,215 | 73 (not labeled) | ~283k | CC BY-NC-SA 4.0 |
| [WLASL](https://dxli94.github.io/WLASL/) | Video | 2,000 | ~119 | ~21k | C-UDA, academic only |
| [Slovo](https://github.com/hukenovs/slovo) (Russian SL) | Video | 1,000 | 194 | ~20k | Variant of CC BY-SA 4.0 |
| [Svenskt teckenspråkslexikon](https://teckensprakslexikon.su.se/) (Swedish SL) | Video | 21,692 (2,476 with ≥2 clips) | a few (not labeled) | 21,692 | CC BY-NC-SA 4.0 |
| [Kaggle ASL Signs](https://www.kaggle.com/competitions/asl-signs/data) | MediaPipe Holistic landmarks | 250 | 21 | ~94k | Competition rules |
| [ASL-LEX 2.0](https://osf.io/zpha4/) | Phonological features | | | | CC BY 4.0 |

- **ASL Citizen** is the primary dataset: a large vocabulary, webcam recordings with both hands free,
  and video, so the landmarks come from the same setup the system uses in practice.
- **MM-WLAuslan** and **WLASL** add training signs (MM-WLAuslan's are all new classes).
- **Slovo** is never trained on; with its signer ids it measures transfer to an unseen sign language.
- **Svenskt teckenspråkslexikon** is the Swedish dictionary and the goal vocabulary: one recording per
  entry, so evaluation only, with classes built from entries that share a sign form.
- **Kaggle ASL Signs** is one-handed smartphone signing with landmarks from a MediaPipe version that
  is no longer available; it is only an optional extra.
- **ASL-LEX** gives the phonology (handshape, location, movement, ...) of ASL Citizen's signs.
- [Sem-Lex](https://github.com/leekezar/SemLex) (3,149 ASL signs, aligned with ASL Citizen through
  ASL-LEX) is a candidate second source, not yet adapted.

Extraction is slow (hours per dataset) and resumable: run it in `tmux` to survive a dropped SSH
connection, and run the same command again to resume. Most adapters take `--signs N` to extract a
sample into a separate store instead.

## ASL Citizen

No registration is needed. The zip is ~46 GB:

```sh
wget -c -P data/raw https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip
unzip -q data/raw/ASL_Citizen.zip -d data/raw/asl-citizen
uv run python -m sign_data.datasets.asl_citizen   # -> data/processed/asl_citizen/, ~44 GB, about half a day
```

For a quick look, extract all videos of a few random signs (a few minutes) and view them:

```sh
uv run python -m sign_data.datasets.asl_citizen --signs 10   # -> data/processed/asl_citizen_10_signs/
uv run scripts/isolated_sign_verification/view_clips.py --store data/processed/asl_citizen_10_signs --sign <SIGN>
```

## MM-WLAuslan

A public Google Drive folder, downloaded with [rclone](https://rclone.org/) and a Google Drive remote
(here named `personal gdrive`). Only the RGB videos of the front Kinect camera are used, from the
subsets Train, Valid, Test-STU, Test-ITW and Test-SYN (27.6 GB of zips):

```sh
rclone copy "personal gdrive:" data/raw/mm-wlauslan --drive-root-folder-id 1EQ1Nh3lidEcu1QLFw0IjRN7YqEq1N48q \
    --include "Annotation/Labels & Split/**" --include "WWW_CV_ISLR_Challenge/Dictionary_Mapping/**" \
    --include "{Train,Valid,Test-STU,Test-ITW,Test-SYN}/Kinect_F/rgb.zip" -P
for subset in Train Valid Test-STU Test-ITW Test-SYN; do
    unzip -q data/raw/mm-wlauslan/$subset/Kinect_F/rgb.zip -d data/raw/mm-wlauslan/$subset/Kinect_F
done
uv run python -m sign_data.datasets.mm_wlauslan                             # 64,300 videos, ~36 GB, about 11 hours
uv run python -m sign_data.datasets.mm_wlauslan --subsets Valid --signs 30  # a sample
```

## Slovo

No registration is needed. The trimmed videos and annotations are a single ~16 GB zip. The 400
`no_event` videos hold no signing and are left out:

```sh
wget -c -P data/raw https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/slovo/slovo.zip
unzip -q data/raw/slovo.zip -d data/raw/slovo
uv run python -m sign_data.datasets.slovo   # 20,000 videos, 5.5 hours
```

## WLASL

WLASL is distributed as links to YouTube and ASL dictionary sites, many of them dead. The surviving
videos come from the [wlasl-processed](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed)
mirror on Kaggle (11,880 of the 21,083 instances, 4.8 GB, `missing.txt` lists the dead ones), which
includes WLASL's metadata. It needs the Kaggle API token (see Kaggle ASL Signs below). The mirror has
none of the 5,135 YouTube instances, and they are not downloaded since YouTube stops bulk downloads.
([Voxel51/WLASL](https://huggingface.co/datasets/Voxel51/WLASL) on Hugging Face has the same videos as
single files, but runs into rate limiting.)

```sh
uvx kaggle datasets download -d risangbaskoro/wlasl-processed -p data/raw
unzip -q data/raw/wlasl-processed.zip -d data/raw/wlasl
uv run python -m sign_data.datasets.wlasl   # 11,980 videos, 5.1 GB, about 4.5 hours
```

## Svenskt teckenspråkslexikon

There is no bulk download and no registration: the crawler fetches the entry pages, the same-form
groups they link to, and the sign videos into `data/raw/sts-lexikon/`, skipping what an earlier run
already has. The crawl of 2026-09-18 took about 50 minutes and found 21,692 entries with a sign video
(16.2 GB). The lexicon is updated continuously, so note the crawl date.

```sh
uv run scripts/sign_data/download_sts_lexikon.py
uv run python -m sign_data.datasets.sts_lexikon   # -> data/processed/sts_lexikon/, 16 GB, about 5.5 hours
```

The dictionary publishes one recording per entry and no signer ids. Entries marked as sharing a sign
form ("Teckenformen kan också betyda") are one sign: a class of separate recordings of that form under
different Swedish meanings, usually by different model signers (2,476 classes of 8,138 clips). Every
other entry is a sign with a single clip. A self-recorded clip can be scored against any entry, but a
trial of the lexicon against itself needs a class.

The entry pages also carry the lexicon's subject categories (Djur, Kläder, Mat och dryck, ..., as a
path like "Sport > klubbar och föreningar > NHL"), the entry's other wording (`also`), its English
translation and its hit counts in the lexicon, the corpus and the surveys. The crawl stores them per
entry in `entries.jsonl`; the practice app's themes are built from them. The category listing pages
are not used: they miss categories an entry page names (15 of 84 in a sample of 120 entries) and hide
the deeper levels of the path.

## ASL-LEX

The sign data (2 MB) is public:

```sh
mkdir -p data/raw/asl-lex
curl -L -o data/raw/asl-lex/signdata.csv https://osf.io/download/9nygd/
curl -L -o data/raw/asl-lex/signdataKEY.csv https://osf.io/download/ygq4v/  # column descriptions
```

## Kaggle ASL Signs

1. Accept the competition rules on the [competition page](https://www.kaggle.com/competitions/asl-signs/data).
2. Create an API token (Kaggle → Settings → API) and save it as `~/.kaggle/access_token`.
3. Download and convert (~22 GB):

```sh
uvx kaggle competitions download -c asl-signs -p data/raw
unzip -q data/raw/asl-signs.zip -d data/raw/asl-signs
uv run python -m sign_data.datasets.kaggle_asl_signs   # -> data/processed/kaggle_asl_signs/
```
