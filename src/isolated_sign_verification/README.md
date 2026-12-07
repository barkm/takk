# isolated_sign_verification

The verification problem, built on the landmark stores of `sign_data`: splits (`splits.py`), training
data preparation (`preparation.py`), the PyTorch dataset and augmentation (`dataset.py`), models
(`models.py`), training (`training.py`), k-shot evaluation (`evaluation.py`, `baselines.py`), the
public API apps use the model through (`verifier.py`), and a browser app for recording your own clips
(`collection.py`, `recordings.py`). Scripts are in `scripts/isolated_sign_verification/`.

## Preparing training data

Preparation turns a landmark store into training clips: hands resting low below the shoulders count
as undetected, broken clips are excluded, clips are trimmed to the frames with hands, corrected for
the video's aspect ratio, short hand gaps are interpolated, landmarks normalized by the shoulders,
mirrored so the dominant hand is always in the `right_hand` slot, reduced to the hands, upper body and
face reference points, and resampled to 30 fps (at most 128 frames). ASL Citizen clips also get their
sign's ASL-LEX phonological features. Each script writes `data/prepared/<dataset>-<config id>/`:

```sh
uv run scripts/isolated_sign_verification/prepare_asl_citizen.py   # ~1 GB, a few seconds
uv run scripts/isolated_sign_verification/prepare_mm_wlauslan.py
uv run scripts/isolated_sign_verification/prepare_slovo.py
uv run scripts/isolated_sign_verification/prepare_sts_lexikon.py
uv run scripts/isolated_sign_verification/view_clips.py --prepared data/prepared/asl_citizen-<config id> --sign APPLE --augment
```

The viewer shows the prepared clips below the original ones, and with `--augment` a random training
augmentation below them.

- **MM-WLAuslan** is extra training data: all its clips train, except signs whose gloss or English
  keyword matches an ASL Citizen val or test sign. Labels get the prefix `auslan:`.
- **Slovo** is an evaluation set: every clip is `test`, labels get the prefix `rsl:`. Classes whose
  label is a phrase are left out, as are classes whose median clip takes longer than
  `--max_median_seconds` (3 s), which catches phrases the label doesn't reveal (935 signs, 18,563
  clips).
- **Svenskt teckenspråkslexikon** is an evaluation set and the glossary for recording Swedish signs,
  labels prefixed `sts:`. The lexicon's resting pose (hands clasped at the waist, in frame) is hidden
  with `max_hand_y` 0.9 instead of 1.0 (21,680 clips of 16,026 signs).

## Training

```sh
uv run scripts/isolated_sign_verification/evaluate_baselines.py   # hand-crafted embedding and DTW, no training
uv run scripts/isolated_sign_verification/train.py --name gru_best
```

The model is a bidirectional GRU embedding trained with an ArcFace loss over the training signs. The
defaults are the best configuration of the validation search: hidden size 384, 20 epochs, an
exponential moving average of the weights, and training on ASL Citizen, MM-WLAuslan and WLASL
together. Linear heads on the pooled encoder output also predict each sign's ASL-LEX features as an
auxiliary loss (`phonology_weight` 1); clips without features only get the ArcFace loss. Settings are
changed with `--set key=value`, the datasets with `--prepared <dir> ...`.

A run writes `outputs/runs/<name>/`: `config.json`, per-epoch `metrics.csv` and `curves.png`, the
checkpoint with the lowest validation EER at k = 1 (`best.pt`), and its full validation evaluation.

## Evaluation

Splits (`splits.py`) hold out both signs and signers:

- **Held-out signs:** signs go to train, val or test (~80/10/10) by a hash of the sign label, so a
  held-out sign stays held out when datasets are added.
- **Held-out signers:** test clips are test signs by the official ASL Citizen test signers, who never
  appear in training or validation.
- **Validation:** val signs by the training signers. It measures generalization to unseen signs but
  not signers, so it is somewhat optimistic; only test measures both.
- **One fixed split** during development, with bootstrap confidence intervals.

For ASL Citizen this gives 40,126 train clips (2,172 signs, 40 signers), 5,342 val clips (290 signs)
and 3,239 test clips (269 signs, 11 signers).

Evaluation (`evaluation.py`) works on a similarity matrix between the clips of a split, e.g. cosine
similarities of embeddings or negative DTW distances:

- **k-shot references (k = 1, 3, 5):** for each query and sign, k reference clips by k different
  signers, never the query's. The query's score for a sign is its mean similarity to the references.
- **Verification:** the query's own sign is a positive trial, every other sign a negative one. ROC-AUC
  and equal error rate over all trials pooled, i.e. for one global threshold.
- **Identification:** top-1 and top-5 accuracy of the query's own sign among all signs of the split.
- **Uncertainty:** pooled over 5 reference draws, 95% bootstrap confidence intervals over signs, and
  per-sign metrics to find hard signs.

Model decisions are made on validation. The test split is for final numbers and important
comparisons (gains are relative to the first run, paired over signs):

```sh
uv run scripts/isolated_sign_verification/evaluate_test.py gru_hide_low gru_auslan   # -> outputs/runs/<run>/test_*.parquet
uv run scripts/isolated_sign_verification/evaluate_test.py gru_auslan_phonpool1 --prepared data/prepared/slovo-<config id> --name slovo --signs 269
```

Top-1 and top-5 drop as the evaluated set holds more signs, so they cannot be compared between sets of
different sizes; `--signs` evaluates random subsets of that many signs instead (5 draws, averaged),
which matches Slovo's 935 signs to the test split's 269.

### Exploring the embedding space

`explore_embeddings.py` serves a page in the spirit of the
[ASL-LEX visualization](https://asl-lex.org/visualization/), built from a run's embeddings: each sign
is a point (its mean embedding), laid out by t-SNE and clustered. Points can be colored by cluster,
split or ASL-LEX feature, and clicking one shows its clips, nearest signs and cluster:

```sh
uv run scripts/isolated_sign_verification/explore_embeddings.py --run gru_auslan_phonpool1   # http://localhost:8001
uv run scripts/isolated_sign_verification/explore_embeddings.py --prepared data/prepared/asl_citizen-<config id> data/prepared/slovo-<config id>
```

## Recording your own clips

The deployment setting is a user copying a dictionary clip in front of their own camera, which no
public dataset covers. `collect.py` serves a web app that records exactly that: it shows reference
clips of a sign from a glossary (any prepared evaluation set) and records the attempt with the
webcam. The default glossary is the held-out test signs of ASL Citizen:

```sh
uv run scripts/isolated_sign_verification/collect.py --signs 25 --takes 3   # http://localhost:8000
uv run scripts/isolated_sign_verification/collect.py --glossary data/prepared/sts_lexikon-<config id> --signs 25 --takes 3
```

The browser only gives camera access on `localhost` or over https, so forward the port when the
machine is remote. The sign list follows from `--glossary`, `--signs` and `--seed`, so several people
can record the same signs, which lets the k-shot protocol draw references from other signers.

No score is ever shown. Takes are only checked for whether they are usable (whether preparation would
keep the clip, and how steadily a hand was tracked), so the signer cannot retake until the model
agrees, which would bias the set. Every take is stored, including discarded ones, with the signer,
their handedness and whether they felt sure of the sign, and replayed with its landmarks drawn over
it. Landmarks are extracted on the server by `extraction.py`, the same setup as every dataset. A
session also collects a few `no_event` clips of not signing.

Recordings land in `data/raw/recordings/` (videos plus `clips.csv`) and are converted like any other
dataset, from the kept takes only, then evaluated with the glossary as references and the recordings
as queries:

```sh
uv run python -m isolated_sign_verification.recordings                 # -> data/processed/recordings/
uv run scripts/isolated_sign_verification/prepare_recordings.py        # -> data/prepared/recordings-<config id>/
uv run scripts/isolated_sign_verification/evaluate_recordings.py --run gru_auslan_phonpool1
uv run scripts/isolated_sign_verification/evaluate_recordings.py --name recordings_sts --glossary data/prepared/sts_lexikon-<config id>
```

Every result comes twice: *copied*, against the whole glossary including the clips the recording was
shown, which is the product; and *uncopied*, without them, which asks whether the model knows the
sign rather than the one performance that was copied. It also prints each recording's rank of its
own sign and the signs it scored highest.

## Publishing a verifier

Apps reach the model only through a published verifier (`verifier.py`). `export_verifier.py` makes
one from a training run and a threshold, and `--publish` uploads it and pins it in
`models/verifier.txt`:

```sh
export ISV_VERIFIER_URI=gs://<bucket>/verifiers
uv run scripts/isolated_sign_verification/export_verifier.py --run <run> --publish   # uploads <run>-<prep id>-<sha>.tar.gz
git commit models/verifier.txt -m "Verifier from <run>"
```
