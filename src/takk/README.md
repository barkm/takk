# takk

The TAKK practice app's API (FastAPI): learn a Swedish sign from its lexicon clip, sign it to the
webcam, and repeat what you know by signing your way through a story. The page is a separate
SvelteKit app in [`frontend/`](../../frontend/README.md). It imports `sign_data` and, of the
verification package, only `verifier.py`.

## Running

```sh
export ISV_VERIFIER_URI=gs://<bucket>/verifiers   # where the published verifiers are kept
uv run scripts/takk/build_serving.py              # once per model: the bundle, in outputs/serving/
uv run takk                                       # the API, on port 8002
```

`build_serving.py` builds from the verifier pinned in `models/verifier.txt` (`--verifier <dir>` takes
an unpublished export instead). Everything the API serves comes from the bundle (`bundle.py`, about
40 MB): the verifier, the lexicon's signs as its references, the addresses of their clips and the
words that lead to them. It reads no dataset, prepared store or training run.

## How it works

Landmarks are extracted in the browser, live while the camera runs, with the same MediaPipe version
and model as `extraction.py`; only the landmarks of a recording reach the server, never the video.
The server scores the attempt with the verifier and accepts it when the sign's score reaches the
threshold (a provisional 0.38, `--threshold`). It also names the closest sign of the whole lexicon.
Below 20 fps of tracking the answer is less reliable, since the model was trained on every frame;
`scripts/isolated_sign_verification/compare_browser_extraction.py` compares the browser's landmarks
with the Python extraction.

Speaking is what locates the signs, as TAKK signs the key words of a spoken sentence. The learner
says the words aloud while signing; the words are known, so they are timed rather than recognized, by
forced alignment against a Swedish CTC model (`speech.py`, about 1.2 GB, downloaded on first run),
with a wildcard absorbing everything else said. The recording is split into signs by when their words
are spoken, and each is scored against its sign. If the number of signs found differs from the
expected one, nothing is scored; in a story an unheard word is a miss instead, so the story goes on.

The app has three sections behind a menu (`/`), which asks once which hand the learner signs with:

- **Sök** (`/sök`): search the lexicon for a word or theme (`GET /api/search`, `vocabulary.py`) and
  tick signs to learn. "Sök med tecken" searches by signing: `POST /api/search` returns the twenty
  closest lexicon signs. Themes are the lexicon's own subject categories, their words ordered by the
  lexicon's hit counts.
- **Träna**: "Nya ord" (`/träna/nya`) teaches five ticked signs not yet practised, each card showing
  the word, its clip and the lexicon's description of the form (`GET /api/form/{entry}`). "Repetera"
  (`/träna/repetera`) writes an endless story of connected Swedish over the known words (`story.py`,
  `POST /api/story`), one line at a time, drawing on the words that sit worst.
- **Tecken** (`/tecken`): the learner's signs per Leitner box, signs met over time, and a reset.

Progress is a Leitner box and next-due date per sign class in the browser's `localStorage`
(`frontend/src/lib/progress.ts`); nothing is stored on the server. The four boxes fall due after 1, 3,
7 and 21 days. A right answer moves a sign up only if it was due; a miss drops it to the first box
whatever the day. A ticked sign starts in box 0, picked but not taught. A sign class has many words
(`sts:spader-00016` is "svart", "lakrits" and "spader"), so the word the learner picked is stored with
its box.

## Deploying

```sh
docker build --build-arg BUNDLE=outputs/serving/<bundle> -t takk .
docker run --rm -p 8002:8002 -e ANTHROPIC_API_KEY takk   # without the key, only words can be practised
```

The image is about 4.8 GB, mostly the speech model and CPU torch. In the cloud the API is a Cloud Run
service built by a Cloud Build trigger on this repository (`cloudbuild.yaml`). Neither the verifier
nor the bundle is in the repository: deploying a new model is publishing a verifier (see
[isolated_sign_verification](../isolated_sign_verification/README.md#publishing-a-verifier)), then
the bundle built from it:

```sh
export ISV_VERIFIER_URI=gs://<bucket>/verifiers TAKK_BUNDLE_URI=gs://<bucket>/serving
uv run scripts/takk/build_serving.py --publish   # uploads <run>-<glossary>-<sha>.tar.gz
git commit deploy/bundle.txt -m "Serve <run>" && git push   # this is what deploys it
```

Each archive is named by its sha256 and checked against the digest in its pin when fetched, so an
object is never overwritten and rolling back is committing an older pin.
