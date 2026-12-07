# takk

Open-vocabulary verification of isolated signs from pose landmarks, with an application to learning
Swedish Sign Language.

## Task

Given a sequence of pose landmarks and a target sign, decide whether the sequence is signing that
sign, including signs never seen in training and known only from a few reference clips.

## Method

A sequence encoder maps a clip to an embedding where clips of the same sign lie close together. The
embeddings serve two uses:

- **Verification:** an attempt is accepted when it is similar enough to the reference clips of the
  target sign.
- **Search:** a recorded sign is looked up by ranking the vocabulary's signs by similarity to it.

## Data

Trained on ASL Citizen, MM-WLAuslan and WLASL. Evaluated on held-out ASL signs and signers, on
Russian Sign Language (Slovo), and on Svenskt teckenspråkslexikon, the target vocabulary.

## Application

TAKK is a web app for practising Swedish signs: the learner signs a word to the webcam and the
verifier judges the attempt. The learner also says the words aloud while signing, as TAKK
is used, and aligning the speech to the known words locates each sign in the recording.

## Repository

- [`src/sign_data/`](src/sign_data/README.md): datasets and landmark extraction
- [`src/isolated_sign_verification/`](src/isolated_sign_verification/README.md): the model, training and evaluation
- [`src/takk/`](src/takk/README.md) and [`frontend/`](frontend/README.md): the TAKK app
