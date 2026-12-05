#===================================================================================================
# Monster Genie filter_unseen_pickles.py Python module
# Keeps only the chord-pickle pieces that the frozen base joker never saw in training
#
# The base joker (D_Base_Joker_little_v1) was trained on giantmidi_full_train. The chord pickles
# were split again at random, so ~83 % of their pieces (train AND test) are pieces the base has
# memorised. There the base already knows the next note, so the chord adds nothing to learn
# (docs/D_Chord_Joker_steering_plan.md, step 2). The pickles store no file names, so a piece is
# recognised by its notes: it counts as seen when most of its 8-note pitch sequences also appear
# in the base training pickle (seen pieces have >= 90 % of them there, unseen pieces ~0 %).
#
# Output: giantmidi_full_w_chords_unseen_{train,test}.pickle, same format, whole pieces only.
# Rerun it whenever the chord pickles are rebuilt (midis2pickles.py splits at random).
# Since 2026-11-12 it also writes the complement, giantmidi_full_w_chords_seen_{train,test}.pickle: the pieces
# the base trained on, with their chords and keys, for style fine-tunes that need the key labels but must add
# no new pieces (docs/2026-11-11_Button_loss_repair_plan.md, stage 2).
# python filter_unseen_pickles.py [unseen] [seen]: which pickles to write, both by default. Writing only the
# seen ones keeps the date of the unseen pickles, which chord trainings check before resuming.
# Since 2026-12-04, python filter_unseen_pickles.py no_curated writes only giantmidi_full_w_chords_unseen_no_curated_
# {train,test}.pickle: the unseen pickles without the pieces the combined models (AE_style_combined_*) also trained on in
# the hand-segmented files, for adapters on those models (AE_style_combined_v2_plan).
#
# Copyright 2025 Alex Barrachina
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#===================================================================================================


import sys

import numpy as np

from midiUtils import Any_Pickle_File_Reader, Any_Pickle_File_Writer
from params import CHORDS_CHANNEL, HARMONY_CHANNEL

BASE_TRAIN_PATH = './Training-Data/giantmidi_full_train'  # what the frozen base was trained on
CHORD_PATHS = {'train': './Training-Data/giantmidi_full_w_chords_train',
               'test': './Training-Data/giantmidi_full_w_chords_test'}
OUTPUT_NAME = './Training-Data/giantmidi_full_w_chords_unseen'
SEEN_NAME = './Training-Data/giantmidi_full_w_chords_seen'
NGRAM = 8             # length of the pitch sequences that recognise a piece
SEEN_FRACTION = 0.5   # seen = more than half of the piece's sequences are in the base data
BOUNDARY = np.array([126, 126, 0, 0, 0])  # first event of every piece
# The hand-segmented files that the combined models also trained on. Their rebuild of 2026-12-04 removed pasted foreign
# notes; the version the models trained on (giantmidi_sel_segmented_20261129_train) flags the same pieces.
CURATED_TRAIN_PATH = './Training-Data/giantmidi_sel_segmented_train'
NO_CURATED_NAME = './Training-Data/giantmidi_full_w_chords_unseen_no_curated'
CURATED_FRACTION = 0.1  # a piece is left out above this share of 8-note sequences, as MAX_OVERLAP in the tests

#==========================================================================

def pitch_ngrams(events: np.ndarray):
    """Hash of every run of NGRAM performed pitches inside one piece, and that piece's index."""
    boundary = (events == BOUNDARY).all(axis=1)
    channel = events[:, 4]
    # Same performed-note filter as ChordPitchSamplerDataset: annotations are not music.
    notes = (~boundary & (channel >= 0) & (channel < 16) & (channel != 9)
             & (channel != HARMONY_CHANNEL) & (channel != CHORDS_CHANNEL) & (events[:, 3] > 0))
    pitch = events[notes, 2].astype(np.uint64)
    piece = np.cumsum(boundary)[notes]
    count = max(len(pitch) - NGRAM + 1, 0)
    hashes = np.zeros(count, dtype=np.uint64)
    for offset in range(NGRAM):
        hashes = hashes * np.uint64(131) + pitch[offset:offset + count]
    inside = piece[:count] == piece[NGRAM - 1:]  # drop sequences that cross a piece boundary
    return hashes[inside], piece[:count][inside]


def write_no_curated() -> None:
    """The unseen pickles without the pieces that have over CURATED_FRACTION of their pitch sequences in the
    hand-segmented training files (2026-12-04: 99 of 1,505 training and 27 of 370 test pieces)."""
    curated = np.asarray(Any_Pickle_File_Reader(CURATED_TRAIN_PATH), dtype=np.int16).reshape(-1, 5)
    curated_ngrams = np.unique(pitch_ngrams(curated)[0])
    del curated
    for split in CHORD_PATHS:
        events = np.asarray(Any_Pickle_File_Reader(f'{OUTPUT_NAME}_{split}'), dtype=np.int16).reshape(-1, 5)
        event_piece = np.cumsum((events == BOUNDARY).all(axis=1))
        pieces = int(event_piece[-1]) + 1
        hashes, piece = pitch_ngrams(events)
        total = np.bincount(piece, minlength=pieces)
        in_curated = np.bincount(piece, weights=np.isin(hashes, curated_ngrams), minlength=pieces)
        keep = (total > 0) & (in_curated <= CURATED_FRACTION * total)
        print(f'{split}: {keep.sum()} of {(total > 0).sum()} unseen pieces kept')
        Any_Pickle_File_Writer(events[keep[event_piece]].reshape(-1).tolist(), f'{NO_CURATED_NAME}_{split}')


def main() -> None:
    outputs = sys.argv[1:] or ['unseen', 'seen']
    if outputs == ['no_curated']:
        write_no_curated()
        return
    base = np.asarray(Any_Pickle_File_Reader(BASE_TRAIN_PATH), dtype=np.int16).reshape(-1, 5)
    base_ngrams = np.unique(pitch_ngrams(base)[0])
    del base

    for split, path in CHORD_PATHS.items():
        events = np.asarray(Any_Pickle_File_Reader(path), dtype=np.int16).reshape(-1, 5)
        event_piece = np.cumsum((events == BOUNDARY).all(axis=1))
        pieces = int(event_piece[-1]) + 1
        hashes, piece = pitch_ngrams(events)
        # Share of each piece's pitch sequences that the base was trained on.
        total = np.bincount(piece, minlength=pieces)
        in_base = np.bincount(piece, weights=np.isin(hashes, base_ngrams), minlength=pieces)
        unseen = (total > 0) & (in_base <= SEEN_FRACTION * total)
        print('=' * 70)
        print(f'{split}: {unseen.sum()} unseen of {(total > 0).sum()} pieces')
        seen = (total > 0) & ~unseen
        # Whole pieces (boundary, notes, chords, keys) are copied unchanged.
        for output, name, keep in (('unseen', OUTPUT_NAME, unseen), ('seen', SEEN_NAME, seen)):
            if output in outputs:
                Any_Pickle_File_Writer(events[keep[event_piece]].reshape(-1).tolist(), f'{name}_{split}')
        print('=' * 70)


if __name__ == '__main__':
    main()
