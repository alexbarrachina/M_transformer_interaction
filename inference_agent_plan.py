#===================================================================================================
# Monster Genie inference_agent_plan.py Python module (copied from interaction_combined_chords.py, 2026-12-06)
# The player plays buttons, arrows and the joker as in interaction_combined_chords.py, and a simulated agent plays the
# harmony: it sends the RNBert chords and keys of one piece to the two adaptors of AE_style_combined_v2_plan (the
# frozen chord adapter and the key-plan adapter), each at the note where it starts in the recording.
#   - The piece (PIECE, one of PIECES) is an all_key_rnbert file: its performed notes (MIDI channels 1, 2, 11, 12),
#     its RNBert chords in root position (MIDI channel 5, mido channel 4) and its local keys ('key:' markers).
#     read_piece puts the chords and the keys in two lists, each entry at the note where it starts, ordered and
#     assigned as midis2pickles.py writes the training pickles.
#   - The first CTX_LEN notes of the recording are the primer, with their chords and key plan. The agent's clock is
#     the player's note count: the player's n-th note is note CTX_LEN + n of the recording, so a chord or a key change
#     comes after as many notes as in the recording, whatever the player's pace.
#   - Chord message: the chord adapter holds the chord until the next chord or a release (the recording's chord ended
#     before the next one). Key message, at each key change: the key adapter gets the current key, the next key and
#     the note where it starts; the notes until then count down by themselves.
#   - Every note keeps the chord and the key plan that were in force when it was generated, as in the key-plan
#     adapter's training windows (PlanSamplerDataset), so a chord change does not erase the earlier chords.
#   - AE_style_combined_plan has no gen_pitch_token for a plan yet, so next_pitch passes the plan to the decoder
#     itself, without a KV cache, as test/key_plan_lookahead.py does.
# There are no chord keys (Z A Q 1 6 7 play nothing). The status lines show the agent's chord, with its roman numeral in
# the agent's key, and the key plan. Saving (P) also writes the agent's messages to <file>_agent.txt.
# Run: PIECE=chopin python inference_agent_plan.py  (bach, debussy, chopin, scott, satie)
#
# From interaction_combined_chords.py:
# interaction_combined.py with the held chords of interaction_buttons_style_chords.py, for the combined model with the
# chord adapter (AE_style_combined_v2_chords or AE_style_combined_frame_v2_chords; step 3 of the plan). Hold Z A Q 1
# for I, ii, IV, V of the primer's fixed chords, with Option or Ctrl for their dominants, and 6, 7 for vi, bVII
# (CHORD_KEYS): the last pressed wins, and releasing all of them returns to free generation. The chord acts on every
# note, button, joker or arrow. The arrows and the joker keep all their keys. There is no chord-change key: Space stays
# the same-pitch arrow, and no combined preset has the change adapter. The chord keys and the held chord show each
# chord's roman numeral in the key of the tonic shown (H/K moves it), in the primer's mode: Ebm is iv with tonic Bb.
#
# From interaction_combined.py:
# Interaction with the combined model (docs/2026-11-28_Combined_conditioning_training_plan.md), from the MIDI and
# the QWERTY keyboard at the same time, starting with a context extracted from a MIDI file:
#   - MIDI keyboard: buttons, as in interaction_buttons_style.py (one hand, melody or accompaniment);
#   - QWERTY keyboard: the melody with the fine arrows of interaction_arrows.py, on the same keys, or the joker
#     (the other hand).
# Both hands extend one sequence of notes, and each note gets one control code: buttons 0-18, the joker 19
# (model.joker_button_idx), arrows 0-6 as 20-26. The joker and arrow notes are the second hand's notes, which the
# model flags itself from their codes; an arrow is the step from the previous joker or arrow note.
#
# Keys are read from the visualizer window (as in interaction_buttons_style.py), so it must have focus.
# interaction_buttons_style.py's QWERTY keys that are arrow keys here moved: save is P, reset Backspace, the styles
# F1-F5 and the memory style F6. Its Space (held) and T (toggle) turned MIDI keys into the joker; Space and T are
# arrows here, and the joker comes from the QWERTY joker keys, a fast-repeated MIDI key pair or the forced MIDI keys.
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
# limitations under the License.'''


import time
import datetime
import sys
import fluidsynth
import os
import atexit
import signal
from bisect import bisect_right
# pip install pyfluidsynth
from typing import Dict, List, Optional, Tuple
from rtmidi.midiconstants import NOTE_ON, NOTE_OFF
import rtmidi
# pip install python-rtmidi
from threading import Lock, Event
import pygame

import torch
from torch.nn import functional as F

from params import *
from model_loader import load_model
from models import get_model_hparams
from midiUtils import midi2ms_score, to_device, dict_to_song, ms_SONG_to_MIDI_Converter
from visualizer import Visualizer
from timing import TIME_UNIT
from tonic_shift import TonicShift
from pitch_reins import PC_NAMES, pitch_name
from harmony.chord_joker import QUALITIES, Chord, chord_label, key_name
from roman_movement import key_from_marker
from x_transformer import PLAN_DISTANCE_EDGES

TRACES = False
XINXE_INTERFACE = False

# Joker detection on the MIDI keyboard: fast alternation of exactly 2 keys triggers joker mode
JOKER_WINDOW_SIZE = 4       # minimum note-on events to detect the pattern
JOKER_MAX_INTERVAL_MS = 200.0  # max ms between consecutive notes to count as "fast"

JOKER_FORCED_KEYS = {36, 37}  # these MIDI keys are always joker buttons, regardless of alternation

TEMPERATURE = 1#0.0001
SHOW_EVENT_NUMBERS = True

# QWERTY note keys. The fine arrows keep interaction_arrows.py's keys: 0 down 8 semitones or more, 1 down 3-7,
# 2 down 1-2, 3 the same pitch, 4 up 1-2, 5 up 3-7, 6 up 8 or more.
ARROW_KEYS = {
    pygame.K_SPACE: 3,
    pygame.K_e: 6, pygame.K_r: 5, pygame.K_t: 4,  # up keys
    pygame.K_3: 6, pygame.K_4: 5, pygame.K_5: 4,  # alternative keys for up
    pygame.K_d: 0, pygame.K_f: 1, pygame.K_g: 2,  # down keys
    pygame.K_c: 0, pygame.K_v: 1, pygame.K_b: 2,  # alternative keys for down
}
# interaction_arrows.py's coarse-arrow keys (X, S down; W, 2 up). The combined model has no coarse arrows, so here
# they play the joker.
JOKER_KEYS = {pygame.K_x, pygame.K_s, pygame.K_w, pygame.K_2}
QWERTY_VELOCITY = 100  # as in interaction_arrows.py

''' DEVICE SPECIFIC PARAMETERS '''
if torch.backends.mps.is_available():
    # CASA
    device = torch.device('mps')
    CTX_LEN = 128 # num notes in context.
    TOTAL_GEN_LEN = 800 # num notes to generate
    if XINXE_INTERFACE:
        KEY_OFFSET = 60 # esmuc 34, casa 48
    else:
        KEY_OFFSET = 48 # esmuc 34, casa 48
else:
    # ESMUC
    device = torch.device('cuda')
    CTX_LEN = 512 # num notes in context.
    TOTAL_GEN_LEN = 1024 # num notes to generate
    if XINXE_INTERFACE:
        KEY_OFFSET = 60 # esmuc 34, casa 48
    else:
        KEY_OFFSET = 34 # esmuc 34, casa 48

''' MODEL '''
# AE_style_combined_v2_plan: AE_style_combined_v2_chords (frozen, chord adapter included) with the key-plan adapter.
# Its ckpt_file_name is its best checkpoint; CHECKPOINT_PATH can point to another one.
model_name = os.environ.get('MODEL_NAME', 'AE_style_combined_v2_plan')
cfg = get_model_hparams(model_name)
if os.environ.get('CHECKPOINT_PATH'):
    cfg['ckpt_file_name'] = os.environ['CHECKPOINT_PATH']
model = load_model(model_name=model_name, cfg=cfg )
model.to(device)
model.eval()
JOKER = model.joker_button_idx  # control code of a joker note; arrow a is JOKER + 1 + a
''' PIECES '''
# The five pieces of interaction_combined_chords.py's samples, in the same order (styles F1-F5), as the RNBert-labelled
# recordings of giantMIDI/all_key_rnbert: (file, number of notes used, None for all). The samples are excerpts of the
# same recordings, except Chopin: all_key_rnbert has only Nocturnes Op.9 No.2 in Eb major, not the No.1 in Bb minor of
# the sample (the user's choice, 2026-12-06). The Satie file holds the 3 Gymnopédies; its first 488 notes are No.1,
# which ends at the 5 s silence at 205.9 s. The Bach file holds the prelude (568 notes, the sample) and the fugue.
RNBERT_DIR = '../../../DataSets/MIDI/giantMIDI/all_key_rnbert/'
PIECES = {
    'bach': ('Bach, Johann Sebastian, Prelude and Fugue in C major, BWV 846, 0KQW2YnCUrE_rnbert.mid', None),
    'debussy': ('Debussy, Claude, Clair de lune, CvFH_6DNRCY_rnbert.mid', None),
    'chopin': ('Chopin, Frédéric, Nocturnes, Op.9, 9E6b3swbnWg_rnbert.mid', None),
    'scott': ('Scott, Cyril, Lotus Land, Op.47 No.1, DoqDR5Zvu_M_rnbert.mid', None),
    'satie': ('Satie, Erik, 3 Gymnopédies, _fuIMye31Gw_rnbert.mid', 488),
}
PIECE = os.environ.get('PIECE', 'bach')
# Base path; save_performance appends _YYYYMMDD_HHMMSS before .mid (its logs share the stamp)
output_midi_name = f'./out/inference_agent_plan_{PIECE}'

NOTE_NAMES = ('C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')
# Chord names by intervals above the root; the other RNBert shapes are named by their notes.
CHORD_SUFFIXES = {(0, 4, 7): '', (0, 3, 7): 'm', (0, 3, 6): 'dim', (0, 4, 8): 'aug', (0, 4, 7, 10): '7',
                  (0, 4, 7, 11): 'maj7', (0, 3, 7, 10): 'm7', (0, 3, 7, 11): 'mMaj7', (0, 3, 6, 9): 'dim7',
                  (0, 3, 6, 10): 'ø7'}

def read_piece(path: str, note_limit: Optional[int] = None) -> Tuple[Dict[str, List[int]], list, list]:
    """The performed notes of an all_key_rnbert file as midi_to_dict tokens (dtime, dur, pitch, vel, chan), and the
    agent's two lists, each entry at the note where it starts:
      chord_list [(note, seconds, Chord, or None for a release)]: the RNBert chord tones (MIDI channel 5, mido 4). They
          are in root position, so the lowest tone is the root (the chord adapter's anchor).
      key_list [(note, seconds, key, next key, note where the next key starts or None)]: the 'key:' markers. A key is
          pitch class + 12 * mode, HOME_KEY_UNKNOWN for none, as on KEY_CHANNEL.
    As midis2pickles.py writes the training pickles: onsets in 10 ms steps and durations in 20 ms steps, chord tones
    before the notes of their step, a note takes the chord sounding at its onset (none once all its tones have ended)
    and the last key marker at or before its onset."""
    score = midi2ms_score(open(path, 'rb').read())
    events = [event for track in score[1:] for event in track]  # notes: ['note', start ms, dur ms, channel, pitch, vel]
    markers = [(event[1], key_from_marker(event[2].decode('latin-1', 'ignore'))) for event in events if event[0] == 'marker']
    markers = sorted((time_ms // 10, key[0] + 12 * key[1]) for time_ms, key in markers if key is not None)
    notes = [event for event in events if event[0] == 'note' and event[3] != 9]
    notes.sort(key=lambda event: (event[1], -event[4]))  # by time, then from the highest pitch
    notes.sort(key=lambda event: (event[1] // 10, event[3] != CHORDS_CHANNEL))  # chord tones first in their 10 ms step

    performed, note_chords = [], []  # the played notes, and the chord tones sounding at each one (None for no chord)
    chord_tones, chord_onset, chord_end = None, None, -1
    for event in notes:
        onset = event[1] // 10
        if event[3] == CHORDS_CHANNEL:
            if onset != chord_onset:  # a new chord
                chord_onset, chord_tones = onset, []
            chord_tones.append(event[4])
            chord_end = max(chord_end, onset + 2 * (event[2] // 20))
        else:
            if 0 <= chord_end <= onset:  # all its tones have ended
                chord_tones, chord_end = None, -1
            performed.append(event)
            note_chords.append(chord_tones)
    performed, note_chords = performed[:note_limit], note_chords[:note_limit]

    chord_list = []
    for note, tones in enumerate(note_chords):
        if note > 0 and tones is note_chords[note - 1]:
            continue
        chord = None
        if tones is not None:
            root = min(tones) % 12
            intervals = tuple(sorted({(pitch - root) % 12 for pitch in tones}))
            name = NOTE_NAMES[root] + CHORD_SUFFIXES.get(
                intervals, '(' + ' '.join(NOTE_NAMES[(root + step) % 12] for step in intervals) + ')')
            chord = Chord(name, root, intervals)
        chord_list.append((note, performed[note][1] / 1000, chord))

    note_keys, passed = [], 0
    for event in performed:
        while passed < len(markers) and markers[passed][0] <= event[1] // 10:
            passed += 1
        note_keys.append(markers[passed - 1][1] if passed else HOME_KEY_UNKNOWN)
    starts = [note for note, key in enumerate(note_keys) if note == 0 or key != note_keys[note - 1]]
    key_list = [(start, performed[start][1] / 1000, note_keys[start],
                 HOME_KEY_UNKNOWN if following is None else note_keys[following], following)
                for start, following in zip(starts, starts[1:] + [None])]

    onsets = [int(event[1] / (1000 * TIME_UNIT)) for event in performed]  # in TIME_UNIT steps, as midi_to_dict
    tokens = {'dtime': [0] + [min(127, now - before) for before, now in zip(onsets, onsets[1:])],
              'dur': [max(1, min(127, int(event[2] / (1000 * TIME_UNIT)))) for event in performed],
              'pitch': [event[4] for event in performed],
              'vel': [event[5] for event in performed],
              'chan': [event[3] for event in performed]}
    return tokens, chord_list, key_list

def key_text(key: int) -> str:
    return 'unknown' if key == HOME_KEY_UNKNOWN else key_name(key % 12, key >= 12)

def chord_text(chord: Optional[Chord], key: int) -> str:
    """The chord's name, with its roman numeral in the key when harmony.chord_joker has numerals for its shape."""
    if chord is None:
        return 'none'
    if key == HOME_KEY_UNKNOWN or chord.intervals not in QUALITIES:
        return chord.name
    return chord_label(chord, key % 12, key >= 12)

class AdaptorInputs:
    """The inputs of the two adaptors, note by note, aligned with dict_output_tokens: what the agent has told them.
    Chord adapter: the held chord as chroma, anchor (its root) and active. Key-plan adapter: the current key, the next
    key and the notes until it starts, as a PLAN_DISTANCE_EDGES bucket. Each note keeps the inputs that were in force
    when it was generated (stamp), as in the key-plan adapter's training windows (PlanSamplerDataset)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.notes: List[tuple] = []  # per note: (chroma [12], anchor, active, key, next key, distance bucket)
        self.chord: Optional[Chord] = None
        self.key, self.next_key, self.next_key_note = HOME_KEY_UNKNOWN, HOME_KEY_UNKNOWN, None

    def receive(self, message: tuple) -> None:
        """A chord message ('chord', Chord or None to release) or a key message ('key', key, next key, its first note)."""
        if message[0] == 'chord':
            self.chord = message[1]
        else:
            self.key, self.next_key, self.next_key_note = message[1:]

    def chroma(self) -> torch.Tensor:
        chroma = torch.zeros(12, dtype=torch.bool)
        if self.chord is not None:
            chroma[[(self.chord.root_pc + step) % 12 for step in self.chord.intervals]] = True
        return chroma

    def notes_until_next_key(self, note: int) -> int:
        """Notes from this note to the next key's first note; 0 once it is due (the countdown waits there)."""
        return 0 if self.next_key_note is None else max(self.next_key_note - note, 0)

    def stamp(self, note: int) -> None:
        """Keep the inputs in force for this note, an index of dict_output_tokens (notes are stamped in order)."""
        del self.notes[note:]
        self.notes.append((self.chroma(), 0 if self.chord is None else self.chord.root_pc, self.chord is not None,
                           self.key, self.next_key, bisect_right(PLAN_DISTANCE_EDGES, self.notes_until_next_key(note))))

    def window(self, start: int, stop: int) -> Dict[str, torch.Tensor]:
        """The control inputs [1, stop - start, ...] of the notes start..stop-1, aligned with pitch."""
        states = self.notes[start:stop]
        return to_device({'chord_chroma': torch.stack([state[0] for state in states]).unsqueeze(0),
                          'chord_anchor_pc': torch.tensor([[state[1] for state in states]]),
                          'chord_active': torch.tensor([[state[2] for state in states]]),
                          'plan_key': torch.tensor([[[state[3], state[4]] for state in states]]),
                          'plan_key_distance': torch.tensor([[state[5] for state in states]])}, device)

class Agent:
    """The simulated agent: it walks the piece's chord and key lists and sends each message to the adaptors when the
    performance reaches the note where it starts. At the piece's end it releases the chord adapter; the last key stays.
    In play, each message is printed and logged for the saved performance."""

    def __init__(self, chord_list: list, key_list: list, end_note: int) -> None:
        messages = ([(note, seconds, ('key', key, next_key, next_note))
                     for note, seconds, key, next_key, next_note in key_list]
                    + [(note, seconds, ('chord', chord)) for note, seconds, chord in chord_list]
                    + [(end_note, None, ('chord', None))])
        self.messages = sorted(messages, key=lambda entry: entry[0])  # stable: a key before the chord of its note
        self.end_note = end_note
        self.sent = 0
        self.log: List[Tuple[float, int, str]] = []  # (perf_counter time, notes generated so far, message)

    def reset(self) -> None:
        self.sent = 0
        self.log.clear()

    def act(self, note: int, adaptors: AdaptorInputs, in_play: bool = True) -> None:
        """Send every message due at this note, an index of dict_output_tokens and so a note of the recording."""
        while self.sent < len(self.messages) and self.messages[self.sent][0] <= note:
            _, seconds, message = self.messages[self.sent]
            self.sent += 1
            adaptors.receive(message)
            if not in_play:
                continue
            if message[0] == 'key':
                text = (f'key adapter: {key_text(message[1])}, next {key_text(message[2])}'
                        + (f' in {adaptors.notes_until_next_key(note)} notes' if message[3] is not None else ''))
            else:
                text = f'chord adapter: {chord_text(message[1], adaptors.key) if message[1] else "release"}'
            when = 'end of the piece' if seconds is None else f'{seconds:.1f} s in the recording'
            print(f'Agent, note {note} ({when}): {text}')
            self.log.append((time.perf_counter(), note - CTX_LEN, text))

    def status(self, note: int, adaptors: AdaptorInputs) -> str:
        """One line: the held chord, the key plan and where the agent is in the piece."""
        plan = f'Key: {key_text(adaptors.key)}'
        if adaptors.next_key != HOME_KEY_UNKNOWN:
            plan += f', next {key_text(adaptors.next_key)} in {adaptors.notes_until_next_key(note)} notes'
        return (f'Agent chord: {chord_text(adaptors.chord, adaptors.key)}  |  {plan}  |  '
                f'{PIECE} note {min(note, self.end_note)} of {self.end_note}')

piece_tokens, chord_list, key_list = read_piece(RNBERT_DIR + PIECES[PIECE][0], PIECES[PIECE][1])
agent = Agent(chord_list, key_list, len(piece_tokens['pitch']))
adaptors = AdaptorInputs()
print(f"{PIECE}: {len(piece_tokens['pitch'])} notes, {sum(chord is not None for _, _, chord in chord_list)} chords, "
      f"{len(key_list)} keys:")
for note, seconds, key, _, _ in key_list:
    print(f'  note {note} ({seconds:.1f} s): {key_text(key)}')

def start_agent() -> None:
    """The agent from the start: the primer's notes get their chords and key plan, as the agent's past."""
    agent.reset()
    adaptors.reset()
    for note in range(CTX_LEN):
        agent.act(note, adaptors, in_play=False)
        adaptors.stamp(note)

@torch.inference_mode()
def next_pitch(context: Dict[str, torch.Tensor], controls: Dict[str, torch.Tensor], style_context: torch.Tensor,
               style_context_mask: torch.Tensor) -> int:
    """The next pitch under the agent's chord and key plan, over the whole window without a KV cache
    (AE_style_combined_plan has no gen_pitch_token for a plan yet). The controls describe the target notes, so the
    decoder gets them from the window's second note on, as in test/key_plan_lookahead.py."""
    decoder_context = model._uncached_decoder_context(context)
    logits = model.decoder(decoder_context, style_context=style_context, style_context_mask=style_context_mask,
                           **{key: value[:, 1:] for key, value in controls.items()})[:, -1]
    probs = F.softmax(logits.float() / TEMPERATURE, dim=-1)
    return torch.multinomial(probs, 1).item()

# QWERTY function keys, as pygame key names. None of them is a note key.
TONIC_DOWN_KEY, TONIC_UP_KEY = 'h', 'k'
TONIC_KEYS_TEXT = 'H/K tonic'
STYLE_KEYS = ('f1', 'f2', 'f3', 'f4', 'f5')
MOTIF_STYLE_KEY = 'f6'
MEMORY_KEY = 'm'
SAVE_KEY = 'p'          # S in interaction_buttons_style.py
RESET_KEY = 'backspace' # also R there
QUIT_KEY = 'escape'     # as in interaction_arrows.py

# Audible primer preview: only the tail of the context (model + visualizer still use full CTX_LEN).
PRIMER_PLAYBACK_LAST_N = 1
# >1.0 shortens wall-clock waits during play_primer (musical spacing unchanged in tokens).
PRIMER_PLAYBACK_SPEED = 1

NUM_BUTTONS = cfg['num_buttons']
HIGHLIGHT_MOTIF_LEN = 30

class JokerDetector:
    """As in interaction_buttons_style.py. Detects fast repetitive alternation of exactly 2 keys and tracks
    which specific keys are the current joker pair.

    Only the 2 keys involved in the fast alternation become joker keys;
    all other keys remain normal buttons. The joker pair stays active as
    long as the performer keeps pressing those keys fast. Once the gap
    exceeds max_interval_ms the pair is cleared. A new fast 2-key pattern
    (possibly with different keys) establishes a new joker pair."""

    def __init__(self, window_size: int = JOKER_WINDOW_SIZE,
                 max_interval_ms: float = JOKER_MAX_INTERVAL_MS):
        self.window_size: int = window_size
        self.max_interval_ms: float = max_interval_ms
        self.history: List[tuple] = []  # (key, timestamp_ms) sliding window
        self.joker_keys: set = set()    # the 2 MIDI keys currently acting as joker (empty = no joker)
        self.last_joker_time_ms: float = 0.0  # timestamp of last joker-key press

    def update(self, key: int, timestamp_ms: float) -> bool:
        """Register a note-on event. Returns True if THIS key is a joker key."""

        # Expire joker pair if the performer stopped pressing them fast
        if self.joker_keys and (timestamp_ms - self.last_joker_time_ms) > self.max_interval_ms:
            self.joker_keys = set()

        # If this key is already one of the active joker keys, keep it joker
        if key in self.joker_keys:
            self.last_joker_time_ms = timestamp_ms
            self._push_history(key, timestamp_ms)
            return True

        # Not a current joker key — add to history for new-pattern detection
        self._push_history(key, timestamp_ms)

        # Check if the history now shows a new fast 2-key alternation
        if self._detect_pattern():
            self.joker_keys = set(h[0] for h in self.history)
            self.last_joker_time_ms = timestamp_ms
            return True  # this key is part of the newly detected pair

        return False

    def _push_history(self, key: int, timestamp_ms: float) -> None:
        self.history.append((key, timestamp_ms))
        if len(self.history) > self.window_size:
            self.history.pop(0)

    def _detect_pattern(self) -> bool:
        if len(self.history) < self.window_size:
            return False
        # All consecutive intervals must be fast
        for idx in range(1, len(self.history)):
            if self.history[idx][1] - self.history[idx - 1][1] > self.max_interval_ms:
                return False
        # Exactly 2 distinct keys
        keys = set(h[0] for h in self.history)
        return len(keys) == 2

    def reset(self) -> None:
        self.history.clear()
        self.joker_keys = set()
        self.last_joker_time_ms = 0.0


'''THREADING'''
# The MIDI callback runs on another thread; the QWERTY keys come from the main thread (pygame/SDL must run there on
# macOS). Both generate notes under buffer_lock.
buffer_lock = Lock()
save_lock = Lock()
reset_requested = Event()
memory_key_held = Event()

# As interaction_combined.py: paired entries keep the one-row legend within the 1200 px window, and the alternative
# arrow keys (3 4 5 up, C V B down) are not shown. The agent's chord and key plan are in the status lines.
CONTROLS_LEGEND: List[Tuple[str, str]] = [
    ('E R T / D F G', 'Arrows up / down'),
    ('SPACE', 'Same pitch'),
    ('X S W 2', 'Joker'),
    ('M', 'Capture memory'),
    ('P / BACKSPACE', 'Save / Reset'),
    ('F1-F5 / F6', 'Styles / Memory'),
]

''' AGENT '''
# The agent's messages change the adaptor inputs in the MIDI callback, under buffer_lock; the main thread only shows them.
start_agent()

def status_text() -> str:
    """The tonic line, and the agent's chord (numeral in the agent's key) and key plan for the next note."""
    return tonic_status() + '  |  ' + TONIC_KEYS_TEXT + '\n' + agent.status(i + CTX_LEN, adaptors)

# save_agent_log writes the agent's messages relative to the first generated note, which is time 0 of the saved MIDI.
gen_start_time: Optional[float] = None

'''VISUALIZER'''
visualizer = Visualizer(
    button_slots=cfg['num_buttons'],
    controls_legend=CONTROLS_LEGEND,
    show_event_numbers=SHOW_EVENT_NUMBERS,
    status_text=TONIC_KEYS_TEXT + '\n' + agent.status(CTX_LEN, adaptors)  # tonic_shift and i do not exist yet
)

'''MIDI IN CALLBACK'''
def midiin_callback(event, data=None):
    message, deltatime = event

    if message[0] & 0xF0 == NOTE_ON:
        status, note, velocity = message
        with buffer_lock: # lock to avoid race condition
            manageNote(note, velocity)

    if message[0] & 0xF0 == NOTE_OFF:
        status, note, velocity = message
        with buffer_lock:
            manageNote(note, 0)

    if message[0] & 0xF0 == 176:  # 176 is the status for control change

        if message[1] == 18 and message[2] > 0: # Using REC button as a trigger to save performance
          with save_lock:
            print("saving performance")
            save_performance()
            sys.exit(0)

        if message[1] == 17 and message[2] > 0: # Using PLAY button as a trigger to reset the context
          print("resetting context")
          reset_requested.set()

def key_to_button(key):
    key = key - KEY_OFFSET # keyboard starts at C = 48
    button = key #% 20 # 12 white keys, 8 black keys

    # using xinxe interface
    if XINXE_INTERFACE:
        button = key
    else:
        toWhite = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 7, 7, 8, 8, 9, 10, 10, 11, 11, 12, 12, 13, 14, 14, 15, 15, 16, 17, 17, 18, 18, 19, 19, 20, 21, 21, 22,22,23,23,24]
        if key < 0 or key >= len(toWhite):
          button = 0
        else:
          button = toWhite[button] # convert to white key index
        button = max(0, min(cfg['num_buttons'] - 1, button))
    if TRACES:
        print("button", button)
    return button

"""# FLUIDSYNTH INIT """
fs = fluidsynth.Synth()
fs.start()
sfid = fs.sfload("./piano.sf2")
fs.program_select(0, sfid, 0, 0)

def cleanup():
    """Properly release audio and MIDI resources before exit, as in interaction_buttons_style.py"""
    print("Cleaning up...")
    try:
        fluidsynth.delete_fluid_audio_driver(fs.audio_driver)
    except:
        pass
    try:
        midiin.close_port()
    except:
        pass

atexit.register(cleanup)
signal.signal(signal.SIGHUP, lambda signum, frame: sys.exit(0))
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))

def playNote(note, velocity=100):
    if TRACES:
        print("fluidNote", note, velocity)
    if velocity > 0:
        fs.noteon(0, note, velocity)
    else:
        fs.noteoff(0, note)

def save_performance():
  global dict_output_tokens
  global i

  if i <= 0:
      print("nothing recorded to save")
      return

  # Only the generated continuation (indices CTX_LEN .. CTX_LEN+i-1), not the seed primer.
  context = {
      'dtime': dict_output_tokens['dtime'][CTX_LEN:CTX_LEN + i],
      'pitch': dict_output_tokens['pitch'][CTX_LEN:CTX_LEN + i],
      'dur': dict_output_tokens['dur'][CTX_LEN:CTX_LEN + i],
    }

  # generate a midi file from generated pitches
  song_d = dict_to_song(context)

  stamped_path = output_midi_name + '_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
  detailed_stats = ms_SONG_to_MIDI_Converter(song_d, output_file_name = stamped_path,
                                                            timings_multiplier=1
                                                            )
  save_agent_log(stamped_path)
  print("saved performance", stamped_path + '.mid')

def save_agent_log(stamped_path):
  # As save_chord_log of interaction_combined_chords.py: one line per message the agent sent in play; times are seconds
  # since the first generated note (the saved MIDI's time 0), and notes_before counts the generated notes before it.
  with open(stamped_path + '_agent.txt', 'w') as f:
    f.write(f"piece\t{PIECE}\t{PIECES[PIECE][0]}\n")
    f.write("time_s\tnotes_before\tmessage\n")
    for t, notes_before, text in list(agent.log):
      f.write(f"{t - gen_start_time:.3f}\t{notes_before}\t{text}\n")
    # Control code of every generated note, aligned with the saved MIDI's notes: buttons 0-18, joker 19, arrows 20-26.
    f.write("buttons\t" + ' '.join(map(str, b[CTX_LEN:CTX_LEN + i])) + "\n")

def reset_context():
    global i
    global dict_output_tokens, dict_input_tokens
    global b

    with buffer_lock:
        i = 0
        # The window restarts at the seed: the agent starts the piece again after the primer.
        start_agent()
        # Reset and extend dict_output_tokens to accommodate TOTAL_GEN_LEN + CTX_LEN tokens
        for key in dict_input_tokens.keys():
            extended_list = dict_input_tokens[key].copy()
            extended_list.extend([0] * (TOTAL_GEN_LEN + CTX_LEN - len(extended_list)))
            dict_output_tokens[key] = extended_list
        # Rebuild b from seed and extend to match TOTAL_GEN_LEN + CTX_LEN
        seed_context = {
            'dtime': torch.tensor(dict_input_tokens['dtime'], dtype=torch.long).unsqueeze(0).to(device),
            'pitch': torch.tensor(dict_input_tokens['pitch'], dtype=torch.long).unsqueeze(0).to(device),
            'dur':   torch.tensor(dict_input_tokens['dur'],   dtype=torch.long).unsqueeze(0).to(device),
        }
        with torch.inference_mode():
            e = model.encoder(seed_context)
            b = model.real_to_discrete(e).squeeze(0).clone().detach().tolist()
        b.extend([0] * (TOTAL_GEN_LEN + CTX_LEN - len(b)))

        joker_detector.reset()
        # Back on the primer: choose the tonic's octave again.
        tonic_shift.set_tonic(tonic_shift.tonic_pc)
        update_tonic()

''' VARIABLES '''
context = None
timeLast = 0
i = 0 # num current tokens in context after CTX_LEN
noteOn_dict = {} # MIDI note, or ('qwerty', key): (pitch, timeIn, control)
first_note = True
joker_detector = JokerDetector()

''' BUILD CTX '''
# Seed: the first CTX_LEN notes of the agent's recording, its primer (encoded alone, as in test/key_plan_lookahead.py)
dict_input_tokens = {key: values[:CTX_LEN] for key, values in piece_tokens.items()}
num_notes = len(dict_input_tokens['pitch'])

# Extend dict_output_tokens to accommodate TOTAL_GEN_LEN + CTX_LEN tokens
dict_output_tokens = {}
for key in dict_input_tokens.keys():
    # Create a list with enough space for all generated tokens
    extended_list = dict_input_tokens[key].copy()
    # Extend with zeros to ensure we have enough space
    extended_list.extend([0] * (TOTAL_GEN_LEN + CTX_LEN - len(extended_list)))
    dict_output_tokens[key] = extended_list

if TRACES:
    print("num_notes", num_notes)
# Build context tokens
context = {
    'dtime': torch.tensor(dict_input_tokens['dtime'], dtype=torch.long).unsqueeze(0),
    'pitch': torch.tensor(dict_input_tokens['pitch'], dtype=torch.long).unsqueeze(0),
    'dur': torch.tensor(dict_input_tokens['dur'], dtype=torch.long).unsqueeze(0)
    }
context = to_device(context, device)

style_seq_len = int(cfg.get('style_seq_len', CTX_LEN))
MOTIF_STYLE_IDX = len(PIECES)

def _encode_style_pitch_list(pitch_list: List[int], repeat_to_style_len: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    valid_len = min(len(pitch_list), style_seq_len)
    if valid_len <= 0:
        _spp = torch.full((1, style_seq_len), PAD_IDX, dtype=torch.long, device=device)
        _smask = torch.zeros((1, style_seq_len), dtype=torch.bool, device=device)
    elif repeat_to_style_len:
        _motif = torch.tensor(pitch_list[:valid_len], dtype=torch.long, device=device)
        _repeat_count = (style_seq_len + valid_len - 1) // valid_len
        _spp = _motif.repeat(_repeat_count)[:style_seq_len].unsqueeze(0)
        _smask = torch.ones((1, style_seq_len), dtype=torch.bool, device=device)
    else:
        _pitch_list = pitch_list[:style_seq_len]
        if valid_len < style_seq_len:
            _pitch_list = _pitch_list + [PAD_IDX] * (style_seq_len - valid_len)
        _mask_list = [True] * valid_len + [False] * (style_seq_len - valid_len)
        _spp = torch.tensor(_pitch_list, dtype=torch.long).unsqueeze(0).to(device)
        _smask = torch.tensor(_mask_list, dtype=torch.bool).unsqueeze(0).to(device)

    with torch.inference_mode():
        _sctx = model.encode_style(_spp, _smask)
    return _sctx, _smask

# Pre-encode all MIDI style prompts to avoid latency on style switch
style_contexts: List[torch.Tensor] = []
style_context_masks_list: List[torch.Tensor] = []
for _file, _note_limit in PIECES.values():
    _style_tokens, _, _ = read_piece(RNBERT_DIR + _file, _note_limit)
    _sctx, _smask = _encode_style_pitch_list(_style_tokens['pitch'][:style_seq_len])
    style_contexts.append(_sctx)
    style_context_masks_list.append(_smask)
    print(f"Style {len(style_contexts)} encoded: {_file}")

active_style_idx: int = list(PIECES).index(PIECE)  # the agent's piece
highlight_motif_pitch_tokens: List[int] = []
motif_style_ready = False
style_contexts.append(style_contexts[active_style_idx])
style_context_masks_list.append(style_context_masks_list[active_style_idx])
style_context = style_contexts[active_style_idx]
style_context_mask = style_context_masks_list[active_style_idx]

def capture_highlight_motif() -> None:
    global highlight_motif_pitch_tokens
    global motif_style_ready

    with buffer_lock:
        end_idx = CTX_LEN + i
        start_idx = max(CTX_LEN, end_idx - HIGHLIGHT_MOTIF_LEN)
        _pitch_list = list(dict_output_tokens['pitch'][start_idx:end_idx])

    if len(_pitch_list) <= 0:
        print("No generated pitch tokens yet for highlight motif")
        return

    _sctx, _smask = _encode_style_pitch_list(_pitch_list, repeat_to_style_len=True)
    with buffer_lock:
        highlight_motif_pitch_tokens = _pitch_list
        style_contexts[MOTIF_STYLE_IDX] = _sctx
        style_context_masks_list[MOTIF_STYLE_IDX] = _smask
        motif_style_ready = True
    print(f"Highlight motif saved: {len(highlight_motif_pitch_tokens)} pitch tokens. Press {MOTIF_STYLE_KEY.upper()} to activate.")

with torch.inference_mode():
    e = model.encoder(context) # encoder output (batch, seq_len)
    b = model.real_to_discrete(e).squeeze(0) # primer buttons (batch, seq_len); the primer has no second-hand notes
    b = b.clone().detach().tolist()
    b.extend([0] * (TOTAL_GEN_LEN + CTX_LEN - len(b)))

''' TONIC DISPLAY '''
# As in interaction_buttons_style.py: the tonic in the model's map is only shown.
# It starts on the tonic of the agent's key at the end of the primer; H/K moves it.
tonic_shift = TonicShift(0 if adaptors.key == HOME_KEY_UNKNOWN else adaptors.key % 12, NUM_BUTTONS)

def update_tonic() -> None:
    """Finds the tonic in the model's map again, from the last CTX_LEN notes and their buttons."""
    notes = [(pitch, button) for pitch, button in zip(dict_output_tokens['pitch'][i:i+CTX_LEN], b[i:i+CTX_LEN])
             if button < NUM_BUTTONS]  # a joker or arrow note has no place in the map
    if tonic_shift.update([pitch for pitch, _ in notes], [button for _, button in notes]):
        print(tonic_status())

def tonic_status() -> str:
    if tonic_shift.tonic is None:
        return f"Tonic {PC_NAMES[tonic_shift.tonic_pc]}"
    return f"Tonic {pitch_name(tonic_shift.tonic)} on button {tonic_shift.tonic_button}"

update_tonic()

# Full CTX_LEN in the primer strip and in the model; audible tail runs after MIDI opens (main loop).
visualizer.primer(dict_input_tokens['pitch'][:CTX_LEN], dict_input_tokens['dtime'][:CTX_LEN],
                  b[:CTX_LEN], dict_input_tokens['dur'][:CTX_LEN])

def manageNote(note, velocity, control=None):
  """Note-on (velocity > 0) or note-off of one key of either keyboard.
  A MIDI key is its note number and gets a button, or the joker when it is one of a fast-repeated pair or a
  forced key. A QWERTY key is ('qwerty', pygame key) and brings its control: JOKER, or JOKER + 1 + arrow."""
  global context  # Access the global context
  global timeLast # time of last note, global variable
  global b # control code array
  global i # num current tokens in context after CTX_LEN
  global dict_output_tokens # output tokens
  global noteOn_dict # key: (pitch, timeIn, control)
  global first_note
  global visualizer
  global active_style_idx
  global gen_start_time

  if TRACES:
    print("key", note)

  now = time.perf_counter()
  timeNew = now / TIME_UNIT

  if velocity > 0: # noteOn
    # Update position token
    dtime = min(127, max(0, int(timeNew) - int(timeLast)))
    # The recording can grow past TOTAL_GEN_LEN, as for interaction_buttons_style.py's timing models.
    for values in (*dict_output_tokens.values(), b):
        if len(values) <= i + CTX_LEN:
            values.extend([0] * (i + CTX_LEN + 1 - len(values)))
    if first_note:
        dtime = 0
        first_note = False

    timeLast = timeNew
    if i == 0:
        gen_start_time = time.perf_counter()
    dict_output_tokens['dtime'][i+CTX_LEN] = dtime

    if control is None:
        # A MIDI key: keep tracking fast 2-key alternation.
        repeated_pair_joker = joker_detector.update(note, now * 1000)
        if repeated_pair_joker or note in JOKER_FORCED_KEYS:
            control = JOKER
            if TRACES:
                print("JOKER detected")
        else:
            try:
                control = key_to_button(note)
            except:
                control = 0
                print("ERROR key_to_button", note)
    second_hand = control >= JOKER  # the joker and arrow notes, which the model flags

    b[i+CTX_LEN] = control
    context = {
      'pitch': torch.tensor(dict_output_tokens['pitch'][i:i+CTX_LEN+1], dtype=torch.long).unsqueeze(0),
      'button': torch.tensor(b[i:i+CTX_LEN+1], dtype=torch.long).unsqueeze(0)
    }
    context = to_device(context, device)
    # The agent sends the messages due at this note of the recording; the note keeps the adaptor inputs then in force.
    agent.act(i + CTX_LEN, adaptors)
    adaptors.stamp(i + CTX_LEN)
    # The adaptor inputs over the same window: chord chroma [1, CTX_LEN+1, 12], anchor and active [1, CTX_LEN+1], key
    # plan [1, CTX_LEN+1, 2] and its distance [1, CTX_LEN+1].
    controls = adaptors.window(i, i + CTX_LEN + 1)
    if TRACES:
        print("ctx", i+CTX_LEN+1, "of", TOTAL_GEN_LEN+CTX_LEN)
    new_pitch_token = next_pitch(context, controls, style_contexts[active_style_idx],
                                 style_context_masks_list[active_style_idx])
    dict_output_tokens['pitch'][i+CTX_LEN] = new_pitch_token

    playNote(new_pitch_token, velocity)
    visualizer.get_note(new_pitch_token, velocity, is_joker=second_hand)
    visualizer.get_button(control, velocity)  # the codes from JOKER up go to the joker lane

    noteOn_dict[note] = (new_pitch_token, timeNew, control)

    i += 1
    # After the new note, so the tonic row and status include it.
    update_tonic()

  else: # noteOff
    if note in noteOn_dict:

      # get pitch, time, and control from dictionary of accumulated notesOns without noteOff
      pitch, noteOn_time, control = noteOn_dict[note]

      playNote(pitch, 0)
      visualizer.get_note(pitch, 0)
      visualizer.get_button(control, 0)
      # Remove from dictionary to allow the same note to be played again
      del noteOn_dict[note]

"""# KEYBOARD — the QWERTY note keys play arrow and joker notes, and the other keys are the functions above. Keys come from the visualizer window as pygame events, read in the main loop. """
def _on_key_press(c: str) -> None:
    global active_style_idx
    global style_context
    global style_context_mask
    if c == MEMORY_KEY:
        if not memory_key_held.is_set():
            memory_key_held.set()
            capture_highlight_motif()
        return
    if c in STYLE_KEYS:
        active_style_idx = STYLE_KEYS.index(c)
        style_context = style_contexts[active_style_idx]
        style_context_mask = style_context_masks_list[active_style_idx]
        print(f"Style {c.upper()} active: {list(PIECES)[active_style_idx]}")
    if c == MOTIF_STYLE_KEY:
        if motif_style_ready:
            active_style_idx = MOTIF_STYLE_IDX
            style_context = style_contexts[active_style_idx]
            style_context_mask = style_context_masks_list[active_style_idx]
            print("Highlight motif active")
        else:
            print("No highlight motif saved yet. Press M first.")
    if c == RESET_KEY:
        print("resetting context")
        reset_context()
    if c == SAVE_KEY:
        save_performance()
    if c in (TONIC_DOWN_KEY, TONIC_UP_KEY):
        with buffer_lock:
            tonic_shift.set_tonic(tonic_shift.tonic_pc + (1 if c == TONIC_UP_KEY else -1))
            update_tonic()
    if c == QUIT_KEY:
        raise SystemExit

def _on_key_release(c: str) -> None:
    if c == MEMORY_KEY:
        memory_key_held.clear()

def handle_pygame_events() -> None:
    """Keyboard events from the visualizer window (main thread)."""
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            raise SystemExit
        if event.type in (pygame.KEYDOWN, pygame.KEYUP):
            if event.key in ARROW_KEYS or event.key in JOKER_KEYS:
                control = JOKER if event.key in JOKER_KEYS else JOKER + 1 + ARROW_KEYS[event.key]
                velocity = QWERTY_VELOCITY if event.type == pygame.KEYDOWN else 0
                with buffer_lock:
                    manageNote(('qwerty', event.key), velocity, control)
                continue
            c, pressed = pygame.key.name(event.key), event.type == pygame.KEYDOWN
            (_on_key_press if pressed else _on_key_release)(c)
        elif event.type == pygame.WINDOWFOCUSLOST:
            # A key-up may go to another app after focus changes: release the held QWERTY notes.
            with buffer_lock:
                for note in [note for note in noteOn_dict if isinstance(note, tuple)]:
                    manageNote(note, 0)

"""# MIDI IN """

try:
   # Create MIDI input object
    if torch.backends.mps.is_available():
        midiin = rtmidi.MidiIn(rtmidi.API_MACOSX_CORE)  #  for Mac
        MIDI_PORT = 0 #  Axiom 0 for Mac
    else:
        midiin = rtmidi.MidiIn(rtmidi.API_LINUX_ALSA)  #  for Linux
        MIDI_PORT = 1 # minicontrol32 in linux


    # List available ports
    available_ports = midiin.get_ports()

    if available_ports:
        print("Available MIDI input ports:")
        for port_index, port in enumerate(available_ports):
            print(f"[{port_index}] {port}")
        # Open first available port
        midiin.open_port(MIDI_PORT)

        print(f"Using MIDI input port: {available_ports[MIDI_PORT]}")

    midiin.set_callback(midiin_callback)

    startup_primer_done = False
    while True:
      time.sleep(0.0001)
      if not startup_primer_done:
          with buffer_lock:
              visualizer.play_primer(playNote, last_n=PRIMER_PLAYBACK_LAST_N,
                                     playback_speed=PRIMER_PLAYBACK_SPEED)
          startup_primer_done = True
      if reset_requested.is_set():
          reset_requested.clear()
          reset_context()
      handle_pygame_events()
      visualizer.status_text = status_text()
      visualizer.set_chord_chroma(adaptors.chroma().float().tolist(), adaptors.chord is not None)
      visualizer.tonic_pitch = tonic_shift.tonic  # the tonic nearest button 7, as a faint row in the pitch roll
      visualizer.draw(handle_events=False)
except (EOFError, KeyboardInterrupt, SystemExit):
    print("Bye.")
