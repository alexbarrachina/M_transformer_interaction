#===================================================================================================
# Monster Genie interaction_combined_chords.py Python module (copied from interaction_combined.py)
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
# pip install pyfluidsynth
from typing import List, Optional, Tuple
from rtmidi.midiconstants import NOTE_ON, NOTE_OFF
import rtmidi
# pip install python-rtmidi
from threading import Lock, Event
import pygame

import torch

from params import *
from model_loader import load_model
from models import get_model_hparams
from midiUtils import midi_to_dict, to_device, dict_to_song, ms_SONG_to_MIDI_Converter
from visualizer import Visualizer
from timing import TIME_UNIT
from tonic_shift import TonicShift
from pitch_reins import PC_NAMES, pitch_name
from harmony.chord_joker import Chord, ChordControls, chord_label, key_name, tonic_key
from interaction_1_button_chords import FIXED_CHORDS

TRACES = False
USE_CACHE = False
CACHE_IDLE_TIMEOUT = 2.0  # seconds - clear KV cache after this idle gap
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
# AE_style_combined_frame_v2_chords
# AE_style_combined_v2_chords
# AE_style_combined_v2_all_chords
# A chord preset's ckpt_file_name is its last checkpoint; CHECKPOINT_PATH can point to its best one.
model_name = os.environ.get('MODEL_NAME', 'AE_style_combined_frame_v2_chords')
cfg = get_model_hparams(model_name)
if os.environ.get('CHECKPOINT_PATH'):
    cfg['ckpt_file_name'] = os.environ['CHECKPOINT_PATH']
model = load_model(model_name=model_name, cfg=cfg )
model.to(device)
model.eval()
JOKER = model.joker_button_idx  # control code of a joker note; arrow a is JOKER + 1 + a
''' PARAMS '''
# Get sample seed MIDI path
sample_midi_path1 = './samples/Bach_Prelude_and_Fugue_in_C_major.mid'
sample_midi_path2 = './samples/clairTester_to_end.midi'
sample_midi_path3 = './samples/Chopin_Nocturnes_Op9No1_In_B_Flat_Minor.mid'
sample_midi_path4 = './samples/Scott_Cyril_Lotus_Land.mid'
sample_midi_path5 = './samples/Satie_Gymnopedie_No1_no_melody.midi'

sample_midi_path_init = sample_midi_path3
STYLE_IDX_INIT = 3

# Style prompts for keys F1-F5 — set each path to a different MIDI to transfer style on-the-fly.
style_prompt_midi_paths: List[str] = [
    sample_midi_path1,  # key F1
    sample_midi_path2,  # key F2
    sample_midi_path3,  # key F3
    sample_midi_path4,  # key F4
    sample_midi_path5,  # key F5
]
# Base path; save_performance appends _YYYYMMDD_HHMMSS before .mid (its logs share the stamp)
output_midi_name = './out/interactive_combined_chords'

# FIXED_CHORDS of interaction_1_button_chords.py follows this order (path5 is the same Satie piece).
sample_midi_paths = [sample_midi_path1, sample_midi_path2, sample_midi_path3,
                     sample_midi_path4, sample_midi_path5]
fixed_chords = FIXED_CHORDS[sample_midi_paths.index(sample_midi_path_init)]

# Chord keys (the user's layout, 2026-12-01): Z A Q 1, the column left of the joker keys, hold I, ii, IV and V of the
# primer's chords (fixed_chords keys 1, 2, 4, 5), and 6, 7 its vi and bVII. With Option or Ctrl (Option+Z A Q 1 type
# Ω å œ | on the Spanish Mac keyboard), Z A Q 1 hold the dominant seventh of their chord: V7, V/ii, V/IV, V/V.
# They replace fixed_chords' Shift chords (V/V, and Satie's V7), which are the same chords; Shift does nothing here.
CHORD_KEYS = {'z': '1', 'a': '2', 'q': '4', '1': '5', '6': '6', '7': '7'}  # key: fixed_chords key
DOMINANT_KEYS = ('z', 'a', 'q', '1')
NOTE_NAMES = ('C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')
chord_bank = {key: fixed_chords[fixed_key] for key, fixed_key in CHORD_KEYS.items()}
for key in DOMINANT_KEYS:
    target = chord_bank[key]
    root = (target.root_pc + 7) % 12
    # ChordControls names a key's second chord 'shift+<key>'; handle_pygame_events passes Option or Ctrl as its shift.
    chord_bank['shift+' + key] = Chord(f"{NOTE_NAMES[root]}7 (V of {target.name.split(' (')[0]})", root, (0, 4, 7, 10))
# The numerals are in the tonic shown, in the primer's mode (its tonic chord is major or minor).
PRIMER_MINOR = tonic_key(fixed_chords['1'])[1]

def chord_legend(music_key: Tuple[int, bool]) -> str:
    """The chord keys and their chords, with each chord's numeral in music_key (tonic pitch class, minor)."""
    legend = key_name(*music_key) + ':  ' + '  |  '.join(f'{key.upper()}: {chord_label(chord_bank[key], *music_key)}'
                                                         for key in CHORD_KEYS)
    legend += '\nOption/Ctrl +  ' + '  |  '.join(f"{key.upper()}: {chord_label(chord_bank['shift+' + key], *music_key)}"
                                                for key in DOMINANT_KEYS)
    return legend

# Tonic (pitch class) per primer, as in interaction_buttons_style.py.
SAMPLE_TONICS = {
    sample_midi_path1: 0,    # C major
    sample_midi_path2: 1,    # Db major
    sample_midi_path3: 10,   # Bb minor
    sample_midi_path4: 3,    # Eb minor
    sample_midi_path5: 2,    # D major
}

def primer_tonic(path: str) -> int:
    if path in SAMPLE_TONICS:
        return SAMPLE_TONICS[path]
    from pathlib import Path
    from harmony.key_track import track_key
    track = track_key(Path(path))
    if track is None or track.global_key is None:
        print(f"No key found for {path}; the tonic display uses C")
        return 0
    return track.global_key.tonic_pc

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
# arrow keys (3 4 5 up, C V B down) are not shown. The chord keys are in the status lines.
CONTROLS_LEGEND: List[Tuple[str, str]] = [
    ('E R T / D F G', 'Arrows up / down'),
    ('SPACE', 'Same pitch'),
    ('X S W 2', 'Joker'),
    ('M', 'Capture memory'),
    ('P / BACKSPACE', 'Save / Reset'),
    ('F1-F5 / F6', 'Styles / Memory'),
]

''' CHORD CONTROLS '''
# As in interaction_buttons_style_chords.py: held chord states aligned with the CTX_LEN+1 window of manageNote. Protect
# them with buffer_lock: keys change them on the main thread, notes read them in the MIDI callback.
chord_controls = ChordControls(CTX_LEN, CTX_LEN, chord_bank)

def status_text() -> str:
    """The tonic line, the held chord on one line, and the chord keys on two, with numerals in the tonic shown."""
    music_key = (tonic_shift.tonic_pc, PRIMER_MINOR)
    return (tonic_status() + '  |  ' + TONIC_KEYS_TEXT + '\n'
            + chord_controls.status(music_key).replace('\n', '  |  ') + '\n' + chord_legend(music_key))

# Chord presses for reconstructing a performance: (perf_counter time, notes generated so far, chord name).
# save_chord_log writes them relative to the first generated note, which is time 0 of the saved MIDI.
chord_log: List[Tuple[float, int, str]] = []
logged_chord_name = ''
gen_start_time: Optional[float] = None

'''VISUALIZER'''
visualizer = Visualizer(
    button_slots=cfg['num_buttons'],
    controls_legend=CONTROLS_LEGEND,
    show_event_numbers=SHOW_EVENT_NUMBERS,
    status_text=TONIC_KEYS_TEXT + '\n' + chord_controls.status().replace('\n', '  |  ') + '\n'
                + chord_legend(tonic_key(fixed_chords['1']))  # tonic_shift does not exist yet: the primer's key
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
  save_chord_log(stamped_path)
  print("saved performance", stamped_path + '.mid')

def save_chord_log(stamped_path):
  # As in interaction_buttons_style_chords.py: one line per chord change; times are seconds since the first generated
  # note (the saved MIDI's time 0), so a chord pressed before that note has a negative time.
  with open(stamped_path + '_chords.txt', 'w') as f:
    f.write("time_s\tnotes_before\tchord\n")
    for t, notes_before, name in list(chord_log):
      f.write(f"{t - gen_start_time:.3f}\t{notes_before}\t{name or 'free'}\n")
    # Control code of every generated note, aligned with the saved MIDI's notes: buttons 0-18, joker 19, arrows 20-26.
    f.write("buttons\t" + ' '.join(map(str, b[CTX_LEN:CTX_LEN + i])) + "\n")

def reset_context():
    global i
    global dict_output_tokens, dict_input_tokens
    global kv_cache
    global b
    global logged_chord_name

    with buffer_lock:
        i = 0
        kv_cache = None
        # The window restarts at the seed: forget chord history and release held chords.
        chord_controls.reset(CTX_LEN)
        chord_log.clear()
        logged_chord_name = ''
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
kv_cache = None
last_gen_time: float = 0.0
joker_detector = JokerDetector()

''' BUILD CTX '''
# Load seed MIDI
dict_input_tokens, num_notes = midi_to_dict(sample_midi_path_init) # tokens, without vel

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
MOTIF_STYLE_IDX = len(style_prompt_midi_paths)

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
for _spath in style_prompt_midi_paths:
    _style_tokens, _ = midi_to_dict(_spath)
    _sctx, _smask = _encode_style_pitch_list(_style_tokens['pitch'][:style_seq_len])
    style_contexts.append(_sctx)
    style_context_masks_list.append(_smask)
    print(f"Style {len(style_contexts)} encoded: {_spath}")

active_style_idx: int = STYLE_IDX_INIT - 1 # -1 because list is 0-indexed
highlight_motif_pitch_tokens: List[int] = []
motif_style_ready = False
style_contexts.append(style_contexts[active_style_idx])
style_context_masks_list.append(style_context_masks_list[active_style_idx])
style_context = style_contexts[active_style_idx]
style_context_mask = style_context_masks_list[active_style_idx]

def capture_highlight_motif() -> None:
    global highlight_motif_pitch_tokens
    global motif_style_ready
    global kv_cache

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
        kv_cache = None
    print(f"Highlight motif saved: {len(highlight_motif_pitch_tokens)} pitch tokens. Press {MOTIF_STYLE_KEY.upper()} to activate.")

with torch.inference_mode():
    e = model.encoder(context) # encoder output (batch, seq_len)
    b = model.real_to_discrete(e).squeeze(0) # primer buttons (batch, seq_len); the primer has no second-hand notes
    b = b.clone().detach().tolist()
    b.extend([0] * (TOTAL_GEN_LEN + CTX_LEN - len(b)))

''' TONIC DISPLAY '''
# As in interaction_buttons_style.py: the tonic in the model's map is only shown.
tonic_shift = TonicShift(primer_tonic(sample_midi_path_init), NUM_BUTTONS)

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
  global kv_cache
  global last_gen_time
  global active_style_idx
  global gen_start_time

  if TRACES:
    print("key", note)

  now = time.perf_counter()
  timeNew = now / TIME_UNIT

  if velocity > 0: # noteOn
    if USE_CACHE and kv_cache is not None and (time.perf_counter() - last_gen_time) > CACHE_IDLE_TIMEOUT:
        kv_cache = None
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
    # The held chord over the same window: chroma [1, CTX_LEN+1, 12], anchor and active [1, CTX_LEN+1].
    context.update(chord_controls.next_tokens(device))
    if TRACES:
        print("ctx", i+CTX_LEN+1, "of", TOTAL_GEN_LEN+CTX_LEN)
    with torch.inference_mode():
        if USE_CACHE:
            # A held chord recomputes the window and returns no cache.
            new_pitch_token, kv_cache = model.gen_pitch_token(
                context,
                style_context=style_contexts[active_style_idx],
                style_context_mask=style_context_masks_list[active_style_idx],
                cache=kv_cache
            )
        else:
            new_pitch_token, _ = model.gen_pitch_token(
                context,
                style_context=style_contexts[active_style_idx],
                style_context_mask=style_context_masks_list[active_style_idx]
            , temperature=TEMPERATURE)
        last_gen_time = time.perf_counter()
    dict_output_tokens['pitch'][i+CTX_LEN] = new_pitch_token
    chord_controls.commit_note()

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

"""# KEYBOARD — the QWERTY note keys play arrow and joker notes, CHORD_KEYS hold chords, and the other keys are the
   functions above. Keys come from the visualizer window as pygame events, read in the main loop. """
def _on_key_press(c: str) -> None:
    global active_style_idx
    global kv_cache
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
        kv_cache = None
        print(f"Style {c.upper()} active: {style_prompt_midi_paths[active_style_idx]}")
    if c == MOTIF_STYLE_KEY:
        if motif_style_ready:
            active_style_idx = MOTIF_STYLE_IDX
            style_context = style_contexts[active_style_idx]
            style_context_mask = style_context_masks_list[active_style_idx]
            kv_cache = None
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
            # Chord keys, with Option or Ctrl for the dominants (ChordControls' shift chords).
            with buffer_lock:
                handled = chord_controls.handle_key(c, pressed,
                                                    shift=bool(event.mod & (pygame.KMOD_ALT | pygame.KMOD_CTRL)))
            if not handled:
                (_on_key_press if pressed else _on_key_release)(c)
        elif event.type == pygame.WINDOWFOCUSLOST:
            # A key-up may go to another app after focus changes: release the held QWERTY notes and chords.
            with buffer_lock:
                for note in [note for note in noteOn_dict if isinstance(note, tuple)]:
                    manageNote(note, 0)
                chord_controls.release_keyboard()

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
      if chord_controls.chord_name != logged_chord_name:
          logged_chord_name = chord_controls.chord_name
          chord_log.append((time.perf_counter(), i, logged_chord_name))
      visualizer.status_text = status_text()
      visualizer.set_chord_chroma(chord_controls.chroma.float().tolist(), chord_controls.active)
      visualizer.tonic_pitch = tonic_shift.tonic  # the tonic nearest button 7, as a faint row in the pitch roll
      visualizer.draw(handle_events=False)
except (EOFError, KeyboardInterrupt, SystemExit):
    print("Bye.")
