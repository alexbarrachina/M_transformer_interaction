"""
Question: In the user's recordings of 2026-12-06, where do one-step button moves break the melodic shape or repeat the note?
The user heard that AE_style_combined_frame_v2_chords and AE_style_tester_frame_v2 break the melodic shape, mostly on the
higher buttons, and that AE_style_combined_v2_chords and AE_style_tester_v2 repeat pitches on consecutive buttons of a
descending run. This script counts it in those recordings; test/button_runs_shape.py measures it over 60 pieces.
Expected if the user is right: frame models, more notes against the button's direction on the top buttons (12-18) than
below; v2 models, more repeats on descending one-step moves than on ascending ones.
Recordings: the six out/AE_style_*_20261206_*.mid files, each with its _chords.txt button log (one button per note, no chord
pressed), played with the apps interaction_buttons_style.py and interaction_combined_chords.py. out/ is not in git, so the
SHA-256 of every file is written with the result.
Method: no model is run. The notes are read in the order they were pressed (note-on order of the MIDI file) and paired with
the logged buttons. Every pair of consecutive notes whose buttons differ by one is counted, by the register of its lower
button (top: 12-17, so moves within buttons 12-18; below: 0-11) and by direction.
Measures: share of those moves on which the note goes the button's way, repeats the previous note, or goes against the
button's direction, pooled per model over its recordings.
Size and time: 6 recordings, 600 notes; under 1 s.
This is descriptive: one session per model and 2 to 40 moves per cell, and moves within a recording are not independent,
so there is no uncertainty range.
Run: python test/case_studies/button_runs_recordings.py
Results: test/results/button_runs_recordings__out_20261206.txt
Result (2026-12-06): as the user heard. On the top buttons the frame models' notes go against one-step moves 22-34 % of the
time (below button 12: 0-13 %); the v2 models repeat the note on 17-21 % of descending one-step moves on the top buttons
(ascending: 0-15 %; below button 12: 0-7 %). test/button_runs_shape.py confirms both over 60 pieces.
"""

import collections
import hashlib
import sys
from pathlib import Path

import mido

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'test'))

from button_control_strength import git_line

RECORDINGS = ['AE_style_combined_frame_v2_chords_20261206_114553', 'AE_style_combined_frame_v2_chords_20261206_114739',
              'AE_style_tester_frame_v2_20261206_120040', 'AE_style_tester_frame_v2_20261206_120123',
              'AE_style_combined_v2_chords_20261206_115615', 'AE_style_tester_v2_20261206_120329']
TOP = 12  # lowest button of the top register
RESULTS = ROOT / 'test/results/button_runs_recordings__out_20261206.txt'


def pressed_pitches(path: Path) -> list:
    """Pitches in note-on order."""
    return [message.note for message in mido.MidiFile(path) if message.type == 'note_on' and message.velocity > 0]


def logged_buttons(path: Path) -> list:
    return [int(button) for button in path.read_text().split('buttons')[1].split()]


def main() -> None:
    counts = collections.defaultdict(collections.Counter)  # (model, register, direction) -> outcome -> moves
    lines = []
    for name in RECORDINGS:
        midi, log = ROOT / f'out/{name}.mid', ROOT / f'out/{name}_chords.txt'
        pitch, button = pressed_pitches(midi), logged_buttons(log)
        assert len(pitch) == len(button), f'{name}: {len(pitch)} notes, {len(button)} buttons'
        model = name.rsplit('_', 2)[0]
        for index in range(1, len(button)):
            move, interval = button[index] - button[index - 1], pitch[index] - pitch[index - 1]
            if abs(move) != 1:
                continue
            register = 'top 12-18' if min(button[index], button[index - 1]) >= TOP else 'below 12'
            outcome = 'with' if interval * move > 0 else 'repeat' if interval == 0 else 'against'
            counts[(model, register, 'up' if move > 0 else 'down')][outcome] += 1
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        lines.append(f'  {name:<52} {len(pitch):>4} notes  {digest(midi)} {digest(log)}')

    report = ['#' * 64, git_line(), 'Recordings, notes and SHA-256 of .mid and _chords.txt:', *lines, '',
              'One-step button moves, pooled per model; % of the moves of the row.',
              f'{"Model":<36} {"Register":<10} {"Moves":<5} {"Number":>6} {"With":>6} {"Repeat":>7} {"Against":>8}']
    for model, register, direction in sorted(counts):
        outcome = counts[(model, register, direction)]
        moves = sum(outcome.values())
        report.append(f'{model:<36} {register:<10} {direction:<5} {moves:>6} {100 * outcome["with"] / moves:>6.0f} '
                      f'{100 * outcome["repeat"] / moves:>7.0f} {100 * outcome["against"] / moves:>8.0f}')
    report.append('')
    report = '\n'.join(report)
    print(report)
    with open(RESULTS, 'a', encoding='utf-8') as file:
        file.write(report + '\n')


if __name__ == '__main__':
    main()
