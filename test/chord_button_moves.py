"""
Question: While a chord is held, does the note still follow the button moves as with no chord pressed, and does a chord
adapter trained only on clear passages keep them worse than one trained on all labelled chords?
Claim 1 (cost of the new adapter): with the piece's real chord held, the new adapter's notes move in the button's direction
less often than with no chord pressed.
Supported if: the 95 % range of chord held minus no chord lies below zero. Refuted if it lies above zero. Undecided if it
contains zero.
Claim 2 (new against reference): with the same chord held, the new adapter's notes move in the button's direction less
often than the reference adapter's.
Supported if: the 95 % range of new minus reference lies below zero. Refuted if it lies above zero. Undecided if it
contains zero.
Models: two chord adapter checkpoints on the same frozen base (AE_style_jokerParam_chords on the style joker
AE_style_jokerParam_tester_v2, or AE_style_combined_chords on a combined model), the new one first and the reference
second. By default new = save_models/AE_style_jokerParam_chords_clear_best.pth (trained only on chords that at least 60 %
of their notes follow) and reference = save_models/AE_style_jokerParam_chords_best.pth (trained on all labelled chords of
the same data). A base with a single adapter (the combined models) is run with the same checkpoint twice: claim 2 is then
a check run, and the two adapter rows must generate identical notes.
Data: the 60 moments of test/button_moves_generation.py: one chord change in each of 60 pieces of
Training-Data/giantmidi_full_w_chords_unseen_test with at least 33 notes after it, leaving out pieces with over 10 % of
their 8-note sequences in the training data. The adapters used this split only to choose their best checkpoint; their
frozen bases never saw it, except the combined models, which also trained on the hand-segmented files
(giantmidi_sel_segmented_train): since 2026-12-04 the claims are also reported without the moments from those pieces.
Method: test/button_moves_generation.py with a chord. The primer is the pianist's 128 notes before the change, encoded
alone as in the app; then 33 notes are sampled at temperature 1 over a sliding 128-note window while an automatic player
presses the same 33 buttons in every piece (PATTERN: 11 repeats of the same button, 11 one-step, 6 two-step and 4
four-step moves). In the held conditions the piece's real chord at the change is held from the first generated note to
the last. The three conditions (no chord, reference adapter with the chord held, new adapter with the chord held) use the
same primer, style, buttons and sampling noise; only the chord and the adapter change. Without a chord both adapters are
their frozen base, so one no-chord row serves both.
Measure: share of the pattern's moves of 1 to 4 buttons on which the note moves in the button's direction (higher for a
higher button, lower for a lower one), in % per piece; a repeated note counts as not following. Higher keeps the shape
the buttons draw.
Exploratory: the other measures of test/button_moves_generation.py (repeats by move size, octave jumps on one-step moves,
direction and mean interval by move size); the share of generated notes in the held chord, which shows how much the
chord steers (with no chord pressed: the same chord's notes); and plausibility, the probability a model without buttons
or chord (the joker of AE_style_jokerParam_tester_v2, the frozen base of the default adapters) gives the generated notes,
with the pianist's real notes as reference.
Size and time: 60 pieces, 33 notes, 3 conditions; 245 s on the M1 (about 32 s per condition, the rest loading and judging).
Run: python test/chord_button_moves.py [new checkpoint] [reference checkpoint]
Results: test/results/chord_button_moves__<new checkpoint name>.txt, one file per evaluated model.
Result (2026-12-01, AE_style_jokerParam_chords_clear against AE_style_jokerParam_chords, both on the style joker
AE_style_jokerParam_tester_v2): claim 1 supported, claim 2 undecided. With the real chord held, the clear adapter's notes
follow the button's direction on 72.1 % of moves, against 77.8 % with no chord (-5.6 points, 95 % range -8.6 to -2.8) and
73.5 % with the light adapter (-1.3 points, range -4.0 to +1.3), while 63.6 % of its notes are in the chord against 53.1 %
(light) and 36.2 % (no chord). See test/results/chord_button_moves__AE_style_jokerParam_chords_clear_best.txt.
Result (2026-12-01, AE_style_combined_v2_chords, same checkpoint as reference): check run passed (adapter rows identical);
claim 1 undecided: 92.3 % of moves follow the button with the chord held against 93.8 % with no chord (-1.5 points, range
-3.7 to +0.8); 51.9 % of the notes in the chord against 35.6 %. Rerun 2026-12-04 with identical numbers; without the 4 moments
from the hand-segmented files it trained on: -1.3 points (range -3.6 to +1.1, 56 moments), still undecided. See
test/results/chord_button_moves__AE_style_combined_v2_chords_best_691_eps_309356_steps_0.5208_val_loss.txt.
Result (2026-12-01, AE_style_combined_frame_v2_chords, same checkpoint as reference): check run passed; claim 1 undecided:
97.3 % against 97.8 % (-0.5 points, range -1.9 to +0.7); 51.8 % of the notes in the chord against 38.3 %; the same button
repeats the note 55.3 % of the time against 50.5 %. Rerun 2026-12-04 with identical numbers; without the 4 moments from the
hand-segmented files it trained on: -0.3 points (range -1.8 to +0.9, 56 moments), still undecided. See
test/results/chord_button_moves__AE_style_combined_frame_v2_chords_best_606_eps_271329_steps_0.4591_val_loss.txt.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from button_control_strength import git_line, load_style_model
from button_moves_generation import (CONTEXT, GENERATED, JUDGE, PATTERN, judge_log_probability, model_style, move_values,
                                     read_passages)
from chord_strength_guidance import bootstrap_ci, permutation_p, require
from chord_strength_many_chords import PIECES, SEED, TEST_PICKLE, chords_at, outside_curated
from chord_strength_style import ADAPTERS, load_style_checkpoint, player_buttons

NEW = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'save_models/AE_style_jokerParam_chords_clear_best.pth'
REFERENCE = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / 'save_models/AE_style_jokerParam_chords_best.pth'
DEVICE = 'mps'
RESULTS = ROOT / f'test/results/chord_button_moves__{NEW.stem}.txt'  # one file per evaluated adapter
CONDITIONS = ('No chord pressed', 'Reference adapter, chord held', 'New adapter, chord held')


def real_chords(data, moments: np.ndarray, device: torch.device) -> tuple:
    """The piece's real chord at each moment: pitch classes [P, 12] (bool) and anchor pitch class [P]."""
    chroma = torch.zeros(len(moments), 12, dtype=torch.bool)
    anchor = torch.zeros(len(moments), dtype=torch.long)
    for row, onset in enumerate(moments.tolist()):
        chord = chords_at(data, onset)['real']
        chroma[row, chord['pcs']] = True
        anchor[row] = chord['anchor']
    return chroma.to(device), anchor.to(device)


@torch.inference_mode()
def generate(model, real: torch.Tensor, style: torch.Tensor, style_mask: torch.Tensor, noise: torch.Tensor,
             chord: tuple = None) -> torch.Tensor:
    """Pitches [P, CONTEXT + GENERATED] as test/button_moves_generation.generate: the real primer encoded alone, then one
    note sampled on each button of PATTERN with the Gumbel noise [P, GENERATED, 128]. chord (chroma [P, 12], anchor [P])
    is held on every generated note; None plays with no chord."""
    pitch = F.pad(real[:, :CONTEXT], (0, GENERATED))
    button = torch.cat((player_buttons(model, real[:, :CONTEXT]),
                        torch.tensor(PATTERN, device=real.device).expand(len(real), -1)), 1)
    generated = (torch.arange(CONTEXT + GENERATED, device=real.device) >= CONTEXT).expand(len(real), -1)
    for step in range(GENERATED):
        window = slice(step, step + CONTEXT + 1)  # the app's sliding window: CONTEXT notes + the target
        tokens = {'pitch': pitch[:, window], 'button': button[:, window]}
        if chord is not None:
            active = generated[:, window]
            tokens.update(chord_active=active, chord_chroma=active.unsqueeze(-1) & chord[0].unsqueeze(1),
                          chord_anchor_pc=chord[1].unsqueeze(1).expand_as(active))
        logits = model.next_pitch_logits(tokens, style, style_mask).float()
        pitch[:, CONTEXT + step] = (logits - noise[:, step].log()).argmax(-1)
    return pitch


def main() -> None:
    started = time.time()
    device = torch.device(DEVICE)
    real, data, moments, usable_pieces, pieces_in_pickle = read_passages()
    real = torch.as_tensor(real, device=device)
    noise = torch.empty(PIECES, GENERATED, 128).exponential_(generator=torch.Generator().manual_seed(SEED)).to(device)
    chord = real_chords(data, moments, device)
    new = load_style_checkpoint(NEW, device)
    reference = new if REFERENCE == NEW else load_style_checkpoint(REFERENCE, device)
    frozen = [{key: value for key, value in model.state_dict().items() if not key.startswith(ADAPTERS)}
              for model in (reference, new)]
    require(frozen[0].keys() == frozen[1].keys() and all(torch.equal(value, frozen[1][key]) for key, value in frozen[0].items()),
            'The checkpoints do not share the same frozen base')
    style = model_style(new, data, moments, device)  # the frozen style encoder both adapters share
    pitches = {}
    for condition, model, held in zip(CONDITIONS, (new, reference, new), (None, chord, chord)):
        pitches[condition] = generate(model, real, *style, noise, held)
        print(f'{condition}: generated, {time.time() - started:.0f} s', flush=True)
    base = Path(new.cfg.get('init_from_ckpt', '?')).name
    del new, reference, frozen
    judge = load_style_model(JUDGE, device)
    judge_style = model_style(judge, data, moments, device)
    log_probability = {role: judge_log_probability(judge, pitch, *judge_style)
                       for role, pitch in (('real', real), *pitches.items())}
    in_chord = lambda pitch: 100 * chord[0].gather(1, pitch[:, CONTEXT:] % 12).float().mean(-1).cpu().numpy()
    values = {condition: {**move_values(pitch.cpu().numpy()), 'chord_notes': in_chord(pitch)}
              for condition, pitch in pitches.items()}
    free, held_reference, held_new = (values[condition] for condition in CONDITIONS)
    same_checkpoint = REFERENCE == NEW
    identical = torch.equal(pitches[CONDITIONS[1]], pitches[CONDITIONS[2]])

    rng = np.random.default_rng(SEED)
    claims = (('Claim 1, new adapter: chord held minus no chord', held_new['direction'] - free['direction']),
              ('Claim 2, chord held: new minus reference adapter', held_new['direction'] - held_reference['direction']),
              ('Reference adapter: chord held minus no chord', held_reference['direction'] - free['direction']))
    claim_lines, verdicts = [], []
    for label, difference in claims:
        low, high = bootstrap_ci(difference, rng)
        verdicts.append('supported' if high < 0 else 'refuted' if low > 0 else 'undecided')
        claim_lines.append(f'{label}: {difference.mean():+.1f} points, 95 % range {low:+.1f} to {high:+.1f}, '
                           f'p = {permutation_p(difference, rng):.1e}, lower in {(difference < 0).sum()} of {len(difference)} '
                           f'pieces, higher in {(difference > 0).sum()}. {verdicts[-1].capitalize()}.')
    if same_checkpoint:
        verdicts[1] = f'check run (same checkpoint; adapter rows identical: {identical})'
    # The combined models also trained on the hand-segmented files: the same claims without the moments from those pieces.
    clean = outside_curated(data, moments)
    clean_lines = [f'Without the {(~clean).sum()} moments whose piece is in the hand-segmented files the combined models trained on '
                   f'({clean.sum()} moments; this matters only for combined models):']
    for label, difference in claims:
        low, high = bootstrap_ci(difference[clean], rng)
        clean_lines.append(f'  {label}: {difference[clean].mean():+.1f} points, 95 % range {low:+.1f} to {high:+.1f}, '
                           f'lower in {(difference[clean] < 0).sum()} of {clean.sum()} pieces.')

    rows = (('direction', 'Move of 1-4 buttons: note in its direction, %'),
            ('direction_1', 'One-step move: note in its direction, %'),
            ('direction_2', 'Two-step move: note in its direction, %'),
            ('direction_4', 'Four-step move: note in its direction, %'),
            ('same_repeat', 'Same button: previous note repeated, %'),
            ('repeat_1', 'One-step move: previous note repeated, %'),
            ('repeat_2', 'Two-step move: previous note repeated, %'),
            ('repeat_4', 'Four-step move: previous note repeated, %'),
            ('step_octave', 'One-step move: same pitch class, other octave, %'),
            ('interval_1', 'One-step move: mean interval, semitones'),
            ('interval_2', 'Two-step move: mean interval, semitones'),
            ('interval_4', 'Four-step move: mean interval, semitones'),
            ('chord_notes', "Generated notes in the piece's real chord, %"))
    judge_probability = {role: 100 * np.exp(value.mean()) for role, value in log_probability.items()}
    judge_difference = log_probability[CONDITIONS[2]] - log_probability[CONDITIONS[0]]
    judge_low, judge_high = bootstrap_ci(judge_difference, rng)
    report = ['#' * 64, git_line(),
              f'New adapter: {NEW.name}  Reference adapter: {REFERENCE.name}  Frozen base: {base}',
              f'Judge without buttons or chord: {JUDGE}, joker held  Device: {DEVICE}',
              f'Data: {TEST_PICKLE.name}, {PIECES} of the {usable_pieces} usable pieces ({pieces_in_pickle} in the file), one chord '
              f'change each. Primer and window {CONTEXT} notes, {GENERATED} generated notes on the pattern {PATTERN}, '
              f'the real chord held on all of them, temperature 1, seed {SEED}.',
              f'Running time: {time.time() - started:.0f} s', '',
              'Means over pieces of the per-piece values; moves counted from the second generated note on.',
              f'{"Measure":<52} {"No chord":>9} {"Reference held":>15} {"New held":>9} {"New held minus no chord":>24}'
              f' {"New minus reference":>20}']
    for key, label in rows:
        report.append(f'{label:<52} {free[key].mean():>9.1f} {held_reference[key].mean():>15.1f} {held_new[key].mean():>9.1f}'
                      f' {(held_new[key] - free[key]).mean():>+24.1f} {(held_new[key] - held_reference[key]).mean():>+20.1f}')
    report += ['',
               'Plausibility (exploratory): typical probability the judge gives a note, e^(mean log-probability), higher is more plausible:',
               f'  pianist\'s real notes {judge_probability["real"]:.1f} %, '
               + ', '.join(f'{condition.lower()} {judge_probability[condition]:.1f} %' for condition in CONDITIONS)
               + f'. New adapter held minus no chord: {judge_difference.mean():+.3f} nats per note, '
               f'95 % range {judge_low:+.3f} to {judge_high:+.3f}.', '',
               *claim_lines, *clean_lines,
               f'Result: claim 1 {verdicts[0]}, claim 2 {verdicts[1]}.', '']
    report = '\n'.join(report)
    print(report)
    with open(RESULTS, 'a', encoding='utf-8') as file:
        file.write(report + '\n')


if __name__ == '__main__':
    main()
