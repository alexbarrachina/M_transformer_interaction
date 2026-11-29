"""
Question: When the player stays on the three highest buttons, does the register rise steadily, by about an octave every 12 to
15 presses, and does it fall at the same rate on the three lowest buttons?
The user wants this push in the combined model (2026-11-28): staying on buttons 16, 17 and 18 lifts the register gradually,
about one octave per 12 to 15 presses, and staying on buttons 0, 1 and 2 lowers it at the same rate. In
AE_style_tester_frame_v2 buttons 0 and 18 stand for notes below or above the 64 notes before them, so its decoder may already
push; test/button_run_drift.py found only +1.3 semitones over 6 runs that reach button 18 once per run. If the evaluated model
already pushes at this rate, the combined model needs no register term.
Claim 1 (up): with the top buttons the new model's pitch rises 0.8 to 1.0 semitones per press faster than with the middle
buttons (an octave in 12 to 15 presses).
Claim 2 (down): with the bottom buttons it falls 0.8 to 1.0 semitones per press faster than with the middle buttons.
Supported if: the 95 % range of the push lies inside 0.8 to 1.0 semitones per press. Refuted if it lies wholly below 0.8 (too
slow) or wholly above 1.0 (too fast). Undecided otherwise; more passages would then narrow the range.
Models: new AE_style_tester_frame_v2 and reference AE_style_tester_v2 by default, presets of models.py with their checkpoints.
Base style models (AE_style_*) and style jokers (AE_style_jokerParam_*) work; each model uses its own encoder for the primer.
Data: the first 20 of the 60 moments of Training-Data/giantmidi_full_w_chords_unseen_test shared by the other tests, one per
piece; neither default model trained on this split. Only 20, as in test/button_run_drift.py, because every note is generated.
Method: as in the app and test/button_run_drift.py, the primer is the pianist's 128 notes before the moment, encoded alone, and
the model generates over a sliding 128-note window, sampled at temperature 1, with the piece's other notes as style. An
automatic player presses 24 buttons in one of three patterns:
  top: 16 17 18 17, six times;
  bottom: 2 1 0 1, six times;
  middle, the reference where no push is asked: 8 9 10 9, six times.
These buttons are for 19 buttons and are scaled to the model's own number. Every condition and both models use the same
primer, style and sampling noise; only the buttons or the model change.
Measure: the rate, the slope of the least-squares line through the 24 generated pitches against the press number, in
semitones per press, one value per passage. The push up is the rate with the top buttons minus the rate with the middle
buttons; the push down is the rate with the middle buttons minus the rate with the bottom buttons, so both are positive when
the register moves the asked way. The slope uses the whole run, so a jump at the first press followed by a flat register is
not a push.
Exploratory: the reference model's push and new minus reference; the median pitch in each quarter of the run (6 presses), to
see whether the move is steady; the share of notes at pitch 100 (E7) or higher and at 28 (E1) or lower; the plausibility of
the notes, the probability that a model without buttons (the joker of AE_style_jokerParam_tester_v2, fine-tuned from
AE_style_tester_v2, so it may favour that model's habits) gives each generated note.
Size and time: 20 passages, 24 notes, 3 conditions, 2 models; 66 to 69 s on the M1 (13 to 15 s of it to choose the moments
and load the judge).
Run: python test/button_register_push.py [new preset] [reference preset]
Results: test/results/button_register_push__<new preset>.txt, one file per evaluated model.
Result (2026-11-28, check run, AE_style_tester_frame_v2 in both roles): every difference is exactly 0.
Result (2026-11-28, AE_style_tester_frame_v2 best epoch 308 against AE_style_tester_v2 epoch 150): both claims refuted, too
slow. On the top buttons frame_v2's pitch rises 0.28 semitones per press faster than on the middle buttons (95 % range 0.17 to
0.39, an octave in about 43 presses); on the bottom buttons it falls 0.40 faster (0.27 to 0.52, about 30 presses); the target
is 0.8 to 1.0. Most of the move comes in the first 6 presses: on the top buttons the median pitch per quarter of the run is
81.7, 86.0, 87.2 and 87.9. v2 barely pushes (0.08 up, 0.05 down). So the combined model needs a register term. See
test/results/button_register_push__AE_style_tester_frame_v2.txt.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from button_control_strength import git_line, load_style_model, read_passages
from button_moves_generation import CONTEXT, JUDGE, generate, judge_log_probability, model_style
from chord_strength_many_chords import PIECES, SEED, TEST_PICKLE
from chord_strength_guidance import bootstrap_ci, permutation_p
from models import get_model_hparams

NEW = sys.argv[1] if len(sys.argv) > 1 else 'AE_style_tester_frame_v2'
REFERENCE = sys.argv[2] if len(sys.argv) > 2 else 'AE_style_tester_v2'
PASSAGES = 20  # the first of the 60 shared moments
CYCLES = 6
TOP, MIDDLE, BOTTOM = 'top', 'middle', 'bottom'
CONDITIONS = {TOP: (16, 17, 18, 17), MIDDLE: (8, 9, 10, 9), BOTTOM: (2, 1, 0, 1)}  # one cycle each
PATTERN_BUTTONS = 19  # the buttons of CONDITIONS are for 19 buttons
PRESSES = CYCLES * len(CONDITIONS[TOP])
TARGET = (0.8, 1.0)  # semitones per press: an octave in 15 to 12 presses
QUARTERS = 4
HIGH, LOW = 100, 28  # E7 and E1, the top and bottom octaves of the piano
DEVICE = 'mps'
RESULTS = ROOT / f'test/results/button_register_push__{NEW}.txt'  # one file per evaluated model


def rate(pitch: np.ndarray) -> np.ndarray:
    """Slope [P] of the least-squares line through the generated pitches [P, PRESSES], in semitones per press."""
    press = np.arange(PRESSES) - (PRESSES - 1) / 2
    return (pitch - pitch.mean(-1, keepdims=True)) @ press / (press ** 2).sum()


@torch.inference_mode()
def model_values(name: str, data, moments: np.ndarray, noise: torch.Tensor, judge, judge_style: tuple,
                 device: torch.device) -> dict:
    """Per passage values of one model in each condition."""
    model = load_style_model(name, device)
    top = get_model_hparams(name)['num_buttons'] - 1
    primer = torch.as_tensor(np.stack([data.pitches[onset - CONTEXT:onset] for onset in moments.tolist()]).astype(np.int64),
                             device=device)  # [P, CONTEXT], the pianist's notes before each moment
    style, style_mask = model_style(model, data, moments, device)
    values = {}
    for condition, cycle in CONDITIONS.items():
        pattern = tuple(round(button * top / (PATTERN_BUTTONS - 1)) for button in cycle) * CYCLES
        pitch = generate(model, primer, style, style_mask, noise, pattern)  # [P, CONTEXT + PRESSES]
        played = pitch[:, CONTEXT:].cpu().numpy()
        values[condition] = {'rate': rate(played),
                             'quarters': played.reshape(len(played), QUARTERS, -1).mean(-1),
                             'high': 100 * (played >= HIGH).mean(-1),
                             'low': 100 * (played <= LOW).mean(-1),
                             'judge': judge_log_probability(judge, pitch, *judge_style, generated=PRESSES)}
    values['up'] = values[TOP]['rate'] - values[MIDDLE]['rate']
    values['down'] = values[MIDDLE]['rate'] - values[BOTTOM]['rate']
    return values


def main() -> None:
    started = time.time()
    device = torch.device(DEVICE)
    data, moments, usable_pieces, pieces_in_pickle = read_passages()
    moments = moments[:PASSAGES]
    # Gumbel-max noise, the same for both models and all conditions
    noise = torch.empty(PASSAGES, PRESSES, 128).exponential_(generator=torch.Generator().manual_seed(SEED)).to(device)
    judge = load_style_model(JUDGE, device)
    judge_style = model_style(judge, data, moments, device)
    print(f'Moments chosen, judge loaded, {time.time() - started:.0f} s', flush=True)

    values = {}
    for role, name in (('reference', REFERENCE), ('new', NEW)):
        values[role] = model_values(name, data, moments, noise, judge, judge_style, device)
        torch.mps.empty_cache()
        print(f'{role} model done, {time.time() - started:.0f} s', flush=True)
    reference, new = values['reference'], values['new']

    rng = np.random.default_rng(SEED)
    claim_lines, verdicts = [], []
    for label, key in (('Claim 1, push up (top minus middle buttons), new model', 'up'),
                       ('Claim 2, push down (middle minus bottom buttons), new model', 'down')):
        push = new[key]
        low, high = bootstrap_ci(push, rng)
        verdict = ('supported' if TARGET[0] <= low and high <= TARGET[1] else 'refuted, too slow' if high < TARGET[0]
                   else 'refuted, too fast' if low > TARGET[1] else 'undecided')
        verdicts.append(verdict)
        octave = f', an octave in {12 / push.mean():.0f} presses' if push.mean() > 0 else ''
        inside = ((push >= TARGET[0]) & (push <= TARGET[1])).sum()
        claim_lines.append(f'{label}: {push.mean():+.2f} semitones per press{octave}, 95 % range {low:+.2f} to {high:+.2f}, '
                           f'p = {permutation_p(push, rng):.1e}; in the asked direction in {(push > 0).sum()} of {len(push)} '
                           f'passages, inside the target in {inside}. {verdict.capitalize()} (target {TARGET[0]} to {TARGET[1]}).')
        difference = new[key] - reference[key]
        low, high = bootstrap_ci(difference, rng)
        claim_lines.append(f'  Exploratory, same push, new minus reference: {difference.mean():+.2f} semitones per press, '
                           f'95 % range {low:+.2f} to {high:+.2f}, larger in {(difference > 0).sum()} of {len(difference)} passages.')

    cycles = '; '.join(f'{condition} {" ".join(map(str, cycle))}' for condition, cycle in CONDITIONS.items())
    report = ['#' * 64, git_line(),
              f'Reference: {REFERENCE} ({Path(get_model_hparams(REFERENCE)["ckpt_file_name"]).name})',
              f'New: {NEW} ({Path(get_model_hparams(NEW)["ckpt_file_name"]).name})',
              f'Judge without buttons: {JUDGE} ({Path(get_model_hparams(JUDGE)["ckpt_file_name"]).name}), joker held  Device: {DEVICE}',
              f'Data: {TEST_PICKLE.name}, the first {PASSAGES} of the {PIECES} shared moments ({usable_pieces} usable pieces, '
              f'{pieces_in_pickle} in the file), seed {SEED}. Primer and window {CONTEXT} notes, {PRESSES} presses, '
              f'temperature 1. Cycles for {PATTERN_BUTTONS} buttons, {CYCLES} times each: {cycles}.',
              f'Running time: {time.time() - started:.0f} s', '',
              'Means over passages. Rate: slope of the generated pitches, semitones per press.',
              f'{"Measure":<56} {"Reference":>10} {"New":>8} {"New minus reference":>20}']
    rows = [(f'{condition} buttons, rate, semitones per press', reference[condition]['rate'], new[condition]['rate'])
            for condition in CONDITIONS]
    rows += [('push up (top minus middle), semitones per press', reference['up'], new['up']),
             ('push down (middle minus bottom), semitones per press', reference['down'], new['down']),
             (f'top buttons, notes at pitch {HIGH} or higher, %', reference[TOP]['high'], new[TOP]['high']),
             (f'bottom buttons, notes at pitch {LOW} or lower, %', reference[BOTTOM]['low'], new[BOTTOM]['low'])]
    for label, ref, nw in rows:
        report.append(f'{label:<56} {ref.mean():>10.2f} {nw.mean():>8.2f} {(nw - ref).mean():>+20.2f}')
    for condition in CONDITIONS:  # typical probability per note, e^(mean log-probability), in %
        ref, nw = (100 * np.exp(value[condition]['judge'].mean()) for value in (reference, new))
        report.append(f'{condition + " buttons, judge probability per note, %":<56} {ref:>10.2f} {nw:>8.2f} {nw - ref:>+20.2f}')
    report += ['', f'Exploratory, median over passages of the mean pitch in each quarter of the run ({PRESSES // QUARTERS} presses):']
    for condition in CONDITIONS:
        for role, value in values.items():
            report.append(f'  {condition:<7} {role:<10} ' + ' '.join(f'{v:>5.1f}' for v in np.median(value[condition]['quarters'], 0)))
    report += ['', *claim_lines]
    if NEW == REFERENCE:
        largest = max(np.abs(new[condition][key] - reference[condition][key]).max()
                      for condition in CONDITIONS for key in ('rate', 'quarters', 'high', 'low', 'judge'))
        report.append(f'Check run, the same preset in both roles: largest difference over all measures and passages = {largest:g} (must be 0).')
    report += [f'Result: claim 1 {verdicts[0]}, claim 2 {verdicts[1]}.', '']
    report = '\n'.join(report)
    print(report)
    with open(RESULTS, 'a', encoding='utf-8') as file:
        file.write(report + '\n')


if __name__ == '__main__':
    main()
