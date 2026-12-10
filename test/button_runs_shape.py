"""
Question: When the player runs up and down the buttons one step at a time, does the melody keep the shape of the run on the
top buttons as well as in the middle, and do descending steps repeat the previous note?
The user heard both while playing (2026-12-06, recordings in out/): AE_style_combined_frame_v2_chords and
AE_style_tester_frame_v2 break the melodic shape, mostly on the higher buttons; AE_style_combined_v2_chords and
AE_style_tester_v2 keep the shape but repeat pitches on consecutive buttons of a descending run.
test/case_studies/button_runs_recordings.py counts the same in those recordings. test/button_moves_generation.py and
test/chord_button_moves.py never press buttons above 13, so they cannot see either.
Claim 1 (direction on the top buttons): on one-step moves, the note goes against the button's direction (lower for a higher
button, higher for a lower one) more than 5 points more often on the top run than on the middle run.
Supported if: the 95 % range of top minus middle lies above +5 points. Refuted if it lies below +5. Undecided if it contains +5.
Claim 2 (repeats on descending steps): on the top run, descending one-step moves repeat the previous note more than 5 points
more often than ascending ones.
Supported if: the 95 % range of descending minus ascending lies above +5 points. Refuted if it lies below +5. Undecided if
it contains +5.
5 points is one extra wrong move in 20, about one per run up and down.
Models: new AE_style_tester_frame_v2 and reference AE_style_tester_v2 by default, presets of models.py with their checkpoints.
Base style models (AE_style_*) and style jokers load with button_control_strength.load_style_model; combined chord presets
(AE_style_combined_chords, such as AE_style_combined_v2_chords) load from their ckpt_file_name and play with no chord
pressed, as in the recordings. Each model uses its own encoder for the primer.
Data: the 60 moments of test/button_moves_generation.py: one chord change in each of 60 pieces of
Training-Data/giantmidi_full_w_chords_unseen_test with at least 33 notes after it, leaving out pieces with over 10 % of
their 8-note sequences in the training data. The base style models never trained on this split. The combined models also
trained on the hand-segmented files (giantmidi_sel_segmented_train), so the claims are also reported without the 4 moments
from those pieces.
Method: as in the app and test/button_moves_generation.py, the primer is the pianist's 128 notes before the moment, encoded
alone, and the model generates over a sliding 128-note window, sampled at temperature 1, with the piece's notes next to the
passage as style. An automatic player presses 25 buttons, a one-step run up and down twice, in one of three registers:
  top: 12 13 14 15 16 17 18 17 16 15 14 13 12, then 13 ... 18 ... 12 again;
  middle, the reference: the same from 6 to 12;
  bottom (exploratory): the same from 0 to 6.
These buttons are for 19 buttons and are scaled to the model's own number. The 24 moves between generated notes are 12 up
and 12 down; the move from the primer to the first note is not counted. Every register and both models use the same primer,
style and Gumbel sampling noise; only the buttons or the model change.
Measures, one value per passage, in % of that passage's one-step moves of the run: the note goes against the button's
direction (claim 1); the note equals the previous note (claim 2); the note goes the button's way.
Exploratory: the same shares in every register and direction, and new minus reference. Cause: the same shares in the
buttons the model's encoder gives the 60 real passages (161 notes each, encoded whole as in training), the buttons its
decoder was trained with. For the combined models these are the buttons of their frozen base encoder. A consecutive pair of
real notes counts when its buttons differ by one; its register is that of its lower button (0-5 bottom, 6-11 middle, 12-17
top, so the pairs of each run). These shares are pooled over the passages' pairs.
Size and time: 60 passages, 25 notes, 3 registers, 2 models; 160 to 181 s on the M1.
Run: python test/button_runs_shape.py [new preset] [reference preset]
Results: test/results/button_runs_shape__<new preset>.txt, one file per evaluated model.
Result (2026-12-06, check run, AE_style_tester_frame_v2 in both roles): every generated pitch is identical.
Result (2026-12-06, AE_style_tester_frame_v2 against AE_style_tester_v2): claim 1 supported, claim 2 refuted. On the top run
15.6 % of one-step moves go against the button, on the middle run 0.3 % (+15.3 points, 95 % range +11.7 to +19.0); descending
and ascending moves repeat alike (-0.1 points). The bottom run breaks too (10.2 %, exploratory). Its encoder's buttons for
real music go against the pitch on 7-8 % of one-step moves on the top buttons and 0-0.4 % in the middle.
Result (2026-12-06, AE_style_tester_v2 against AE_style_tester_frame_v2): claim 1 refuted, claim 2 supported. On the top run
descending moves repeat the note 14.0 % of the time, ascending ones 2.1 % (+11.9 points, range +8.2 to +16.0); against the
button 3.8 % on the top run, 1.9 % in the middle (+1.9 points, range +0.6 to +3.3). Exploratory: on the bottom run it is the
ascending moves that repeat (7.2 % against 2.5 %), as in its encoder's buttons for real music.
Result (2026-12-06, AE_style_combined_frame_v2_chords against AE_style_combined_v2_chords, no chord): claim 1 supported,
claim 2 refuted: against the button 16.9 % on the top run, 0.1 % in the middle (+16.8 points, range +13.0 to +20.9); repeats
+1.2 points (range -1.0 to +3.5). The same without the 4 moments from the hand-segmented files.
Result (2026-12-06, AE_style_combined_v2_chords against AE_style_combined_frame_v2_chords, no chord): claim 1 refuted, claim 2
supported: repeats on the top run 11.1 % descending, 1.7 % ascending (+9.4 points, range +6.4 to +12.8); against the button
+2.8 points (range +1.0 to +4.9; without the 4 moments from the hand-segmented files +0.9 to +5.1, undecided).
See test/results/button_runs_shape__<model>.txt for each of the four models.
Result (2026-12-06, AE_style_tester_v2_repeat_fix epoch 78 against AE_style_tester_v2, a candidate fix for v2's repeats):
both claims refuted. Descending steps on the top run repeat the note 3.6 % of the time against v2's 14.0 %, but ascending ones
6.4 % against 2.1 % (descending minus ascending -2.8 points, range -4.4 to -1.3; v2 +11.9). Against the button 3.4 % on the
top run, 0.6 % in the middle (+2.8 points). The note goes the button's way more often on every run: top 91.6 % against 88.1 %,
middle 97.4 % against 95.2 %, bottom 98.8 % against 93.3 %. See test/results/button_runs_shape__AE_style_tester_v2_repeat_fix.txt.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from button_control_strength import git_line, last_logits, load_style_model
from button_moves_generation import CONTEXT, model_style, read_passages
from chord_strength_guidance import bootstrap_ci, permutation_p
from chord_strength_many_chords import PIECES, SEED, TEST_PICKLE, outside_curated
from chord_strength_style import load_style_checkpoint, player_buttons
from models import get_model_hparams

NEW = sys.argv[1] if len(sys.argv) > 1 else 'AE_style_tester_frame_v2'
REFERENCE = sys.argv[2] if len(sys.argv) > 2 else 'AE_style_tester_v2'
TOP, MIDDLE, BOTTOM = 'top', 'middle', 'bottom'
LOWEST = {TOP: 12, MIDDLE: 6, BOTTOM: 0}  # lowest button of each run, for 19 buttons
RUN = 6  # one-step moves per run up or down
RUNS = 4  # up, down, up, down
PATTERN_BUTTONS = 19  # the buttons of LOWEST are for 19 buttons
PRESSES = RUN * RUNS + 1
LIMIT = 5.0  # points: one extra wrong move in 20
CHORD_TYPES = ('AE_style_combined_chords', 'AE_style_combined_plan', 'AE_style_jokerParam_chords')  # load from a checkpoint
DEVICE = 'mps'
RESULTS = ROOT / f'test/results/button_runs_shape__{NEW}.txt'  # one file per evaluated model


def run_pattern(lowest: int) -> np.ndarray:
    """Buttons [PRESSES] for 19 buttons: up and down one step at a time between lowest and lowest + RUN, twice."""
    up = np.arange(lowest, lowest + RUN)
    down = np.arange(lowest + RUN, lowest, -1)
    return np.concatenate((up, down, up, down, [lowest]))


def load(name: str, device: torch.device):
    """The preset's model with its checkpoint; a chord preset plays with no chord pressed."""
    cfg = get_model_hparams(name)
    if cfg['model_type'] in CHORD_TYPES:
        return load_style_checkpoint(ROOT / cfg['ckpt_file_name'], device)
    return load_style_model(name, device)


@torch.inference_mode()
def generate(model, primer: torch.Tensor, style: torch.Tensor, style_mask: torch.Tensor, noise: torch.Tensor,
             pattern: tuple) -> torch.Tensor:
    """Pitches [P, len(pattern)] sampled on each button of the pattern after the primer [P, CONTEXT], as
    test/button_moves_generation.generate; a chord model gets no chord inputs, so it plays with no chord pressed.
    noise [P, len(pattern), 128] gives Gumbel-max sampling at temperature 1."""
    pitch = F.pad(primer, (0, len(pattern)))
    button = torch.cat((player_buttons(model, primer),  # the primer encoded alone, as the app's seed
                        torch.tensor(pattern, device=primer.device).expand(len(primer), -1)), 1)
    passage = torch.arange(len(primer), device=primer.device)
    for step in range(len(pattern)):
        window = slice(step, step + CONTEXT + 1)  # the app's sliding window: CONTEXT notes + the target
        if hasattr(model, 'next_pitch_logits'):  # chord models
            logits = model.next_pitch_logits({'pitch': pitch[:, window], 'button': button[:, window]}, style, style_mask).float()
        else:
            logits = last_logits(model, pitch[:, window], button[:, window], style, style_mask, passage, 1)[:, 0]
        pitch[:, CONTEXT + step] = (logits - noise[:, step].log()).argmax(-1)
    return pitch[:, CONTEXT:]


def step_shares(interval: np.ndarray, move: np.ndarray) -> dict:
    """Shares (%) of one-step moves by direction: the note goes the button's way, repeats, goes against it.
    interval [..., M] in semitones and move [..., M] in buttons; moves other than one step are left out. The last axis is
    averaged, so a [P, M] input gives one value per passage."""
    shares = {}
    for direction, sign in (('up', 1), ('down', -1)):
        where = move == sign
        count = where.sum(-1)
        shares[f'with_{direction}'] = 100 * ((np.sign(interval) == sign) & where).sum(-1) / count
        shares[f'repeat_{direction}'] = 100 * ((interval == 0) & where).sum(-1) / count
        shares[f'against_{direction}'] = 100 * ((np.sign(interval) == -sign) & where).sum(-1) / count
        shares[f'pairs_{direction}'] = count
    for kind in ('with', 'repeat', 'against'):  # the runs have as many moves up as down
        shares[kind] = (shares[f'{kind}_up'] + shares[f'{kind}_down']) / 2
    return shares


@torch.inference_mode()
def label_shares(model, real: torch.Tensor, scale) -> dict:
    """Cause: step_shares over the real passages [P, T] with the buttons the model's encoder gives them, the buttons its
    decoder was trained with, pooled over all pairs, by the register of the pair's lower button."""
    button = player_buttons(model, real)[:, 1:].cpu().numpy()  # the first note has no button
    pitch = real[:, 1:].cpu().numpy()
    move, interval = np.diff(button, axis=1), np.diff(pitch, axis=1)
    lower = np.minimum(button[:, 1:], button[:, :-1])
    shares = {}
    for register, lowest in LOWEST.items():
        inside = (lower >= scale(lowest)) & (lower < scale(lowest + RUN))
        shares[register] = step_shares(interval[inside], move[inside])
    return shares


@torch.inference_mode()
def model_values(name: str, data, moments: np.ndarray, real: torch.Tensor, noise: torch.Tensor,
                 device: torch.device) -> dict:
    """Per passage shares of one model on each run, and the shares in its training buttons."""
    model = load(name, device)
    top = get_model_hparams(name)['num_buttons'] - 1
    scale = lambda button: round(button * top / (PATTERN_BUTTONS - 1))
    style, style_mask = model_style(model, data, moments, device)
    values = {}
    for register, lowest in LOWEST.items():
        pattern = np.array([scale(button) for button in run_pattern(lowest)])
        played = generate(model, real[:, :CONTEXT], style, style_mask, noise, tuple(pattern.tolist())).cpu().numpy()
        values[register] = step_shares(np.diff(played, axis=1), np.diff(pattern)[None].repeat(len(played), 0))
        values[register]['played'] = played
    values['labels'] = label_shares(model, real, scale)
    return values


def claim(label: str, difference: np.ndarray, rng: np.random.Generator) -> tuple:
    """Verdict and report line for a difference [P] in points against LIMIT."""
    low, high = bootstrap_ci(difference, rng)
    verdict = 'supported' if low > LIMIT else 'refuted' if high < LIMIT else 'undecided'
    return verdict, (f'{label}: {difference.mean():+.1f} points, 95 % range {low:+.1f} to {high:+.1f}, '
                     f'p = {permutation_p(difference, rng):.1e} (against 0), higher in {(difference > 0).sum()} of '
                     f'{len(difference)} passages, lower in {(difference < 0).sum()}. {verdict.capitalize()} (limit +{LIMIT:g}).')


def main() -> None:
    started = time.time()
    device = torch.device(DEVICE)
    real, data, moments, usable_pieces, pieces_in_pickle = read_passages()
    real = torch.as_tensor(real, device=device)  # [P, CONTEXT + 33], the pianist's notes around each moment
    # Gumbel-max noise, the same for both models and all registers
    noise = torch.empty(PIECES, PRESSES, 128).exponential_(generator=torch.Generator().manual_seed(SEED)).to(device)
    print(f'Moments chosen, {time.time() - started:.0f} s', flush=True)

    values = {}
    for role, name in (('reference', REFERENCE), ('new', NEW)):
        values[role] = model_values(name, data, moments, real, noise, device)
        torch.mps.empty_cache()
        print(f'{role} model done, {time.time() - started:.0f} s', flush=True)
    reference, new = values['reference'], values['new']

    measures = {'top_minus_middle': lambda value: value[TOP]['against'] - value[MIDDLE]['against'],
                'down_minus_up': lambda value: value[TOP]['repeat_down'] - value[TOP]['repeat_up']}
    rng = np.random.default_rng(SEED)
    claim_lines, verdicts = [], []
    for label, key in (('Claim 1, new model: against the button, top run minus middle run', 'top_minus_middle'),
                       ('Claim 2, new model: repeats on the top run, descending minus ascending', 'down_minus_up')):
        verdict, line = claim(label, measures[key](new), rng)
        verdicts.append(verdict)
        claim_lines.append(line)
        difference = measures[key](new) - measures[key](reference)
        low, high = bootstrap_ci(difference, rng)
        claim_lines.append(f'  Exploratory, the same for the reference model: {measures[key](reference).mean():+.1f} points; '
                           f'new minus reference {difference.mean():+.1f}, 95 % range {low:+.1f} to {high:+.1f}.')
    clean = outside_curated(data, moments)
    claim_lines.append(f'Without the {(~clean).sum()} moments whose piece is in the hand-segmented files the combined models '
                       f'trained on ({clean.sum()} moments; this matters only for combined models):')
    for label, key in (('Claim 1', 'top_minus_middle'), ('Claim 2', 'down_minus_up')):
        difference = measures[key](new)[clean]
        low, high = bootstrap_ci(difference, rng)
        claim_lines.append(f'  {label}, new model: {difference.mean():+.1f} points, 95 % range {low:+.1f} to {high:+.1f}.')

    runs = '; '.join(f'{register} {" ".join(map(str, run_pattern(lowest)))}' for register, lowest in LOWEST.items())
    report = ['#' * 64, git_line(),
              f'Reference: {REFERENCE} ({Path(get_model_hparams(REFERENCE)["ckpt_file_name"]).name})',
              f'New: {NEW} ({Path(get_model_hparams(NEW)["ckpt_file_name"]).name})  Device: {DEVICE}',
              f'Data: {TEST_PICKLE.name}, {PIECES} of the {usable_pieces} usable pieces ({pieces_in_pickle} in the file), '
              f'one chord change each, seed {SEED}. Primer and window {CONTEXT} notes, {PRESSES} presses, temperature 1, '
              f'no chord pressed. Runs for {PATTERN_BUTTONS} buttons: {runs}.',
              f'Running time: {time.time() - started:.0f} s', '',
              'Generated runs: means over passages of the share of one-step moves, in %. "Against": the note goes the other',
              'way from the button; "repeat": the note equals the previous one; "with": the note goes the button\'s way.',
              f'{"Run and moves":<30} {"Reference against":>18} {"repeat":>7} {"with":>6}   {"New against":>12} {"repeat":>7} {"with":>6}']
    for register in LOWEST:
        for direction, suffix in (('up', '_up'), ('down', '_down'), ('both', '')):
            cells = [value[register][f'{kind}{suffix}'].mean() for value in (reference, new) for kind in ('against', 'repeat', 'with')]
            report.append(f'{register + " run, " + direction:<30} {cells[0]:>18.1f} {cells[1]:>7.1f} {cells[2]:>6.1f}   '
                          f'{cells[3]:>12.1f} {cells[4]:>7.1f} {cells[5]:>6.1f}')
    report += ['', 'Exploratory, cause: the same shares in the buttons each model\'s encoder gives the 60 real passages (its',
               'decoder\'s training buttons), pooled over the consecutive note pairs whose buttons differ by one; register of',
               'the lower button. Pairs: number of such pairs.',
               f'{"Register and moves":<30} {"Reference pairs":>16} {"against":>8} {"repeat":>7} {"with":>6}   {"New pairs":>10} '
               f'{"against":>8} {"repeat":>7} {"with":>6}']
    for register in LOWEST:
        for direction in ('up', 'down'):
            cells = [value['labels'][register][f'{kind}_{direction}'] for value in (reference, new)
                     for kind in ('pairs', 'against', 'repeat', 'with')]
            report.append(f'{register + ", " + direction:<30} {cells[0]:>16d} {cells[1]:>8.1f} {cells[2]:>7.1f} {cells[3]:>6.1f}   '
                          f'{cells[4]:>10d} {cells[5]:>8.1f} {cells[6]:>7.1f} {cells[7]:>6.1f}')
    report += ['', *claim_lines]
    if NEW == REFERENCE:
        largest = max(np.abs(new[register]['played'] - reference[register]['played']).max() for register in LOWEST)
        report.append(f'Check run, the same preset in both roles: largest difference between the generated pitches = {largest:g} '
                      f'(must be 0).')
    report += [f'Result: claim 1 {verdicts[0]}, claim 2 {verdicts[1]}.', '']
    report = '\n'.join(report)
    print(report)
    with open(RESULTS, 'a', encoding='utf-8') as file:
        file.write(report + '\n')


if __name__ == '__main__':
    main()
