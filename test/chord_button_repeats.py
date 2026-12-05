"""
Question: When a chord is held, does a style chord adapter make different buttons give the same note?
Claim 1 (main): with the piece's real chord held on the new adapter, the 19 buttons give fewer different notes than with no chord pressed.
Supported if: the 95 % range of chord held minus no chord lies below zero. Refuted if it reaches zero or lies above it.
Claim 2: with the same chord held, the new adapter gives fewer different notes than the present adapter.
Supported if: the 95 % range of new minus present lies below zero. Refuted if it reaches zero or lies above it.
Models: two style chord adapters (AE_style_jokerParam_chords checkpoints) with the same frozen style joker, the new one as first argument and the present one as second. By default new = save_models/AE_style_jokerParam_chords_clear_best.pth (clear, trained only on chords that at least 60 % of their notes follow) and present = save_models/AE_style_jokerParam_chords_best_best.pth (previous, trained on all labelled chords of the same data). Since 2026-12-01 also the chord adapters of the combined models (AE_style_combined_chords checkpoints); a base with a single adapter takes the same path as new and present, which makes claim 2 a check run (exactly 0).
Data: Training-Data/giantmidi_full_w_chords_unseen_test, the adapters' validation split: it chose their best checkpoints but never trained them, and the style joker never saw it. The same 60 pieces and chord changes as test/chord_strength_many_chords.py, which leaves out pieces with over 10 % of their 8-note sequences in training data. Since 2026-12-04 the claims are also reported without the moments whose piece is in the hand-segmented files that the combined models trained on (giantmidi_sel_segmented_train, 4 of the 60).
Method: at each chord change, the history is the pianist's 200 notes before it with the buttons the frozen encoder gives them, as in training, and the style is the piece's notes next to the passage. The real chord is pressed at the change. At notes 1, 4 and 8 of the hold (1 = the note where the chord is pressed), each of the 19 buttons is tried in turn, with the pianist's real notes and buttons before it. Pressing the chord or not is the only difference, and both adapters see the same inputs. No sampling.
Measure: how many different notes the 19 buttons give as their most likely note, averaged over the 3 hold notes; one value per piece. Lower means more buttons repeat a note that another button gives.
Exploratory: share of buttons whose most likely note is a chord note or has the previous note's pitch class, the chance that two neighbouring buttons play the same note when sampled at temperature 1 (as the app does), the probability given to the chord's notes, and the measure at each of the 3 hold notes.
Size and time: 60 pieces, 3 hold notes, 19 buttons, 3 conditions, 274 s on the M1 (all 8 hold notes would take about 11 minutes).
Run: python test/chord_button_repeats.py [new checkpoint] [present checkpoint]
Results: test/results/chord_button_repeats__<new checkpoint name>.txt, one file per evaluated model.
Result (2026-11-08, clear against previous): claim 1 refuted, claim 2 supported but tiny. Over the pianist's real notes, holding the real chord barely changes how many different notes the buttons give: 14.6 of 19 with the clear adapter against 14.8 with no chord (range -0.50 to +0.06) and 14.8 with the previous adapter. The chord moves the buttons onto chord notes (72.5 % against 50.5 % of buttons) without making them repeat. See test/results/chord_button_repeats__AE_style_jokerParam_chords_clear_best.txt.
Result (2026-12-01, AE_style_combined_v2_chords as new and present, a check run for claim 2: exactly 0, which the script prints as refuted): claim 1 supported but small. Holding the real chord makes the 19 buttons give 14.8 different notes against 15.3 with no chord (-0.47, range -0.71 to -0.26), twice the clear adapter's -0.22 on the style joker; 73.8 % of the buttons give a chord note against 50.5 %. Rerun 2026-12-04 with identical numbers; without the 4 moments from the hand-segmented files it trained on: -0.50 (range -0.74 to -0.26, 56 moments), so the verdict holds. See test/results/chord_button_repeats__AE_style_combined_v2_chords_best_691_eps_309356_steps_0.5208_val_loss.txt.
"""

import datetime
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The same moments as the many-chords test: its constants (200-note context, 8 notes, 60 pieces, seed) apply here too.
from chord_strength_many_chords import (CONTEXT, NOTES, PIECES, SEED, TEST_PICKLE, choose_moments, chords_at,
                                        outside_curated, overlap_per_piece, read_events)
from chord_strength_guidance import bootstrap_ci, permutation_p, require
from chord_strength_style import ADAPTERS, load_style_checkpoint, player_buttons, style_inputs
from train_chords import ChordPitchSamplerDataset

NEW = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'save_models/AE_style_jokerParam_chords_clear_best.pth'
PRESENT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / 'save_models/AE_style_jokerParam_chords_best_best.pth'
DEVICE = 'mps'
HOLD_NOTES = (1, 4, 8)  # notes of the hold where every button is tried; 1 = the note where the chord is pressed
ROWS_PER_PASS = 38  # 19 buttons at two hold notes per forward pass
RESULTS = ROOT / f'test/results/chord_button_repeats__{NEW.stem}.txt'  # one file per evaluated adapter
CONDITIONS = ('No chord pressed', 'Present adapter, real chord held', 'New adapter, real chord held')


@torch.inference_mode()
def button_sweep(model, data: ChordPitchSamplerDataset, onset: int, chord: dict, hold: bool, device: torch.device) -> torch.Tensor:
    """Next-note logits [hold notes, buttons, 128]: at each of the HOLD_NOTES from onset, each button in turn,
    with the pianist's real notes and buttons before it. hold presses the chord from onset on."""
    piece = data.note_piece[onset]
    start, end = data.piece_edges[piece], data.piece_edges[piece + 1]
    passage = torch.as_tensor(data.pitches[onset - CONTEXT:onset + NOTES].astype(np.int64), device=device)
    style, style_mask = style_inputs(model, data.pitches[start:end], onset - CONTEXT - start, onset + NOTES - start, device)
    buttons = player_buttons(model, passage.unsqueeze(0))[0]  # as training: the encoder over the whole passage
    count = model.joker_button_idx  # buttons 0..count-1; count itself is the joker
    # One window of CONTEXT notes + the target per hold note: [hold notes, CONTEXT + 1], then one row per button.
    hold_index = torch.tensor(HOLD_NOTES, device=device) - 1
    windows = lambda values: values.unfold(0, CONTEXT + 1, 1)[hold_index].unsqueeze(1).expand(-1, count, -1).flatten(0, 1)
    pitch, button = windows(passage), windows(buttons).clone()
    button[:, -1] = torch.arange(count, device=device).repeat(len(HOLD_NOTES))
    inputs = {'pitch': pitch, 'button': button}
    if hold:
        active = windows(torch.arange(CONTEXT + NOTES, device=device) >= CONTEXT)
        chroma = torch.zeros(12, dtype=torch.bool, device=device)
        chroma[chord['pcs']] = True
        inputs.update(chord_active=active, chord_chroma=active.unsqueeze(-1) & chroma,
                      chord_anchor_pc=torch.full_like(pitch, chord['anchor']))
    # The hold notes * buttons rows do not fit in the M1's memory in one pass.
    logits = torch.cat([model.next_pitch_logits({key: value[rows] for key, value in inputs.items()},
                                                style.expand(len(rows), -1, -1), style_mask.expand(len(rows), -1))
                        for rows in torch.arange(len(pitch), device=device).split(ROWS_PER_PASS)])
    return logits.float().view(len(HOLD_NOTES), count, -1)


def measure(logits: torch.Tensor, member: np.ndarray, previous_pc: np.ndarray) -> dict:
    """Per hold note [hold notes] values of one sweep. member: [12] chord pitch classes; previous_pc: [hold notes]."""
    top = logits.argmax(-1).cpu().numpy()  # [hold notes, buttons], most likely note of each button
    probs = F.softmax(logits, dim=-1)
    pc_mass = (probs @ F.one_hot(torch.arange(128, device=probs.device) % 12, 12).float()).cpu().numpy()
    return {'different': np.array([len(np.unique(row)) for row in top]),
            'chord_note': member[top % 12].mean(-1),
            'previous_pc': (top % 12 == previous_pc[:, None]).mean(-1),
            'neighbours_same': (probs[:, 1:] * probs[:, :-1]).sum(-1).mean(-1).cpu().numpy(),
            'chord_probability': pc_mass[..., member].sum(-1).mean(-1)}


def main() -> None:
    started = time.time()
    device = torch.device(DEVICE)
    events = read_events(TEST_PICKLE)
    data = ChordPitchSamplerDataset(events, CONTEXT + NOTES, is_eval=True)
    pieces_in_pickle = len(data.piece_edges) - 1
    moments, usable_pieces = choose_moments(data, overlap_per_piece(events.reshape(-1, 5), pieces_in_pickle))
    present, new = load_style_checkpoint(PRESENT, device), load_style_checkpoint(NEW, device)
    frozen = [{key: value for key, value in model.state_dict().items() if not key.startswith(ADAPTERS)} for model in (present, new)]
    require(frozen[0].keys() == frozen[1].keys() and all(torch.equal(value, frozen[1][key]) for key, value in frozen[0].items()),
            'The checkpoints do not share the same frozen style joker')
    values = {condition: {} for condition in CONDITIONS}  # condition -> measure -> [pieces, hold notes]
    for index, onset in enumerate(moments.tolist()):
        chord = chords_at(data, onset)['real']
        member = np.zeros(12, dtype=bool)
        member[chord['pcs']] = True
        previous_pc = data.pitches[onset + np.array(HOLD_NOTES) - 2].astype(np.int64) % 12  # the note before each tried one
        sweeps = (button_sweep(new, data, onset, chord, False, device),  # no chord: the shared frozen style joker
                  button_sweep(present, data, onset, chord, True, device),
                  button_sweep(new, data, onset, chord, True, device))
        for condition, logits in zip(CONDITIONS, sweeps):
            for key, value in measure(logits, member, previous_pc).items():
                values[condition].setdefault(key, []).append(value)
        print(f'moment {index + 1}/{PIECES}, {time.time() - started:.0f} s', flush=True)
    values = {condition: {key: np.stack(value) for key, value in measures.items()} for condition, measures in values.items()}
    free, held_present, held_new = (values[condition] for condition in CONDITIONS)

    rng = np.random.default_rng(SEED)
    per_piece = lambda store, key: store[key].mean(-1)  # mean over the hold notes: [pieces]
    claims = [('Claim 1, new adapter: chord held minus no chord', per_piece(held_new, 'different') - per_piece(free, 'different')),
              ('Claim 2, chord held: new minus present adapter', per_piece(held_new, 'different') - per_piece(held_present, 'different')),
              ('Present adapter: chord held minus no chord', per_piece(held_present, 'different') - per_piece(free, 'different'))]
    lines = []
    verdicts = []
    for label, difference in claims:
        low, high = bootstrap_ci(difference, rng)
        verdicts.append('supported' if high < 0 else 'refuted')
        lines.append(f'{label}: {difference.mean():+.2f} different notes, 95 % range {low:+.2f} to {high:+.2f}, '
                     f'p = {permutation_p(difference, rng):.1e}, fewer in {(difference < 0).sum()} of {len(difference)} pieces, '
                     f'more in {(difference > 0).sum()}.')
    # The combined models also trained on the hand-segmented files: the same claims without the moments from those pieces.
    clean = outside_curated(data, moments)
    clean_lines = [f'Without the {(~clean).sum()} moments whose piece is in the hand-segmented files the combined models trained on '
                   f'({clean.sum()} moments; this matters only for combined models):']
    for label, difference in claims:
        low, high = bootstrap_ci(difference[clean], rng)
        clean_lines.append(f'  {label}: {difference[clean].mean():+.2f} different notes, 95 % range {low:+.2f} to {high:+.2f}, '
                           f'fewer in {(difference[clean] < 0).sum()} of {clean.sum()} pieces.')

    git = lambda *args: subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    head = (f'{"Condition":<36} {"Different notes of 19":>21} {"Chord note %":>12} {"Previous pc %":>13}'
            f' {"Neighbours same %":>17} {"Chord probability %":>19}')
    report = ['#' * 64,
              f'Date: {datetime.datetime.now():%Y-%m-%d %H:%M}  Commit: {git("rev-parse", "--short", "HEAD")}'
              f'  Uncommitted files: {len(git("status", "--short").splitlines())}',
              f'Present: {PRESENT.name}  New: {NEW.name}  Device: {DEVICE}',
              f'Data: {TEST_PICKLE.name}, {PIECES} of the {usable_pieces} usable pieces ({pieces_in_pickle} in the file), one chord change each. '
              f'Context {CONTEXT} real notes, notes {HOLD_NOTES} of the hold, all 19 buttons, seed {SEED}.',
              f'Running time: {time.time() - started:.0f} s', '',
              'Columns: different most likely notes among the 19 buttons; buttons whose most likely note is a chord note, and has the',
              "previous note's pitch class; chance two neighbouring buttons play the same note when sampled; probability on the chord's notes.",
              'Means over pieces and hold notes.', head]
    for condition, store in values.items():
        report.append(f'{condition:<36} {store["different"].mean():>21.2f} {100 * store["chord_note"].mean():>12.1f}'
                      f' {100 * store["previous_pc"].mean():>13.1f} {100 * store["neighbours_same"].mean():>17.1f}'
                      f' {100 * store["chord_probability"].mean():>19.1f}')
    report += ['', f'Different notes of 19 at hold notes {HOLD_NOTES}, 1 = the note where the chord is pressed (exploratory):']
    report += [f'  {condition:<36} ' + ' '.join(f'{value:5.2f}' for value in store['different'].mean(0)) for condition, store in values.items()]
    report += ['', *lines, *clean_lines, f'Result: claim 1 {verdicts[0]}, claim 2 {verdicts[1]}.', '']
    report = '\n'.join(report)
    print(report)
    with open(RESULTS, 'a', encoding='utf-8') as file:
        file.write(report + '\n')


if __name__ == '__main__':
    main()
