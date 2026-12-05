"""
Question: Does knowing the planned next key help the model expect the pianist's notes before a key change?
Supported if: with the full key plan, the pianist's 32 notes before the key change get a lower NLL than with the same
model shown only the current key, and the 95 % range of the difference lies below 0.
Refuted if: the range contains 0 or lies above it.
Models: the key-plan adapter (AE_style_combined_plan, preset AE_style_combined_v2_plan) is the first argument: a
checkpoint, or `untrained` for the model before training. That is the check run: its key FiLM is 0, so every difference
between key plans must be exactly 0. The reference, second argument, is the combined chord adapter that the key-plan
model keeps frozen, by default save_models/AE_style_combined_v2_chords_best_691_eps_309356_steps_0.5208_val_loss.pth.
Without a key plan or chord, both models must give identical notes (checked every run).
Data: one key change in each of 60 pieces of Training-Data/giantmidi_full_w_chords_unseen_test, chosen with seed 1729
with the rule of the shared moments (test/README.md: at most 10 % of a piece's 8-note sequences in the training data).
Not the shared 60 moments, because those are chord changes and the question is about key changes. Both keys must be
known and last at least 32 notes, so the 32 judged notes before the change are all in the old key and the new key is
more than a brief tonicization. Keys are the RNBert local keys of the pickle. The key-plan adapter trained on none of
these pieces and used those outside the hand-segmented files for validation (giantmidi_full_w_chords_unseen_no_curated_
test); the claims are also reported without the pieces that the frozen base trained on in those files.
Method: one forward pass per condition over the pianist's 200 notes before the change and 8 after it, with the piece's
notes next to them as style. Every note gets the key plan as it stood when that note was played, with the real timing:
the current key, and the next key with the notes until it starts. No-button mode: the first 168 notes are encoded alone
and the last 40 get the joker, as in the app. Button mode: every note gets the button that the encoder gives the whole
passage. Conditions: the full key plan; the same model with only the current key; no key plan (the frozen chord model
without a chord); a wrong next key, announced on the notes of the old key with the real timing: one of the 22 keys that
are neither the old nor the new one, chosen per moment with the seed. In no-button mode also the real chord on every
labelled note, with the full key plan and with only the current key. No sampling.
Measure: NLL (negative log-likelihood, in nats) of the pianist's 32 real notes before the key change, averaged per
moment, full key plan minus only the current key, in no-button mode. Lower means the announced key made those notes more
expected.
Also measured: the same difference in button mode; steering: before the change, the probability given to the new notes
of the wrong announced key (its scale notes that are not in the old key), wrong plan minus only the current key; its
cost: the NLL of the pianist's 32 real notes, wrong plan minus only the current key. Scales: major, and minor with both
the natural and the leading seventh. This test generates nothing, so it does not measure how plausible generated music
is.
Exploratory: before the change, the probability given to the real new key's new notes, full plan minus only the current
key (does the plan prepare the change?); the main difference with the real chords on.
Not shown: RNBert may label a key change after the music has already moved, so the notes before a labelled change may
already be in the new key; then the plan helps by naming a key that has partly started.
Size and time: 60 moments; 6 conditions in no-button mode and 2 in button mode, one forward pass each, plus the
reference's pass; 47 s on the M1 (14 s to choose the moments and load the models).
Run: python test/key_plan_lookahead.py [key-plan checkpoint, or untrained] [reference chord checkpoint]
Results: test/results/key_plan_lookahead__<checkpoint name>.txt, one file per evaluated model
(AE_style_combined_v2_plan_untrained for the check run).
Result (2026-12-05, untrained): check run passed: every key plan gives exactly the same notes as no key plan, with and
without chords. Not yet run on a trained key-plan adapter. See
test/results/key_plan_lookahead__AE_style_combined_v2_plan_untrained.txt.
Until 2026-12-05 this test was test/chord_plan_lookahead.py, for a plan of chords and keys; its check run is in
test/results/chord_plan_lookahead__AE_style_combined_v2_plan_untrained.txt.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from button_control_strength import git_line, passage_inputs
from chord_strength_guidance import bootstrap_ci, permutation_p, require
from chord_strength_many_chords import (CONTEXT, MAX_OVERLAP, NOTES, PIECES, SEED, TEST_PICKLE, outside_curated,
                                        overlap_per_piece, read_events)
from chord_strength_style import load_style_checkpoint, mode_buttons, player_buttons
from model_loader import load_model, warm_start_chord
from models import get_model_hparams
from params import HOME_KEY_UNKNOWN
from train_style_chords import PlanSamplerDataset
from x_transformer import plan_without_future

NEW = sys.argv[1] if len(sys.argv) > 1 else 'untrained'
REFERENCE = (Path(sys.argv[2]).resolve() if len(sys.argv) > 2
             else ROOT / 'save_models/AE_style_combined_v2_chords_best_691_eps_309356_steps_0.5208_val_loss.pth')
PRESET = 'AE_style_combined_v2_plan'  # built and warm-started for the check run
NEW_NAME = f'{PRESET}_untrained' if NEW == 'untrained' else Path(NEW).stem
DEVICE = 'mps'
RESULTS = ROOT / f'test/results/key_plan_lookahead__{NEW_NAME}.txt'  # one file per evaluated model
JUDGED = 32  # judged notes before the key change; also the shortest key region allowed on both sides
BEFORE = slice(CONTEXT - JUDGED - 1, CONTEXT - 1)  # logits of the 32 notes before the change (logit i predicts note i + 1)
AFTER = slice(CONTEXT - 1, CONTEXT + NOTES - 1)  # logits of the change note and the 7 after it

# Scale of each key (pitch class + 12 * mode) as 12 booleans: major, and minor with the natural and the leading seventh.
SCALES = torch.zeros(HOME_KEY_UNKNOWN, 12, dtype=torch.bool)
for tonic in range(12):
    SCALES[tonic, [(tonic + step) % 12 for step in (0, 2, 4, 5, 7, 9, 11)]] = True
    SCALES[12 + tonic, [(tonic + step) % 12 for step in (0, 2, 3, 5, 7, 8, 10, 11)]] = True


def read_key_passages() -> tuple:
    """The data (with its key regions), one key change per piece in 60 pieces (the first note in the new key), the
    usable pieces and the pieces in the file."""
    events = read_events(TEST_PICKLE)
    data = PlanSamplerDataset(events, CONTEXT + NOTES, 512, is_eval=True, with_melody=True, chord_window_prob=1.0)
    pieces_in_pickle = len(data.piece_edges) - 1
    overlap = overlap_per_piece(events.reshape(-1, 5), pieces_in_pickle)
    region = np.arange(1, len(data.region_start) - 1)  # every region but the first; each starts at a candidate change
    change = data.region_start[region]
    piece = data.note_piece[change]
    length = np.diff(data.region_start)
    usable = (data.region_followed[region - 1] & (data.region_key[region - 1] != HOME_KEY_UNKNOWN)
              & (data.region_key[region] != HOME_KEY_UNKNOWN) & (length[region - 1] >= JUDGED) & (length[region] >= JUDGED)
              & (change - data.piece_edges[piece] >= CONTEXT) & (change + NOTES <= data.piece_edges[piece + 1])
              & (overlap[piece] <= MAX_OVERLAP))
    pieces = np.unique(piece[usable])
    require(len(pieces) >= PIECES, f'Only {len(pieces)} usable pieces')
    chosen = pieces[np.linspace(0, len(pieces) - 1, PIECES).round().astype(int)]
    rng = np.random.default_rng(SEED)
    moments = np.array([rng.choice(change[usable & (piece == index)]) for index in chosen])
    return data, moments, len(pieces), pieces_in_pickle


def load_plan_model(device: torch.device):
    if NEW == 'untrained':
        cfg = get_model_hparams(PRESET)
        model = load_model(PRESET, cfg=cfg, set_only=True)
        warm_start_chord(model, cfg['init_from_ckpt'])
        return model.to(device).eval()
    return load_style_checkpoint(Path(NEW).resolve(), device)


def stack_rows(rows: list, device: torch.device) -> dict:
    return {key: torch.stack([row[key] for row in rows]).to(device) for key in rows[0]}


@torch.inference_mode()
def log_probabilities(model, pitch: torch.Tensor, button: torch.Tensor, style: torch.Tensor, style_mask: torch.Tensor,
                      controls: dict) -> torch.Tensor:
    """Log-probabilities [P, T - 1, 128] of the next note for pitch[:, 1:], with the decoder inputs of play
    (_uncached_decoder_context) and controls (key plan and chord inputs aligned with pitch) for the target notes."""
    context = model._uncached_decoder_context({'pitch': pitch, 'button': button})
    logits = model.decoder(context, style_context=style, style_context_mask=style_mask,
                           **{key: value[:, 1:] for key, value in controls.items()})
    return F.log_softmax(logits.float(), dim=-1)


def nll(log_p: torch.Tensor, pitch: torch.Tensor, part: slice) -> np.ndarray:
    """Mean NLL per moment [P] of the real notes predicted by the logits in part."""
    return -log_p[:, part].gather(-1, pitch[:, 1:][:, part, None])[..., 0].mean(-1).cpu().numpy()


def mass(log_p: torch.Tensor, chroma: torch.Tensor, part: slice) -> np.ndarray:
    """Mean probability per moment [P] given to the pitch classes in chroma [P, 12] by the logits in part."""
    member = chroma[:, torch.arange(log_p.size(-1), device=chroma.device) % 12].float()  # [P, 128]
    return (log_p[:, part].exp() * member.unsqueeze(1)).sum(-1).mean(-1).cpu().numpy()


def claim_line(label: str, difference: np.ndarray, unit: str, rng: np.random.Generator) -> tuple:
    low, high = bootstrap_ci(difference, rng)
    return (f'  {label}: {difference.mean():+.4f} {unit}, 95 % range {low:+.4f} to {high:+.4f}, '
            f'p = {permutation_p(difference, rng):.4f}, lower in {(difference < 0).sum()} of {len(difference)} moments.',
            low, high)


def main() -> None:
    started = time.time()
    device = torch.device(DEVICE)
    data, moments, usable_pieces, pieces_in_pickle = read_key_passages()
    model = load_plan_model(device)
    reference = load_style_checkpoint(REFERENCE, device)
    pitch, style, style_mask = passage_inputs(model, data, moments, device)
    spans = [(onset - CONTEXT, onset + NOTES) for onset in moments.tolist()]
    plan = stack_rows([data.plan(start, stop, 0, None) for start, stop in spans], device)
    chords = stack_rows([data.chords(start, stop, 0, None) for start, stop in spans], device)
    old_key, new_key = plan['plan_key'][:, CONTEXT - 1, 0], plan['plan_key'][:, CONTEXT, 0]  # [P]
    require(bool((plan['plan_key'][:, CONTEXT - 1, 1] == new_key).all() & (new_key != old_key).all()),
            'The plan must show the new key next, one note before the change')
    # The wrong next key, announced on the notes of the old key's region (with its real timing).
    rng = np.random.default_rng(SEED)
    wrong_key = torch.tensor([rng.choice([key for key in range(HOME_KEY_UNKNOWN) if key not in (old, new)])
                              for old, new in zip(old_key.tolist(), new_key.tolist())], device=device)  # [P]
    in_old_region = torch.from_numpy(np.stack([data.note_region[start:stop] == data.note_region[stop - NOTES - 1]
                                               for start, stop in spans])).to(device)  # [P, T]
    wrong = {**plan, 'plan_key': plan['plan_key'].clone()}
    wrong['plan_key'][..., 1] = torch.where(in_old_region, wrong_key.unsqueeze(1), plan['plan_key'][..., 1])
    new_notes = SCALES.to(device)[new_key] & ~SCALES.to(device)[old_key]  # [P, 12]
    wrong_notes = SCALES.to(device)[wrong_key] & ~SCALES.to(device)[old_key]  # [P, 12]
    print(f'Moments, models and plans ready, {time.time() - started:.0f} s', flush=True)

    buttons = {'no button': mode_buttons(model, pitch, CONTEXT - JUDGED, 'joker'),
               'button': player_buttons(model, pitch)}
    conditions = {'no button': {'Full key plan': plan, 'Current key only': plan_without_future(plan),
                                'No key plan (frozen chord model)': {}, 'Wrong next key': wrong,
                                'Chords + full key plan': {**chords, **plan},
                                'Chords + current key only': {**chords, **plan_without_future(plan)}},
                  'button': {'Full key plan': plan, 'Current key only': plan_without_future(plan)}}
    log_p = {}
    for mode, controls in conditions.items():
        log_p[mode] = {}
        for condition, inputs in controls.items():
            log_p[mode][condition] = log_probabilities(model, pitch, buttons[mode], style, style_mask, inputs)
            print(f'{mode}, {condition}: done at {time.time() - started:.0f} s', flush=True)
    reference_free = log_probabilities(reference, pitch, buttons['no button'], style, style_mask, {})
    require(torch.equal(reference_free, log_p['no button']['No key plan (frozen chord model)']),
            'Without a key plan or chord both models must be the same frozen chord model')

    values = {mode: {condition: {'nll_before': nll(lp, pitch, BEFORE), 'nll_after': nll(lp, pitch, AFTER),
                                 'new_before': mass(lp, new_notes, BEFORE), 'wrong_before': mass(lp, wrong_notes, BEFORE)}
                     for condition, lp in by_condition.items()}
              for mode, by_condition in log_p.items()}
    free, button = values['no button'], values['button']
    claims = {'Main (no button): NLL before the change, full key plan minus current key only':
              (free['Full key plan']['nll_before'] - free['Current key only']['nll_before'], 'nats'),
              'Button mode: NLL before the change, full key plan minus current key only':
              (button['Full key plan']['nll_before'] - button['Current key only']['nll_before'], 'nats'),
              "Steering (no button): wrong key's new notes before the change, wrong plan minus current key only":
              (free['Wrong next key']['wrong_before'] - free['Current key only']['wrong_before'], 'of probability'),
              'Cost (no button): NLL before the change, wrong plan minus current key only':
              (free['Wrong next key']['nll_before'] - free['Current key only']['nll_before'], 'nats'),
              "Exploratory (no button): real new key's new notes before the change, full key plan minus current key only":
              (free['Full key plan']['new_before'] - free['Current key only']['new_before'], 'of probability'),
              'Exploratory (no button, real chords on): NLL before the change, full key plan minus current key only':
              (free['Chords + full key plan']['nll_before'] - free['Chords + current key only']['nll_before'], 'nats')}

    rng = np.random.default_rng(SEED)
    clean = outside_curated(data, moments)
    lines, clean_lines = [], [f'Without the {(~clean).sum()} moments whose piece is in the hand-segmented files the frozen base '
                              f'trained on ({clean.sum()} moments):']
    for label, (difference, unit) in claims.items():
        line, low, high = claim_line(label, difference, unit, rng)
        lines.append(line)
        clean_lines.append(claim_line(label, difference[clean], unit, rng)[0])
        if label.startswith('Main'):
            main_high = high

    if NEW == 'untrained':
        # Every condition without chords against the current key only, and the two chord conditions against each other.
        same = [torch.equal(log_p[mode][condition], log_p[mode]['Current key only'])
                for mode in log_p for condition in log_p[mode] if not condition.startswith('Chords')]
        same.append(torch.equal(log_p['no button']['Chords + full key plan'], log_p['no button']['Chords + current key only']))
        passed = all(same)
        verdict = (f'check run {"passed" if passed else "FAILED"}: every key plan gives {"" if passed else "not "}exactly the '
                   f'same notes as no key plan, with and without chords')
    else:
        verdict = 'supported' if main_high < 0 else 'refuted'

    head = f'{"":<34} {"NLL before":>11} {"NLL after":>10} {"new key notes":>14} {"wrong key notes":>16}'
    report = ['#' * 64, git_line(),
              f'Key-plan model: {NEW_NAME}  Reference: {REFERENCE.name}  Device: {DEVICE}',
              f'Data: {TEST_PICKLE.name}, {len(moments)} of the {usable_pieces} usable pieces ({pieces_in_pickle} in the file), one key '
              f'change each. Context {CONTEXT} real notes, {JUDGED} judged notes before the change and {NOTES} after it, '
              f'real plan timing, seed {SEED}.',
              f'Running time: {time.time() - started:.0f} s', '',
              'NLL of the real notes in nats (lower = more expected). Before the change, the probability in % given to the '
              "new notes (not in the old key's scale) of the real new key and of the wrong announced key. Means over moments."]
    for mode, by_condition in values.items():
        report += ['', f'{mode.capitalize()} mode', head]
        report += [f'{condition:<34} {store["nll_before"].mean():>11.3f} {store["nll_after"].mean():>10.3f}'
                   f' {100 * store["new_before"].mean():>14.1f} {100 * store["wrong_before"].mean():>16.1f}'
                   for condition, store in by_condition.items()]
    report += ['', 'Differences per moment:', *lines, '', *clean_lines, '', f'Result: {verdict}.', '']
    report = '\n'.join(report)
    print(report)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, 'a', encoding='utf-8') as file:
        file.write(report + '\n')


if __name__ == '__main__':
    main()
