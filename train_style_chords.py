#===================================================================================================
# Monster Genie train_style_chords.py Python module
# Training the chord and change FiLM adapters of D_Chord_Joker over the frozen style joker
# (AE_style_jokerParam_chords), one stage after the other:
#   1. AE_style_jokerParam_chords: chord adapter over AE_style_jokerParam_tester_v2.
#   2. AE_style_jokerParam_change: change adapter over AE_style_jokerParam_chords_best.pth.
# AE_style_jokerParam_chords_clear is stage 1 trained only on clear passages (chord_clear_min_rate).
# AE_style_combined_v2_chords (2026-11-30) is chords_clear on the frozen combined model of step 2.
# AE_style_combined_v2_plan (2026-12-04) reads the harmonic plan ahead: PlanSamplerDataset windows carry the plan on
# every note instead of one chord press. Since 2026-12-05 the plan holds keys only, in its own FiLM beside the frozen
# chord adapter, which gets the window's real chords in half the windows.
# MODEL_NAME=<preset> runs a single stage. Both use the warmup + cosine LR schedule of train_chords.py.
#
# Pickle format: as in train_chords.py (giantmidi_full_w_chords_unseen_*). Each sample is a
# train_chords.py press window plus a style window from the same piece, as in train_style.py.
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
#===================================================================================================


import os
from training_trace import TrainingTrace, enable_fault_handler
enable_fault_handler()

import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)

import tqdm
import json
import logging
import math
from itertools import count
from pathlib import Path
from typing import Dict

os.environ['USE_FLASH_ATTENTION'] = '1'

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from filter_unseen_pickles import BOUNDARY
from midiUtils import Any_Pickle_File_Reader
from model_loader import load_model, warm_start_chord
from models import get_model_hparams
from params import CHORDS_CHANNEL, HARMONY_CHANNEL, HOME_KEY_UNKNOWN, KEY_CHANNEL, TESTING
from train_chords import (ChordPitchSamplerDataset, collate_chord_windows, find_latest_checkpoint,
                          load_checkpoint, save_checkpoint, scheduled_lr, validate_chords)
from train_style import make_melody_control_masks, save_replacing
from x_transformer import PLAN_DISTANCE_EDGES, plan_without_future

NSTEPS_INIT = 0
RESUME = os.environ.get('RESUME', '1') != '0'

STAGES = ('AE_style_jokerParam_chords', 'AE_style_jokerParam_change')

JOKER_GUIDED_FRACTION = 0.25
JOKER_MIXED_FRACTION = 0.50
JOKER_MIN_SPAN = 32
JOKER_MAX_SPAN = 128

#==========================================================================

def make_joker_training_mask(batch_size, seq_len, device):
    """Mix guided, one long joker passage, and entirely joker sequences.

    The proportions are per sequence, in expectation across training batches.
    The mask aligns with target pitches (pitch[:, 1:]), not the primer pitch.
    """
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    if batch_size == 0 or seq_len == 0:
        return mask

    modes = torch.rand(batch_size, device=device)
    mixed = (modes >= JOKER_GUIDED_FRACTION) & (
        modes < JOKER_GUIDED_FRACTION + JOKER_MIXED_FRACTION
    )
    mask[modes >= JOKER_GUIDED_FRACTION + JOKER_MIXED_FRACTION] = True

    min_span = min(seq_len, JOKER_MIN_SPAN)
    max_span = min(seq_len, JOKER_MAX_SPAN)
    lengths = torch.randint(min_span, max_span + 1, (batch_size,), device=device)
    starts = (torch.rand(batch_size, device=device) * (seq_len - lengths + 1)).long()
    positions = torch.arange(seq_len, device=device).unsqueeze(0)
    mask |= mixed.unsqueeze(1) & (positions >= starts.unsqueeze(1)) & (
        positions < (starts + lengths).unsqueeze(1)
    )
    return mask


#==========================================================================

class StyleChordSamplerDataset(ChordPitchSamplerDataset):
    """ChordPitchSamplerDataset press windows plus a style window for the StyleEncoder.

    The style window holds the style_seq_len performed notes next to the target window, on its
    longer side, with the same transposition (train_style.py also takes both windows from one
    stretch of a piece). Only pieces with room for both windows are used, so a style window is
    at least half full; a shorter one is padded and masked.

    with_melody adds 'melody' [seq_len + 1], the window's notes on MELODY_CHANNEL, for the combined model.
    """

    def __init__(self, data: np.ndarray, seq_len: int, style_seq_len: int, with_melody: bool = False,
                 **kwargs) -> None:
        super().__init__(data, seq_len, include_source=True, **kwargs)
        self.style_seq_len = style_seq_len
        self.with_melody = with_melody
        lengths = np.diff(self.piece_edges)
        roomy = lengths[self.note_piece] >= seq_len + 1 + style_seq_len
        self.targets = self.targets[roomy[self.targets]]
        self.onsets = self.onsets[roomy[self.onsets]]
        if not len(self.targets) or ((self.onset_prob or self.change_control) and not len(self.onsets)):
            raise ValueError('No chord targets in pieces long enough for a style window')
        self.sample_count = min(self.sample_count, max(1, len(self.targets) // seq_len))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = super().__getitem__(index)
        start, stop, shift = (int(sample.pop(key)) for key in ('source_start', 'source_stop', 'transpose'))
        self.add_style(sample, start, stop, shift)
        return sample

    def add_style(self, sample: Dict[str, torch.Tensor], start: int, stop: int, shift: int) -> None:
        """Add to sample the style window (and the melody) of the notes start..stop-1, transposed by shift."""
        piece = int(self.note_piece[start])
        lower, upper = int(self.piece_edges[piece]), int(self.piece_edges[piece + 1])
        if upper - stop >= start - lower:
            begin, end = stop, min(upper, stop + self.style_seq_len)
        else:
            begin, end = max(lower, start - self.style_seq_len), start
        style = torch.from_numpy(self.pitches[begin:end].astype(np.int64)) + shift
        sample['style_pitch'] = torch.zeros(self.style_seq_len, dtype=torch.long)
        sample['style_pitch'][:len(style)] = style.clamp(0, 127)
        sample['style_mask'] = torch.arange(self.style_seq_len) < len(style)
        if self.with_melody:
            sample['melody'] = torch.from_numpy(self.melody[start:stop].copy())


class PlanSamplerDataset(StyleChordSamplerDataset):
    """StyleChordSamplerDataset windows with the key plan on every note (AE_style_combined_plan).

    Each note gets the key plan as it would stand when that note is predicted: the current key, and the next key with
    the notes until it starts. Keys are the KEY_CHANNEL labels (RNBert local keys). Until 2026-12-05 the plan also
    showed the current chord and the next 3 chords, with the notes until each one starts.

    Chords (since 2026-12-05): in chord_window_prob of the windows the frozen chord adapter gets the real chord on every
    labelled note, as if the agent pressed the piece's chords one after the other; the other windows have no chord.

    Timing noise: the planned length of each key region is its real length times a factor between 1 / timing_noise and
    timing_noise. So a change can come before its countdown ends, or the countdown can stay at 0 until the change comes.
    The plan starts again from the real time at every change. Validation draws the factors and the chord windows with a
    fixed seed per window.
    Future dropout (training only): that share of the windows show only the current key.
    Re-planned windows (training only, since 2026-12-05): in replan_prob of the windows, each key region shows a wrong
    next key until a random note of the region and the real one after it, as when the agent changes its plan. The notes
    stay the same, so the model learns to follow the plan it is shown now rather than an earlier one.
    """

    def __init__(self, data: np.ndarray, seq_len: int, style_seq_len: int, timing_noise: float = 1.0,
                 future_dropout: float = 0.0, chord_window_prob: float = 0.0, replan_prob: float = 0.0,
                 **kwargs) -> None:
        super().__init__(data, seq_len, style_seq_len, **kwargs)
        self.timing_noise = timing_noise
        self.future_dropout = 0.0 if self.is_eval else future_dropout
        self.chord_window_prob = chord_window_prob
        self.replan_prob = 0.0 if self.is_eval else replan_prob
        notes = len(self.pitches)
        first = np.r_[True, self.note_piece[1:] != self.note_piece[:-1]]  # each piece's first note

        # Keys: the KEY_CHANNEL label in force at each performed note (the parent's note filter), as pitch class
        # + 12 * mode, HOME_KEY_UNKNOWN before a piece's first label.
        events = data.reshape(-1, 5)
        boundary = (events == BOUNDARY).all(axis=1)
        channel = events[:, 4]
        performed = (~boundary & (channel >= 0) & (channel < 16) & (channel != 9)
                     & (channel != HARMONY_CHANNEL) & (channel != CHORDS_CHANNEL) & (events[:, 3] > 0))
        is_key = (channel == KEY_CHANNEL) & (events[:, 2] <= 1)  # mode 2 is an unknown mode
        label = np.where(is_key, events[:, 1].astype(np.int64) + 12 * events[:, 2], HOME_KEY_UNKNOWN)
        latest = np.maximum.accumulate(np.where(is_key | boundary, np.arange(len(events)), 0))
        note_key = label[latest][performed]  # [notes]
        # Key regions: one starts at each piece's first note and wherever the key changes.
        new_region = first | np.r_[True, note_key[1:] != note_key[:-1]]
        self.note_region = np.cumsum(new_region) - 1  # [notes]
        region_starts = np.flatnonzero(new_region)
        self.region_start = np.r_[region_starts, notes]
        self.region_key = np.r_[note_key[region_starts], HOME_KEY_UNKNOWN]
        region_piece = self.note_piece[region_starts]
        self.region_followed = np.r_[region_piece[1:] == region_piece[:-1], False]  # the next region is in the same piece

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.validation_seed + index) if self.is_eval else None
        # A window of the parent sampler; its chord press is replaced by the window's chords or by none.
        sample = ChordPitchSamplerDataset.__getitem__(self, index)
        start, stop, shift = (int(sample.pop(key)) for key in ('source_start', 'source_stop', 'transpose'))
        self.add_style(sample, start, stop, shift)
        sample.update(self.chords(start, stop, shift, generator))
        sample.update(self.plan(start, stop, shift, generator))
        if self.future_dropout and float(torch.rand(())) < self.future_dropout:
            sample = plan_without_future(sample)
        return sample

    def timing_factors(self, count: int, generator) -> np.ndarray:
        """count factors between 1 / timing_noise and timing_noise, uniform on a log scale."""
        spread = math.log(self.timing_noise)
        return np.exp((2 * torch.rand(count, generator=generator, dtype=torch.float64).numpy() - 1) * spread)

    def chords(self, start: int, stop: int, shift: int, generator) -> Dict[str, torch.Tensor]:
        """Chord inputs for the notes start..stop-1, transposed by shift: the real chord on every labelled note in
        chord_window_prob of the windows, no chord in the others."""
        group = self.groups[start:stop]  # group 0 is no chord
        if float(torch.rand((), generator=generator)) >= self.chord_window_prob:
            group = np.zeros_like(group)
        return {'chord_chroma': torch.from_numpy(np.roll(self.chroma[group], shift, axis=-1)),
                'chord_anchor_pc': torch.from_numpy((self.anchors[group] + shift) % 12),
                'chord_active': torch.from_numpy(group > 0)}

    def plan(self, start: int, stop: int, shift: int, generator) -> Dict[str, torch.Tensor]:
        """Key plan (PLAN_KEYS of x_transformer) for the notes start..stop-1, transposed by shift."""
        positions = np.arange(start, stop)
        region = self.note_region[start:stop]
        first_region = int(region.min())
        regions = int(region.max()) - first_region + 1
        # Planned start of the next key region: the current region's real start plus its length times its factor.
        region_factor = self.timing_factors(regions, generator)
        region_length = self.region_start[region + 1] - self.region_start[region]
        planned_key = self.region_start[region] + region_length * region_factor[region - first_region]
        key_distance = np.maximum(np.rint(planned_key) - positions, 0)  # [L], notes from the predicted note
        followed = self.region_followed[region]
        keys = np.stack((self.region_key[region], np.where(followed, self.region_key[region + 1], HOME_KEY_UNKNOWN)), axis=1)
        if self.replan_prob and float(torch.rand(())) < self.replan_prob:
            # Per region, a switch note and a wrong key: one of the other 23 keys (it may be the current key, as when
            # the agent drops a modulation it had planned).
            switch = self.region_start[region] + region_length * torch.rand(regions, dtype=torch.float64).numpy()[region - first_region]
            wrong = (keys[:, 1] + 1 + torch.randint(23, (regions,)).numpy()[region - first_region]) % 24
            keys[:, 1] = np.where((positions < switch) & (keys[:, 1] != HOME_KEY_UNKNOWN), wrong, keys[:, 1])
        keys = np.where(keys != HOME_KEY_UNKNOWN, (keys + shift) % 12 + 12 * (keys // 12), keys)  # [L, 2]
        return {'plan_key': torch.from_numpy(keys),
                'plan_key_distance': torch.from_numpy(np.searchsorted(PLAN_DISTANCE_EDGES, key_distance, side='right'))}


@torch.inference_mode()
def validate_plan(model, loader, device: torch.device) -> Dict[str, float]:
    """NLL of the target notes whose current key is known, with the full key plan, with the plan without its future (no
    next key) and with no key plan (the combined chord model, with the window's chords if it has them)."""
    model.eval()
    sums = torch.zeros(5, dtype=torch.float64, device=device)
    for batch in loader:
        tokens = {key: value.to(device) for key, value in batch.items()}
        labels = tokens['pitch'][:, 1:]
        weights = (tokens['plan_key'][:, 1:, 0] != HOME_KEY_UNKNOWN).float()
        free = {key: value for key, value in tokens.items() if not key.startswith('plan_')}
        for index, variant in enumerate((tokens, plan_without_future(tokens), free)):
            logits = model.pitch_logits(variant)
            ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
            sums[index] += (ce * weights).sum()
            if index == 0:
                sums[3] += ((logits.argmax(-1) == labels) * weights).sum()
        sums[4] += weights.sum()
    true, no_future, free, accuracy = (sums[:4] / sums[4]).cpu().tolist()
    return {'nll_true': true, 'nll_no_future': no_future, 'nll_free': free, 'nll_gain_vs_free': free - true,
            'nll_gain_vs_no_future': no_future - true, 'accuracy': accuracy}


@torch.inference_mode()
def validate_style_chords(model, loader: DataLoader, device: torch.device,
                          modes=('guided', 'joker'), validate=validate_chords) -> Dict[str, float]:
    """validate (validate_chords, or validate_plan for the plan model) once per mode, with that control on every note:
    guided buttons, the joker or (the combined model) fine arrows. The combined model takes the joker and arrows on
    melody notes only."""
    validation: Dict[str, float] = {}
    for mode in modes:
        batches = ({**batch, 'joker_mask': torch.full_like(batch['pitch'][:, 1:], mode == 'joker', dtype=torch.bool),
                    'arrow_mask': torch.full_like(batch['pitch'][:, 1:], mode == 'arrow', dtype=torch.bool)}
                   for batch in loader)
        validation.update({f'{mode}_{key}': value
                           for key, value in validate(model, batches, device).items()})
    return validation


#==========================================================================

def main():
    # Only the parent process opens this log; spawned dataset workers import
    # the module without calling main(). FileHandler flushes after each record.
    log_path = Path(os.environ.get('TRAIN_LOG_FILE', 'train_style_chords.log')).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.Logger('train_style_chords', level=logging.INFO)
    handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s [%(process)d] %(levelname)s %(message)s'))
    logger.addHandler(handler)
    print(f'Local training log: {log_path.resolve()}', flush=True)
    logger.info('Training run started')
    try:
        _train(logger)
    except Exception:
        logger.exception('Training failed')
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def _train(logger):
    # Set up CUDA settings
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)

    #==========================================================================

    ''' DEVICE '''
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trace = TrainingTrace(torch, device)
    trace.mark('startup', resources=True)
    logger.info('Environment: device=%s torch=%s CUDA=%s', device, torch.__version__, torch.version.cuda)

    # The change stage starts from the chord stage's best checkpoint, so it runs second.
    stages = [os.environ['MODEL_NAME']] if 'MODEL_NAME' in os.environ else STAGES
    for model_name in stages:
        if not _train_stage(model_name, device, trace, logger):
            break  # Interrupted: never start the change stage from an unfinished chord stage.


def _train_stage(model_name, device, trace, logger) -> bool:
    """Train one adapter until its schedule ends. Returns False when interrupted."""
    device_type = device.type

    #==========================================================================

    ''' MODEL & HYPERPARAMETERS '''
    project_name = 'monsterGenie_chords'
    cfg = get_model_hparams(model_name)
    if cfg['model_type'] not in ('AE_style_jokerParam_chords', 'AE_style_combined_chords', 'AE_style_combined_plan'):
        raise ValueError('train_style_chords.py requires an AE_style_jokerParam_chords, AE_style_combined_chords or '
                         'AE_style_combined_plan preset')
    # The combined model (2026-11-30) also trains and validates its chords under fine arrows on melody notes.
    combined = cfg['model_type'] in ('AE_style_combined_chords', 'AE_style_combined_plan')
    # The plan model (2026-12-04) reads the harmonic plan on every note instead of one chord press; keys only since
    # 2026-12-05, with the window's chords in plan_chord_window_prob of the windows.
    plan = cfg['model_type'] == 'AE_style_combined_plan'
    dataset_class = PlanSamplerDataset if plan else StyleChordSamplerDataset
    plan_settings = ({'timing_noise': cfg['plan_timing_noise'], 'future_dropout': cfg['plan_future_dropout'],
                      'chord_window_prob': cfg['plan_chord_window_prob'], 'replan_prob': cfg['plan_replan_prob']}
                     if plan else {})
    modes = ('guided', 'joker', 'arrow') if combined else ('guided', 'joker')
    cfg['batch_size'] = int(os.environ.get('BATCH_SIZE', cfg['batch_size']))
    cfg['num_workers'] = int(os.environ.get('NUM_WORKERS', cfg['num_workers']))
    max_steps = int(os.environ.get('MAX_STEPS', '0'))  # Additional updates per stage; 0 runs to chord_total_steps.
    if max_steps < 0 or cfg['batch_size'] < 1 or cfg['num_workers'] < 0:
        raise ValueError('Invalid batch size, worker count or MAX_STEPS')
    cfg['chord_training_seed'] = int(os.environ.get('SEED', cfg.get('chord_training_seed', 42)))
    torch.manual_seed(cfg['chord_training_seed'])
    logger.info('Stage %s configuration: %s', model_name, json.dumps(cfg, sort_keys=True))
    pin_memory = device_type == 'cuda' and os.environ.get('PIN_MEMORY', '1') != '0'
    persistent_workers = cfg['num_workers'] > 0 and os.environ.get('PERSISTENT_WORKERS', '1') != '0'
    model = load_model(model_name=model_name, cfg=cfg, set_only=True)
    model.to(device)

    #==========================================================================

    ''' DATA '''

    style_seq_len = cfg.get('style_seq_len', 256)

    train_data = Any_Pickle_File_Reader(cfg['dataset_train_path'])
    # Keep compact CPU arrays; the sampler returns tensors for the selected windows.
    data_train = np.asarray(train_data, dtype=np.int16)
    del train_data
    print("Building training dataset...")
    train_dataset = dataset_class(
        data_train, cfg['seq_len'], style_seq_len, with_melody=combined, transpose_max=cfg['data_augment_transpose_max'],
        whole_span_prob=cfg['chord_whole_span_prob'], validation_seed=cfg['chord_validation_seed'],
        max_samples=cfg.get('chord_max_samples', 0),
        onset_prob=cfg.get('chord_onset_prob', 0.0), onset_weight=cfg.get('chord_onset_weight', 0.0),
        onset_tau=cfg.get('chord_onset_tau', 3.0), change_control=cfg.get('chord_change_enabled', False),
        change_min_notes=cfg.get('chord_change_min_notes', 4),
        change_min_new_tones=cfg.get('chord_change_min_new_tones', 2),
        clear_min_rate=cfg.get('chord_clear_min_rate', 0.0), **plan_settings)
    del data_train
    print(f"BATCH_SIZE: {cfg['batch_size']}")
    print(f"NUM_WORKERS: {cfg['num_workers']}")
    print(f"Dataset size: {len(train_dataset)}")
    train_loader = DataLoader(
        train_dataset, batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
        shuffle=True, pin_memory=pin_memory, persistent_workers=persistent_workers,
        collate_fn=collate_chord_windows)
    print(f"Number of batches: {len(train_loader)}")
    logger.info('Training dataset: samples=%d batches=%d batch_size=%d num_workers=%d',
                len(train_dataset), len(train_loader), cfg['batch_size'], cfg['num_workers'])

    eval_data = Any_Pickle_File_Reader(cfg['dataset_val_path'])
    data_eval = np.asarray(eval_data, dtype=np.int16)
    del eval_data
    print("Building validation dataset...")
    val_dataset = dataset_class(
        data_eval, cfg['seq_len'], style_seq_len, with_melody=combined, is_eval=True,
        whole_span_prob=cfg['chord_whole_span_prob'], validation_seed=cfg['chord_validation_seed'],
        max_samples=cfg.get('chord_max_val_samples', 0), change_control=cfg.get('chord_change_enabled', False),
        change_min_notes=cfg.get('chord_change_min_notes', 4),
        change_min_new_tones=cfg.get('chord_change_min_new_tones', 2),
        clear_min_rate=cfg.get('chord_clear_min_rate', 0.0), **plan_settings)
    del data_eval
    val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'], num_workers=0,
                            shuffle=False, pin_memory=pin_memory, collate_fn=collate_chord_windows)
    val_iter = iter(val_loader)
    logger.info('Validation dataset: samples=%d batches=%d validate_every=%d',
                len(val_dataset), len(val_loader), cfg['validate_every'])
    cfg['data_signature'] = {}
    for key in ('dataset_train_path', 'dataset_val_path'):
        path = Path(cfg[key] if cfg[key].endswith('.pickle') else cfg[key] + '.pickle').resolve()
        cfg['data_signature'][key] = (str(path), path.stat().st_size, path.stat().st_mtime_ns)

    #==========================================================================

    ''' PRECISION/OPTIMIZER/SCALER '''

    dtype = torch.bfloat16
    # Only this stage's adapter is trainable; the style joker model stays frozen.
    optim = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=cfg['learning_rate'])
    # BF16 has FP32's exponent range and does not need gradient scaling.
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))

    ''' LOAD CHECKPOINT '''
    nsteps = NSTEPS_INIT
    start_epoch = 0
    best_val_nll = float('inf')
    checkpoint_path = None
    if RESUME:
        checkpoint_path, _, _ = find_latest_checkpoint(
            checkpoint_dir=str(Path(cfg['ckpt_file_name']).parent), model_name=model_name,
            latest_path=cfg['ckpt_file_name'])
    if checkpoint_path:
        start_epoch, nsteps, best_val_nll = load_checkpoint(model, optim, checkpoint_path, device, scaler)
        print(f"Resuming training from epoch {start_epoch}, step {nsteps}")
        logger.info('Resuming from %s: epoch=%d step=%d', checkpoint_path, start_epoch, nsteps)
    else:
        warm_start_chord(model, cfg['init_from_ckpt'])
        print(f"Warm-started {model_name} from {cfg['init_from_ckpt']}")
        logger.info('Warm-started %s from %s', model_name, cfg['init_from_ckpt'])

    # Training ends where the cosine schedule ends; MAX_STEPS can stop it earlier.
    stop_step = min(cfg['chord_total_steps'], nsteps + max_steps) if max_steps else cfg['chord_total_steps']
    if nsteps >= stop_step:
        # A rerun after this stage finished goes straight to the next stage.
        print(f'{model_name} already finished at step {nsteps}')
        logger.info('Stage already finished: %s step=%d', model_name, nsteps)
        return True

    #==========================================================================

    ''' WANDB '''
    wandb_run = None
    if cfg['use_logs']:
        import wandb
        wandb.login()
        wandb_run = wandb.init(project=project_name, name=model_name, config=cfg)
        wandb_run.define_metric('epoch')
        wandb_run.define_metric('validation/*', step_metric='epoch')
        for mode in modes:
            for metric, summary in (
                    ('nll_true', 'min'),
                    ('nll_gain_vs_free', 'max'),
                    ('nll_gap_shifted', 'max')):
                wandb_run.define_metric(f'validation/{mode}_{metric}', step_metric='epoch', summary=summary)

    ''' TRAINING '''
    val_loss_temp = 0.0
    validation: Dict[str, float] = {}
    ep = start_epoch
    epoch_complete = False

    def checkpoint() -> dict:
        return {'model_state_dict': model.state_dict(), 'optimizer_state_dict': optim.state_dict(),
                'scaler_state_dict': scaler.state_dict(), 'cfg': cfg, 'epoch': ep,
                'epoch_complete': epoch_complete, 'steps': nsteps, 'best_val_nll': best_val_nll,
                'validation': validation, 'data_signature': cfg['data_signature']}

    epochs = count(start_epoch) if cfg['epochs'] is None else range(start_epoch, cfg['epochs'])
    try:
        for ep in epochs:
            print('Epoch #', ep)
            logger.info('Epoch started: epoch=%d step=%d', ep, nsteps)
            trace.mark('epoch_start_fetch_next', ep, resources=True)
            epoch_complete = False
            model.train()
            with tqdm.tqdm(total=len(train_dataset), unit='samp') as bar_train:
                for i, batch in enumerate(train_loader):
                    batch.pop('history_kind')  # Always full history in these presets.
                    trace.mark('batch_received_transfer', ep, i)
                    optim.zero_grad()
                    # The rate follows the step count, so a resumed run continues the same schedule.
                    for group in optim.param_groups:
                        group['lr'] = scheduled_lr(cfg, nsteps)
                    x = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                    if combined:
                        # The joker and arrow spans of step 2, on melody notes (train_style.py).
                        x['joker_mask'], x['arrow_mask'] = make_melody_control_masks(x['melody'])
                    else:
                        # Chords are trained under guided, mixed and all-joker buttons, as in train_style.py.
                        x['joker_mask'] = make_joker_training_mask(
                            x['pitch'].shape[0], x['pitch'].shape[1] - 1, device
                        )
                    trace.mark('forward', ep, i)
                    with torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=device_type == 'cuda'):
                        loss, acc = model(x)
                    trace.mark('backward', ep, i)
                    scaler.scale(loss['loss_total']).backward()
                    trace.mark('logging', ep, i)
                    if (i % cfg['print_stats_every'] == 0) or TESTING:
                        metrics = {name: value.item() for name, value in loss.items()}
                        metrics.update(epoch=ep, batch=i, step=nsteps, train_acc=acc.item(),
                                       grad_scale=scaler.get_scale(), lr=optim.param_groups[0]['lr'])
                        logger.info('Training metrics: %s', json.dumps(metrics, sort_keys=True))
                        if cfg['use_logs']:
                            wandb.log({**{name: value.item() for name, value in loss.items()},
                                       'train_acc': acc.item(), 'lr': metrics['lr']}, step=nsteps)
                    trace.mark('optimizer', ep, i)
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                    scaler.step(optim)
                    scaler.update()
                    nsteps += 1  # Checkpoints count optimizer updates, independently of logging.
                    if i % 25 == 0 or i == len(train_loader) - 1:
                        bar_train.set_description(f'Epoch: {ep} Loss: {float(loss["loss_total"]):.4}')
                    bar_train.update(batch['pitch'].shape[0])

                    if (i % cfg['validate_every'] == 0) or TESTING:
                        trace.mark('validation_fetch', ep, i)
                        try:
                            val_batch = next(val_iter)
                        except StopIteration:
                            val_iter = iter(val_loader)
                            val_batch = next(val_iter)
                        model.eval()
                        trace.mark('validation_forward', ep, i)
                        with torch.no_grad():
                            with torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=device_type == 'cuda'):
                                # No joker_mask in eval mode: guided buttons everywhere.
                                vx = {key: value.to(device, non_blocking=True) for key, value in val_batch.items()}
                                val_loss, val_acc = model(vx)
                                val_loss_temp = val_loss['loss_total'].item()
                            logger.info('Validation metrics: epoch=%d batch=%d step=%d val_loss=%.6f val_acc=%.6f',
                                        ep, i, nsteps, val_loss_temp, val_acc.item())
                            if cfg['use_logs']:
                                wandb.log({'val_loss': val_loss_temp, 'val_acc': val_acc.item()}, step=nsteps)
                        model.train()
                        del val_batch, vx
                        torch.cuda.empty_cache()
                    trace.mark('batch_end', ep, i)
                    trace.mark('fetch_next', ep, i)
                    epoch_complete = i + 1 == len(train_loader)
                    if nsteps >= stop_step:
                        break

            trace.mark('epoch_end', ep, resources=True)
            logger.info('Epoch ended: epoch=%d step=%d', ep, nsteps)
            # Full validation (three passes per window and button mode) runs every few epochs
            # and at the end of training. The best checkpoint has the lowest mean nll_true.
            validated = ep % cfg['chord_validate_every_epochs'] == 0 or nsteps >= stop_step
            improved = False
            if validated:
                validation = validate_style_chords(model, val_loader, device, modes,
                                                   validate_plan if plan else validate_chords)
                val_loss_temp = sum(validation[f'{mode}_nll_true'] for mode in modes) / len(modes)
                improved = val_loss_temp < best_val_nll
                best_val_nll = min(best_val_nll, val_loss_temp)
                logger.info('Chord validation: %s', json.dumps(validation, sort_keys=True))
                print('Chord validation:', validation)
                if cfg['use_logs']:
                    wandb.log({'epoch': ep, **{f'validation/{key}': value for key, value in validation.items()}},
                              step=nsteps)

            trace.mark('checkpoint_save', ep)
            state = checkpoint()
            save_checkpoint(cfg['ckpt_file_name'], state)
            if improved:
                # As train_style.py since 2026-11-30: any lower validation loss, one best file named with its epoch.
                # It keeps the full state, so it could also resume. Until then: <ckpt stem>_best.pth.
                path = save_replacing(state, cfg['model_name'], 'best', ep, nsteps, val_loss_temp)
                logger.info('Best checkpoint saved: path=%s epoch=%d step=%d', path, ep, nsteps)
            # Only the best and the rolling (last) files, as train_style.py. Until 2026-12-01 a named copy was also
            # saved every save_every epochs.
            logger.info('Rolling checkpoint saved: path=%s step=%d', cfg['ckpt_file_name'], nsteps)
            if nsteps >= stop_step:
                break
    except KeyboardInterrupt:
        save_checkpoint(cfg['ckpt_file_name'], checkpoint())
        print(f"Interrupted; saved step {nsteps} to {cfg['ckpt_file_name']}")
        logger.info('Interrupted: saved step=%d', nsteps)
        return False
    finally:
        if wandb_run is not None:
            wandb_run.finish()
    logger.info('Stage finished: %s step=%d', model_name, nsteps)
    return True


if __name__ == '__main__':
    mp.freeze_support()
    main()
