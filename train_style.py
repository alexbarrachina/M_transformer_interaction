#===================================================================================================
# Monster Genie train_style.py Python module
# Training with style cross-attention conditioning + dual conditioning (buttons + harmony)
#
# Pickle format: flat [dtime, dur, pitch, vel, chan] with:
#   - Harmony movements as [0, 0, movement_type, 0, 3] (channel 3)
#   - Piece boundaries as [126, 126, 0, 0, 0]
#
# For each sample we draw TWO non-overlapping windows from the same piece:
#   - target window → pitch + harmony regime/strength (decoder input/target)
#   - style window  → pitch-only sequence (style encoder cross-attention context)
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
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)

import tqdm
import glob
import json
import logging
import math
import re
import hashlib
import random as python_random
from itertools import count
from pathlib import Path

os.environ['USE_FLASH_ATTENTION'] = '1'

from random import Random, randint, random
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from midiUtils import Any_Pickle_File_Reader
from model_loader import load_model
from models import get_model_hparams
from params import *
from x_transformer import *
from timing import TIME_UNIT, HISTORY_SIZE, timing_features, augment_timing
from pitch_reins import reference_pitches

NSTEPS_INIT = 0
RESUME = os.environ.get('RESUME', '1') != '0'

JOKER_GUIDED_FRACTION = 0.25
JOKER_MIXED_FRACTION = 0.50
JOKER_MIN_SPAN = 32
JOKER_MAX_SPAN = 128

# Checkpoints of the models without timing (the timing model keeps its own, checked in test/code_checks/test_timing.py).
# After every epoch the training objective is measured on the same validation windows. One "last" file (full training
# state, to resume) and one "best" file (weights with the lowest validation loss) are kept, both named with their epoch.
# A new best is any lower validation loss: the windows and masks are fixed and the model is in eval mode, so the same
# weights always give the same number. Until 2026-11-30 a new best had to beat the old one by the standard error of its
# own validation loss; that error is mostly how hard the windows are, which both checkpoints share, so during a slow
# decline the saved best lagged many epochs behind the lowest loss. Training stops at the preset's 'epochs', or earlier
# only when asked with STOP_PATIENCE=<epochs>: after that many epochs without a new best. By default it never stops
# early, because the validation loss can rise for a while and fall again (the 20 epochs proposed on 2026-11-16 are now
# opt-in).
VALIDATION_WINDOWS = 256
VALIDATION_SEED = 1729
STOP_PATIENCE_EPOCHS = int(os.environ.get('STOP_PATIENCE', '0'))  # 0: no automatic stop

#==========================================================================

def find_latest_checkpoint(checkpoint_dir: str = './save_models',
                           model_name: str = None) -> tuple[str, int, int]:
    """
    Find the latest checkpoint in the save_models directory.
    
    Returns:
        tuple: (checkpoint_path, epoch, steps) or (None, 0, 0) if no checkpoint found
    """
    if not os.path.exists(checkpoint_dir):
        print(f"Checkpoint directory {checkpoint_dir} does not exist.")
        return None, 0, 0
    
    # Pattern to match checkpoint files: MODEL_NAME_epoch_eps_steps_steps_loss_loss_acc_acc.pth
    file_pattern = f"{model_name}_*.pth" if model_name else "*.pth"
    pattern = os.path.join(checkpoint_dir, file_pattern)
    checkpoint_files = glob.glob(pattern)
    
    if not checkpoint_files:
        print(f"No checkpoint files found in {checkpoint_dir}")
        return None, 0, 0
    
    # Extract epoch and steps from filename
    latest_checkpoint = None
    max_steps = -1
    max_epoch = -1
    
    for checkpoint_file in checkpoint_files:
        filename = os.path.basename(checkpoint_file)
        # Parse filename: MODEL_NAME_epoch_eps_steps_steps_loss_loss_acc_acc.pth
        match = re.search(r'(\d+)_eps_(\d+)_steps', filename)
        if match:
            epoch = int(match.group(1))
            steps = int(match.group(2))
            
            # Choose checkpoint with highest steps (most recent)
            if steps > max_steps or (steps == max_steps and epoch > max_epoch):
                max_steps = steps
                max_epoch = epoch
                latest_checkpoint = checkpoint_file
    
    if latest_checkpoint:
        print(f"Found latest checkpoint: {latest_checkpoint}")
        print(f"Resuming from epoch {max_epoch}, step {max_steps}")
        return latest_checkpoint, max_epoch, max_steps
    else:
        print("No valid checkpoint files found")
        return None, 0, 0

def load_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, 
                   checkpoint_path: str, device: torch.device, scaler=None) -> tuple[int, int]:
    """
    Load model and optimizer state from checkpoint.
    
    Returns:
        tuple: (start_epoch, start_steps, progress), progress being the best validation loss and its epoch, as saved
        in a "last" file ({} for other checkpoints)
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    
    # Load the state dict
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if model.cfg.get('timing_enabled', False):
        # Keep the warmup and learning rates consistent. The stopping limit may
        # change so an older capped checkpoint can continue training.
        for key in ('timing_enabled', 'timing_warmup_steps',
                    'timing_lr', 'timing_decoder_lr'):
            if checkpoint['cfg'].get(key) != model.cfg.get(key):
                raise ValueError(f'Timing resume configuration differs for {key}')
        expected_stage = ('warmup' if checkpoint['steps'] < model.cfg['timing_warmup_steps']
                          else 'adaptation')
        if checkpoint['stage'] != expected_stage:
            raise ValueError('Timing checkpoint stage does not match its step count')
    
    # If checkpoint is just the model state dict (as saved in original code)
    if isinstance(checkpoint, dict) and 'model_state_dict' not in checkpoint:
        # This is just the model state dict
        model.load_state_dict(checkpoint)
        print("Loaded model state dict from checkpoint")
        
        # Extract epoch and steps from filename
        filename = os.path.basename(checkpoint_path)
        match = re.search(r'(\d+)_eps_(\d+)_steps', filename)
        if match:
            start_epoch = int(match.group(1))
            start_steps = int(match.group(2))
        else:
            start_epoch = 0
            start_steps = 0
            
    else:
        # This is a full checkpoint with model, optimizer, etc.
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        start_steps = checkpoint.get('steps', 0)
        print("Loaded full checkpoint with model and optimizer state")
        if model.cfg.get('timing_enabled', False):
            model.timing_base_checkpoint = checkpoint['base_checkpoint']
            # Resume the saved random streams used for augmentation and sampling.
            python_random.setstate(checkpoint['python_rng'])
            torch.set_rng_state(checkpoint['torch_rng'].cpu())
            if torch.cuda.is_available() and checkpoint['cuda_rng'] is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng']])
            if scaler is not None and checkpoint.get('scaler_state_dict') is not None:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            # requires_grad flags are not part of state_dict; restore the stage
            # explicitly so a checkpoint at the boundary resumes in adaptation.
            set_timing_stage(model, optimizer, start_steps)

    progress = {key: checkpoint[key] for key in ('best_val_loss', 'best_epoch') if key in checkpoint}
    return start_epoch, start_steps, progress


def warm_start_timing(model, checkpoint_path):
    """Allow only the new timing weights to be absent in the base checkpoint."""
    state = torch.load(checkpoint_path, map_location='cpu')
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    # strict=False is needed only for the new branch; verify every omitted key
    # so an unrelated architecture mismatch cannot pass unnoticed.
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected = {name for name in model.state_dict() if name.startswith('decoder.timing_mlp.')}
    if set(missing) != expected or unexpected:
        raise ValueError(f'Unsafe timing warm start: missing={missing}, unexpected={unexpected}')
    projection = model.decoder.timing_mlp[-1]
    if projection.weight.count_nonzero() or projection.bias.count_nonzero():
        raise ValueError('Timing projection must be zero at warm start')
    # Record the checkpoint contents as well as its path, which may be reused.
    digest = hashlib.sha256()
    with open(checkpoint_path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    model.timing_base_checkpoint = {
        'path': str(Path(checkpoint_path).resolve()), 'sha256': digest.hexdigest(),
    }


def make_timing_optimizer(model):
    """Select existing modules explicitly; never unfreeze style cross-attention."""
    cfg = model.cfg
    model.requires_grad_(False)
    layers = model.decoder.attn_layers
    # 'a' starts each decoder block. Select self-attention ('a') and feed-forward
    # ('f') entries, including their norms; exclude style cross-attention ('c').
    block_starts = [i for i, kind in enumerate(layers.layer_types) if kind == 'a']
    start = block_starts[max(0, len(block_starts) - 2)]
    modules = [layer for kind, layer in zip(layers.layer_types[start:], layers.layers[start:])
               if kind in ('a', 'f')]
    modules.extend([layers.final_norm, model.decoder.to_logits])
    # Keep both groups in the optimizer from the start. Stage changes only toggle
    # gradients, preserving parameter-group layout and optimizer state on resume.
    optimizer = torch.optim.Adam([
        {'params': model.decoder.timing_mlp.parameters(), 'lr': cfg['timing_lr']},
        {'params': [p for module in modules for p in module.parameters()],
         'lr': cfg['timing_decoder_lr']},
    ])
    set_timing_stage(model, optimizer, 0)
    return optimizer


def set_timing_stage(model, optimizer, step):
    adapting = step >= model.cfg['timing_warmup_steps']
    if adapting and getattr(model, '_timing_stage', None) == 'warmup':
        # Check that warm-up moved the projection away from zero before allowing
        # inherited decoder weights to adapt to timing.
        projection = model.decoder.timing_mlp[-1]
        if not projection.weight.count_nonzero() or not torch.isfinite(projection.weight).all():
            raise RuntimeError('Timing warm-up produced an inactive or nonfinite projection')
    for parameter in optimizer.param_groups[0]['params']:
        parameter.requires_grad_(True)
    for parameter in optimizer.param_groups[1]['params']:
        parameter.requires_grad_(adapting)
    model._timing_stage = 'adaptation' if adapting else 'warmup'
    # Frozen encoders provide stable button and style conditioning, without dropout.
    model.encoder.eval()
    model.style_encoder.eval()


def save_timing_checkpoint(model, optimizer, epoch, step, scaler=None):
    """Save resumable training state; publish it only after the write completes."""
    path = Path(model.cfg['ckpt_file_name'])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    # Save the completed-update count and its corresponding next training stage.
    # The temporary file prevents an interrupted write replacing a good resume.
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'epoch': epoch, 'steps': step,
        'stage': 'warmup' if step < model.cfg['timing_warmup_steps'] else 'adaptation',
        'cfg': dict(model.cfg), 'base_checkpoint': model.timing_base_checkpoint,
        'python_rng': python_random.getstate(), 'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, temporary)
    os.replace(temporary, path)


def save_replacing(state, model_name, kind, epoch, steps, val_loss):
    """Save ./save_models/<model>_<kind>_<epoch>_eps_<steps>_steps_<val_loss>_val_loss.pth and remove the older file
    of that kind (last or best), so that one of each remains. The temporary name keeps the older file intact if the
    write is interrupted."""
    path = Path('./save_models') / f'{model_name}_{kind}_{epoch}_eps_{steps}_steps_{val_loss:.4f}_val_loss.pth'
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)
    for older in path.parent.glob(f'{model_name}_{kind}_*.pth'):
        if older != path:
            older.unlink()
    return path


def fixed_validation_batches(dataset, batch_size):
    """The same validation windows, and Joker masks, at every full validation: drawn once with VALIDATION_SEED.
    The dataset draws from the global random streams, so they are seeded here and restored afterwards."""
    python_state, torch_state = python_random.getstate(), torch.get_rng_state()
    python_random.seed(VALIDATION_SEED)
    torch.default_generator.manual_seed(VALIDATION_SEED)  # CPU only, where the dataset draws
    loader = iter(DataLoader(dataset, batch_size=batch_size, shuffle=False))
    batches = []
    for _ in range(math.ceil(VALIDATION_WINDOWS / batch_size)):
        batch = next(loader)
        if dataset.combined_model:
            # The training mix of buttons, joker and arrows, as for the joker below.
            batch['joker_mask'], batch['arrow_mask'] = make_melody_control_masks(batch['melody'])
        elif dataset.joker_param_model:
            # The training mix of guided and Joker targets, so validation measures the training objective.
            batch['joker_mask'] = make_joker_training_mask(len(batch['pitch']), batch['pitch'].shape[1] - 1, 'cpu')
        batches.append(batch)
    python_random.setstate(python_state)
    torch.set_rng_state(torch_state)
    return batches


@torch.no_grad()
def full_validation(model, batches, device, device_type, dtype):
    """Mean of every loss term (and the accuracy) over the fixed validation batches, and the standard error of the
    mean total loss: spread of the batch means / sqrt(number of batches), the batches being independent windows."""
    model.eval()
    sums = {}
    totals = []
    for batch in batches:
        x = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.amp.autocast(device_type=device_type, dtype=dtype):
            loss, acc = model(x)
        values = {name: value for name, value in loss.items() if torch.is_tensor(value) and value.numel() == 1}
        values['acc'] = acc
        for name, value in values.items():
            sums[name] = sums.get(name, 0.) + value.float()
        totals.append(loss['loss_total'].float())
    model.train()
    means = {name: (value / len(batches)).item() for name, value in sums.items()}
    standard_error = (torch.stack(totals).std() / len(batches) ** 0.5).item()
    return means, standard_error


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


def make_melody_control_masks(melody):
    """Joker and arrow masks [B, T] of the combined model (docs/2026-11-28_Combined_conditioning_training_plan.md,
    step 2) from the melody notes melody [B, T+1] (channel 0). The modes of make_joker_training_mask, counted on the
    melody line instead of on every note: buttons only, one passage of JOKER_MIN_SPAN to JOKER_MAX_SPAN melody notes,
    or the whole melody line. Each passage or whole line is joker or arrows, half each. The other notes keep their
    buttons. The masks align with target pitches (pitch[:, 1:]), not the primer pitch.
    """
    is_melody = melody[:, 1:].bool()
    batch_size, device = len(is_melody), is_melody.device
    melody_index = is_melody.long().cumsum(dim=1) - 1  # place on the melody line (of the last melody note so far)
    melody_count = is_melody.sum(dim=1)

    modes = torch.rand(batch_size, device=device)
    mixed = (modes >= JOKER_GUIDED_FRACTION) & (modes < JOKER_GUIDED_FRACTION + JOKER_MIXED_FRACTION)
    whole = modes >= JOKER_GUIDED_FRACTION + JOKER_MIXED_FRACTION

    lengths = torch.minimum(torch.randint(JOKER_MIN_SPAN, JOKER_MAX_SPAN + 1, (batch_size,), device=device), melody_count)
    starts = (torch.rand(batch_size, device=device) * (melody_count - lengths + 1)).long()
    in_passage = (melody_index >= starts.unsqueeze(1)) & (melody_index < (starts + lengths).unsqueeze(1))
    controlled = is_melody & (whole.unsqueeze(1) | (mixed.unsqueeze(1) & in_passage))

    is_arrow = (torch.rand(batch_size, device=device) < 0.5).unsqueeze(1)
    return controlled & ~is_arrow, controlled & is_arrow


@torch.no_grad()
def encoder_outside_percentage(model, pitch):
    """Percentage of non-padding target encoder values outside [-1, 1]."""
    target_pitch = pitch[:, 1:]
    valid = target_pitch != model.ignore_index
    if getattr(model, 'cfg', {}).get('timing_enabled', False):
        raw_values = model.encoder({'pitch': target_pitch.masked_fill(~valid, 0)}, mask=valid)
    else:
        raw_values = model.encoder({'pitch': target_pitch})
    raw_values = raw_values[valid]
    if raw_values.numel() == 0:
        return None
    return (raw_values.abs() > 1).float().mean().mul(100).item()


def performed_notes(events):
    """Events [N, 5] that are performed notes. The chord pickles also hold chord tones (CHORDS_CHANNEL),
    chord, key and home-key markers (channels above 15) and piece boundaries, which are not music."""
    channel = events[:, 4]
    boundary = (events == events.new_tensor([126, 126, 0, 0, 0])).all(dim=1)
    return ~boundary & (channel < 16) & (channel != HARMONY_CHANNEL) & (channel != CHORDS_CHANNEL)


def local_keys(events):
    """Key in force at every event [N, 5]: pitch class + 12 * mode (1 = minor) of the last KEY_CHANNEL
    marker of its piece, -1 before the first one or in pickles without keys. int8 [N]."""
    is_key = events[:, 4] == KEY_CHANNEL
    boundary = (events == events.new_tensor([126, 126, 0, 0, 0])).all(dim=1)
    positions = torch.arange(len(events))
    last_marker = torch.where(is_key | boundary, positions, 0).cummax(dim=0).values
    keys = events[last_marker, 1] + 12 * events[last_marker, 2]
    return torch.where(is_key[last_marker], keys, -1).to(torch.int8)


#==========================================================================

class StyleMusicSamplerDataset(Dataset):
    """
    Dataset for style-conditioned model.

    For each sample, selects a single piece (bounded by [126,126,0,0,0] events),
    then draws two non-overlapping windows:
      - target window: pitch sequence for encoder/decoder (standard autoregressive)
      - style window:  pitch-only sequence for StyleEncoder cross-attention

    Same transposition is applied to both windows to preserve key consistency.

    With loss_tonic (docs/2026-11-11_Button_loss_repair_plan.md, stage 2) the data are chord pickles: only performed
    notes count, and each target window also gets 'reference_pitch' [T+1], the pitch the encoder should put
    on button tonic_button at every note (-1 when the window has no key). The key is the local key that
    covers most of the window's notes, and the octave follows pitch_reins.reference_pitches.

    The combined model (AE_style_combined, 2026-11-28) also trains on chord pickles, with performed_notes_only instead
    of loss_tonic, and each target window gets 'melody' [T+1], its notes on MELODY_CHANNEL. It is sampled as the joker
    model: the same validation windows, and the source order of notes that start together.
    """
    def __init__(self, data, seq_len, style_seq_len, is_eval=False, cfg=None):
        super().__init__()

        self.data = data
        self.seq_len = seq_len
        self.style_seq_len = style_seq_len
        self.tokens_per_note = 5  # dtime, dur, pitch, vel, chan
        self.cfg = cfg if cfg is not None else {}
        self.is_eval = is_eval
        self.combined_model = self.cfg.get('model_type') == 'AE_style_combined'
        self.joker_param_model = self.cfg.get('model_type') == 'AE_style_jokerParam' or self.combined_model
        self.timing_enabled = self.cfg.get('timing_enabled', False)
        self.deterministic_eval = self.joker_param_model and self.is_eval
        self.tonic_reference = self.cfg.get('loss_tonic', 0) > 0

        # Pre-compute piece boundaries from [126,126,0,0,0] events
        self.piece_ranges = self._find_piece_boundaries()

        # Oversample factor: ~2x to account for harmony events mixed in with notes
        self.target_oversample = self.seq_len * 2
        self.style_oversample = self.style_seq_len * 2
        self.notes_only_windows = self.cfg.get('notes_only_windows', False)
        if self.notes_only_windows:
            # A notes-only pickle (2026-11-29, the hand-segmented giantmidi_sel_segmented) needs no margin, so pieces
            # of seq_len + 1 + style_seq_len notes are long enough.
            self.target_oversample = self.seq_len + 1
            self.style_oversample = self.style_seq_len
        min_events = self.target_oversample + self.style_oversample

        # Keep only pieces with enough events for both windows
        self.valid_pieces = [
            (start, end) for start, end in self.piece_ranges
            if (end - start) >= min_events
        ]

        if len(self.valid_pieces) == 0:
            raise ValueError(
                f"No pieces have enough events ({min_events}) for "
                f"seq_len={seq_len} + style_seq_len={style_seq_len}. "
                f"Total pieces found: {len(self.piece_ranges)}"
            )

        print(f"  Pieces total: {len(self.piece_ranges)}, "
              f"valid (long enough): {len(self.valid_pieces)}")

        # Pre-compute events view (no copy, just reshape)
        num_events = len(self.data) // self.tokens_per_note
        self.all_events = self.data[:num_events * self.tokens_per_note].view(
            num_events, self.tokens_per_note
        ).long()
        if self.notes_only_windows and not all(self._is_note(self.all_events[start:end]).all()
                                               for start, end in self.valid_pieces):
            # Without the margin, a window with other events would hold too few notes and be padded by repetition.
            raise ValueError('notes_only_windows needs a pickle whose pieces hold notes only')
        if self.tonic_reference:
            self.event_keys = local_keys(self.all_events)
            print(f"  Events with a key: {(self.event_keys >= 0).float().mean().item():.1%}")

        # Estimate dataset size: total note-events in valid pieces / seq_len
        self._total_samples = sum(
            (end - start) // (self.seq_len + 1)
            for start, end in self.valid_pieces
        )

    def _find_piece_boundaries(self):
        """
        Detect [126,126,0,0,0] boundary events and return per-piece (start, end)
        ranges in event-index space (each event = 5 tokens).
        """
        num_events = len(self.data) // self.tokens_per_note
        events = self.data[:num_events * self.tokens_per_note].view(
            num_events, self.tokens_per_note
        ).long()

        is_boundary = (
            (events[:, 0] == 126) &
            (events[:, 1] == 126) &
            (events[:, 2] == 0) &
            (events[:, 3] == 0) &
            (events[:, 4] == 0)
        )
        boundary_indices = torch.where(is_boundary)[0].tolist()

        if len(boundary_indices) == 0:
            return [(0, num_events)]

        ranges = []
        for i in range(len(boundary_indices)):
            start = boundary_indices[i] + 1  # skip the boundary event itself
            end = boundary_indices[i + 1] if i + 1 < len(boundary_indices) else num_events
            if end > start:
                ranges.append((start, end))

        return ranges

    def __len__(self):
        return max(1, self._total_samples)

    def __getitem__(self, index):
        # Joker validation must return the same excerpt for a given index.
        rng = Random(index) if self.deterministic_eval else None
        draw_int = rng.randint if rng is not None else randint
        draw_float = rng.random if rng is not None else random

        piece_idx = draw_int(0, len(self.valid_pieces) - 1)
        start_event, end_event = self.valid_pieces[piece_idx]
        piece_events = self.all_events[start_event:end_event]  # [L, 5]
        piece_len = piece_events.shape[0]

        total_needed = self.target_oversample + self.style_oversample
        max_start = piece_len - total_needed
        window_start = draw_int(0, max(0, max_start))

        # Randomly assign order so model doesn't learn positional bias
        if draw_float() < 0.5:
            target_start = window_start
            target_events = piece_events[window_start : window_start + self.target_oversample]
            style_events = piece_events[window_start + self.target_oversample : window_start + total_needed]
        else:
            target_start = window_start + self.style_oversample
            style_events = piece_events[window_start : window_start + self.style_oversample]
            target_events = piece_events[window_start + self.style_oversample : window_start + total_needed]

        # Same transposition for both windows (preserves key relationship)
        transposition = 0 if self.deterministic_eval else draw_int(
            -self.cfg.get('data_augment_transpose_max', 6),
            self.cfg.get('data_augment_transpose_max', 6)
        )

        target_data = self._process_target_window(target_events, transposition)
        if self.tonic_reference:
            first_event = start_event + target_start
            keys = self.event_keys[first_event:first_event + len(target_events)]
            target_data['reference_pitch'] = self._reference_pitch(
                target_data['pitch'], keys[self._is_note(target_events)], transposition)
        if self.timing_enabled:
            target_data.update(self._target_timing(piece_events, target_start))
        style_data = self._process_style_window(style_events, transposition)

        # Merge into a single dict
        target_data.update(style_data)
        return target_data

    def _is_note(self, events):
        """Note events of a window. Presets without loss_tonic keep the old rule: all but harmony events.
        performed_notes_only (2026-11-28) gives chord pickles the performed-note rule without the tonic loss."""
        if self.tonic_reference or self.cfg.get('performed_notes_only', False):
            return performed_notes(events)
        return events[:, 4] != HARMONY_CHANNEL

    def _reference_pitch(self, pitches, note_keys, transposition):
        """Reference pitch [T+1] for the window's pitches [T+1], from the keys of its notes before any repeat."""
        note_keys = note_keys[:len(pitches)].long()
        note_keys = note_keys[note_keys >= 0]
        if len(note_keys) == 0:
            return torch.full_like(pitches, -1)  # no key: no pitch is the reference, so no tonic loss
        key = int(torch.bincount(note_keys, minlength=24).argmax())  # one key per passage, as in performance
        tonic_pc = (key % 12 + transposition) % 12
        return torch.tensor(reference_pitches(pitches.tolist(), tonic_pc, key >= 12,
                                              self.cfg.get('tonic_button', 7)))

    def _target_timing(self, piece_events, start):
        """Include 17 preceding notes so all 16 preceding intervals are known."""
        end = start + self.target_oversample
        positions = torch.where(piece_events[:end, 4] != HARMONY_CHANNEL)[0]
        offset = int((positions < start).sum())
        # One extra preceding note supplies the first of the 16 history intervals.
        begin = max(0, offset - HISTORY_SIZE - 1)
        selected = positions[begin:offset + self.seq_len + 1]
        prefix_len = offset - begin
        features = torch.zeros(self.seq_len + 1, 4)
        valid = torch.zeros(self.seq_len + 1, dtype=torch.bool)
        if len(selected):
            # Non-note events also advance the clock. Sum all event intervals
            # before filtering, so their elapsed time stays in the note spacing.
            origin = int(selected[0])
            onsets = piece_events[origin:int(selected[-1]) + 1, 0].double().cumsum(0)
            onsets = onsets[selected - origin] * TIME_UNIT
            intervals = [None] + torch.diff(onsets).tolist()
            if not self.is_eval:
                # Transform history and target together, then encode causally.
                intervals = augment_timing(intervals, prefix_len)
            encoded, known = timing_features(intervals)
            count = len(selected) - prefix_len
            # Return one row per pitch, including the primer position. The model
            # drops that first row when pairing timing with predicted pitches.
            features[:count] = encoded[prefix_len:]
            valid[:count] = known[prefix_len:]
        if not self.is_eval and random() < 0.25:
            # Disable timing for a whole excerpt to train the live fallback mode.
            valid.zero_()
        return {'timing_features': features, 'timing_mask': valid}

    # ------------------------------------------------------------------ #
    #  Target window: pitch + harmony regime/strength                      #
    #  (replicates train_harm.py MusicSamplerDataset logic)                #
    # ------------------------------------------------------------------ #

    def _process_target_window(self, events, transposition):
        """
        Extract pitch + harmony regime/strength from an event window.
        Returns dict with 'pitch' [T+1], 'harm_regime' [T+1], 'harm_strength' [T+1].
        """
        target_len = self.seq_len + 1

        # --- Vectorized harmony regime + strength (same as train_harm.py) ---
        is_harmony = (events[:, 4] == HARMONY_CHANNEL)
        is_note = self._is_note(events)  # ~is_harmony, unless the data are chord pickles (loss_tonic)
        note_indices = torch.where(is_note)[0]

        if len(note_indices) == 0:
            return self._create_dummy_target()

        harm_cumsum = torch.cumsum(is_harmony.long(), dim=0)
        harm_event_indices = torch.where(is_harmony)[0]
        num_harm = harm_event_indices.shape[0]

        move_lookup = torch.zeros(num_harm + 1, dtype=torch.long)
        if num_harm > 0:
            move_lookup[1:] = torch.clamp(events[harm_event_indices, 2] - 60, min=0, max=7)

        harm_group_notes = harm_cumsum[note_indices]
        harm_regime_notes = move_lookup[harm_group_notes]

        group_changes = torch.cat([
            torch.tensor([True]),
            harm_group_notes[1:] != harm_group_notes[:-1]
        ])
        group_start_indices = torch.where(group_changes)[0]
        note_arange = torch.arange(len(harm_group_notes))
        group_of_note = torch.searchsorted(group_start_indices, note_arange, side='right') - 1
        position_in_group = note_arange - group_start_indices[group_of_note]

        span_lengths = torch.diff(
            group_start_indices, append=torch.tensor([len(harm_group_notes)])
        )
        span_length_per_note = span_lengths[group_of_note]

        harm_strength_notes = 1.0 - position_in_group.float() / span_length_per_note.float()
        unguided = (harm_group_notes == 0)
        harm_strength_notes = harm_strength_notes.masked_fill(unguided, 0.0)

        # --- Filter to note events and truncate/pad to target_len ---
        note_events = events[note_indices]
        note_count = min(len(note_events), target_len)
        if len(note_events) < target_len:
            if self.timing_enabled:
                # Pad instead of repeating notes: repetition would invent onset
                # history inconsistent with the timing rows. PAD_IDX masks loss.
                pad = target_len - len(note_events)
                note_events = torch.cat([note_events, note_events.new_zeros(pad, 5)])
                harm_regime_notes = F.pad(harm_regime_notes, (0, pad))
                harm_strength_notes = F.pad(harm_strength_notes, (0, pad))
            else:
                num_repeats = (target_len // len(note_events)) + 1
                note_events = note_events.repeat(num_repeats, 1)[:target_len]
                harm_regime_notes = harm_regime_notes.repeat(num_repeats)[:target_len]
                harm_strength_notes = harm_strength_notes.repeat(num_repeats)[:target_len]
        else:
            note_events = note_events[:target_len]
            harm_regime_notes = harm_regime_notes[:target_len]
            harm_strength_notes = harm_strength_notes[:target_len]

        pitches = note_events[:, 2]
        dtimes = note_events[:, 0]
        durs = note_events[:, 1]
        harm_regime = harm_regime_notes
        harm_strength = harm_strength_notes

        # Validation has no random augmentation for the joker model. The timing
        # preset instead uses the shared augmentation in _target_timing.
        if not self.deterministic_eval and not self.timing_enabled:
            stretch_factor = random() * self.cfg.get('data_augment_time_stretch_max', 0.05) * 2
            stretch_factor += 1 - self.cfg.get('data_augment_time_stretch_max', 0.05)
            dtimes = (dtimes.float() * stretch_factor).long()
            dtimes = torch.clamp(dtimes, min=0, max=RANGE_DTIME_SHIFT)

            stretch_factor = random() * self.cfg.get('data_augment_time_stretch_max', 0.05) * 2
            stretch_factor += 1 - self.cfg.get('data_augment_time_stretch_max', 0.05)
            durs = (durs.float() * stretch_factor).long()
            durs = torch.clamp(durs, min=0, max=RANGE_DUR_SHIFT)

        # The joker decoder sees pitches only. Keep source chord-note order;
        # preserve the original micro-alterations for other style models.
        if not self.joker_param_model:
            abs_times = torch.cumsum(dtimes, dim=0)
            chord_groups = []
            current_chord = [0]
            for i in range(1, len(abs_times)):
                if abs_times[i] - abs_times[i-1] <= self.cfg.get('data_augment_chord_threshold', 2):
                    current_chord.append(i)
                else:
                    if len(current_chord) > 1:
                        chord_groups.append(current_chord)
                    current_chord = [i]
            if len(current_chord) > 1:
                chord_groups.append(current_chord)
            for chord in chord_groups:
                shifts = torch.randint(-1, 2, (len(chord),))
                abs_times[chord] = abs_times[chord] + shifts

            sorted_indices = torch.argsort(abs_times)
            abs_times = abs_times[sorted_indices]
            pitches = pitches[sorted_indices]
            harm_regime = harm_regime[sorted_indices]
            harm_strength = harm_strength[sorted_indices]

            dtimes = torch.cat([abs_times[0:1], abs_times[1:] - abs_times[:-1]])
            dtimes = torch.clamp(dtimes, min=0, max=RANGE_DTIME_SHIFT)

        # Transposition (shared with style window)
        pitches = torch.clamp(pitches + transposition, min=0, max=VOCAB_SIZE_PITCH - 1)
        if self.timing_enabled:
            pitches[note_count:] = PAD_IDX

        target = {
            'pitch': pitches,
            'harm_regime': harm_regime,
            'harm_strength': harm_strength,
        }
        if self.combined_model:
            # Aligned with pitches: the combined model keeps the source note order (no chord re-sorting above).
            target['melody'] = note_events[:, 4] == MELODY_CHANNEL
        return target

    # ------------------------------------------------------------------ #
    #  Style window: pitch-only (for StyleEncoder)                         #
    # ------------------------------------------------------------------ #

    def _process_style_window(self, events, transposition):
        """
        Extract pitch-only sequence from a style reference window.
        Returns dict with 'style_pitch' [S] and 'style_mask' [S].
        """
        # Filter to note events only (drop harmony events, and chord annotations with loss_tonic)
        is_note = self._is_note(events)
        note_events = events[is_note]

        pitches = note_events[:, 2].clone()

        # Same transposition as target
        pitches = torch.clamp(pitches + transposition, min=0, max=VOCAB_SIZE_PITCH - 1)

        # Truncate or pad to style_seq_len
        if len(pitches) >= self.style_seq_len:
            pitches = pitches[:self.style_seq_len]
            style_mask = torch.ones(self.style_seq_len, dtype=torch.bool)
        else:
            pad_len = self.style_seq_len - len(pitches)
            style_mask = torch.cat([
                torch.ones(len(pitches), dtype=torch.bool),
                torch.zeros(pad_len, dtype=torch.bool)
            ])
            pitches = torch.cat([pitches, torch.zeros(pad_len, dtype=torch.long)])

        return {
            'style_pitch': pitches,
            'style_mask': style_mask,
        }

    # ------------------------------------------------------------------ #
    #  Dummy samples for degenerate cases                                  #
    # ------------------------------------------------------------------ #

    def _create_dummy_target(self):
        target_len = self.seq_len + 1
        print("********** Creating dummy target sample **********")
        target = {
            'pitch': torch.full((target_len,), PAD_IDX if self.timing_enabled else 60, dtype=torch.long),
            'harm_regime': torch.zeros(target_len, dtype=torch.long),
            'harm_strength': torch.zeros(target_len, dtype=torch.float),
        }
        if self.combined_model:
            target['melody'] = torch.zeros(target_len, dtype=torch.bool)
        return target


class MixedStyleDataset(Dataset):
    """Two training datasets in fixed proportions (2026-11-29, the combined model's mixed run): in every batch of
    batch_size windows, the first curated_per_batch come from the curated dataset (hand-segmented melody) and the
    others from the main one (the chord pickles). Training windows are drawn at random whatever the index, so the
    index only chooses the dataset, and the loader must not shuffle. An epoch is one pass over the main windows."""
    def __init__(self, main, curated, batch_size, curated_per_batch):
        super().__init__()
        self.main = main
        self.curated = curated
        self.batch_size = batch_size
        self.curated_per_batch = curated_per_batch
        self.num_batches = math.ceil(len(main) / (batch_size - curated_per_batch))

    def __len__(self):
        return self.num_batches * self.batch_size

    def __getitem__(self, index):
        dataset = self.curated if index % self.batch_size < self.curated_per_batch else self.main
        return dataset[index]


#==========================================================================

def main():
    # Only the parent process opens this log; spawned dataset workers import
    # the module without calling main(). FileHandler flushes after each record.
    log_path = Path(os.environ.get('TRAIN_LOG_FILE', 'train_style.log')).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.Logger('train_style', level=logging.INFO)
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
    device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
    trace = TrainingTrace(torch, device)
    trace.mark('startup', resources=True)
    if trace.enabled:
        print(f'Trace environment: torch={torch.__version__} CUDA={torch.version.cuda} '
              f'cuDNN={torch.backends.cudnn.version()} '
              f'GPU={torch.cuda.get_device_name() if device_type == "cuda" else "CPU"}',
              file=trace.stream, flush=True)

    #==========================================================================

    ''' MODEL & HYPERPARAMETERS '''
    project_name = 'monsterGenie_style'
    # Keep this trainer reusable while making the new joker model the default.
    # Override with MODEL_NAME=... when training another style configuration.
    model_name = os.environ.get('MODEL_NAME', 'AE_style_jokerParam_v2')
    cfg = get_model_hparams(model_name)
    is_timing_model = cfg.get('timing_enabled', False)
    cfg['batch_size'] = int(os.environ.get('BATCH_SIZE', cfg['batch_size']))
    cfg['num_workers'] = int(os.environ.get('NUM_WORKERS', cfg['num_workers']))
    logger.info('Environment: device=%s torch=%s CUDA=%s', device, torch.__version__, torch.version.cuda)
    logger.info('Configuration: %s', json.dumps(cfg, sort_keys=True))
    pin_memory = device_type == 'cuda' and os.environ.get('PIN_MEMORY', '1') != '0'
    persistent_workers = cfg['num_workers'] > 0 and os.environ.get('PERSISTENT_WORKERS', '1') != '0'
    model = load_model(model_name=model_name, cfg=cfg, set_only=True)
    model.to(device)

    #==========================================================================

    ''' DATA '''

    # A list of paths (2026-11-28, the combined model) is read as one file: every pickle starts with a piece boundary.
    train_paths = cfg['dataset_train_path'] if isinstance(cfg['dataset_train_path'], list) else [cfg['dataset_train_path']]
    data_train = torch.cat([torch.Tensor(Any_Pickle_File_Reader(path)) for path in train_paths])

    style_seq_len = cfg.get('style_seq_len', 256)

    print("Building training dataset...")
    train_dataset = StyleMusicSamplerDataset(
        data_train, cfg['seq_len'], style_seq_len, cfg=cfg
    )
    is_mixed = bool(cfg.get('dataset_curated_path'))
    if is_mixed:
        # The combined model's mixed run (2026-11-29): curated windows in every batch. The curated pickle holds notes only.
        print("Building curated dataset...")
        data_curated = torch.Tensor(Any_Pickle_File_Reader(cfg['dataset_curated_path']))
        curated_dataset = StyleMusicSamplerDataset(
            data_curated, cfg['seq_len'], style_seq_len, cfg={**cfg, 'notes_only_windows': True}
        )
        train_dataset = MixedStyleDataset(train_dataset, curated_dataset, cfg['batch_size'], cfg['curated_per_batch'])
        print(f"Curated windows per batch: {cfg['curated_per_batch']} of {cfg['batch_size']}")
    print(f"BATCH_SIZE: {cfg['batch_size']}")
    print(f"NUM_WORKERS: {cfg['num_workers']}")
    print(f"Dataset size: {len(train_dataset)}")
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        num_workers=cfg['num_workers'],
        shuffle=not is_mixed,  # the mixed dataset's index places each window in its batch
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    print(f"Number of batches: {len(train_loader)}")
    logger.info('Training dataset: samples=%d batches=%d batch_size=%d num_workers=%d',
                len(train_dataset), len(train_loader), cfg['batch_size'], cfg['num_workers'])

    eval_data = Any_Pickle_File_Reader(cfg['dataset_val_path'])
    data_eval = torch.Tensor(eval_data)
    print("Building validation dataset...")
    val_dataset = StyleMusicSamplerDataset(
        data_eval, cfg['seq_len'], style_seq_len, is_eval=True, cfg=cfg
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg['batch_size'],
        num_workers=0,
        shuffle=False,
        pin_memory=pin_memory,
    )
    val_iter = iter(val_loader)
    logger.info('Validation dataset: samples=%d batches=%d validate_every=%d',
                len(val_dataset), len(val_loader), cfg['validate_every'])
    if not is_timing_model:
        validation_batches = fixed_validation_batches(val_dataset, cfg['batch_size'])
        logger.info('Fixed validation: batches=%d windows=%d seed=%d', len(validation_batches),
                    sum(len(batch['pitch']) for batch in validation_batches), VALIDATION_SEED)

    #==========================================================================

    ''' PRECISION/OPTIMIZER/SCALER '''

    dtype = torch.bfloat16

    is_combined_model = cfg['model_type'] == 'AE_style_combined'
    is_joker_param_model = cfg['model_type'] == 'AE_style_jokerParam' or is_combined_model
    # The zero-initialised parameters a joker model adds to its base; the combined model (2026-11-28) adds three.
    new_parameter_names = {'decoder.joker_mode'}
    if is_combined_model:
        new_parameter_names |= {'decoder.melody_flag_mode', 'decoder.arrow_mode'}
    if is_timing_model:
        optim = make_timing_optimizer(model)
    elif is_joker_param_model:
        joker_params = []
        inherited_params = []
        for param_name, parameter in model.named_parameters():
            if param_name in new_parameter_names:
                joker_params.append(parameter)
            else:
                inherited_params.append(parameter)
        if len(joker_params) != len(new_parameter_names):
            raise RuntimeError(
                f"{cfg['model_type']} must expose exactly {sorted(new_parameter_names)}; "
                f"found {len(joker_params)} matching parameters"
            )
        optim = torch.optim.Adam([
            {
                'params': inherited_params,
                'lr': cfg['learning_rate'] * cfg.get('base_lr_multiplier', 0.1),
            },
            {
                'params': joker_params,
                'lr': cfg['learning_rate'] * cfg.get('joker_lr_multiplier', 1.0),
            },
        ])
    else:
        optim = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])

    # BF16 has FP32's exponent range and does not need gradient scaling.
    # A scale that keeps growing can overflow otherwise finite gradients.
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))

    ''' LOAD CHECKPOINT '''
    nsteps = 0
    resumed_from_checkpoint = False
    best_val_loss, best_epoch = float('inf'), 0

    def warm_start_from_base():
        init_ckpt = cfg.get('init_from_ckpt', '')
        if not init_ckpt:
            return
        if is_timing_model:
            warm_start_timing(model, init_ckpt)
            print(f'Warm-started timing model from {init_ckpt}')
            logger.info('Warm-started timing model from %s', init_ckpt)
            return
        if not os.path.isfile(init_ckpt):
            # For example the AE_style_tester_v2 file on a machine it was never copied to: train from scratch instead.
            print(f"WARNING: warm-start checkpoint {init_ckpt} not found; training from scratch")
            logger.warning('Warm-start checkpoint %s not found; training from scratch', init_ckpt)
            return
        state = torch.load(init_ckpt, map_location=device)
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        missing, unexpected = model.load_state_dict(state, strict=False)

        if is_joker_param_model:
            # A base checkpoint lacks the new parameters. A combined checkpoint already has them trained, as the
            # start of the curated fine-tune (2026-11-29), so then nothing may be missing.
            expected_missing = new_parameter_names - set(state)
            if set(missing) != expected_missing or unexpected:
                raise RuntimeError(
                    "Unsafe AE_style_v2 warm start: expected only "
                    f"{sorted(expected_missing)} to be missing and no unexpected keys; "
                    f"got missing={missing}, unexpected={unexpected}"
                )
            parameters = dict(model.named_parameters())
            if any(parameters[name].detach().count_nonzero().item() != 0 for name in expected_missing):
                raise RuntimeError(f"{sorted(expected_missing)} must remain exactly zero after warm start")
        print(f"Warm-started from {init_ckpt}: missing={missing}, unexpected={unexpected}")
        logger.info('Warm-started from %s: missing=%s unexpected=%s', init_ckpt, missing, unexpected)

    if RESUME:
        if is_timing_model:
            checkpoint_path = cfg['ckpt_file_name'] if os.path.isfile(cfg['ckpt_file_name']) else None
            # A specific named checkpoint can still be selected in the config.
            # Otherwise prefer saved snapshots over the legacy _latest file.
            if checkpoint_path is None or checkpoint_path.endswith('_latest.pth'):
                named_checkpoint, _, _ = find_latest_checkpoint(
                    checkpoint_dir=str(Path(cfg['ckpt_file_name']).parent), model_name=model_name
                )
                if named_checkpoint is not None:
                    checkpoint_path = named_checkpoint
        else:
            # The last file holds the full training state; runs before it saved only named weight files.
            checkpoint_path, start_epoch, start_steps = find_latest_checkpoint(
                model_name=model_name + '_last'
            )
            if checkpoint_path is None:
                checkpoint_path, start_epoch, start_steps = find_latest_checkpoint(
                    model_name=model_name
                )

        if checkpoint_path:
            start_epoch, start_steps, progress = load_checkpoint(model, optim, checkpoint_path, device, scaler)
            best_val_loss = progress.get('best_val_loss', best_val_loss)
            best_epoch = progress.get('best_epoch', start_epoch)
            print(f"Resuming training from epoch {start_epoch}, step {start_steps}")
            logger.info('Resuming from %s: epoch=%d step=%d', checkpoint_path, start_epoch, start_steps)
            nsteps = start_steps
            resumed_from_checkpoint = True
            # The checkpoint was saved after its epoch finished, so continue with the next one.
            start_epoch += 1
        else:
            start_epoch = 0
            start_steps = 0
            print("No model-specific checkpoint found; applying configured warm start")
            warm_start_from_base()
    else:
        start_epoch = 0
        start_steps = 0
        warm_start_from_base()

    #==========================================================================

    ''' WANDB '''
    # Initialised after loading the checkpoint, so a resumed training can
    # continue the latest wandb run of this model and its charts.
    wandb_run = None
    if cfg['use_logs']:
        import wandb
        wandb.login()
        resume_run_id = None
        if resumed_from_checkpoint:
            api = wandb.Api()
            old_runs = api.runs(f'{api.default_entity}/{project_name}',
                                filters={'display_name': model_name}, order='-created_at')
            if len(old_runs) > 0:
                resume_run_id = old_runs[0].id
                print(f'Continuing wandb run {resume_run_id}')
        wandb_run = wandb.init(project=project_name, name=model_name, config=cfg,
                               id=resume_run_id, resume='allow' if resume_run_id else None,
                               allow_val_change=resume_run_id is not None)


    ''' TRAINING '''

    val_loss_temp = 0.0

    if is_timing_model:
        schedule_message = (f"Timing schedule: {nsteps} optimizer updates completed; "
                            f"warmup={cfg['timing_warmup_steps']} updates. "
                            'Training continues until Ctrl+C. '
                            f"Checkpoints save every {cfg['save_every']} epochs. "
                            f"Validation runs every {cfg['validate_every']} batches.")
        print(schedule_message, flush=True)
        logger.info(schedule_message)
    else:
        early_stop = (f"after {STOP_PATIENCE_EPOCHS} epochs without a new best (STOP_PATIENCE), or "
                      if STOP_PATIENCE_EPOCHS else "")
        schedule_message = (f"Checkpoints: one last and one best file in ./save_models, named with their epoch. "
                            f"Full validation on {sum(len(batch['pitch']) for batch in validation_batches)} fixed "
                            f"windows after every epoch. Training stops {early_stop}at epoch {cfg['epochs']}.")
        print(schedule_message, flush=True)
        logger.info(schedule_message)
    epochs = count(start_epoch) if is_timing_model else range(start_epoch, cfg['epochs'])
    for ep in epochs:
        print('Epoch #', ep)
        logger.info('Epoch started: epoch=%d step=%d', ep, nsteps)
        trace.mark('epoch_start_fetch_next', ep, resources=True)

        joker_only_warmup = (
            is_joker_param_model
            and not resumed_from_checkpoint
            and ep < int(cfg.get('joker_param_warmup_epochs', 0))
        )
        if is_joker_param_model and not is_timing_model:
            for param_name, parameter in model.named_parameters():
                parameter.requires_grad = (
                    param_name in new_parameter_names or not joker_only_warmup
                )
                if is_combined_model and not param_name.startswith('decoder.'):
                    # The button encoder and the style encoder stay frozen (the combined plan's step 1).
                    parameter.requires_grad = False
            if joker_only_warmup:
                print(f"Joker adaptation warmup: training {sorted(new_parameter_names)} only")
            elif ep == int(cfg.get('joker_param_warmup_epochs', 0)):
                print("Joint fine-tuning: inherited decoder parameters unfrozen" if is_combined_model
                      else "Joint fine-tuning: inherited AE_style_v2 parameters unfrozen")

        model.train()
        with tqdm.tqdm(total=len(train_dataset), unit='samp') as bar_train:
            for i, batch in enumerate(train_loader):
                trace.mark('batch_received_transfer', ep, i)
                if is_timing_model:
                    set_timing_stage(model, optim, nsteps)
                optim.zero_grad()

                x = {
                    'pitch': batch['pitch'].to(device, non_blocking=True),
                    'harm_regime': batch['harm_regime'].to(device, non_blocking=True),
                    'harm_strength': batch['harm_strength'].to(device, non_blocking=True),
                    'style_pitch': batch['style_pitch'].to(device, non_blocking=True),
                    'style_mask': batch['style_mask'].to(device, non_blocking=True),
                }
                if is_timing_model:
                    for key in ('timing_features', 'timing_mask'):
                        x[key] = batch[key].to(device, non_blocking=True)
                if 'reference_pitch' in batch:
                    x['reference_pitch'] = batch['reference_pitch'].to(device, non_blocking=True)
                if is_combined_model:
                    x['melody'] = batch['melody'].to(device, non_blocking=True)
                    x['joker_mask'], x['arrow_mask'] = make_melody_control_masks(x['melody'])
                elif is_joker_param_model:
                    x['joker_mask'] = make_joker_training_mask(
                        x['pitch'].shape[0], x['pitch'].shape[1] - 1, device
                    )

                trace.mark('forward', ep, i)
                with torch.amp.autocast(device_type=device_type, dtype=dtype):
                    loss, acc = model(x)
                # Timing learns to predict pitch only; keep the existing guided
                # and Joker sampling without adding auxiliary training losses.
                objective = loss['loss_recons'] if is_timing_model else loss['loss_total']
                trace.mark('backward', ep, i)
                scaler.scale(objective).backward()
                trace.mark('logging', ep, i)

                if (i % cfg['print_stats_every'] == 0) or TESTING:
                    metrics = {name: value.item() for name, value in loss.items()
                               if torch.is_tensor(value) and value.numel() == 1}
                    metrics.update(epoch=ep, batch=i, step=nsteps, train_acc=acc.item(),
                                   grad_scale=scaler.get_scale())
                    if is_timing_model:
                        metrics['timing_stage'] = model._timing_stage
                    logger.info('Training metrics: %s', json.dumps(metrics, sort_keys=True))
                    if cfg['use_logs']:
                        wandb.log({"loss_total": loss['loss_total'].item()}, step=nsteps)
                        wandb.log({"train_acc": acc.item()}, step=nsteps)
                        if is_timing_model:
                            wandb.log({'train_objective': objective.item()}, step=nsteps)
                        if cfg.get('loss_recons', 0) > 0 and 'loss_recons' in loss:
                            wandb.log({"loss_recons": cfg['loss_recons'] * loss['loss_recons'].item()}, step=nsteps)
                        if cfg.get('loss_margin', 0) > 0 and 'loss_margin' in loss:
                            wandb.log({"loss_margin": cfg['loss_margin'] * loss['loss_margin'].item()}, step=nsteps)
                        if cfg.get('loss_deviate', 0) > 0 and 'loss_deviate' in loss:
                            wandb.log({"loss_deviate": cfg['loss_deviate'] * loss['loss_deviate'].item()}, step=nsteps)
                        if cfg.get('loss_contour', 0) > 0 and 'loss_contour' in loss:
                            wandb.log({"loss_contour_all": cfg['loss_contour'] * loss['loss_contour'].item()}, step=nsteps)
                        if cfg.get('loss_contour_perc', 0) > 0 and 'loss_contour_perc' in loss:
                            wandb.log({"loss_contour_perc": cfg['loss_contour'] * cfg['loss_contour_perc'] * loss['loss_contour_perc'].item()}, step=nsteps)
                        if cfg.get('loss_multi_step_perc', 0) > 0 and 'loss_multi_step_perc' in loss:
                            wandb.log({"loss_multi_step": cfg['loss_contour'] * cfg['loss_multi_step_perc'] * loss['loss_multi_step_perc'].item()}, step=nsteps)
                        if cfg.get('loss_direction_perc', 0) > 0 and 'loss_direction_perc' in loss:
                            wandb.log({"loss_direction": cfg['loss_contour'] * cfg['loss_direction_perc'] * loss['loss_direction_perc'].item()}, step=nsteps)
                        if cfg.get('loss_range', 0) > 0 and 'loss_range' in loss:
                            wandb.log({"loss_range": cfg['loss_range'] * loss['loss_range'].item()}, step=nsteps)
                        if cfg.get('loss_tonic', 0) > 0 and 'loss_tonic' in loss:
                            wandb.log({"loss_tonic": cfg['loss_tonic'] * loss['loss_tonic'].item(),
                                       "tonic_on_button": loss['tonic_on_button'].item(),
                                       "tonic_share_of_button": loss['tonic_share_of_button'].item()}, step=nsteps)
                        if cfg.get('loss_interval_perc', 0) > 0 and 'loss_interval_perc' in loss:
                            wandb.log({"loss_interval": cfg['loss_contour'] * cfg['loss_interval_perc'] * loss['loss_interval_perc'].item()}, step=nsteps)
                        if cfg.get('loss_shape_perc', 0) > 0 and 'loss_shape_perc' in loss:
                            wandb.log({"loss_shape": cfg['loss_contour'] * cfg['loss_shape_perc'] * loss['loss_shape_perc'].item()}, step=nsteps)
                        if cfg.get('loss_button_held', 0) > 0 and 'loss_button_held' in loss:
                            wandb.log({"loss_button_held": cfg['loss_button_held'] * loss['loss_button_held'].item()}, step=nsteps)
                        if cfg.get('loss_norm_pos', 0) > 0 and 'loss_norm_pos' in loss:
                            wandb.log({"loss_norm_pos": cfg['loss_norm_pos'] * loss['loss_norm_pos'].item()}, step=nsteps)
                        if cfg.get('loss_order', 0) > 0 and 'loss_order' in loss:
                            wandb.log({"loss_order": cfg['loss_order'] * loss['loss_order'].item()}, step=nsteps)
                        for metric_name in (
                            'loss_recons_guided', 'loss_recons_joker',
                            'acc_guided', 'acc_joker', 'joker_fraction', 'timing_contribution_ratio'
                        ):
                            if metric_name in loss:
                                wandb.log({metric_name: loss[metric_name].item()}, step=nsteps)
                        if is_joker_param_model:
                            with torch.amp.autocast(device_type=device_type, dtype=dtype):
                                train_outside_pct = encoder_outside_percentage(
                                    model, x['pitch']
                                )
                            if train_outside_pct is not None:
                                wandb.log({
                                    'train_encoder_outside_pct': train_outside_pct
                                }, step=nsteps)

                        if not is_timing_model:
                            nsteps += 1
                    if is_timing_model:
                        print(f"Timing {model._timing_stage}: step={nsteps} "
                              f"loss={objective.item():.4f} "
                              f"contribution={loss['timing_contribution_ratio'].item():.4f}")

                trace.mark('optimizer', ep, i)
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'],
                                               error_if_nonfinite=is_timing_model)
                scaler.step(optim)
                scaler.update()
                if is_timing_model:
                    # Unlike the legacy logging counter, timing's schedule and
                    # checkpoint step advance after every optimizer update.
                    nsteps += 1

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
                        with torch.amp.autocast(device_type=device_type, dtype=dtype):
                            vx = {
                                'pitch': val_batch['pitch'].to(device, non_blocking=True),
                                'harm_regime': val_batch['harm_regime'].to(device, non_blocking=True),
                                'harm_strength': val_batch['harm_strength'].to(device, non_blocking=True),
                                'style_pitch': val_batch['style_pitch'].to(device, non_blocking=True),
                                'style_mask': val_batch['style_mask'].to(device, non_blocking=True),
                            }
                            if is_timing_model:
                                for key in ('timing_features', 'timing_mask'):
                                    vx[key] = val_batch[key].to(device, non_blocking=True)
                            if 'reference_pitch' in val_batch:
                                vx['reference_pitch'] = val_batch['reference_pitch'].to(device, non_blocking=True)
                            if 'melody' in val_batch:
                                # The combined model: buttons on every note here; the joker pass below puts the
                                # joker on every melody note.
                                vx['melody'] = val_batch['melody'].to(device, non_blocking=True)
                            val_loss, val_acc = model(vx)
                            val_loss_temp = val_loss['loss_total'].item()
                            logger.info('Validation metrics: epoch=%d batch=%d step=%d val_loss=%.6f val_acc=%.6f',
                                        ep, i, nsteps, val_loss_temp, val_acc.item())

                            val_joker_loss = None
                            val_joker_acc = None
                            if is_joker_param_model:
                                vx_joker = dict(vx)
                                vx_joker['joker_mask'] = torch.ones_like(
                                    vx['pitch'][:, 1:], dtype=torch.bool
                                )
                                val_joker_loss, val_joker_acc = model(vx_joker)
                                val_outside_pct = (
                                    encoder_outside_percentage(model, vx['pitch'])
                                    if cfg['use_logs'] else None
                                )

                        if cfg['use_logs']:
                            wandb.log({"val_loss": val_loss['loss_total'].item()}, step=nsteps)
                            wandb.log({"val_acc": val_acc.item()}, step=nsteps)
                            if 'tonic_on_button' in val_loss:
                                wandb.log({"val_tonic_on_button": val_loss['tonic_on_button'].item(),
                                           "val_tonic_share_of_button": val_loss['tonic_share_of_button'].item()}, step=nsteps)
                            if val_joker_loss is not None:
                                wandb.log({
                                    "val_joker_loss": val_joker_loss['loss_recons_joker'].item(),
                                    "val_joker_acc": val_joker_loss['acc_joker'].item(),
                                    "val_guided_loss": val_loss['loss_recons'].item(),
                                    "val_guided_acc": val_acc.item(),
                                }, step=nsteps)
                                if val_outside_pct is not None:
                                    wandb.log({
                                        'val_encoder_outside_pct': val_outside_pct
                                    }, step=nsteps)
                    model.train()
                    if is_timing_model:
                        set_timing_stage(model, optim, nsteps)
                    del val_batch, vx
                    torch.cuda.empty_cache()
                trace.mark('batch_end', ep, i)
                trace.mark('fetch_next', ep, i)

        trace.mark('epoch_end', ep, resources=True)
        logger.info('Epoch ended: epoch=%d step=%d', ep, nsteps)
        if is_timing_model and ep % cfg['save_every'] == 0:
            trace.mark('checkpoint_save', ep)
            checkpoint_dir = str(Path(cfg['ckpt_file_name']).parent)
            fname = (
                checkpoint_dir + '/' + cfg['model_name'] + '_' +
                str(ep) + '_eps_' +
                str(nsteps) + '_steps_' +
                str(round(float(loss['loss_total'].item()), 4)) + '_loss_' + str(round(float(val_loss_temp), 4)) + '_val_loss_' +
                str(round(float(acc.item()), 4)) + '_acc.pth'
            )
            cfg['ckpt_file_name'] = fname
            save_timing_checkpoint(model, optim, ep, nsteps, scaler)
            logger.info('Checkpoint saved: path=%s epoch=%d step=%d', fname, ep, nsteps)
        elif not is_timing_model:
            # Until 2026-11-16 a named weight file was saved every save_every epochs; see VALIDATION_WINDOWS.
            trace.mark('full_validation', ep)
            validation, standard_error = full_validation(model, validation_batches, device, device_type, dtype)
            val_score = validation['loss_total']
            logger.info('Full validation: epoch=%d step=%d standard_error=%.6f %s',
                        ep, nsteps, standard_error, json.dumps(validation, sort_keys=True))
            if cfg['use_logs']:
                wandb.log({f'full_val_{name}': value for name, value in validation.items()}, step=nsteps)
            if not math.isfinite(val_score):
                # Stop before saving, so the last and best files keep the weights from before the failure.
                print(f'Stopping: validation loss is {val_score} at epoch {ep}')
                logger.error('Stopping: validation loss is %s at epoch %d', val_score, ep)
                break
            trace.mark('checkpoint_save', ep)
            if val_score < best_val_loss:
                best_val_loss, best_epoch = val_score, ep
                path = save_replacing(model.state_dict(), model_name, 'best', ep, nsteps, val_score)
                logger.info('Best checkpoint saved: path=%s epoch=%d step=%d', path, ep, nsteps)
            if joker_only_warmup and ep + 1 == int(cfg.get('joker_param_warmup_epochs', 0)):
                # Kept for comparison: the model before its inherited parameters are unfrozen.
                path = f'./save_models/{model_name}_{ep}_eps_{nsteps}_steps_{val_score:.4f}_val_loss.pth'
                torch.save(model.state_dict(), path)
                logger.info('Checkpoint saved: path=%s epoch=%d step=%d', path, ep, nsteps)
            path = save_replacing({
                'model_state_dict': model.state_dict(), 'optimizer_state_dict': optim.state_dict(),
                'epoch': ep, 'steps': nsteps, 'best_val_loss': best_val_loss, 'best_epoch': best_epoch,
            }, model_name, 'last', ep, nsteps, val_score)
            logger.info('Last checkpoint saved: path=%s epoch=%d step=%d', path, ep, nsteps)
            print(f'Epoch {ep}: validation loss {val_score:.4f} (standard error {standard_error:.4f}), '
                  f'best {best_val_loss:.4f} at epoch {best_epoch}')
            if STOP_PATIENCE_EPOCHS and ep - best_epoch >= STOP_PATIENCE_EPOCHS:
                print(f'Stopping: no new best for {STOP_PATIENCE_EPOCHS} epochs (best at epoch {best_epoch})')
                logger.info('Stopping: no new best since epoch %d', best_epoch)
                break

    logger.info('Training finished: step=%d', nsteps)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == '__main__':
    mp.freeze_support()
    main()
