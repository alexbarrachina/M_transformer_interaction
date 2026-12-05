#===================================================================================================
# Monster Genie  X Trasformer Module Python module
# Partial x-transformers code With useful modifications
# 
# Copyright 2025 Alex Barrachina
#
# Based on Project Los Angeles / Tegridy Code 2025
# https://github.com/asigalov61/monsterpianotransformer
# 
# Original source code courtesy of lucidrains
# https://github.com/lucidrains/x-transformers
#
# Original source code retrieved on 10/10/2023# Licensed under the Apache License, Version 2.0 (the "License");
#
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


#===================================================================================================================

# Critical dependencies
#
# !pip install torch
# !pip install einops

#===================================================================================================================

from functools import partial
from typing import Optional, Tuple, Callable, Dict, List, Any

import os
os.environ['USE_FLASH_ATTENTION'] = '1'

import torch
from torch import nn, einsum, Tensor
import torch.nn.functional as F
from torch.nn import Module

# Flash attention
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.backends.cuda.enable_flash_sdp(True)

from collections import namedtuple
from functools import wraps
from dataclasses import dataclass

from einops import rearrange, repeat,  pack, unpack
from math import ceil, log

from params import *
from loss_funcs import *

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def cast_tuple(t, length = 1):
    return t if isinstance(t, tuple) else (t,) * length

# nucleus

def top_p(logits, thres = 0.9):
    sorted_logits, sorted_indices = torch.sort(logits, descending = True)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim = -1), dim = -1)

    sorted_indices_to_remove = cum_probs > thres
    sorted_indices_to_remove = F.pad(sorted_indices_to_remove, (1, -1), value = False)

    sorted_logits[sorted_indices_to_remove] = float('-inf')
    return sorted_logits.scatter(1, sorted_indices, sorted_logits)

# topk

def top_k(logits, frac_num_tokens = 0.1, k = None):
    num_tokens = logits.shape[-1]

    k = default(k, ceil(frac_num_tokens * num_tokens))
    k = min(k, num_tokens)

    val, ind = torch.topk(logits, k)
    probs = torch.full_like(logits, float('-inf'))
    probs.scatter_(1, ind, val)
    return probs


# constants

EfficientAttentionConfig = namedtuple('EfficientAttentionConfig', ['enable_flash', 'enable_math', 'enable_mem_efficient'])

@dataclass
class Intermediates:
    qk_similarities: Optional[Tensor] = None
    pre_softmax_attn: Optional[Tensor] = None
    post_softmax_attn: Optional[Tensor] = None
    cached_kv: Optional[Tuple[Tensor, Tensor]] = None

    def to_tuple(self):
        return (self.qk_similarities, self.pre_softmax_attn, self.post_softmax_attn)


# functions for creating causal mask
# need a special one for onnx cpu (no support for .triu)

def create_causal_mask(i, j, device):
    return torch.ones((i, j), device = device, dtype = torch.bool).triu(j - i + 1)

def onnx_create_causal_mask(i, j, device):
    r = torch.arange(i, device = device)
    causal_mask = rearrange(r, 'i -> i 1') < rearrange(r, 'j -> 1 j')
    causal_mask = F.pad(causal_mask, (j - i, 0), value = False)
    return causal_mask

# main class

class Attend(nn.Module):
    def __init__(
        self,
        *,
        dropout = 0.,
        heads = None,
        causal = False,
        scale = None,
        qk_norm = False,
        flash = False,
        onnxable = False
        ):
        
        super().__init__()
        self.scale = scale
        self.qk_norm = qk_norm

        self.causal = causal
        self.create_causal_mask = onnx_create_causal_mask if onnxable else create_causal_mask

        self.attn_fn = partial(F.softmax, dtype = torch.float32)# if not qk_norm else F.softmax

        self.dropout = dropout # 0.0 dropout rate
        self.attn_dropout = nn.Dropout(dropout)

        # flash attention

        self.flash = flash # True

        # determine efficient attention configs for cuda and cpu

        self.cpu_config = EfficientAttentionConfig(True, True, True)
        self.cuda_config = None

        if not torch.cuda.is_available() or not flash:
            return

        device_properties = torch.cuda.get_device_properties(torch.device('cuda'))

        major, minor = device_properties.major, device_properties.minor

        if (major, minor) == (8, 0):
            # ('A100 GPU detected, using flash attention if input tensor is on cuda')
            self.cuda_config = EfficientAttentionConfig(True, False, False)
        elif (major, minor) == (9, 0):
            # ('H100 GPU detected, using flash attention')
            self.cuda_config = EfficientAttentionConfig(True, False, False)
        else:
            # ('Non-A100 GPU detected, using math or mem efficient attention if input tensor is on cuda')
            self.cuda_config = EfficientAttentionConfig(False, True, True)

    def flash_attn(
        self,
        q, k, v,
        mask = None,
        attn_bias = None
        ):

        batch, heads, q_len, _, k_len, is_cuda, device = *q.shape, k.shape[-2], q.is_cuda, q.device

        # Recommended for multi-query single-key-value attention by Tri Dao
        # kv shape torch.Size([1, 512, 64]) -> torch.Size([1, 8, 512, 64])

        if k.ndim == 3:
            k = rearrange(k, 'b ... -> b 1 ...').expand_as(q)

        if v.ndim == 3:
            v = rearrange(v, 'b ... -> b 1 ...').expand_as(q)

        # handle scale - by default they scale by dim_head ** -0.5, but need to take care if using cosine sim attention

        # Check if mask exists and expand to compatible shape
        # The mask is B L, so it would have to be expanded to B H N L

        causal = self.causal

        # in the case of kv caching with one token (q_len == 1), just turn off causal masking
        # in speculative decoding, this may go up to 5-6, so right aligned causal mask will be needed there

        if q_len == 1 and causal:
            causal = False

        # expand key padding mask

        if exists(mask):
            assert mask.ndim == 4
            mask = mask.expand(batch, heads, q_len, k_len)

        # handle kv cache - this should be bypassable in updated flash attention 2

        if k_len > q_len and causal:
            causal_mask = self.create_causal_mask(q_len, k_len, device = device)
            if not exists(mask):
                mask = ~causal_mask
            else:
                mask = mask & ~causal_mask
            causal = False

        # manually handle causal mask, if another mask was given

        row_is_entirely_masked = None

        if exists(mask) and causal:
            causal_mask = self.create_causal_mask(q_len, k_len, device = device)
            mask = mask & ~causal_mask

            # protect against an entire row being masked out

            row_is_entirely_masked = ~mask.any(dim = -1)
            mask[..., 0] = mask[..., 0] | row_is_entirely_masked

            causal = False

        # handle alibi positional bias
        # convert from bool to float

        if exists(attn_bias):
            attn_bias = rearrange(attn_bias, 'h i j -> 1 h i j').expand(batch, heads, -1, -1)

            # if mask given, the mask would already contain the causal mask from above logic
            # otherwise, if no mask given but still causal, mask out alibi positional bias to a large negative number

            mask_value = -torch.finfo(q.dtype).max

            if exists(mask):
                attn_bias = attn_bias.masked_fill(~mask, mask_value // 2)
            elif causal:
                causal_mask = self.create_causal_mask(q_len, k_len, device = device)
                attn_bias = attn_bias.masked_fill(causal_mask, mask_value // 2)
                causal = False

            # scaled_dot_product_attention handles attn_mask either as bool or additive bias
            # make it an additive bias here

            mask = attn_bias

        # Check if there is a compatible device for flash attention

        config = self.cuda_config if is_cuda else self.cpu_config

        # pytorch 2.0 flash attn: q, k, v, mask, dropout, causal, softmax_scale
        
        # Legacy code...
        # with torch.backends.cuda.sdp_kernel(enable_math=True, enable_mem_efficient=True):
        # with sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):

        # PyTorch 2.3-2.4 SDPA backend code...
        backends = [SDPBackend.MATH] if os.environ.get('SDPA_MATH_ONLY', '0') == '1' else [
            SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
        ]
        with sdpa_kernel(backends):
        # with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):

        # New PyTorch 2.5 SDPA backend code:
        # with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask = mask,
                dropout_p = self.dropout if self.training else 0., 
                is_causal = causal
            )

        # for a row that is entirely masked out, should zero out the output of that row token

        if exists(row_is_entirely_masked):
            out = out.masked_fill(row_is_entirely_masked[..., None], 0.)

        return out, Intermediates()

    def forward(
        self,
        q, k, v,
        mask = None,
        attn_bias = None,
        prev_attn = None 
        ):
        
        """
        einstein notation
        b - batch
        h - heads
        n, i, j - sequence length (base sequence length, source, target)
        d - feature dimension
        """

        n, heads, kv_heads, device = q.shape[-2], q.shape[1], k.shape[1], q.device

        scale = default(self.scale, q.shape[-1] ** -0.5)

        causal = self.causal

        # handle kv cached decoding

        if n == 1 and causal:
            causal = False

        # handle grouped multi-query attention

        if kv_heads == 1:
            k, v = map(lambda t: rearrange(t, 'b 1 n d -> b n d'), (k, v))
        elif kv_heads < heads:
            k, v = map(lambda t: repeat(t, 'b kvh n d -> b (r kvh) n d', r = heads // kv_heads), (k, v))

        if self.flash:
            assert not exists(prev_attn), 'residual attention not compatible with flash attention'
            return self.flash_attn(q, k, v, mask = mask, attn_bias = attn_bias)

        kv_einsum_eq = 'b j d' if k.ndim == 3 else 'b h j d'

        dots = einsum(f'b h i d, {kv_einsum_eq} -> b h i j', q, k) * scale

        if exists(prev_attn):
            dots = dots + prev_attn

        qk_similarities = dots.clone()

        if exists(attn_bias):
            dots = dots + attn_bias

        i, j, dtype = *dots.shape[-2:], dots.dtype

        mask_value = -torch.finfo(dots.dtype).max

        if exists(mask):
            dots = dots.masked_fill(~mask, mask_value)

        if causal:
            causal_mask = self.create_causal_mask(i, j, device = device)
            dots = dots.masked_fill(causal_mask, mask_value)

        pre_softmax_attn = dots.clone()

        attn = self.attn_fn(dots, dim = -1)
        attn = attn.type(dtype)

        post_softmax_attn = attn.clone()

        attn = self.attn_dropout(attn)

        out = einsum(f'b h i j, {kv_einsum_eq} -> b h i d', attn, v)

        intermediates = Intermediates(
            qk_similarities = qk_similarities,
            pre_softmax_attn = pre_softmax_attn,
            post_softmax_attn = post_softmax_attn
        )

        return out, intermediates

#===================================================================================================================


import math
from random import random

import torch
from torch import nn, einsum, Tensor
import torch.nn.functional as F

from functools import partial, wraps
from inspect import isfunction
from collections import namedtuple
from dataclasses import dataclass
from typing import List, Callable, Optional

from einops import rearrange, repeat, reduce, pack, unpack
from einops.layers.torch import Rearrange

# constants

DEFAULT_DIM_HEAD = 64

@dataclass
class LayerIntermediates:
    hiddens: Optional[List[Tensor]] = None
    attn_intermediates: Optional[List[Intermediates]] = None
    layer_hiddens: Optional[List[Tensor]] = None
    attn_z_loss: Optional[Tensor] = None
    mems: Optional[Tensor] = None

# helpers

def exists(val):
    return val is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

def divisible_by(num, den):
    return (num % den) == 0

def maybe(fn):
    @wraps(fn)
    def inner(x, *args, **kwargs):
        if not exists(x):
            return x
        return fn(x, *args, **kwargs)
    return inner

class not_equals():
    def __init__(self, val):
        self.val = val
    def __call__(self, x, *args, **kwargs):
        return x != self.val

class equals():
    def __init__(self, val):
        self.val = val
    def __call__(self, x, *args, **kwargs):
        return x == self.val

def Sequential(*modules):
    return nn.Sequential(*filter(exists, modules))

# tensor helpers

def max_neg_value(tensor):
    return -torch.finfo(tensor.dtype).max

def l2norm(t, groups = 1):
    t = rearrange(t, '... (g d) -> ... g d', g = groups)
    t = F.normalize(t, p = 2, dim = -1)
    return rearrange(t, '... g d -> ... (g d)')

def pad_at_dim(t, pad, dim = -1, value = 0.):
    dims_from_right = (- dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = ((0, 0) * dims_from_right)
    return F.pad(t, (*zeros, *pad), value = value)

def or_reduce(masks):
    head, *body = masks
    for rest in body:
        head = head | rest
    return head

# auxiliary loss helpers

def calc_z_loss(
    pre_softmax_attns: List[Tensor],
    mask = None,
    weight = 1.
):
    # the same loss applied to the mixture of experts router logits in https://arxiv.org/abs/2202.08906
    # in the paper, in a tiny footnote, they mention using it on attention logits with stabilizing effects
    # also used in PaLM as one of the measures

    lse = 0.

    for attn in pre_softmax_attns:
        lse = lse + attn.logsumexp(dim = -1)

    loss = torch.square(lse)
    loss = reduce(loss, 'b h n -> b n', 'sum')

    if not exists(mask):
        return loss.mean() * weight

    loss = loss[mask].sum() / mask.sum().clamp(min = 1e-5)
    return loss * weight

# init helpers

def init_zero_(layer):
    nn.init.constant_(layer.weight, 0.)
    if exists(layer.bias):
        nn.init.constant_(layer.bias, 0.)

# keyword argument helpers

def pick_and_pop(keys, d):
    values = list(map(lambda key: d.pop(key), keys))
    return dict(zip(keys, values))

def group_dict_by_key(cond, d):
    return_val = [dict(),dict()]
    for key in d.keys():
        match = bool(cond(key))
        ind = int(not match)
        return_val[ind][key] = d[key]
    return (*return_val,)

def string_begins_with(prefix, str):
    return str.startswith(prefix)

def group_by_key_prefix(prefix, d):
    return group_dict_by_key(partial(string_begins_with, prefix), d)

def groupby_prefix_and_trim(prefix, d):
    kwargs_with_prefix, kwargs = group_dict_by_key(partial(string_begins_with, prefix), d)
    kwargs_without_prefix = dict(map(lambda x: (x[0][len(prefix):], x[1]), tuple(kwargs_with_prefix.items())))
    return kwargs_without_prefix, kwargs

# structured dropout, more effective than traditional attention dropouts

def dropout_seq(seq, mask, dropout):
    b, n, *_, device = *seq.shape, seq.device
    logits = torch.randn(b, n, device = device)

    if exists(mask):
        mask_value = max_neg_value(logits)
        logits = logits.masked_fill(~mask, mask_value)

    keep_prob = 1. - dropout
    num_keep = max(1,  int(keep_prob * n))
    keep_indices = logits.topk(num_keep, dim = 1).indices

    batch_indices = torch.arange(b, device = device)
    batch_indices = rearrange(batch_indices, 'b -> b 1')

    seq = seq[batch_indices, keep_indices]

    if exists(mask):
        seq_counts = mask.sum(dim = -1)
        seq_keep_counts = torch.ceil(seq_counts * keep_prob).int()
        keep_mask = torch.arange(num_keep, device = device) < rearrange(seq_keep_counts, 'b -> b 1')

        mask = mask[batch_indices, keep_indices] & keep_mask

    return seq, mask

# activations

class ReluSquared(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 2


# positional embeddings

class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        use_xpos = False,
        scale_base = 512,
        interpolation_factor = 1.,
        base = 10000,
        base_rescale_factor = 1.
    ):
        super().__init__()
        # proposed by reddit user bloc97, to rescale rotary embeddings to longer sequence length without fine-tuning
        # has some connection to NTK literature
        # https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/
        base *= base_rescale_factor ** (dim / (dim - 2))

        inv_freq = 1. / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

        assert interpolation_factor >= 1.
        self.interpolation_factor = interpolation_factor

        if not use_xpos:
            self.register_buffer('scale', None)
            return
        
        scale = (torch.arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)

        self.scale_base = scale_base
        self.register_buffer('scale', scale)

    def forward(self, seq_len):
        device = self.inv_freq.device
        t = torch.arange(seq_len, device = device).type_as(self.inv_freq)

        t = t / self.interpolation_factor

        freqs = torch.einsum('i , j -> i j', t, self.inv_freq)
        freqs = torch.cat((freqs, freqs), dim = -1)

        if not exists(self.scale):
            return freqs, 1.

        power = (torch.arange(seq_len, device = device) - (seq_len // 2)) / self.scale_base
        scale = self.scale ** rearrange(power, 'n -> n 1')
        scale = torch.cat((scale, scale), dim = -1)

        return freqs, scale


def rotate_half(x):
    x = rearrange(x, '... (j d) -> ... j d', j = 2)
    x1, x2 = x.unbind(dim = -2)
    return torch.cat((-x2, x1), dim = -1)

def apply_rotary_pos_emb(t, freqs, scale = 1):
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    freqs = freqs[-seq_len:, :]

    if t.ndim == 4 and freqs.ndim == 3:
        freqs = rearrange(freqs, 'b n d -> b 1 n d')

    # partial rotary embeddings, Wang et al. GPT-J
    t, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]
    t = (t * freqs.cos() * scale) + (rotate_half(t) * freqs.sin() * scale)
    return torch.cat((t, t_unrotated), dim = -1)

# norms

class Scale(nn.Module):
    def __init__(self, value, fn):
        super().__init__()
        self.value = value
        self.fn = fn

    def forward(self, x, **kwargs):
        out = self.fn(x, **kwargs)
        scale_fn = lambda t: t * self.value

        if not isinstance(out, tuple):
            return scale_fn(out)

        return (scale_fn(out[0]), *out[1:])

# residual and residual gates

class Residual(nn.Module):
    def __init__(self, dim, scale_residual = False, scale_residual_constant = 1.):
        super().__init__()
        self.residual_scale = nn.Parameter(torch.ones(dim)) if scale_residual else None
        self.scale_residual_constant = scale_residual_constant

    def forward(self, x, residual):
        if exists(self.residual_scale):
            residual = residual * self.residual_scale

        if self.scale_residual_constant != 1:
            residual = residual * self.scale_residual_constant

        return x + residual


# feedforward

class FeedForward(nn.Module):
    def __init__(
        self,
        dim,
        dim_out = None,
        mult = 4,
        post_act_ln = False,
        dropout = 0.,
        no_bias = False
    ):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)

        activation = nn.GELU()

        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim, bias = not no_bias),
            activation
        )

        self.ff = Sequential(
            project_in,
            nn.LayerNorm(inner_dim) if post_act_ln else None,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out, bias = not no_bias)
        )

    def forward(self, x):
        return self.ff(x)

#===================================================================================================================

# attention. it is all we need

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        dim_head = DEFAULT_DIM_HEAD,
        heads = 8,
        causal = False,
        flash = False,
        head_scale = False,
        num_mem_kv = 0,
        dropout = 0.,
        qk_norm = False,
        qk_norm_scale = 10,
        qk_norm_groups = 1,
        qk_norm_dim_scale = False,
        kv_heads = None,
        shared_kv = False,
        value_dim_head = None,
        rotary_embed_values = False,
        onnxable = False
    ):
        super().__init__()
        self.scale = dim_head ** -0.5  # 0.125

        self.heads = heads  # 32
        self.causal = causal # True

        value_dim_head = default(value_dim_head, dim_head)
        kv_heads = default(kv_heads, heads)

        assert divisible_by(heads, kv_heads)

        self.kv_heads = kv_heads

        q_dim = dim_head * heads
        k_dim = dim_head * kv_heads
        v_dim = value_dim_head * kv_heads
        out_dim = value_dim_head * heads

        self.to_q = nn.Linear(dim, q_dim, bias = False)
        self.to_k = nn.Linear(dim, k_dim, bias = False)

        # shared key / values, for further memory savings during inference
        assert not (shared_kv and value_dim_head != dim_head), 'key and value head dimensions must be equal for shared key / values'
        self.to_v = nn.Linear(dim, v_dim, bias = False) if not shared_kv else None
        # relations projection from tp-attention
        self.to_r = None

       # cosine sim attention
        self.qk_norm = qk_norm
        self.qk_norm_groups = qk_norm_groups
        self.qk_norm_scale = qk_norm_scale

        # whether to use the rmsnorm (equivalent to cosine sim attention when scale is equal to 1) - https://arxiv.org/abs/2302.05442
        self.qk_norm_dim_scale = qk_norm_dim_scale

        self.qk_norm_q_scale = self.qk_norm_k_scale = 1
        if qk_norm and qk_norm_dim_scale:
            self.qk_norm_q_scale = nn.Parameter(torch.ones(heads, 1, dim_head))
            self.qk_norm_k_scale = nn.Parameter(torch.ones(heads, 1, dim_head))

        assert (not qk_norm) or divisible_by(dim_head, qk_norm_groups), 'dimension per attention head must be divisible by the qk norm groups'
        assert not (qk_norm and (dim_head // qk_norm_groups) <= 2), 'the group dimension may be too small (2 was too small in my tests, but 4 still works, surprisingly)'


        # attend class - includes core attention algorithm + talking heads

        self.attend = Attend(
            heads = heads,
            causal = causal,
            dropout = dropout,
            qk_norm = qk_norm,
            scale = qk_norm_scale if qk_norm else self.scale,
            flash = flash,
            onnxable = onnxable
        )

        # head scaling
        self.head_scale = head_scale
        if head_scale:
            self.head_scale_params = nn.Parameter(torch.ones(1, heads, 1, 1))

        # add memory key / values
        self.num_mem_kv = num_mem_kv
        if num_mem_kv > 0:
            self.mem_k = nn.Parameter(torch.randn(heads, num_mem_kv, dim_head))
            self.mem_v = nn.Parameter(torch.randn(heads, num_mem_kv, dim_head))

        # attention on attention
        self.to_out = nn.Linear(out_dim, dim, bias = False)

        # whether to rotate positions into values, for absolute positions in addition to relative
        self.rotary_embed_values = rotary_embed_values

    def forward(
        self,
        x,
        context = None,
        mask = None,
        context_mask = None,
        attn_mask = None,
        rel_pos = None,
        rotary_pos_emb = None,
        prev_attn = None,
        mem = None,
        return_intermediates = False,
        cache: Optional[Intermediates] = None,
    ):
        b, n, _, h, kv_h, head_scale, device, has_context = *x.shape, self.heads, self.kv_heads, self.head_scale, x.device, exists(context)
        kv_input = default(context, x)

        q_input = x
        k_input = kv_input
        v_input = kv_input
        r_input = x

        if exists(mem):
            k_input, mem_packed_shape = pack([mem, k_input], 'b * d')
            v_input, _ = pack([mem, v_input], 'b * d')

        q = self.to_q(q_input)

        # Cross-attention with cache: reuse K/V projections (context is fixed)
        cross_attn_cached = exists(cache) and has_context and exists(cache.cached_kv)

        if cross_attn_cached:
            q = rearrange(q, 'b n (h d) -> b h n d', h = h)
            k, v = cache.cached_kv
            r = self.to_r(r_input) if exists(self.to_r) else None
            r = maybe(rearrange)(r, 'b n (h d) -> b h n d', h = kv_h) if exists(r) else None
        else:
            k = self.to_k(k_input)
            v = self.to_v(v_input) if exists(self.to_v) else k
            r = self.to_r(r_input) if exists(self.to_r) else None

            q = rearrange(q, 'b n (h d) -> b h n d', h = h)

            k, v, r = map(lambda t: maybe(rearrange)(t, 'b n (h d) -> b h n d', h = kv_h), (k, v, r))

            # Self-attention cache: concat previous K/V with new
            if exists(cache) and not has_context:
                ck, cv = cache.cached_kv

                if exists(mem):
                    mk, k = unpack(k, mem_packed_shape, 'b h * d')
                    mv, v = unpack(v, mem_packed_shape, 'b h * d')

                k = torch.cat((ck, k), dim = -2)
                v = torch.cat((cv, v), dim = -2)

                if exists(mem):
                    k = torch.cat((mk, k), dim = -2)
                    v = torch.cat((mv, v), dim = -2)

        if return_intermediates:
            mem_len = mem.shape[-2] if exists(mem) else 0
            cached_kv = (k[..., mem_len:, :], v[..., mem_len:, :])

        if self.qk_norm:
            qk_l2norm = partial(l2norm, groups = self.qk_norm_groups)
            q, k = map(qk_l2norm, (q, k))
            scale = self.qk_norm_scale

            q = q * self.qk_norm_q_scale
            k = k * self.qk_norm_k_scale

        if exists(rotary_pos_emb) and not has_context:
            freqs, xpos_scale = rotary_pos_emb
            q_xpos_scale, k_xpos_scale = (xpos_scale, xpos_scale ** -1.) if exists(xpos_scale) else (1., 1.)

            q = apply_rotary_pos_emb(q, freqs, q_xpos_scale)
            k = apply_rotary_pos_emb(k, freqs, k_xpos_scale)

            if self.rotary_embed_values:
                v = apply_rotary_pos_emb(v, freqs, k_xpos_scale)

        input_mask = context_mask

        if not exists(input_mask) and not has_context:
            input_mask = mask

        if self.num_mem_kv > 0:
            mem_k, mem_v = map(lambda t: repeat(t, 'h n d -> b h n d', b = b), (self.mem_k, self.mem_v))

            k = torch.cat((mem_k, k), dim = -2)
            v = torch.cat((mem_v, v), dim = -2)

            if exists(input_mask):
                input_mask = pad_at_dim(input_mask, (self.num_mem_kv, 0), dim = -1, value = True)

        i, j = map(lambda t: t.shape[-2], (q, k))

        # determine masking

        mask_value = max_neg_value(q)
        masks = []
        final_attn_mask = None

        if exists(input_mask):
            input_mask = rearrange(input_mask, 'b j -> b 1 1 j')
            masks.append(~input_mask)

        if exists(attn_mask):
            assert 2 <= attn_mask.ndim <= 4, 'attention mask must have greater than 2 dimensions but less than or equal to 4'
            if attn_mask.ndim == 2:
                attn_mask = rearrange(attn_mask, 'i j -> 1 1 i j')
            elif attn_mask.ndim == 3:
                attn_mask = rearrange(attn_mask, 'h i j -> 1 h i j')
            masks.append(~attn_mask)


        if len(masks) > 0:
            final_attn_mask = ~or_reduce(masks)

        # prepare relative positional bias, if needed

        attn_bias = None
        if exists(rel_pos):
            attn_bias = rel_pos(i, j)

        # attention is all we need

        out, intermediates = self.attend(
            q, k, v,
            mask = final_attn_mask,
            attn_bias = attn_bias,
            prev_attn = prev_attn
        )

        # https://arxiv.org/abs/2208.06061 proposes to add a residual for better gradients

        if exists(r):
            out = out * r + out

        # normformer scaling of heads

        if head_scale:
            out = out * self.head_scale_params

        # merge heads

        out = rearrange(out, 'b h n d -> b n (h d)')

        # combine the heads

        out = self.to_out(out)

        if exists(mask):
            mask = rearrange(mask, 'b n -> b n 1')
            out = out.masked_fill(~mask, 0.)

        if not return_intermediates:
            return out

        intermediates.cached_kv = cached_kv

        return out, intermediates

class AttentionLayers(nn.Module):
    def __init__(
        self,
        dim,  # 2048
        depth, # 4
        heads = 8, # 32
        causal = False,
        cross_attend = False,
        rel_pos_num_buckets = 32,
        rel_pos_max_distance = 128,
        rotary_pos_emb = False, # True
        rotary_emb_dim = None,
        rotary_xpos = False,
        rotary_interpolation_factor = 1.,
        rotary_xpos_scale_base = 512,
        rotary_base_rescale_factor = 1.,
        layers_execute_order = None, # generalizes weight tying, can do arbitrary layer execution orders
        pre_norm = True,
        scale_residual = False,
        scale_residual_constant = 1.,
        shift_tokens = 0,
        layer_dropout = 0.,
        cross_attn_tokens_dropout = 0.,
        **kwargs
    ):
        super().__init__()
        rotary_pos_emb = rotary_pos_emb  # True      or rotary_xpos

        # get extra kwargs (in this case, attn_flash: True)
        ff_kwargs, kwargs = groupby_prefix_and_trim('ff_', kwargs) # attn_flash: True
        attn_kwargs, kwargs = groupby_prefix_and_trim('attn_', kwargs) # att_kwargs = {'attn_flash: True'}

        dim_head = attn_kwargs.get('dim_head', DEFAULT_DIM_HEAD) # dim_head = 64

        self.dim = dim          # 2048
        self.depth = depth      # 4
        self.causal = causal    # True
        self.layers = nn.ModuleList([])

        self.has_pos_emb = rotary_pos_emb # True

        rotary_emb_dim = max(default(rotary_emb_dim, dim_head // 2), 32)   # 32

        assert not (rotary_xpos and not causal), 'rotary xpos is not compatible with bidirectional attention'
        self.rotary_pos_emb = RotaryEmbedding(rotary_emb_dim, use_xpos = rotary_xpos, scale_base = rotary_xpos_scale_base, interpolation_factor = rotary_interpolation_factor, base_rescale_factor = rotary_base_rescale_factor) if rotary_pos_emb else None

        #assert not (alibi_pos_bias and rel_pos_bias), 'you can only choose Alibi positional bias or T5 relative positional bias, not both'
        assert rel_pos_num_buckets <= rel_pos_max_distance, 'number of relative position buckets must be less than the relative position max distance'

        # relative positional bias

        flash_attn = attn_kwargs.get('flash', False)
        #assert (int(rel_pos_bias) + int(dynamic_pos_bias) + int(alibi_pos_bias)) <= 1, 'you can only choose up to one of t5, alibi, or dynamic positional bias'

        self.rel_pos = None

        self.pre_norm = pre_norm  # True

        norm_class = nn.LayerNorm

        norm_fn = partial(norm_class, dim)

        # cross_attend=True inserts cross-attention layers: ('a', 'c', 'f') per block
        default_block = ('a', 'c', 'f') if cross_attend else ('a', 'f')


        # calculate layer block order
        layer_types = default_block * depth  # ('a', 'f', 'a', 'f', 'a', 'f', 'a', 'f')

        self.layer_types = layer_types
        self.layers_execute_order = default(layers_execute_order, tuple(range(len(layer_types)))) # (0, 1, 2, 3, 4, 5, 6, 7)

        assert all([i < len(self.layer_types) for i in self.layers_execute_order])

        self.num_attn_layers = len(list(filter(equals('a'), layer_types)))  # 4

        # stochastic depth

        self.layer_dropouts = cast_tuple(layer_dropout, len(layer_types)) # (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        # structured dropout for cross attending

        self.cross_attn_tokens_dropout = cross_attn_tokens_dropout # 0.0

        # max KV cache length (set by decoder to bound cache growth during inference)
        self.max_cache_len: Optional[int] = None

        # calculate token shifting

        shift_tokens = cast_tuple(shift_tokens, len(layer_types)) # (0, 0, 0, 0, 0, 0, 0, 0)

        # whether it has post norm

        self.final_norm = norm_fn() # LayerNorm((2048,), eps=1e-05, elementwise_affine=True)

        # iterate and construct layers

        for ind, (layer_type, layer_shift_tokens) in enumerate(zip(self.layer_types, shift_tokens)):
            is_last_layer = ind == (len(self.layer_types) - 1)

            if layer_type == 'a':
                layer = Attention(dim, heads = heads, causal = causal, **attn_kwargs)
            elif layer_type == 'c':
                layer = Attention(dim, heads = heads, **attn_kwargs)
            elif layer_type == 'f':
                layer = FeedForward(dim, **ff_kwargs)
            else:
                raise Exception(f'invalid layer type {layer_type}')

            residual_fn = Residual
            residual = residual_fn(dim, scale_residual = scale_residual, scale_residual_constant = scale_residual_constant)

            pre_branch_norm = norm_fn() if pre_norm else None
            post_branch_norm = None
            post_main_norm = norm_fn() if not pre_norm else None

            norms = nn.ModuleList([
                pre_branch_norm,
                post_branch_norm,
                post_main_norm
            ])

            self.layers.append(nn.ModuleList([
                norms,
                layer,
                residual
            ]))

    def forward(
        self,
        x,
        context = None,
        mask = None,
        context_mask = None,
        attn_mask = None,
        self_attn_kv_mask = None,
        mems = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        cache_age = 1,
        return_hiddens = False,
        film_table = None,
        film_intensity = None,
        film_gain: float = 1.0,
        film_debug: bool = False
    ):

        # initialize accums

        hiddens = []
        layer_hiddens = []
        intermediates = []

        prev_attn = None
        prev_cross_attn = None

        mems = mems.copy() if exists(mems) else [None] * self.num_attn_layers

        # handle left padded sequences

        if exists(seq_start_pos):
            seq_arange = torch.arange(x.shape[-2], device = x.device, dtype = torch.long)
            left_pad_mask = seq_arange >= seq_start_pos[..., None]

            if exists(self_attn_kv_mask):
                self_attn_kv_mask = self_attn_kv_mask & left_pad_mask
            else:
                self_attn_kv_mask = left_pad_mask

        # assume cached key / values

        attn_cache = []
        cached_kv_len = 0

        if exists(cache):
            assert not self.training and self.causal and not any([*map(exists, (mask, attn_mask))])

            if cache_age > 0:
                x = x[:, -cache_age:] # for spec decoding, may be greater than 1

            attn_cache = cache.attn_intermediates

            # determine cached self-attention length for correct rotary positions
            for inter in attn_cache:
                if exists(inter.cached_kv):
                    cached_kv_len = inter.cached_kv[0].shape[-2]
                    break

        # rotary positions

        rotary_pos_emb = None

        if exists(self.rotary_pos_emb):
            max_rotary_emb_length = max(list(map(lambda m: (m.shape[1] if exists(m) else 0) + x.shape[1], mems)))
            max_rotary_emb_length += cached_kv_len
            rotary_pos_emb = self.rotary_pos_emb(max_rotary_emb_length)

        iter_attn_cache = iter(attn_cache)

        # outer residual - for resiDual paper

        outer_residual = x

        # get layers to be executed

        layer_variables = (
            self.layer_types,
            self.layers,
            self.layer_dropouts
        )

        layer_variables = tuple(tuple(layer_variable[i] for i in self.layers_execute_order) for layer_variable in layer_variables)

        # go through the attention and feedforward layers

        for ind, (layer_type, (norm, block, residual_fn), layer_dropout) in enumerate(zip(*layer_variables)):
            is_last = ind == (len(self.layers) - 1)

            if self.training and layer_dropout > 0. and random() < layer_dropout:
                continue

            if layer_type == 'a':
                if return_hiddens:
                    hiddens.append(x)
                layer_mem = mems.pop(0) if mems else None

            if layer_type == 'c':
                if self.training and self.cross_attn_tokens_dropout > 0.:
                    context, context_mask = dropout_seq(context, context_mask, self.cross_attn_tokens_dropout)

            inner_residual = x

            if return_hiddens:
                layer_hiddens.append(x)

            pre_norm, post_branch_norm, post_main_norm = norm

            if exists(pre_norm):
                x = pre_norm(x)

            # AdaLN-Zero-style harmony FiLM (default off). Modulates the normed
            # branch INPUT only, scaled by per-position intensity, so intensity=0
            # exactly recovers the base model (classifier-free-guidance / null-safe)
            # and the zero-initialised modulator starts as identity.
            if (film_table is not None) and (film_intensity is not None) and (ind in film_table):
                f_scale, f_shift = film_table[ind]
                # Test 2: instrument the conditioned (last) position BEFORE applying FiLM.
                if film_debug:
                    _x_pre = x[:, -1].norm().item()
                    _sc = (film_intensity[:, -1] * f_scale[:, -1]).norm().item()
                    _sh = (film_intensity[:, -1] * f_shift[:, -1]).norm().item()
                # Test 1: scale the AdaLN-Zero modulation by film_gain (1.0 = original).
                x = x * (1.0 + film_gain * film_intensity * f_scale) + film_gain * film_intensity * f_shift
                if film_debug:
                    print(f"[film] ind={ind} gain={film_gain:.3f} "
                          f"||I*scale||={_sc:.3f} ||I*shift||={_sh:.3f} "
                          f"||x_pre||={_x_pre:.3f} ||x_post||={x[:, -1].norm().item():.3f}")

            if layer_type == 'a':
                out, inter = block(x, mask = mask, context_mask = self_attn_kv_mask, attn_mask = attn_mask, rel_pos = self.rel_pos, rotary_pos_emb = rotary_pos_emb, prev_attn = prev_attn, cache = next(iter_attn_cache, None), mem = layer_mem, return_intermediates = True)
            elif layer_type == 'c':
                out, inter = block(x, context = context, mask = mask, context_mask = context_mask, prev_attn = prev_cross_attn, cache = next(iter_attn_cache, None), return_intermediates = True)
            elif layer_type == 'f':
                out = block(x)

            if exists(post_branch_norm):
                out = post_branch_norm(out)

            x = residual_fn(out, inner_residual)

            if layer_type in ('a', 'c') and return_hiddens:
                if layer_type == 'a' and exists(self.max_cache_len) and exists(inter.cached_kv):
                    ck, cv = inter.cached_kv
                    if ck.shape[-2] > self.max_cache_len:
                        inter.cached_kv = (ck[..., -self.max_cache_len:, :], cv[..., -self.max_cache_len:, :])
                intermediates.append(inter)

            if exists(post_main_norm):
                x = post_main_norm(x)

        if return_hiddens:
            layer_hiddens.append(x)

        x = self.final_norm(x)

        if not return_hiddens:
            return x

        intermediates = LayerIntermediates(
            hiddens = hiddens,
            attn_intermediates = intermediates,
            layer_hiddens = layer_hiddens
        )

        return x, intermediates


#===================================================================================================================

class Decoder(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Decoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = True  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Token embeddings for each feature type
        self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.dur_emb = nn.Embedding(VOCAB_SIZE_DUR, dim)
        #self.button_emb = nn.Embedding(VOCAB_SIZE_BUTTONS, dim)        

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        input_dim = dim + dim + 1  # one-hot pitch + dtime + dur + button (all continuous)
        self.input_proj = nn.Linear(input_dim, dim)
 
       # positional embeddings is inside the attention layers
        #self.pos_emb = nn.Embedding(seq_len, d_model) if rotary_pos_emb else None

        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal
                         )

        self.init_()

        #logits_dim = default(logits_dim, num_tokens) # 385
        # Linear layer
        #self.to_logits = nn.Linear(dim, logits_dim) # if not tie_embedding else lambda t: t @ self.token_emb.emb.weight.t()
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
#       nn.init.kaiming_normal_(self.token_emb.emb.weight)
        nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        #nn.init.kaiming_normal_(self.dur_emb.weight)
        #nn.init.kaiming_normal_(self.button_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains past dtime, vel, pitch, dur, button
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        # One-hot encode pitch for concatenation
        #pitch_onehot = F.one_hot(past_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        pitch = self.pitch_emb(past_tokens['pitch'])
        dtime = self.dtime_emb(past_tokens['dtime'])
        # Handle button, dtime, dur as continuous values
        #dtime= past_tokens['dtime'].float().unsqueeze(-1)
        #dur= past_tokens['dur'].float().unsqueeze(-1)
        button= past_tokens['button'].float().unsqueeze(-1)
        
        # Concatenate all features as in original Piano Genie
        concat_inputs = torch.cat([pitch, dtime, button], dim=-1)

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs)
        

        '''
        # Embed past notes, sum all embedding values, 
        x = ( # (1,4,768)
            self.dtime_emb(past_tokens['dtime']) + # past_notes['dtime'] (1,1024) [1:]
            self.pitch_emb(past_tokens['pitch']) + # [:-1]
            self.dur_emb(past_tokens['dur']) + # [:-1]
            self.button_emb(past_tokens['button']) # [:]
        )  # [B, T, emb_dim] (dtime_emb + pitch_emb + dur_emb + but_emb) -> note embeddings
        '''
    
        # embedding dropout
        x = self.emb_dropout(x)

        # positional embeddings is inside the attention layers
        # x = x + self.pos_emb(positions)  # [B, T, d_model]

        # ¿? Create a causal mask or supply your custom mask if needed
        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        logits = self.to_logits(x) # (B, T (seq_len), Pitch_Vocab_size) (20, 1024, 128)

        if return_intermediates:
            return logits, intermediates

        return logits


class Encoder(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Encoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = False  # False for encoder
    ):
        super().__init__()
        #assert isinstance(attn_layers, AttentionLayers), 'attention layers must be one of Encoder or Decoder'

        #dim = attn_layers.dim # 2048
        #emb_dim = default(emb_dim, dim) # 2048
        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Separate embeddings for each feature.
        # vel and dur are not influencial to the contour, so we don't need to embed them
        self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.input = nn.Linear(VOCAB_SIZE_PITCH + 1, dim) # (89, 128) # orignal implementation, one_hot encoding

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        input_dim = dim + dim  # pitch + dtime 
        self.input_proj = nn.Linear(input_dim, dim)


        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,           
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal # False for encoder
                         )
        self.init_()

        # Linear layer
        self.to_logits = nn.Linear(dim, 1) # a continuous 1D button's axis
        # nn.Tanh()  # Forces output to [-1,1] range
        #self.softmax = nn.Softmax(dim=-1)

        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
        nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        note_tokens: Dict[str, Tensor],
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):

        #B, T = note_tokens['dtime'].size()
        
        # Verify token ranges
        # Token validation
        # TESTING ALEX disabled token validation
        '''if torch.max(note_tokens['dtime']) >= VOCAB_SIZE_DTIME:
            raise ValueError(f"dtime token out of range: {torch.max(note_tokens['dtime'])} >= {VOCAB_SIZE_DTIME}")
        if torch.max(note_tokens['pitch']) >= VOCAB_SIZE_PITCH:
            raise ValueError(f"pitch token out of range: {torch.max(note_tokens['pitch'])} >= {VOCAB_SIZE_PITCH}")
        '''

        '''   
        # Forward the encoder - combine embeddings
        x = (
            self.dtime_emb(note_tokens['dtime']) +
            self.pitch_emb(note_tokens['pitch'])
        ) # [B, T, n_embd]'''
        '''inputs = [ 
        # Convert one-hot encoding to the same dtype as the model's parameters
            F.one_hot(note_tokens['pitch'], VOCAB_SIZE_PITCH).to(dtype=self.input.weight.dtype), 
        # Convert dtime to the same dtype as the model's parameters
            note_tokens['dtime'].unsqueeze(dim=2).to(dtype=self.input.weight.dtype),
        ]
        # concatenated along dimension 2 (the feature dimension), resulting in a combined tensor of shape (32,128,89) - 88 dimensions for the one-hot keys and 1 dimension for the delta time.
        # projection layer that map the combined representation to a shared embeeding space of dimension rnn_dim
        x = self.input(torch.cat(inputs, dim=2))'''
        # absolute positional embedding
        #x = self.token_emb(x) # (B, T(seq_len), D(emb_dim)) (20, 1024, 2048)

                # One-hot encode pitch for concatenation
        pitch = self.pitch_emb(note_tokens['pitch'])
        dtime= self.dtime_emb(note_tokens['dtime'])
        #pitch_onehot = F.one_hot(note_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        # Handle button, dtime, dur as continuous values
        #dtime= note_tokens['dtime'].float().unsqueeze(-1)
        # Concatenate all features as in original Piano Genie
        concat_inputs = torch.cat([pitch, dtime], dim=-1)

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs)

        # embedding dropout
        x = self.emb_dropout(x)

        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        out = self.to_logits(x) # (B, T (seq_len), 1) (20, 1024, 1)

        if return_intermediates:
            return out.squeeze(-1), intermediates

        return out.squeeze(-1) # (B, T (seq_len)) (20, 1024)
    
    ''' QUANTIZER '''
class IntegerQuantizer(nn.Module):
    """ Quantizing encoder output to discrete buttons
    Quantizing continuous encoder output to eight discrete values 
    as the centroid of the nearest of eight bins between [−1,1]"""

    def __init__(self, num_buttons=12):
        super().__init__()
        self.num_bins = num_buttons # 12

    def real_to_discrete(self, x, eps=1e-6):
        x = (x + 1) / 2 # x, numbers between -1 and 1, normalize to [0,1]
        x = torch.clamp(x, 0, 1) # clip to [0,1]
        x *= (self.num_bins - 1) # scale to [0,NUM_BUTTONS-1]
        x = (torch.round(x) + eps).long() # round to nearest integer and convert to long
        return x

    def discrete_to_real(self, x):
        x = x.float() 
        x /= (self.num_bins - 1) # scale back to [0,1]
        x = (x * 2) - 1 # scale to [-1,1]
        return x

    def forward(self, x):
        # x = encoder output (batch,seq_len)
        # Quantize and compute delta (used for straight-through estimator)
        # In the backwards pass, we will use the straight-through estimator (Bengio et al. 2013), 
        # i.e., pretend that this discretization did not happen when computing gradients.
        # Quantize w/ straight-through estimator
        with torch.no_grad():
            x_disc = self.real_to_discrete(x)
            x_quant = self.discrete_to_real(x_disc)
            x_quant_delta = x_quant - x

        # Quantize w/ straight-through estimator - add the delta to x
        # This effectively replaces x with x_quant in the forward pass
        # while preserving gradients in the backward pass
        x = x + x_quant_delta

        return x


# autoregressive wrapper class

class AutoregressiveAutoencoder(Module):
    def __init__(
        self,
        encoder,
        decoder,
        cfg = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(cfg['num_buttons'])
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)
        encoder_context = {
            'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, 1:], # includes current pitch
        } # (B, T)
        e = self.encoder(encoder_context) # encoder output (batch, seq_len) (2, 1024)
        b = self.quantizer(e) # generate buttons (batch, seq_len) (2, 1024), continuous values

        # Get current tokens (the last note_token)
        #current_dtime = note_tokens['dtime'][:,-1].unsqueeze(1)
        #current_button = b[:,-1].unsqueeze(1)
        #e = e.unsqueeze(1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        decoder_context = {
            'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, :-1], # no current pitch 
            #'dur': note_tokens['dur'][:, :-1], # no current dur
            'button': b[:, :] # b.shape = (B, T) # includes current button
        } # (B, T)

        logits = self.decoder(decoder_context) # (B, T (seq_len), VOCAB_SIZE_PITCH) (2, 1024, 128)

        # Target should be the pitch at the current (last) position
        target = note_tokens['pitch'][:,1:]

        # Compute reconstruction loss (cross entropy between predicted and true pitches)
        #loss_recons = loss.forward(y, tgt)
        # Compute losses and update params
        # loss_recons = cross entropy loss between predicted pitch sample list and true pitch sample list
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index # 128 vocab_pitch_size
        )
        
        # flat all batches ??
        #loss_recons = F.cross_entropy(y.view(-1, PIANO_NUM_KEYS), tgt.view(-1)) 

        
        # Calculate contour penalty
        #"We also contribute a musically motivated regularization strategy which gives the model an 
        # awareness of melodic contour. By comparing the finite differences (musical intervals in semitones) 
        # of the input ∆x to the finite differences of the real-valued encoder output ∆encs(x), 
        # the Lcontour term encourages the encoder to produce "button contours" that match the shape 
        # of the input melodic contours."
            
        # This implements Lcontour = Σ max(1 − ∆x∆encs(x), 0)²:
        # Encourages button intervals to match piano note intervals in direction

        # Calculate differences between consecutive notes/latents
        # torch.diff(e, dim=1) = ∆encs(x) = e[:, 1:] - e[:, :-1]  # Button intervals
        # torch.diff(k, dim=1) = ∆x = (k[:, 1:] - k[:, :-1]).float()  # Piano note intervals
        
        # Penalizes when the product/quotient is less than the margin
        loss_contour_perc = 0
        if self.cfg['loss_contour_perc'] > 0: 
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'],
                e
            ).mean()
            
        loss_margin = 0
        if self.cfg['loss_margin'] > 0:
            loss_margin = margin_loss( e)
            
            # Add a term to encourage using the full range (prevent collapse to center)
            #range_utilization = 1.0 - torch.var(e, dim=1).mean()  # Penalize low variance
            
            #loss_margin = margin_penalty.mean() + 0.1 * range_utilization

        loss_multi_step_perc = 0
        if self.cfg['loss_multi_step_perc'] > 0:
            # Add multi-step contour losses
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:,1:], 
                e,
                max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg['loss_interval_perc'] > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:,1:],
                e,
                max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg['loss_shape_perc'] > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            ).mean()
         
        # Improved Deviate Penalty
        loss_deviate = 0
        if self.cfg['loss_deviate'] > 0:
             loss_deviate = deviate_loss(
                note_tokens['pitch'],
                e
            ) 

        loss_button_held = 0
        if self.cfg['loss_button_held'] > 0:
            # Soft button-held penalty using continuous e (keeps gradients)
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:,1:],
                e,
                self.cfg['num_buttons']
            )

        # Calculate normalized position loss
        loss_norm_pos = 0
        if self.cfg['loss_norm_pos'] > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:,1:],
                e,
                num_buttons=self.cfg['num_buttons'],
                window_size=5,
            )

        # Calculate pitch-button correlation loss
        loss_pitch_button = 0
        if self.cfg['loss_pitch_button'] > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            )

        # Calculate button concentration loss
        loss_button_concentration = 0
        if self.cfg['loss_button_concentration'] > 0:
            loss_button_concentration = button_concentration_loss(
                e,
                note_tokens,
                self.cfg['num_buttons']
            )

        # Windowed Pearson correlation between local pitch shape and e
        loss_window_corr = 0
        if self.cfg['loss_window_corr'] > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:,1:],
                e
            )

        # Saturated contour loss (allows button saturation at extremes)
        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'],
                e,
                self.cfg['num_buttons']
            )

        # Pitch extreme anchoring loss (ties high pitches to high buttons, low to low)
        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'],
                e
            )

        # Non-linear compression loss (more control in middle, less at extremes)
        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = non_linear_compression_loss_vectorized(
                note_tokens['pitch'],
                e
            )

        # Latent velocity loss (makes buttons control pitch direction like LSTM)
        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'],
                e
            )

        # Drift regularization loss (rewards cumulative pitch motion in latent direction)
        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'],
                e
            )

        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg['loss_recons'] 
        
        loss_contour = 0
        if self.cfg['loss_contour'] > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg['loss_contour_perc'] * loss_contour_perc +
                self.cfg['loss_multi_step_perc'] * loss_multi_step_perc +
                self.cfg['loss_interval_perc'] * loss_interval_perc +
                self.cfg['loss_shape_perc'] * loss_shape_perc    
            )
        loss_total += loss_contour

        if self.cfg['loss_margin'] > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
        
        if self.cfg['loss_deviate'] > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        
        if self.cfg['loss_button_held'] > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held

        # Add normalized position loss
        if self.cfg['loss_norm_pos'] > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos

        # Add pitch-button correlation loss
        if self.cfg['loss_pitch_button'] > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button

        # Add button concentration loss
        if self.cfg['loss_button_concentration'] > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration

        # Add windowed correlation loss (maximize corr -> minimize 1-corr)
        if self.cfg['loss_window_corr'] > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr

        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,

            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,                        
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,

            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

        #return loss_total, acc
 
    @torch.inference_mode()
    def real_to_discrete(self, x, eps=1e-6):
        return self.quantizer.real_to_discrete(x, eps)
    
    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0
            ):

        device = note_tokens['pitch'].device
        b = self.quantizer.discrete_to_real( note_tokens['button'])

        # B = batch size = 1
        # note_tokens suposed on gpu
        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        decoder_context = {
            'dtime': note_tokens['dtime'][:, 1:],
            'pitch': note_tokens['pitch'][:, :-1],
            #'dur': note_tokens['dur'][:, :-1],
            'button': b[:, 1:]
        } # (B, T)

        logits, _ = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = None,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        return next_token

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor])  -> Tensor:
        
        # B = batch size = 1
        # note_tokens suposed on gpu
        # get:
        #    'dtime': note_tokens['dtime'][:, :] -> (B=1, T)
        #    'pitch': note_tokens['pitch'][:, :] -> (B=1, T)
                
        e = self.encoder(note_tokens) # encoder output (batch, seq_len)
        b = self.real_to_discrete(e) # generate buttons (batch, seq_len)

        #b = b[:, -1] # (B=1, 1)
        #b = b.unsqueeze(1).item()
        return b

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc


class EncoderOnly(Module):
    def __init__(
        self,
        encoder,
        cfg = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        #self.quantizer = IntegerQuantizer(cfg['num_buttons'])


    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)
        encoder_context = {
            'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, 1:], # includes current pitch
        } # (B, T)
        e = self.encoder(encoder_context) # encoder output (batch, seq_len) (2, 1024)

        # Calculate contour penalty
        #"We also contribute a musically motivated regularization strategy which gives the model an 
        # awareness of melodic contour. By comparing the finite differences (musical intervals in semitones) 
        # of the input ∆x to the finite differences of the real-valued encoder output ∆encs(x), 
        # the Lcontour term encourages the encoder to produce "button contours" that match the shape 
        # of the input melodic contours."
            
        # This implements Lcontour = Σ max(1 − ∆x∆encs(x), 0)²:
        # Encourages button intervals to match piano note intervals in direction

        # Calculate differences between consecutive notes/latents
        # torch.diff(e, dim=1) = ∆encs(x) = e[:, 1:] - e[:, :-1]  # Button intervals
        # torch.diff(k, dim=1) = ∆x = (k[:, 1:] - k[:, :-1]).float()  # Piano note intervals
        
        # Penalizes when the product/quotient is less than the margin
        loss_contour_perc = 0
        if self.cfg['loss_contour_perc'] > 0: 
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'],
                e
            ).mean()
        
        loss_margin = 0
        if self.cfg['loss_margin'] > 0:
            loss_margin = margin_loss( e)

        loss_multi_step_perc = 0
        if self.cfg['loss_multi_step_perc'] > 0:
            # Add multi-step contour losses
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:,1:], 
                e,
                max_steps=5
            ).mean()
        
        loss_interval_perc = 0
        if self.cfg['loss_interval_perc'] > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:,1:],
                e,
                max_steps=5
            ).mean()
        
        loss_shape_perc = 0
        if self.cfg['loss_shape_perc'] > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            ).mean()
        
        # Improved Deviate Penalty
        loss_deviate = 0
        if self.cfg['loss_deviate'] > 0:
             loss_deviate = deviate_loss(
                note_tokens['pitch'],
                e
            ) 

        loss_button_held = 0
        if self.cfg['loss_button_held'] > 0:
            # Soft button-held penalty using continuous e (keeps gradients)
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:,1:],
                e,
                self.cfg['num_buttons']
            )

         # Calculate normalized position loss
        loss_norm_pos = 0
        if self.cfg['loss_norm_pos'] > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:,1:],
                e,
                num_buttons=self.cfg['num_buttons'],
                window_size=5,
            )

        # Calculate pitch-button correlation loss
        loss_pitch_button = 0
        if self.cfg['loss_pitch_button'] > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            )

        # Calculate button concentration loss
        loss_button_concentration = 0
        if self.cfg['loss_button_concentration'] > 0:
            loss_button_concentration = button_concentration_loss(
                e,
                note_tokens,
                self.cfg['num_buttons']
            )

        # Windowed Pearson correlation between local pitch shape and e
        loss_window_corr = 0
        if self.cfg['loss_window_corr'] > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:,1:],
                e
            )

        # Saturated contour loss (allows button saturation at extremes)
        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'],
                e,
                self.cfg['num_buttons']
            )

        # Pitch extreme anchoring loss (ties high pitches to high buttons, low to low)
        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'],
                e
            )

        # Non-linear compression loss (more control in middle, less at extremes)
        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = non_linear_compression_loss_vectorized(
                note_tokens['pitch'],
                e
            )

        # Latent velocity loss (makes buttons control pitch direction like LSTM)
        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'],
                e
            )

        # Drift regularization loss (rewards cumulative pitch motion in latent direction)
        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'],
                e
            )

        loss_contour = 0
        if self.cfg['loss_contour'] > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg['loss_contour_perc'] * loss_contour_perc +
                self.cfg['loss_multi_step_perc'] * loss_multi_step_perc +
                self.cfg['loss_interval_perc'] * loss_interval_perc +
                self.cfg['loss_shape_perc'] * loss_shape_perc
            )
        loss_total = loss_contour

        if self.cfg['loss_margin'] > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
        
        if self.cfg['loss_deviate'] > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        
        if self.cfg['loss_button_held'] > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held

        # Add normalized position loss
        if self.cfg['loss_norm_pos'] > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos

        # Add pitch-button correlation loss
        if self.cfg['loss_pitch_button'] > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button

        # Add button concentration loss
        if self.cfg['loss_button_concentration'] > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration

        # Add windowed correlation loss (maximize corr -> minimize 1-corr)
        if self.cfg['loss_window_corr'] > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr

        # Add non-linear compression loss
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression

        # Add latent velocity loss
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity

        # Add drift regularization loss
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        
        loss = {
            'loss_total': loss_total,

            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,                        
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,

            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, torch.tensor(0.0) # acc=0.0

    def gen_buttons(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)
        encoder_context = {
            'dtime': note_tokens['dtime'], # includes current dtime
            'pitch': note_tokens['pitch'], # includes current pitch
        } # (B, T)
        e = self.encoder(encoder_context) # encoder output (batch, seq_len) (2, 1024)

        return e

    def real_to_discrete(self, x, eps=1e-6):
        x = (x + 1) / 2 # normalize to [0,1]
        x = torch.clamp(x, 0, 1) # clip to [0,1]
        x *= self.cfg['num_buttons'] - 1 # scale to [0,7]
        x = (torch.round(x) + eps).long() # round to nearest integer and convert to long
        return x
  

#===================================================================================================================

class DecoderSimple(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Decoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = True  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Token embeddings for each feature type
        self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.dur_emb = nn.Embedding(VOCAB_SIZE_DUR, dim)
        #self.button_emb = nn.Embedding(VOCAB_SIZE_BUTTONS, dim)        

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        #input_dim = dim + 2  # one-hot pitch + dtime + dur (all continuous)
        # testing Alex, with no duration
        input_dim = dim + dim  # one-hot pitch + dtime (all continuous)
        self.input_proj = nn.Linear(input_dim, dim)
 
       # positional embeddings is inside the attention layers
        #self.pos_emb = nn.Embedding(seq_len, d_model) if rotary_pos_emb else None
 
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal
                         )

        self.init_()

        #logits_dim = default(logits_dim, num_tokens) # 385
        # Linear layer
        #self.to_logits = nn.Linear(dim, logits_dim) # if not tie_embedding else lambda t: t @ self.token_emb.emb.weight.t()
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
#       nn.init.kaiming_normal_(self.token_emb.emb.weight)
        #nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        #nn.init.kaiming_normal_(self.dur_emb.weight)
        #nn.init.kaiming_normal_(self.button_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains past dtime, vel, pitch, dur, button
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        # One-hot encode pitch for concatenation
        #pitch_onehot = F.one_hot(past_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        pitch = self.pitch_emb(past_tokens['pitch']) # [Batch, SeqLen, EmbDim]
        dtime= self.dtime_emb(past_tokens['dtime']) # [Batch, SeqLen, EmbDim]
        # Handle button, dtime, dur as continuous values
        #dur= past_tokens['dur'].float().unsqueeze(-1)
        #button= past_tokens['button'].float().unsqueeze(-1)
        
        # Concatenate all features as in original Piano Genie
        #concat_inputs = torch.cat([pitch, dtime, dur], dim=-1)
        # testing Alex, with no duration
        concat_inputs = torch.cat([pitch, dtime], dim=-1) # [Batch, SeqLen, EmbDim * 2]

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs) # [Batch, SeqLen, EmbDim]
        

        '''
        # Embed past notes, sum all embedding values, 
        x = ( # (1,4,768)
            self.dtime_emb(past_tokens['dtime']) + # past_notes['dtime'] (1,1024) [1:]
            self.pitch_emb(past_tokens['pitch']) + # [:-1]
            self.dur_emb(past_tokens['dur']) + # [:-1]
            self.button_emb(past_tokens['button']) # [:]
        )  # [B, T, emb_dim] (dtime_emb + pitch_emb + dur_emb + but_emb) -> note embeddings
        '''

        # embedding dropout
        x = self.emb_dropout(x)

        # positional embeddings is inside the attention layers
        # x = x + self.pos_emb(positions)  # [B, T, d_model]

        # ¿? Create a causal mask or supply your custom mask if needed
        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        logits = self.to_logits(x) # (B, T (seq_len), Pitch_Vocab_size) (20, 1024, 128)

        if return_intermediates:
            return logits, intermediates

        return logits

class DecoderSimple_continuous_dtime(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Decoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = True  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Token embeddings for each feature type
        #self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.dur_emb = nn.Embedding(VOCAB_SIZE_DUR, dim)
        #self.button_emb = nn.Embedding(VOCAB_SIZE_BUTTONS, dim)        

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        #input_dim = dim + 2  # one-hot pitch + dtime + dur (all continuous)
        # testing Alex, with no duration
        input_dim = dim + 1  # one-hot pitch + dtime (all continuous)
        self.input_proj = nn.Linear(input_dim, dim)
 
       # positional embeddings is inside the attention layers
        #self.pos_emb = nn.Embedding(seq_len, d_model) if rotary_pos_emb else None
 
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal
                         )

        self.init_()

        #logits_dim = default(logits_dim, num_tokens) # 385
        # Linear layer
        #self.to_logits = nn.Linear(dim, logits_dim) # if not tie_embedding else lambda t: t @ self.token_emb.emb.weight.t()
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
#       nn.init.kaiming_normal_(self.token_emb.emb.weight)
        #nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        #nn.init.kaiming_normal_(self.dur_emb.weight)
        #nn.init.kaiming_normal_(self.button_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains past dtime, vel, pitch, dur, button
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        # One-hot encode pitch for concatenation
        #pitch_onehot = F.one_hot(past_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        pitch = self.pitch_emb(past_tokens['pitch']) # [Batch, SeqLen, EmbDim]
        dtime= past_tokens['dtime'].float().unsqueeze(-1)
        
        # Concatenate all features as in original Piano Genie
        #concat_inputs = torch.cat([pitch, dtime, dur], dim=-1)
        # testing Alex, with no duration
        concat_inputs = torch.cat([pitch, dtime], dim=-1) # [Batch, SeqLen, EmbDim +1]

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs) # [Batch, SeqLen, EmbDim]
        

        '''
        # Embed past notes, sum all embedding values, 
        x = ( # (1,4,768)
            self.dtime_emb(past_tokens['dtime']) + # past_notes['dtime'] (1,1024) [1:]
            self.pitch_emb(past_tokens['pitch']) + # [:-1]
            self.dur_emb(past_tokens['dur']) + # [:-1]
            self.button_emb(past_tokens['button']) # [:]
        )  # [B, T, emb_dim] (dtime_emb + pitch_emb + dur_emb + but_emb) -> note embeddings
        '''

        # embedding dropout
        x = self.emb_dropout(x)

        # positional embeddings is inside the attention layers
        # x = x + self.pos_emb(positions)  # [B, T, d_model]

        # ¿? Create a causal mask or supply your custom mask if needed
        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        logits = self.to_logits(x) # (B, T (seq_len), Pitch_Vocab_size) (20, 1024, 128)

        if return_intermediates:
            return logits, intermediates

        return logits

class DecoderOnly(Module):
    def __init__(
        self,
        #encoder,
        decoder,
        cfg = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        #self.encoder = encoder
        #self.quantizer = IntegerQuantizer(cfg['num_buttons'])
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)
        '''encoder_context = {
            'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, 1:], # includes current pitch
        } # (B, T)
        e = self.encoder(encoder_context) # encoder output (batch, seq_len) (2, 1024)
        b = self.quantizer(e) # generate buttons (batch, seq_len) (2, 1024), continuous values
        '''
        # Get current tokens (the last note_token)
        #current_dtime = note_tokens['dtime'][:,-1].unsqueeze(1)
        #current_button = b[:,-1].unsqueeze(1)
        #e = e.unsqueeze(1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        decoder_context = {
            'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, :-1], # no current pitch 
            'dur': note_tokens['dur'][:, :-1], # no current dur
            #'button': b[:, :] # b.shape = (B, T) # includes current button
        } # (B, T)

        logits = self.decoder(decoder_context) # (B, T (seq_len), VOCAB_SIZE_PITCH) (2, 1024, 128)

        # Target should be the pitch at the current (last) position
        target = note_tokens['pitch'][:,1:]

        # Compute reconstruction loss (cross entropy between predicted and true pitches)
        #loss_recons = loss.forward(y, tgt)
        # Compute losses and update params
        # loss_recons = cross entropy loss between predicted pitch sample list and true pitch sample list
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index # 128 vocab_pitch_size
        )
        
        # flat all batches ??
        #loss_recons = F.cross_entropy(y.view(-1, PIANO_NUM_KEYS), tgt.view(-1)) 

        
        # Calculate contour penalty
        #"We also contribute a musically motivated regularization strategy which gives the model an 
        # awareness of melodic contour. By comparing the finite differences (musical intervals in semitones) 
        # of the input ∆x to the finite differences of the real-valued encoder output ∆encs(x), 
        # the Lcontour term encourages the encoder to produce "button contours" that match the shape 
        # of the input melodic contours."
            
        # This implements Lcontour = Σ max(1 − ∆x∆encs(x), 0)²:
        # Encourages button intervals to match piano note intervals in direction

        # Calculate differences between consecutive notes/latents
        # torch.diff(e, dim=1) = ∆encs(x) = e[:, 1:] - e[:, :-1]  # Button intervals
        # torch.diff(k, dim=1) = ∆x = (k[:, 1:] - k[:, :-1]).float()  # Piano note intervals
        '''
        # Penalizes when the product/quotient is less than the margin
        pitch_diff = torch.diff(note_tokens['pitch'][:,1:], dim=1)
        e_diff = torch.diff(e, dim=1) # [:, :-1]    
        loss_contour = torch.square(
            torch.maximum(
                1 - pitch_diff.float() * e_diff,
                    torch.zeros_like(pitch_diff, dtype=torch.float)
            )
        ).mean()
        
        # Regularize to encourage encoder to output in range [-1, 1]
        loss_margin = torch.square(
            # torch.abs(e) - 1: only values outside the range [-1,1] are negative, no penalty
            # in higher values (like 10, or -10), torch.abs(e) - 1 > 0, so penalty
            torch.maximum(torch.abs(e) - 1, torch.zeros_like(e))
        ).mean()

        # Add multi-step contour losses
        loss_multi_step = multi_step_contour_loss(
            note_tokens['pitch'][:,1:], 
            e,
            max_steps=5
        ).mean()
        
        loss_interval = interval_preservation_loss(
            note_tokens['pitch'][:,1:],
            e,
            max_steps=5
        ).mean()
        
        loss_shape = melodic_shape_loss(
            note_tokens['pitch'][:,1:],
            e,
            window_size=5
        ).mean()
         '''
        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons
        '''
        if LOSS_CONTOUR_MULTIPLIER > 0:
            loss_total += LOSS_CONTOUR_MULTIPLIER * (
                0.4 * loss_contour +
                0.3 * loss_multi_step +
                0.2 * loss_interval +
                0.1 * loss_shape
            )
        
        if LOSS_MARGIN_MULTIPLIER > 0:
            loss_total += LOSS_MARGIN_MULTIPLIER * loss_margin
            # Total loss
        
        
        if LOSS_DEVIATE_MULTIPLIER > 0:
            loss_total += LOSS_DEVIATE_MULTIPLIER * loss_deviate
        '''

        #loss_total = loss_recons
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
        }
        return loss, acc
 
    @torch.inference_mode()
    def real_to_discrete(self, x, eps=1e-6):
        return self.quantizer.real_to_discrete(x, eps)
    
    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0
            ):

        # B = batch size = 1
        # note_tokens suposed on gpu
        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        decoder_context = {
            'dtime': note_tokens['dtime'][:, 1:],
            'pitch': note_tokens['pitch'][:, :-1],
            'dur': note_tokens['dur'][:, :-1],
            #'button': note_tokens['button'][:, 1:]
        } # (B, T)

        #decoder_context['dtime'] = torch.div(decoder_context['dtime'], OFFSET_DUR)        
        
        logits, _ = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = None,
                seq_start_pos = None
        )

        #decoder_context['dtime'] = torch.mul(decoder_context['dtime'], OFFSET_DUR)        

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        sample = torch.multinomial(probs, 1)

        return sample.unsqueeze(1).item()

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor])  -> Tensor:
        
        # B = batch size = 1
        # note_tokens suposed on gpu
        # get:
        #    'dtime': note_tokens['dtime'][:, :] -> (B=1, T)
        #    'pitch': note_tokens['pitch'][:, :] -> (B=1, T)
        
        e = self.encoder(note_tokens) # encoder output (batch, seq_len)
        b = self.real_to_discrete(e) # generate buttons (batch, seq_len)

        #b = b[:, -1] # (B=1, 1)
        #b = b.unsqueeze(1).item()
        return b
    
    
    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc

class Decoder_no_dtime(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Decoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = True  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Token embeddings for each feature type
        #self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.dur_emb = nn.Embedding(VOCAB_SIZE_DUR, dim)
        #self.button_emb = nn.Embedding(VOCAB_SIZE_BUTTONS, dim)        

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        input_dim = dim + 1  # one-hot pitch + dur + button (all continuous)
        self.input_proj = nn.Linear(input_dim, dim)
 
       # positional embeddings is inside the attention layers
        #self.pos_emb = nn.Embedding(seq_len, d_model) if rotary_pos_emb else None

        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal
                         )

        self.init_()

        #logits_dim = default(logits_dim, num_tokens) # 385
        # Linear layer
        #self.to_logits = nn.Linear(dim, logits_dim) # if not tie_embedding else lambda t: t @ self.token_emb.emb.weight.t()
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
#       nn.init.kaiming_normal_(self.token_emb.emb.weight)
        #nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        #nn.init.kaiming_normal_(self.dur_emb.weight)
        #nn.init.kaiming_normal_(self.button_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains past dtime, vel, pitch, dur, button
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        # One-hot encode pitch for concatenation
        #pitch_onehot = F.one_hot(past_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        pitch = self.pitch_emb(past_tokens['pitch'])
        #dtime = self.dtime_emb(past_tokens['dtime'])
        # Handle button, dtime, dur as continuous values
        #dtime= past_tokens['dtime'].float().unsqueeze(-1)
        #dur= past_tokens['dur'].float().unsqueeze(-1)
        button= past_tokens['button'].float().unsqueeze(-1)
        
        # Concatenate all features as in original Piano Genie
        concat_inputs = torch.cat([pitch, button], dim=-1)

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs)
        

        '''
        # Embed past notes, sum all embedding values, 
        x = ( # (1,4,768)
            self.dtime_emb(past_tokens['dtime']) + # past_notes['dtime'] (1,1024) [1:]
            self.pitch_emb(past_tokens['pitch']) + # [:-1]
            self.dur_emb(past_tokens['dur']) + # [:-1]
            self.button_emb(past_tokens['button']) # [:]
        )  # [B, T, emb_dim] (dtime_emb + pitch_emb + dur_emb + but_emb) -> note embeddings
        '''
    
        # embedding dropout
        x = self.emb_dropout(x)

        # positional embeddings is inside the attention layers
        # x = x + self.pos_emb(positions)  # [B, T, d_model]

        # ¿? Create a causal mask or supply your custom mask if needed
        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        logits = self.to_logits(x) # (B, T (seq_len), Pitch_Vocab_size) (20, 1024, 128)

        if return_intermediates:
            return logits, intermediates

        return logits



class Encoder_no_dtime(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Encoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = False  # False for encoder
    ):
        super().__init__()
        #assert isinstance(attn_layers, AttentionLayers), 'attention layers must be one of Encoder or Decoder'

        #dim = attn_layers.dim # 2048
        #emb_dim = default(emb_dim, dim) # 2048
        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Separate embeddings for each feature.
        # vel and dur are not influencial to the contour, so we don't need to embed them
        #self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.input = nn.Linear(VOCAB_SIZE_PITCH + 1, dim) # (89, 128) # orignal implementation, one_hot encoding

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        #input_dim = dim  # one-hot pitch + dtime (continuous)
        #self.input_proj = nn.Linear(input_dim, dim)


        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,           
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal # False for encoder
                         )
        self.init_()

        # Linear layer
        self.to_logits = nn.Linear(dim, 1) # a continuous 1D button's axis
        # nn.Tanh()  # Forces output to [-1,1] range
        #self.softmax = nn.Softmax(dim=-1)

        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
        #nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        #nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        note_tokens: Dict[str, Tensor],
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):

        #B, T = note_tokens['dtime'].size()
        
        # Verify token ranges
        # Token validation
        # TESTING ALEX disabled token validation
        '''if torch.max(note_tokens['dtime']) >= VOCAB_SIZE_DTIME:
            raise ValueError(f"dtime token out of range: {torch.max(note_tokens['dtime'])} >= {VOCAB_SIZE_DTIME}")
        if torch.max(note_tokens['pitch']) >= VOCAB_SIZE_PITCH:
            raise ValueError(f"pitch token out of range: {torch.max(note_tokens['pitch'])} >= {VOCAB_SIZE_PITCH}")
        '''

        '''   
        # Forward the encoder - combine embeddings
        x = (
            self.dtime_emb(note_tokens['dtime']) +
            self.pitch_emb(note_tokens['pitch'])
        ) # [B, T, n_embd]'''
        '''inputs = [ 
        # Convert one-hot encoding to the same dtype as the model's parameters
            F.one_hot(note_tokens['pitch'], VOCAB_SIZE_PITCH).to(dtype=self.input.weight.dtype), 
        # Convert dtime to the same dtype as the model's parameters
            note_tokens['dtime'].unsqueeze(dim=2).to(dtype=self.input.weight.dtype),
        ]
        # concatenated along dimension 2 (the feature dimension), resulting in a combined tensor of shape (32,128,89) - 88 dimensions for the one-hot keys and 1 dimension for the delta time.
        # projection layer that map the combined representation to a shared embeeding space of dimension rnn_dim
        x = self.input(torch.cat(inputs, dim=2))'''
        # absolute positional embedding
        #x = self.token_emb(x) # (B, T(seq_len), D(emb_dim)) (20, 1024, 2048)

                # One-hot encode pitch for concatenation
        x = self.pitch_emb(note_tokens['pitch'])
        #pitch_onehot = F.one_hot(note_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        # Handle button, dtime, dur as continuous values
        #dtime= note_tokens['dtime'].float().unsqueeze(-1)
        # Concatenate all features as in original Piano Genie
        #concat_inputs = torch.cat([pitch, dtime], dim=-1)

        # Project concatenated inputs to embedding dimension
        #x = self.input_proj(pitch)

        # embedding dropout
        x = self.emb_dropout(x)

        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        out = self.to_logits(x) # (B, T (seq_len), 1) (20, 1024, 1)

        if return_intermediates:
            return out.squeeze(-1), intermediates

        return out.squeeze(-1) # (B, T (seq_len)) (20, 1024)
    
    ''' QUANTIZER '''
# autoregressive wrapper class
class AutoregressiveAutoencoder_no_dtime(Module):
    def __init__(
        self,
        encoder,
        decoder,
        cfg = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(self.cfg['num_buttons'])
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)
        encoder_context = {
            #'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, 1:], # includes current pitch
        } # (B, T)
        e = self.encoder(encoder_context) # encoder output (batch, seq_len) (2, 1024)
        b = self.quantizer(e) # generate buttons (batch, seq_len) (2, 1024), continuous values

        # Get current tokens (the last note_token)
        #current_dtime = note_tokens['dtime'][:,-1].unsqueeze(1)
        #current_button = b[:,-1].unsqueeze(1)
        #e = e.unsqueeze(1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        decoder_context = {
            #'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, :-1], # no current pitch 
            #'dur': note_tokens['dur'][:, :-1], # no current dur
            'button': b[:, :] # b.shape = (B, T) # includes current button
        } # (B, T)

        logits = self.decoder(decoder_context) # (B, T (seq_len), VOCAB_SIZE_PITCH) (2, 1024, 128)

        # Target should be the pitch at the current (last) position
        target = note_tokens['pitch'][:,1:]

        # Compute reconstruction loss (cross entropy between predicted and true pitches)
        #loss_recons = loss.forward(y, tgt)
        # Compute losses and update params
        # loss_recons = cross entropy loss between predicted pitch sample list and true pitch sample list
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index # 128 vocab_pitch_size
        )
        
        # flat all batches ??
        #loss_recons = F.cross_entropy(y.view(-1, PIANO_NUM_KEYS), tgt.view(-1)) 

        
        # Calculate contour penalty
        #"We also contribute a musically motivated regularization strategy which gives the model an 
        # awareness of melodic contour. By comparing the finite differences (musical intervals in semitones) 
        # of the input ∆x to the finite differences of the real-valued encoder output ∆encs(x), 
        # the Lcontour term encourages the encoder to produce "button contours" that match the shape 
        # of the input melodic contours."
            
        # This implements Lcontour = Σ max(1 − ∆x∆encs(x), 0)²:
        # Encourages button intervals to match piano note intervals in direction

        # Calculate differences between consecutive notes/latents
        # torch.diff(e, dim=1) = ∆encs(x) = e[:, 1:] - e[:, :-1]  # Button intervals
        # torch.diff(k, dim=1) = ∆x = (k[:, 1:] - k[:, :-1]).float()  # Piano note intervals
        
        # Penalizes when the product/quotient is less than the margin
        loss_contour_perc = 0
        if self.cfg['loss_contour_perc'] > 0: 
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'],
                e
            ).mean()
           
        loss_margin = 0
        if self.cfg['loss_margin'] > 0:
            loss_margin = margin_loss( e)

        loss_multi_step_perc = 0
        if self.cfg['loss_multi_step_perc'] > 0:
            # Add multi-step contour losses
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:,1:], 
                e,
                max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg['loss_interval_perc'] > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:,1:],
                e,
                max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg['loss_shape_perc'] > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            ).mean()

       # Improved Deviate Penalty
        loss_deviate = 0
        if self.cfg['loss_deviate'] > 0:
             loss_deviate = deviate_loss(
                note_tokens['pitch'],
                e
            )          
 
        loss_button_held = 0
        if self.cfg['loss_button_held'] > 0:
            # Soft button-held penalty using continuous e (keeps gradients)
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:,1:],
                e,
                self.cfg['num_buttons']
            )

        # Calculate normalized position loss
        loss_norm_pos = 0
        if self.cfg['loss_norm_pos'] > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:,1:],
                e,
                num_buttons=self.cfg['num_buttons'],
                window_size=5,
            )

        # Calculate pitch-button correlation loss
        loss_pitch_button = 0
        if self.cfg['loss_pitch_button'] > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            )

        # Calculate button concentration loss
        loss_button_concentration = 0
        if self.cfg['loss_button_concentration'] > 0:
            loss_button_concentration = button_concentration_loss(
                e,
                note_tokens,
                self.cfg['num_buttons']
            )

        # Windowed Pearson correlation between local pitch shape and e
        loss_window_corr = 0
        if self.cfg['loss_window_corr'] > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:,1:],
                e
            )

        # Saturated contour loss (allows button saturation at extremes)
        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'],
                e,
                self.cfg['num_buttons']
            )

        # Pitch extreme anchoring loss (ties high pitches to high buttons, low to low)
        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'],
                e
            )

        # Non-linear compression loss (more control in middle, less at extremes)
        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = companded_warp_loss(
                note_tokens['pitch'],
                e
            )

        # Latent velocity loss (makes buttons control pitch direction like LSTM)
        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'],
                e
            )

        # Drift regularization loss (rewards cumulative pitch motion in latent direction)
        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'],
                e
            )

        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg['loss_recons'] 
        
        loss_contour = 0
        if self.cfg['loss_contour'] > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg['loss_contour_perc'] * loss_contour_perc +
                self.cfg['loss_multi_step_perc'] * loss_multi_step_perc +
                self.cfg['loss_interval_perc'] * loss_interval_perc +
                self.cfg['loss_shape_perc'] * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg['loss_margin'] > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
            # Total loss
        
        if self.cfg['loss_deviate'] > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        
        if self.cfg['loss_button_held'] > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held

        # Add normalized position loss
        if self.cfg['loss_norm_pos'] > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos

        # Add pitch-button correlation loss
        if self.cfg['loss_pitch_button'] > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button


        # Add button concentration loss
        if self.cfg['loss_button_concentration'] > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration

        # Add windowed correlation loss (maximize corr -> minimize 1-corr)
        if self.cfg['loss_window_corr'] > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr

        # Add saturated contour loss
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour

        # Add pitch extreme anchoring loss
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring

        # Add non-linear compression loss
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression

        # Add latent velocity loss
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity

        # Add drift regularization loss
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        #loss_total = loss_recons
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,

            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,                        
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,

            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

        #return loss_total, acc
 
    @torch.inference_mode()
    def real_to_discrete(self, x, eps=1e-6):
        return self.quantizer.real_to_discrete(x, eps)
    
    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0,
            cache: Optional[LayerIntermediates] = None,
            use_cache: bool = False
            ):

        device = note_tokens['pitch'].device
        b = self.quantizer.discrete_to_real( note_tokens['button'])

        # B = batch size = 1
        # note_tokens suposed on gpu
        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -2:-1],
                'button': b[:, -1:]
            }
        else:
            decoder_context = {
                #'dtime': note_tokens['dtime'][:, 1:],
                'pitch': note_tokens['pitch'][:, :-1],
                #'dur': note_tokens['dur'][:, :-1],
                'button': b[:, 1:]
            } # (B, T)

        logits, intermediates = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        if use_cache:
            return next_token, intermediates
        return next_token

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor])  -> Tensor:
        
        # B = batch size = 1
        # note_tokens suposed on gpu
        # get:
        #    'dtime': note_tokens['dtime'][:, :] -> (B=1, T)
        #    'pitch': note_tokens['pitch'][:, :] -> (B=1, T)
                
        e = self.encoder(note_tokens) # encoder output (batch, seq_len)
        b = self.real_to_discrete(e) # generate buttons (batch, seq_len)

        #b = b[:, -1] # (B=1, 1)
        #b = b.unsqueeze(1).item()
        return b

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc


class AutoregressiveAutoencoder_no_dtime_joker(AutoregressiveAutoencoder_no_dtime):
    """Variant with a joker button (index = num_buttons) that teaches the decoder
    to predict pitch without button guidance. During training, ~joker_ratio of
    (melody) buttons are replaced with joker in consecutive blocks; if
    `note_tokens['channel']` is present, joker is applied only at timesteps whose
    current note is on MELODY_CHANNEL (melody), not on accompaniment. During
    inference, the performer alternates guided sequences with joker sequences."""

    JOKER_REAL_VALUE: float = 2.0  # Outside the normal [-1, 1] button range

    def __init__(
        self,
        encoder,
        decoder,
        cfg = None,
    ):
        super().__init__(encoder, decoder, cfg)
        self.joker_ratio: float = float(self.cfg.get('joker_ratio', 0.15))
        self.joker_button_idx: int = int(self.cfg['num_buttons'])

    def _make_joker_mask(
        self,
        B: int,
        T: int,
        device: torch.device,
        melody_eligible: Optional[Tensor] = None,
    ) -> Tensor:
        """Create a boolean mask with consecutive blocks of joker positions
        covering approximately self.joker_ratio of the sequence length
        (among eligible timesteps, if `melody_eligible` is given).
        Uses smoothed random noise + quantile thresholding to produce
        natural contiguous blocks (fully tensorized, no loops)."""
        noise = torch.rand(B, T, device=device)
        kernel_size: int = max(3, T // 20)
        kernel = torch.ones(1, 1, kernel_size, device=device) / kernel_size
        pad_left: int = kernel_size // 2
        pad_right: int = kernel_size - 1 - pad_left
        noise_padded = F.pad(noise.unsqueeze(1), (pad_left, pad_right), mode='reflect')
        smoothed = F.conv1d(noise_padded, kernel).squeeze(1).float()  # (B, T)
        if melody_eligible is not None:
            # Bias the quantile so ~joker_ratio of *melody* steps can become joker
            # (ineligible timesteps are forced low before thresholding)
            ineligible: Tensor = ~melody_eligible
            neg_fill: float = -1.0e9
            smoothed_for_q: Tensor = torch.where(
                ineligible, torch.full_like(smoothed, neg_fill, dtype=smoothed.dtype, device=smoothed.device), smoothed
            )
            threshold = torch.quantile(
                smoothed_for_q, 1.0 - self.joker_ratio, dim=1, keepdim=True
            )
            mask = (smoothed >= threshold) & melody_eligible
        else:
            threshold = torch.quantile(smoothed, 1.0 - self.joker_ratio, dim=1, keepdim=True)
            mask = smoothed >= threshold
        return mask

    def _buttons_discrete_to_real(self, button_discrete: Tensor) -> Tensor:
        """Convert discrete button indices to real values, mapping joker
        button (index = num_buttons) to JOKER_REAL_VALUE."""
        joker_mask = (button_discrete == self.joker_button_idx)
        safe_buttons = torch.where(joker_mask, torch.zeros_like(button_discrete), button_discrete)
        b = self.quantizer.discrete_to_real(safe_buttons)
        b = torch.where(joker_mask, torch.full_like(b, self.JOKER_REAL_VALUE), b)
        return b

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''

        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],
        } # (B, T)
        e = self.encoder(encoder_context) # encoder output (batch, seq_len)
        b = self.quantizer(e) # generate buttons (batch, seq_len), continuous values

        # During training, replace ~joker_ratio of buttons with joker value
        # in consecutive blocks to teach the decoder to predict without guidance.
        # When `channel` is in note_tokens, only steps aligned with
        # MELODY_CHANNEL (same indexing as `pitch[:, 1:]` for encoder) get joker.
        if self.training:
            melody_eligible: Optional[Tensor] = None
            ch: Optional[Tensor] = note_tokens.get('channel')
            if ch is not None:
                # Same length as b: one label per "current" note in encoder view (aligned with `pitch[:, 1:]`)
                melody_eligible = (ch[:, 1:] == MELODY_CHANNEL)
                T_b: int = b.shape[1]
                if melody_eligible.shape[1] < T_b:
                    pad_w: int = T_b - int(melody_eligible.shape[1])
                    melody_eligible = F.pad(melody_eligible, (0, pad_w), value=False)
                elif melody_eligible.shape[1] > T_b:
                    melody_eligible = melody_eligible[:, :T_b]
                melody_eligible = melody_eligible.to(device=b.device, dtype=torch.bool)
            joker_mask = self._make_joker_mask(
                b.shape[0], b.shape[1], b.device, melody_eligible
            )
            b = torch.where(joker_mask, torch.full_like(b, self.JOKER_REAL_VALUE), b)

        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1], # no current pitch
            'button': b[:, :] # b.shape = (B, T) # includes current button
        } # (B, T)

        logits = self.decoder(decoder_context) # (B, T (seq_len), VOCAB_SIZE_PITCH)

        # Target should be the pitch at the current (last) position
        target = note_tokens['pitch'][:,1:]

        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index
        )

        # Calculate contour penalty (all contour losses computed on original e, not joker-modified b)
        loss_contour_perc = 0
        if self.cfg['loss_contour_perc'] > 0: 
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'],
                e
            ).mean()
           
        loss_margin = 0
        if self.cfg['loss_margin'] > 0:
            loss_margin = margin_loss( e)

        loss_multi_step_perc = 0
        if self.cfg['loss_multi_step_perc'] > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:,1:], 
                e,
                max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg['loss_interval_perc'] > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:,1:],
                e,
                max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg['loss_shape_perc'] > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            ).mean()

       # Improved Deviate Penalty
        loss_deviate = 0
        if self.cfg['loss_deviate'] > 0:
             loss_deviate = deviate_loss(
                note_tokens['pitch'],
                e
            )          
 
        loss_button_held = 0
        if self.cfg['loss_button_held'] > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:,1:],
                e,
                self.cfg['num_buttons']
            )

        # Calculate normalized position loss
        loss_norm_pos = 0
        if self.cfg['loss_norm_pos'] > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:,1:],
                e,
                num_buttons=self.cfg['num_buttons'],
                window_size=5,
            )

        # Calculate pitch-button correlation loss
        loss_pitch_button = 0
        if self.cfg['loss_pitch_button'] > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            )

        # Calculate button concentration loss
        loss_button_concentration = 0
        if self.cfg['loss_button_concentration'] > 0:
            loss_button_concentration = button_concentration_loss(
                e,
                note_tokens,
                self.cfg['num_buttons']
            )

        # Windowed Pearson correlation between local pitch shape and e
        loss_window_corr = 0
        if self.cfg['loss_window_corr'] > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:,1:],
                e
            )

        # Saturated contour loss (allows button saturation at extremes)
        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'],
                e,
                self.cfg['num_buttons']
            )

        # Pitch extreme anchoring loss (ties high pitches to high buttons, low to low)
        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'],
                e
            )

        # Non-linear compression loss (more control in middle, less at extremes)
        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = companded_warp_loss(
                note_tokens['pitch'],
                e
            )

        # Latent velocity loss (makes buttons control pitch direction like LSTM)
        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'],
                e
            )

        # Drift regularization loss (rewards cumulative pitch motion in latent direction)
        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'],
                e
            )

        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg['loss_recons'] 
        
        loss_contour = 0
        if self.cfg['loss_contour'] > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg['loss_contour_perc'] * loss_contour_perc +
                self.cfg['loss_multi_step_perc'] * loss_multi_step_perc +
                self.cfg['loss_interval_perc'] * loss_interval_perc +
                self.cfg['loss_shape_perc'] * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg['loss_margin'] > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
        
        if self.cfg['loss_deviate'] > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        
        if self.cfg['loss_button_held'] > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held

        # Add normalized position loss
        if self.cfg['loss_norm_pos'] > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos

        # Add pitch-button correlation loss
        if self.cfg['loss_pitch_button'] > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button

        # Add button concentration loss
        if self.cfg['loss_button_concentration'] > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration

        # Add windowed correlation loss (maximize corr -> minimize 1-corr)
        if self.cfg['loss_window_corr'] > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr

        # Add saturated contour loss
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour

        # Add pitch extreme anchoring loss
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring

        # Add non-linear compression loss
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression

        # Add latent velocity loss
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity

        # Add drift regularization loss
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,

            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,                        
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,

            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0,
            cache: Optional[LayerIntermediates] = None,
            use_cache: bool = False
            ):

        device = note_tokens['pitch'].device
        b = self._buttons_discrete_to_real(note_tokens['button'])

        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -2:-1],
                'button': b[:, -1:]
            }
        else:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, :-1],
                'button': b[:, 1:]
            } # (B, T)

        logits, intermediates = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        next_token = next_token.item()
        
        if use_cache:
            return next_token, intermediates
        return next_token


class Decoder_no_dtime_anticipation(Decoder_no_dtime):
    """
    Decoder with anticipation support for user-injected MIDI notes.
    Adds an anticipated-pitch embedding (separate from the regular pitch embedding,
    analogous to the CONTROL_OFFSET vocabulary in the Anticipatory Music Transformer)
    and a mode embedding (AR=0 / ANTIC=1).

    When antic_mask is all zeros the behaviour degrades to Decoder_no_dtime.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        dim: int = self.emb_dim
        self.antic_pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        self.mode_emb = nn.Embedding(2, dim)
        nn.init.kaiming_normal_(self.antic_pitch_emb.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        past_tokens keys: 'pitch', 'button', 'antic_pitch', 'antic_mask', 'mode'
        """
        pitch = self.pitch_emb(past_tokens['pitch'])            # [B, T, dim]
        button = past_tokens['button'].float().unsqueeze(-1)     # [B, T, 1]

        # Anticipated pitch signal (additive, zeroed where antic_mask == 0)
        antic_emb = self.antic_pitch_emb(past_tokens['antic_pitch'])       # [B, T, dim]
        antic_mask_val = past_tokens['antic_mask'].float().unsqueeze(-1)   # [B, T, 1]
        pitch = pitch + antic_emb * antic_mask_val

        # Mode embedding broadcast to all positions
        mode_signal = self.mode_emb(past_tokens['mode']).unsqueeze(1)      # [B, 1, dim]
        pitch = pitch + mode_signal

        concat_inputs = torch.cat([pitch, button], dim=-1)
        x = self.input_proj(concat_inputs)

        x = self.emb_dropout(x)

        x, intermediates = self.attn_layers(
            x, mask=mask, mems=mems, cache=cache,
            return_hiddens=True, seq_start_pos=seq_start_pos, **kwargs
        )

        logits = self.to_logits(x)   # [B, T, VOCAB_SIZE_PITCH]

        if return_intermediates:
            return logits, intermediates
        return logits


class AE_antic(AutoregressiveAutoencoder_no_dtime):
    """
    Piano-Genie autoencoder with Anticipatory-Music-Transformer-style
    anticipation for user-injected MIDI notes.

    During training, random target positions are designated as "controls"
    (user-injected pitches). Their pitch values are revealed to the decoder
    *delta* positions early via a dedicated anticipated-pitch embedding, so
    the model learns to steer its autoregressive trajectory toward the
    upcoming injected note.

    ── Minimum delta analysis ──
    In a causal Transformer every position can attend to all earlier
    positions in a single forward pass (across all depth layers).
    Therefore the anticipation signal placed at position j is immediately
    available at positions j+1, j+2, … through standard causal attention.

    The minimum number of *gap notes* the model must generate before the
    injected note is placed equals **1** (MIN_DELTA = 1):

      • delta = 0  →  no anticipation, no gap → the injected pitch appears
        without warning → breaks causal coherence (this is the original
        problem).
      • delta = 1  →  the anticipation appears at position j; the model
        generates *one* bridge note at j+1 with full awareness of the
        upcoming injection; at j+2 the injected note is placed.  The
        context  …, p_j, bridge, X  is causally coherent because `bridge`
        was produced knowing X was coming.
      • delta > 1  →  more bridge notes, smoother melodic transitions,
        but longer wait before the user can switch back to button mode.

    Larger delta improves transition quality but increases latency.
    Recommended starting point: 2-4.

    ── Training augmentation strategies (matching the paper §3.2) ──
    Per batch element one of three strategies is selected at random:
      0. No anticipation (pure AR) - so the model still works without controls.
      1. Random anticipation - each position independently becomes a control.
      2. Span anticipation  - a contiguous phrase becomes a control span
         (simulates a user playing several consecutive notes).

    Config keys (all optional, sensible defaults provided):
      anticipation_delta      - lookahead in note positions  (default 4)
      anticipation_rate       - per-position control probability for random mode  (default 0.15)
      ar_prob                 - probability of pure-AR strategy  (default 0.5)
      random_prob             - probability of random-control strategy  (default 0.25)
          (span_prob = 1 - ar_prob - random_prob)
      anticipation_min_span   - minimum span length in positions  (default 5)
      anticipation_max_span   - maximum span length in positions  (default 20)
    """

    MIN_DELTA: int = 4

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,   # Decoder_no_dtime_anticipation
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(encoder, decoder, cfg)
        self.delta: int = int(self.cfg.get('anticipation_delta', 4))
        assert self.delta >= self.MIN_DELTA, (
            f"anticipation_delta must be >= {self.MIN_DELTA}, got {self.delta}"
        )
        self.control_rate: float = float(self.cfg.get('anticipation_rate', 0.15))
        # Per-strategy probabilities (must sum to 1.0)
        self.ar_prob: float = float(self.cfg.get('ar_prob', 0.5))
        self.random_prob: float = float(self.cfg.get('random_prob', 0.25))
        # span_prob is implicit: 1.0 - ar_prob - random_prob
        # Span anticipation parameters
        self.min_span: int = int(self.cfg.get('anticipation_min_span', 5))
        self.max_span: int = int(self.cfg.get('anticipation_max_span', 20))

    # ------------------------------------------------------------------ #
    #  Training augmentation                                               #
    # ------------------------------------------------------------------ #

    def _build_anticipation(
        self,
        target: Tensor,     # [B, T]  target pitches
        B: int,
        T: int,
        device: torch.device,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Build anticipation tensors for one training batch (pure tensor ops).

        Three augmentation strategies are selected per batch element:
          0 – No anticipation  (pure AR, probability = ar_prob)
          1 – Random controls  (each position independently, probability = random_prob)
          2 – Span controls    (contiguous phrase, probability = 1 − ar_prob − random_prob)

        For each control at target index j (j >= delta) the anticipated
        pitch is placed at decoder index j − delta so the model sees it
        delta steps before the control position.

        Returns
        -------
        antic_pitch      : LongTensor  [B, T]  anticipated pitch values (0 where inactive)
        antic_mask_tensor: FloatTensor  [B, T]  1.0 at positions carrying an anticipation signal
        mode             : LongTensor  [B]      0 = autoregressive, 1 = anticipation
        """
        roll: Tensor = torch.rand(B, device=device)
        # strategy: 0 = AR, 1 = random, 2 = span
        strategy: Tensor = torch.where(
            roll < self.ar_prob,
            torch.zeros(B, dtype=torch.long, device=device),
            torch.where(
                roll < self.ar_prob + self.random_prob,
                torch.ones(B, dtype=torch.long, device=device),
                2 * torch.ones(B, dtype=torch.long, device=device),
            )
        )                                                                      # [B]
        mode: Tensor = (strategy > 0).long()                                   # [B]

        control_mask: Tensor = torch.zeros(B, T, dtype=torch.bool, device=device)

        # ── Strategy 1: random controls ──
        random_ctrl: Tensor = (torch.rand(B, T, device=device) < self.control_rate)
        is_random: Tensor = (strategy == 1).unsqueeze(1)                       # [B, 1]
        control_mask = control_mask | (random_ctrl & is_random)

        # ── Strategy 2: span controls (one contiguous span per element) ──
        safe_hi: int = max(T - self.min_span, self.delta + 1)
        span_start: Tensor = torch.randint(
            self.delta, safe_hi, (B,), device=device
        )                                                                      # [B]
        span_len: Tensor = torch.randint(
            self.min_span, self.max_span + 1, (B,), device=device
        )                                                                      # [B]
        positions: Tensor = torch.arange(T, device=device).unsqueeze(0)        # [1, T]
        span_ctrl: Tensor = (
            (positions >= span_start.unsqueeze(1)) &
            (positions < (span_start + span_len).unsqueeze(1))
        )                                                                      # [B, T]
        is_span: Tensor = (strategy == 2).unsqueeze(1)                         # [B, 1]
        control_mask = control_mask | (span_ctrl & is_span)

        # ── Common: positions < delta can't be anticipated ──
        control_mask[:, :self.delta] = False

        # ── Build antic_pitch / antic_mask from control_mask ──
        antic_pitch: Tensor = torch.zeros(B, T, dtype=torch.long, device=device)
        antic_mask_tensor: Tensor = torch.zeros(B, T, device=device)

        if self.delta < T:
            antic_len: int = T - self.delta
            # Controls at target positions [delta, T) → antic at positions [0, T−delta)
            ctrl_slice: Tensor = control_mask[:, self.delta:]      # [B, antic_len]
            pitch_slice: Tensor = target[:, self.delta:]           # [B, antic_len]

            antic_pitch[:, :antic_len] = torch.where(
                ctrl_slice, pitch_slice, torch.zeros_like(pitch_slice)
            )
            antic_mask_tensor[:, :antic_len] = ctrl_slice.float()

        return antic_pitch, antic_mask_tensor, mode

    # ------------------------------------------------------------------ #
    #  Training forward                                                    #
    # ------------------------------------------------------------------ #

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        B: int = note_tokens['pitch'].shape[0]
        T: int = note_tokens['pitch'].shape[1] - 1
        device: torch.device = note_tokens['pitch'].device

        # ── encoder → buttons (identical to base) ──
        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],
        } # (B, T)
        e = self.encoder(encoder_context)
        b = self.quantizer(e)

        # ── anticipation augmentation (NEW) ──
        target = note_tokens['pitch'][:, 1:]  # [B, T]
        antic_pitch, antic_mask_tensor, mode = self._build_anticipation(
            target, B, T, device
        )

        # ── decoder context (adds anticipation channels) ──
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],
            'button': b[:, :],
            'antic_pitch': antic_pitch,
            'antic_mask': antic_mask_tensor,
            'mode': mode,
        } # (B, T)

        logits = self.decoder(decoder_context)

        # ── losses (identical to base AutoregressiveAutoencoder_no_dtime) ──

        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index # 128 vocab_pitch_size
        )
        
        # Calculate contour penalty
        #"We also contribute a musically motivated regularization strategy which gives the model an 
        # awareness of melodic contour. By comparing the finite differences (musical intervals in semitones) 
        # of the input ∆x to the finite differences of the real-valued encoder output ∆encs(x), 
        # the Lcontour term encourages the encoder to produce "button contours" that match the shape 
        # of the input melodic contours."
            
        # This implements Lcontour = Σ max(1 − ∆x∆encs(x), 0)²:
        # Encourages button intervals to match piano note intervals in direction

        # Calculate differences between consecutive notes/latents
        # torch.diff(e, dim=1) = ∆encs(x) = e[:, 1:] - e[:, :-1]  # Button intervals
        # torch.diff(k, dim=1) = ∆x = (k[:, 1:] - k[:, :-1]).float()  # Piano note intervals
        
        # Penalizes when the product/quotient is less than the margin
        loss_contour_perc = 0
        if self.cfg['loss_contour_perc'] > 0: 
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'],
                e
            ).mean()
           
        loss_margin = 0
        if self.cfg['loss_margin'] > 0:
            loss_margin = margin_loss( e)

        loss_multi_step_perc = 0
        if self.cfg['loss_multi_step_perc'] > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:,1:], 
                e,
                max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg['loss_interval_perc'] > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:,1:],
                e,
                max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg['loss_shape_perc'] > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            ).mean()

       # Improved Deviate Penalty
        loss_deviate = 0
        if self.cfg['loss_deviate'] > 0:
             loss_deviate = deviate_loss(
                note_tokens['pitch'],
                e
            )          
 
        loss_button_held = 0
        if self.cfg['loss_button_held'] > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:,1:],
                e,
                self.cfg['num_buttons']
            )

        loss_norm_pos = 0
        if self.cfg['loss_norm_pos'] > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:,1:],
                e,
                num_buttons=self.cfg['num_buttons'],
                window_size=5,
            )

        loss_pitch_button = 0
        if self.cfg['loss_pitch_button'] > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            )

        loss_button_concentration = 0
        if self.cfg['loss_button_concentration'] > 0:
            loss_button_concentration = button_concentration_loss(
                e,
                note_tokens,
                self.cfg['num_buttons']
            )

        loss_window_corr = 0
        if self.cfg['loss_window_corr'] > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:,1:],
                e
            )

        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'],
                e,
                self.cfg['num_buttons']
            )

        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'],
                e
            )

        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = companded_warp_loss(
                note_tokens['pitch'],
                e
            )

        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'],
                e
            )

        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'],
                e
            )

        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg['loss_recons'] 
        
        loss_contour = 0
        if self.cfg['loss_contour'] > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg['loss_contour_perc'] * loss_contour_perc +
                self.cfg['loss_multi_step_perc'] * loss_multi_step_perc +
                self.cfg['loss_interval_perc'] * loss_interval_perc +
                self.cfg['loss_shape_perc'] * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg['loss_margin'] > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
            # Total loss
        
        if self.cfg['loss_deviate'] > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        
        if self.cfg['loss_button_held'] > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held

        if self.cfg['loss_norm_pos'] > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos

        if self.cfg['loss_pitch_button'] > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button


        if self.cfg['loss_button_concentration'] > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration

        if self.cfg['loss_window_corr'] > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr

        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour

        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring

        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression

        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity

        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        #loss_total = loss_recons
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,

            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,                        
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,

            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        temperature: float = 1.0,
    ) -> int:
        """
        Generate next pitch, optionally conditioned on anticipated notes.

        note_tokens must contain 'pitch' and 'button' (same as base).
        It may also contain:
          'antic_pitch' [B, N]  – anticipated pitch values (same length as 'pitch')
          'antic_mask'  [B, N]  – 1.0 where anticipation is active
          'mode'        [B]     – 0 = AR, 1 = anticipation

        If the anticipation keys are absent, pure autoregressive mode is used.
        """
        device: torch.device = note_tokens['pitch'].device
        B: int = note_tokens['pitch'].shape[0]
        b: Tensor = self.quantizer.discrete_to_real(note_tokens['button'])

        # Anticipation tensors (default to no-anticipation when absent)
        T_dec: int = note_tokens['pitch'].shape[1] - 1
        if 'antic_pitch' in note_tokens:
            antic_pitch: Tensor = note_tokens['antic_pitch'][:, :-1]
            antic_mask: Tensor  = note_tokens['antic_mask'][:, :-1]
            mode: Tensor        = note_tokens['mode']
        else:
            antic_pitch = torch.zeros(B, T_dec, dtype=torch.long, device=device)
            antic_mask  = torch.zeros(B, T_dec, device=device)
            mode        = torch.zeros(B, dtype=torch.long, device=device)

        decoder_context: Dict[str, Tensor] = {
            'pitch':       note_tokens['pitch'][:, :-1],
            'button':      b[:, 1:],
            'antic_pitch': antic_pitch,
            'antic_mask':  antic_mask,
            'mode':        mode,
        }

        logits, _ = self.decoder(
            decoder_context,
            return_intermediates=True,
            cache=None,
            seq_start_pos=None,
        )

        logits = logits[:, -1]  # [B, vocab_size]
        probs: Tensor = F.softmax(logits / temperature, dim=-1)
        next_token: Tensor = torch.multinomial(probs, 1)
        return next_token.item()

    @torch.inference_mode()
    def gen_anticipation_gap(
        self,
        pitch_history: Tensor,      # [1, N]  all generated pitches so far
        button_history: Tensor,     # [1, N]  discrete buttons so far
        injected_pitch: int,        # user's MIDI note to inject
        temperature: float = 1.0,
    ) -> Tuple[Tensor, Tensor]:
        """
        Two-phase gap filling for button → note-injection mode transition.

        Phase 1 – Generate *delta* bridge pitches auto-regressively while
        holding the last user button and broadcasting the anticipation
        signal for the upcoming injected pitch.  These pitches are NOT
        played; they maintain context coherence.

        Phase 2 – Run the encoder on the full pitch sequence (history +
        gap + injected note) to compute coherent discrete buttons for the
        gap positions AND the injected note.  This keeps the button
        trajectory consistent so subsequent generation (in either mode)
        sees a valid past context.

        Parameters
        ----------
        pitch_history  : LongTensor [1, N]  pitches generated so far
        button_history : LongTensor [1, N]  discrete buttons so far
        injected_pitch : int                the user's MIDI note
        temperature    : float              sampling temperature for gap pitches

        Returns
        -------
        gap_pitches : LongTensor [delta]       bridge pitch values (unplayed)
        gap_buttons : LongTensor [delta + 1]   discrete buttons for gap + injected note

        After calling, the caller should extend their histories:
          pitch_history  = cat([pitch_history, gap_pitches, injected_pitch])
          button_history = cat([button_history, gap_buttons])
        """
        device: torch.device = pitch_history.device
        delta: int = self.delta
        N: int = pitch_history.shape[1]

        held_button: Tensor = button_history[:, -1:]              # [1, 1]

        # The anticipation signal lives at position N-1 (last position of
        # the original context) throughout gap generation.
        antic_pos: int = N - 1

        cur_pitch: Tensor = pitch_history.clone()                 # [1, N]
        cur_button: Tensor = button_history.clone()               # [1, N]
        gap_pitches_list: List[int] = []

        # ── Phase 1: generate delta gap pitches with held button ──
        for _ in range(delta):
            # Extend by one placeholder position
            cur_pitch = torch.cat(
                [cur_pitch, torch.zeros(1, 1, dtype=torch.long, device=device)], dim=1
            )
            cur_button = torch.cat([cur_button, held_button], dim=1)

            L: int = cur_pitch.shape[1]

            # Build anticipation tensors (same length as cur_pitch)
            antic_pitch_t: Tensor = torch.zeros(1, L, dtype=torch.long, device=device)
            antic_mask_t: Tensor = torch.zeros(1, L, device=device)
            antic_pitch_t[0, antic_pos] = injected_pitch
            antic_mask_t[0, antic_pos] = 1.0
            mode_t: Tensor = torch.ones(1, dtype=torch.long, device=device)

            gen_tokens: Dict[str, Tensor] = {
                'pitch':       cur_pitch,
                'button':      cur_button,
                'antic_pitch': antic_pitch_t,
                'antic_mask':  antic_mask_t,
                'mode':        mode_t,
            }

            next_p: int = self.gen_pitch_token(gen_tokens, temperature=temperature)
            gap_pitches_list.append(next_p)

            # Replace placeholder with the generated pitch
            cur_pitch[0, -1] = next_p

        # Append the injected note
        cur_pitch = torch.cat(
            [cur_pitch, torch.tensor([[injected_pitch]], dtype=torch.long, device=device)], dim=1
        )                                                         # [1, N + delta + 1]

        # ── Phase 2: encoder → coherent buttons for gap + injected note ──
        # Training convention: encoder receives pitch[:, 1:] (the targets).
        # gen_buttons passes note_tokens directly to the encoder, so we
        # replicate the training shift here.
        encoder_input: Dict[str, Tensor] = {'pitch': cur_pitch[:, 1:]}
        all_buttons: Tensor = self.gen_buttons(encoder_input)     # [1, N + delta]

        # In the encoder output, gap positions start at index N-1:
        #   encoder_input[0] = pitch[1], ..., encoder_input[N-2] = pitch[N-1],
        #   encoder_input[N-1] = g_1,   ..., encoder_input[N-1+delta] = X
        gap_start_enc: int = N - 1
        gap_buttons: Tensor = all_buttons[0, gap_start_enc:]     # [delta + 1]

        gap_pitches_tensor: Tensor = torch.tensor(
            gap_pitches_list, dtype=torch.long, device=device
        )

        return gap_pitches_tensor, gap_buttons

    @torch.inference_mode()
    def gen_anticipation_bridge_step(
        self,
        context_pitch: Tensor,      # [1, L]  = [history(N), g_1..g_{k-1}]
        context_button: Tensor,     # [1, L]  discrete buttons for those positions
        injected_pitch: int,        # anticipation target (first injected note); < 0 → plain AR
        antic_pos: int,             # index carrying the anticipation signal (= N-1)
        cond_button: int,           # conditioning button for THIS bridge position
        temperature: float = 1.0,
        antic_strength: float = 2.0,
    ) -> int:
        """
        Generate ONE bridge pitch for *incremental* gap filling (single
        forward pass), so the per-keypress latency during a button →
        injection transition stays at one inference instead of the
        `delta + 1` passes spent by the batched `gen_anticipation_gap`.

        This reproduces a single iteration of `gen_anticipation_gap`'s
        Phase-1 loop:
          • the anticipation of `injected_pitch` is broadcast at `antic_pos`
            (the last original-context position), exactly as in the batched
            version (causal attention exposes it to every later bridge);
          • `cond_button` replaces the held last-user button so the gap can
            follow the melodic-shape tendency from the last generated note
            toward the first injected note instead of a flat held button.

        The caller maintains the growing context (`[history, g_1..g_{k-1}]`)
        and the interpolated button trajectory, appending the returned pitch
        after each call.  Once `delta` bridges have been produced the caller
        lays out `[history, g_1..g_delta, X_1..X_m]` and recomputes coherent
        buttons with the encoder (see `gen_buttons`).

        Parameters
        ----------
        context_pitch  : LongTensor [1, L]  history + bridges generated so far
        context_button : LongTensor [1, L]  discrete buttons for `context_pitch`
        injected_pitch : int                anticipation target (< 0 disables it)
        antic_pos      : int                position of the anticipation signal
        cond_button    : int                discrete button for the new bridge
        temperature    : float              sampling temperature
        antic_strength : float              side-channel scale for injected pitch (>1.0 boosts)

        Returns
        -------
        next_pitch : int   the generated bridge pitch (unplayed)
        """
        device: torch.device = context_pitch.device

        # Extend by one placeholder position + its conditioning button.
        cur_pitch: Tensor = torch.cat(
            [context_pitch, torch.zeros(1, 1, dtype=torch.long, device=device)], dim=1
        )
        cur_button: Tensor = torch.cat(
            [
                context_button,
                torch.full((1, 1), cond_button, dtype=torch.long, device=device),
            ],
            dim=1,
        )

        L: int = cur_pitch.shape[1]

        # Build anticipation tensors (same length as cur_pitch).
        antic_pitch_t: Tensor = torch.zeros(1, L, dtype=torch.long, device=device)
        antic_mask_t: Tensor = torch.zeros(1, L, device=device)
        if injected_pitch >= 0:
            antic_pitch_t[0, antic_pos] = injected_pitch
            antic_mask_t[0, antic_pos] = antic_strength
        mode_t: Tensor = torch.ones(1, dtype=torch.long, device=device)

        gen_tokens: Dict[str, Tensor] = {
            'pitch':       cur_pitch,
            'button':      cur_button,
            'antic_pitch': antic_pitch_t,
            'antic_mask':  antic_mask_t,
            'mode':        mode_t,
        }

        next_p: int = self.gen_pitch_token(gen_tokens, temperature=temperature)
        return next_p


class Decoder_only_no_dtime(Module):
    def __init__(
        self,
        decoder, # Decoder_no_dtime
        cfg = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1], # no current pitch 
        } # (B, T)

        logits = self.decoder(decoder_context) # (B, T (seq_len), VOCAB_SIZE_PITCH) (2, 1024, 128)

        # Target should be the pitch at the current (last) position
        target = note_tokens['pitch'][:,1:]

        # Compute reconstruction loss (cross entropy between predicted and true pitches)
        #loss_recons = loss.forward(y, tgt)
        # Compute losses and update params
        # loss_recons = cross entropy loss between predicted pitch sample list and true pitch sample list
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index # 128 vocab_pitch_size
        )
        
        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons 
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,

            'loss_margin': torch.tensor(0.0),
            'loss_deviate': torch.tensor(0.0),
            'loss_button_held': torch.tensor(0.0),
            'loss_norm_pos': torch.tensor(0.0),
            'loss_pitch_button': torch.tensor(0.0),
            'loss_button_concentration': torch.tensor(0.0),                        
            'loss_window_corr': torch.tensor(0.0),
            'loss_contour': torch.tensor(0.0),
        }
        #loss_total = loss_recons
        acc = self.compute_accuracy(logits, target)
        
        return loss, acc

        #return loss_total, acc
 
    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0
            ):

        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],
        } # (B, T)

        logits, _ = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = None,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        return next_token

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc

class Encoder_antic(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Encoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = False  # False for encoder
    ):
        super().__init__()
        #assert isinstance(attn_layers, AttentionLayers), 'attention layers must be one of Encoder or Decoder'

        #dim = attn_layers.dim # 2048
        #emb_dim = default(emb_dim, dim) # 2048
        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Separate embeddings for each feature.
        # vel and dur are not influencial to the contour, so we don't need to embed them
        #self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.input = nn.Linear(VOCAB_SIZE_PITCH + 1, dim) # (89, 128) # orignal implementation, one_hot encoding

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        input_dim = dim + 1  # pitch + dtime 
        self.input_proj = nn.Linear(input_dim, dim)


        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,           
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal # False for encoder
                         )
        self.init_()

        # Linear layer
        self.to_logits = nn.Linear(dim, 1) # a continuous 1D button's axis
        # nn.Tanh()  # Forces output to [-1,1] range
        #self.softmax = nn.Softmax(dim=-1)

        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
        #nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        note_tokens: Dict[str, Tensor],
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):

        #B, T = note_tokens['dtime'].size()
        
        # Verify token ranges
        # Token validation
        # TESTING ALEX disabled token validation
        '''if torch.max(note_tokens['dtime']) >= VOCAB_SIZE_DTIME:
            raise ValueError(f"dtime token out of range: {torch.max(note_tokens['dtime'])} >= {VOCAB_SIZE_DTIME}")
        if torch.max(note_tokens['pitch']) >= VOCAB_SIZE_PITCH:
            raise ValueError(f"pitch token out of range: {torch.max(note_tokens['pitch'])} >= {VOCAB_SIZE_PITCH}")
        '''

        '''   
        # Forward the encoder - combine embeddings
        x = (
            self.dtime_emb(note_tokens['dtime']) +
            self.pitch_emb(note_tokens['pitch'])
        ) # [B, T, n_embd]'''
        '''inputs = [ 
        # Convert one-hot encoding to the same dtype as the model's parameters
            F.one_hot(note_tokens['pitch'], VOCAB_SIZE_PITCH).to(dtype=self.input.weight.dtype), 
        # Convert dtime to the same dtype as the model's parameters
            note_tokens['dtime'].unsqueeze(dim=2).to(dtype=self.input.weight.dtype),
        ]
        # concatenated along dimension 2 (the feature dimension), resulting in a combined tensor of shape (32,128,89) - 88 dimensions for the one-hot keys and 1 dimension for the delta time.
        # projection layer that map the combined representation to a shared embeeding space of dimension rnn_dim
        x = self.input(torch.cat(inputs, dim=2))'''
        # absolute positional embedding
        #x = self.token_emb(x) # (B, T(seq_len), D(emb_dim)) (20, 1024, 2048)

                # One-hot encode pitch for concatenation
        pitch = self.pitch_emb(note_tokens['pitch'])
        #dtime= self.dtime_emb(note_tokens['dtime'])
        #pitch_onehot = F.one_hot(note_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        # Handle button, dtime, dur as continuous values
        dtime= note_tokens['dtime'].float().unsqueeze(-1)
        # Concatenate all features as in original Piano Genie
        concat_inputs = torch.cat([pitch, dtime], dim=-1)

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs)

        # embedding dropout
        x = self.emb_dropout(x)

        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        out = self.to_logits(x) # (B, T (seq_len), 1) (20, 1024, 1)

        if return_intermediates:
            return out.squeeze(-1), intermediates

        return out.squeeze(-1) # (B, T (seq_len)) (20, 1024)
    

class Decoder_melody(nn.Module):
    """
    Decoder for melody generation using arrow guidance instead of learned buttons.
    Accepts previous pitches and arrow directions to predict next pitch.
    
    Arrows are treated as continuous scalar values (like buttons in Decoder_no_dtime)
    to preserve their ordinal relationship: 0 < 1 < 2 < 3 < 4 < 5 < 6
    (from "large down" to "large up").
    
    Pitch history dropout: During training, randomly zeros out pitch embeddings to force
    the model to rely more on arrow guidance. This prevents the model from ignoring arrows
    and just predicting autoregressively from pitch history alone.
    """
    def __init__(
        self,
        *,
        max_seq_len: int,  # SEQ_LEN
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        pitch_history_dropout: float = 0.0,  # Dropout rate for pitch embeddings (0.0-1.0)
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True  # True for decoder
    ):
        super().__init__()
        
        self.emb_dim = dim # 2048
        self.max_seq_len = max_seq_len
        self.pitch_history_dropout = pitch_history_dropout  # Store for use in forward()
        
        # Embedding for pitch only (arrows are treated as continuous scalars)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        
        # Arrow Embedding (Stronger conditioning)
        # 0-6: fine arrows (specific intervals)
        # Arrow 3 (stay) is shared between fine and coarse modes
        self.arrow_emb = nn.Embedding(7, dim)
        
        # OLD: No arrow_emb - arrows are continuous scalars like buttons in original
        # Input projection for concatenated features
        # pitch embedding (dim) + arrow scalar (1)
        # input_dim = dim + 1  # pitch_emb + arrow (continuous scalar)
        # self.input_proj = nn.Linear(input_dim, dim)
        
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )
        
        self.init_()
        
        # Output projection to pitch logits
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)        
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self):
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.arrow_emb.weight)
        # nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains 'pitch' and 'arrow'
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward pass.
        Returns logits of shape [B, T, VOCAB_SIZE_PITCH],
        predicting the pitch at every time step.
        
        Args:
            past_tokens: Dict with 'pitch' [B, T] and 'arrow' [B, T]
                - pitch: integer tensor with MIDI pitch values (0-127)
                - arrow: integer tensor with arrow indices (0-6)
        """
        # Embed pitch
        pitch = self.pitch_emb(past_tokens['pitch'])  # [B, T, dim]
        
        # PITCH HISTORY DROPOUT: During training, randomly zero out pitch embeddings
        # to force the model to rely more on arrow guidance.
        # A zero embedding vector is distinct from any learned pitch embedding,
        # so the model learns: "zero = unknown pitch, trust the arrow"
        if self.training and self.pitch_history_dropout > 0:
            # Create random mask: keep_prob of positions are kept (1), rest are zeroed (0)
            keep_prob = 1.0 - self.pitch_history_dropout
            mask_shape = (pitch.shape[0], pitch.shape[1], 1)  # [B, T, 1] for broadcasting
            keep_mask = (torch.rand(mask_shape, device=pitch.device) < keep_prob).float()
            pitch = pitch * keep_mask  # Zero out dropped positions
        
        # NEW: Embed arrows (Strong conditioning)
        # Cast to long to ensure it works with nn.Embedding
        arrow = self.arrow_emb(past_tokens['arrow'].long()) # [B, T, dim]
        
        # Combine by addition
        x = pitch + arrow
        
        # OLD: Treat arrow as continuous scalar (preserves ordinal relationship)
        # This matches the original Decoder_no_dtime approach for buttons
        # arrow = past_tokens['arrow'].float().unsqueeze(-1)  # [B, T, 1]
        
        # Concatenate pitch embedding with arrow scalar
        # concat_inputs = torch.cat([pitch, arrow], dim=-1)  # [B, T, dim+1]
        
        # Project to model dimension
        # x = self.input_proj(concat_inputs)  # [B, T, dim]
        
        # Apply dropout
        x = self.emb_dropout(x)
        
        # Pass through attention layers
        x, intermediates = self.attn_layers(
            x, 
            mask=mask, 
            mems=mems, 
            cache=cache, 
            return_hiddens=True, 
            seq_start_pos=seq_start_pos, 
            **kwargs
        )
        
        # Project to pitch logits
        logits = self.to_logits(x)  # [B, T, VOCAB_SIZE_PITCH]
        
        if return_intermediates:
            return logits, intermediates
        
        return logits


class AutoregressiveAutoencoder_melody(Module):
    """
    Autoencoder for melody generation using deterministic arrow guidance.
    Instead of learning a latent button space, arrows are directly extracted
    from pitch differences and used to guide the decoder.
    
    Arrow mapping based on pitch differences (dPitch):
        a=0: dPitch <= -8 (large descending jump)
        a=1: -7 <= dPitch <= -3 (medium descending)
        a=2: -2 <= dPitch <= -1 (small descending)
        a=3: dPitch = 0 (stay)
        a=4: 1 <= dPitch <= 2 (small ascending)
        a=5: 3 <= dPitch <= 7 (medium ascending)
        a=6: dPitch >= 8 (large ascending jump)
    """
    def __init__(
        self,
        decoder: Decoder_melody,
        cfg: Optional[Dict] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        # No encoder needed - arrows are deterministically extracted
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def soft_pitch_to_arrow(self, pitch_seq: Tensor, temperature: float = 1.0) -> Tensor:
        """
        Differentiable version of pitch_to_arrow using soft sigmoid boundaries.
        Returns soft arrow probabilities [B, T-1, 7] instead of hard indices.
        
        Arrow mapping (same thresholds as pitch_to_arrow):
            a=0: dPitch <= -8
            a=1: -7 <= dPitch <= -3
            a=2: -2 <= dPitch <= -1
            a=3: dPitch = 0
            a=4: 1 <= dPitch <= 2
            a=5: 3 <= dPitch <= 7
            a=6: dPitch >= 8
        
        Args:
            pitch_seq: Tensor of shape [B, T] containing pitch values
            temperature: Controls sharpness of boundaries (lower = sharper)
        
        Returns:
            soft_arrows: Tensor of shape [B, T-1, 7] with probability distribution over arrows
        """
        # 1. Ensure input is a float tensor and add a dimension for broadcasting
        # We need to compare every single pitch difference against every single threshold.
        d = (pitch_seq[:, 1:] - pitch_seq[:, :-1]).float()  # [B, T-1] pitch differences
        d = d.unsqueeze(-1)  # [B, T-1, 1]
        
        # 2. Define the boundaries (Thresholds)
        # These are the "thresholds" between the arrow bins.
        # Note: -7.5 is the midpoint between -8 (Large Down) and -7 (Medium Down).
        # Arrow boundaries: ..., -8, -3, -1, 0, 1, 3, 8, ...
        # Midpoints:        -7.5, -2.5, -0.5, 0.5, 2.5, 7.5
        thresholds = torch.tensor([-7.5, -2.5, -0.5, 0.5, 2.5, 7.5], device=d.device, dtype=d.dtype)
        
        # Compute soft membership using sigmoids
        # 3. Compute the "Soft Greater Than" probabilities (The Sigmoid)
        # This asks: "What is the probability that d is greater than this threshold?"
        # If d is far above the threshold, result is ~1.0. If far below, result is ~0.0.
        soft_geq = torch.sigmoid((d - thresholds) / temperature)  # [B, T-1, 6]
        
        # 4. Add the "Infinity" boundaries
        # The probability of being > -infinity is always 1.0 (All numbers are > -inf)
        # The probability of being > +infinity is always 0.0 (No numbers are > +inf)
        ones = torch.ones(d.shape[0], d.shape[1], 1, device=d.device, dtype=d.dtype) # Represents boundary at -infinity
        zeros = torch.zeros(d.shape[0], d.shape[1], 1, device=d.device, dtype=d.dtype) # Represents boundary at +infinity

        # 5. Combine boundaries with soft probabilities
        # This creates a "probability distribution" over the 7 arrow bins.
        # The first bin (arrow 0) has probability 1.0 for all differences.
        # The last bin (arrow 6) has probability 0.0 for all differences.
        # The intermediate bins have probabilities based on how far above/below their threshold the difference is.
        # We stack them: [1.0,  prob_>_T1,  prob_>_T2, ... , 0.0]
        soft_geq_extended = torch.cat([ones, soft_geq, zeros], dim=-1)  # [B, T-1, 8]

        # 6. Calculate the "probability of being in each arrow bin"
        # This is the difference between the probabilities of being greater than or equal to each threshold.
        # Probability(Arrow i) = Prob(d > Lower_Wall) - Prob(d > Upper_Wall)
        # ex. probability of Arrow 1 = Probability we are between threshold 1 and threshold 2 = (Probability we are above threshold 1) minus (Probability we are above threshold 2)
        soft_arrows = soft_geq_extended[..., :-1] - soft_geq_extended[..., 1:]  # [B, T-1, 7]
        
        return soft_arrows  # Probability distribution over 7 arrows

    def arrow_consistency_loss(self, input_pitch: Tensor, predicted_logits: Tensor, 
                                soft_temp: float = 2.0) -> Tensor:
        """
        Loss that encourages predicted pitches to follow the same arrow pattern as input.
        Uses soft arrows and KL divergence for differentiability.
        
        Args:
            input_pitch: [B, T+1] - input pitch sequence
            predicted_logits: [B, T, vocab_size] - predicted pitch logits from decoder
            soft_temp: Temperature for soft arrow computation
        
        Returns:
            loss: Scalar tensor with arrow consistency loss
        """
        device = predicted_logits.device
        
        # Get input arrows (soft) from the target pitch sequence
        # input_pitch[:, 1:] are the target pitches, so differences are input_pitch[:, 1:] - input_pitch[:, :-1]
        input_soft_arrows = self.soft_pitch_to_arrow(input_pitch, temperature=soft_temp)  # [B, T, 7]
        
        # Get predicted pitch probabilities
        pred_probs = F.softmax(predicted_logits, dim=-1)  # [B, T, vocab_size]
        
        # Compute expected predicted pitch at each position
        vocab_size = pred_probs.shape[-1]
        pitch_values = torch.arange(vocab_size, device=device, dtype=torch.float)
        expected_pred_pitch = (pred_probs * pitch_values).sum(dim=-1)  # [B, T]
        
        # Previous pitches (from input sequence)
        prev_pitch = input_pitch[:, :-1].float()  # [B, T]
        
        # Predicted pitch difference: expected_pred_pitch - previous_input_pitch
        pred_diff = expected_pred_pitch - prev_pitch  # [B, T]
        pred_diff = pred_diff.unsqueeze(-1)  # [B, T, 1]
        
        # Compute soft arrows for predicted differences
        thresholds = torch.tensor([-8.5, -2.5, -0.5, 0.5, 2.5, 7.5], device=device, dtype=pred_diff.dtype)
        soft_geq = torch.sigmoid((pred_diff - thresholds) / soft_temp)  # [B, T, 6]
        
        ones = torch.ones(pred_diff.shape[0], pred_diff.shape[1], 1, device=device, dtype=pred_diff.dtype)
        zeros = torch.zeros(pred_diff.shape[0], pred_diff.shape[1], 1, device=device, dtype=pred_diff.dtype)
        
        soft_geq_extended = torch.cat([ones, soft_geq, zeros], dim=-1)  # [B, T, 8]
        pred_soft_arrows = soft_geq_extended[..., :-1] - soft_geq_extended[..., 1:]  # [B, T, 7]
        
        # KL divergence: KL(input || pred)
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        pred_soft_arrows_log = (pred_soft_arrows + eps).log()
        
        # F.kl_div expects log-probabilities as input and probabilities as target
        loss = F.kl_div(
            pred_soft_arrows_log,
            input_soft_arrows,
            reduction='batchmean'
        )
        
        return loss

    def forward(self, note_tokens: Dict[str, Tensor]):
        """
        Training forward pass.
        
        Args:
            note_tokens: Dict with 'pitch' [B, T+1] - ground truth pitch sequence
        
        Returns:
            Dictionary with loss components
        
        Training alignment:
            - Input pitch: [p0, p1, ..., pT]  (T+1 pitches)
            - Arrows: [a0, a1, ..., aT-1] where ai = p(i+1) - pi (T arrows)
            - Decoder input: pitch[0:T] and arrows[0:T]
            - Target: pitch[1:T+1]
            
            At position i, the decoder sees pitch[i] and arrow[i].
            Arrow[i] encodes the direction FROM pitch[i] TO pitch[i+1].
            The model learns to predict pitch[i+1] given pitch[i] and arrow[i].
        
        Coarse Arrow Training:
            With coarse_arrow_ratio > 0, some contiguous spans of the sequence
            will use coarse arrows (7=down, 8=up) instead of fine arrows (0-6).
            This teaches the model to handle both fine and coarse guidance,
            mimicking real player behavior where they switch between modes.
        """
        # Extract arrows from pitch differences (ground truth arrows for training)
        # note_tokens['pitch'] is [B, T+1], arrows will be [B, T]
        arrows = self.pitch_to_arrow(note_tokens['pitch'])  # [B, T]

        # Create decoder context
        # At position i: pitch[i] + arrow[i] -> predict pitch[i+1]
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],  # [B, T] - pitch[0:T] avoid pitch[T+1]
            'arrow': arrows                          # [B, T] - direction for each transition
        }
        
        # Get logits from decoder
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]
        
        # Target is the current pitch (shifted by 1)
        target = note_tokens['pitch'][:, 1:]  # [B, T]
        
        # Compute reconstruction loss
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )
        
        # Compute arrow consistency loss (differentiable)
        # This encourages the model to generate pitches that follow the same arrow pattern
        loss_arrow_consistency = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_arrow_consistency = self.arrow_consistency_loss(
                note_tokens['pitch'],
                logits,
                soft_temp=self.cfg.get('arrow_soft_temp', 2.0)
            )
        
        # Compute total loss
        loss_total = loss_recons * self.cfg['loss_recons']
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_total = loss_total + self.cfg['loss_arrow_consistency'] * loss_arrow_consistency
        
        # Compute accuracy
        acc = self.compute_accuracy(logits, target)
        
        # Return loss dictionary (keeping structure for compatibility)
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_arrow_consistency': loss_arrow_consistency,
            # All other losses set to 0 since we don't use them
            'loss_margin': torch.tensor(0.0, device=loss_total.device),
            'loss_deviate': torch.tensor(0.0, device=loss_total.device),
            'loss_button_held': torch.tensor(0.0, device=loss_total.device),
            'loss_norm_pos': torch.tensor(0.0, device=loss_total.device),
            'loss_pitch_button': torch.tensor(0.0, device=loss_total.device),
            'loss_button_concentration': torch.tensor(0.0, device=loss_total.device),
            'loss_window_corr': torch.tensor(0.0, device=loss_total.device),
            'loss_contour': torch.tensor(0.0, device=loss_total.device),
            'loss_contour_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_multi_step_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_interval_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_shape_perc': torch.tensor(0.0, device=loss_total.device),
        }
        return loss, acc


    #@torch.inference_mode()
    def pitch_to_arrow(self, pitch_seq: Tensor) -> Tensor:
        """
        Convert pitch sequence to arrow sequence based on pitch differences.
        
        Fine arrow mapping (0-6):
            a=0: dPitch <= -8 (descending more than 7 semitones)
            a=1: -7 <= dPitch <= -3 (descend between 3 and 7 semitones)
            a=2: -2 <= dPitch <= -1 (descends 1 or 2 semitones)
            a=3: dPitch = 0 (no change) - SHARED with coarse
            a=4: 1 <= dPitch <= 2 (increases 1 or 2 semitones)
            a=5: 3 <= dPitch <= 7 (increases between 3 and 7 semitones)
            a=6: dPitch >= 8 (increases more than 7 semitones)
        
        
        Args:
            pitch_seq: Tensor of shape [B, T] containing pitch values
        
        Returns:
            arrows: Tensor of shape [B, T-1] containing arrow indices (0-8)
        """
        # Calculate pitch differences: d[t] = pitch[t+1] - pitch[t]
        d = pitch_seq[:, 1:] - pitch_seq[:, :-1]  # [B, T-1]
        
        # Initialize arrow tensor with zeros
        arrows = torch.zeros_like(d, dtype=torch.long)
        
        # Apply fine arrow mapping based on pitch difference ranges
        # Note: conditions are mutually exclusive, applied in sequence
        arrows = torch.where(d <= -8, torch.tensor(0, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= -7) & (d <= -3), torch.tensor(1, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= -2) & (d <= -1), torch.tensor(2, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where(d == 0, torch.tensor(3, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= 1) & (d <= 2), torch.tensor(4, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= 3) & (d <= 7), torch.tensor(5, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where(d >= 8, torch.tensor(6, dtype=torch.long, device=d.device), arrows)
        
        return arrows
 
    @torch.inference_mode()
    def gen_pitch_token(
        self, 
            note_tokens: Dict[str, Tensor],
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        use_cache: bool = False
    ) -> int:
        """
        Generate next pitch token given previous pitches and USER-PROVIDED arrows.
        
        The model predicts pitch[T] given:
        - pitch[0:T]: generated pitches so far
        - arrow[0:T]: user-provided arrows, where arrow[i] indicates direction from pitch[i] to pitch[i+1]
        
        At the last position (T-1), arrow[T-1] tells us where to go FROM pitch[T-1],
        so the model predicts pitch[T].
        
        Args:
            note_tokens: Dict with:
                - 'pitch' [B, T]: generated pitches so far
                - 'arrow' [B, T]: user-provided arrows (arrow[-1] is direction for next pitch)
            temperature: Sampling temperature
        
        Returns:
            next_token: Integer pitch value (0-127)
        """
        # Arrows are USER-PROVIDED, not derived from pitches
        # note_tokens['arrow'][:, -1] is the current arrow guiding next pitch generation
        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -1:],
                'arrow': note_tokens['arrow'][:, -1:]
            }
        else:
            decoder_context = {
                'pitch': note_tokens['pitch'],   # [B, T] - generated pitches so far
                'arrow': note_tokens['arrow']    # [B, T] - user-provided arrows
            }

        logits, intermediates = self.decoder(
                decoder_context,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None
        )
        
        logits = logits[:, -1]  # [B, vocab_size] - get last token logits

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        if use_cache:
            return next_token, intermediates
        return next_token

    @torch.inference_mode()
    def gen_arrows(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        """
        Generate arrows from pitch sequence (deterministic extraction).
        
        Args:
            note_tokens: Dict with 'pitch' [B, T]
        
        Returns:
            arrows: Tensor [B, T-1] with arrow indices (0-6)
        """
        # B = batch size = 1
        # note_tokens supposed on gpu
        # Extract arrows deterministically from pitch differences
        arrows = self.pitch_to_arrow(note_tokens['pitch'])  # [B, T-1]
        
        return arrows

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc
    
class Decoder_melody_w_coarse_arrows(nn.Module):
    """
    Decoder for melody generation using arrow guidance instead of learned buttons.
    Accepts previous pitches and arrow directions to predict next pitch.
    
    Arrows are treated as continuous scalar values (like buttons in Decoder_no_dtime)
    to preserve their ordinal relationship: 0 < 1 < 2 < 3 < 4 < 5 < 6
    (from "large down" to "large up").
    
    Pitch history dropout: During training, randomly zeros out pitch embeddings to force
    the model to rely more on arrow guidance. This prevents the model from ignoring arrows
    and just predicting autoregressively from pitch history alone.
    """
    def __init__(
        self,
        *,
        max_seq_len: int,  # SEQ_LEN
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        pitch_history_dropout: float = 0.0,  # Dropout rate for pitch embeddings (0.0-1.0)
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True  # True for decoder
    ):
        super().__init__()
        
        self.emb_dim = dim # 2048
        self.max_seq_len = max_seq_len
        self.pitch_history_dropout = pitch_history_dropout  # Store for use in forward()
        
        # Embedding for pitch only (arrows are treated as continuous scalars)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        
        # Arrow Embedding (Stronger conditioning)
        # 0-6: fine arrows (specific intervals)
        # 7: coarse down (any negative pitch change)
        # 8: coarse up (any positive pitch change)
        # Arrow 3 (stay) is shared between fine and coarse modes
        self.arrow_emb = nn.Embedding(9, dim)
        
        # OLD: No arrow_emb - arrows are continuous scalars like buttons in original
        # Input projection for concatenated features
        # pitch embedding (dim) + arrow scalar (1)
        # input_dim = dim + 1  # pitch_emb + arrow (continuous scalar)
        # self.input_proj = nn.Linear(input_dim, dim)
        
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )
        
        self.init_()
        
        # Output projection to pitch logits
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)        
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self):
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.arrow_emb.weight)
        # nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains 'pitch' and 'arrow'
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward pass.
        Returns logits of shape [B, T, VOCAB_SIZE_PITCH],
        predicting the pitch at every time step.
        
        Args:
            past_tokens: Dict with 'pitch' [B, T] and 'arrow' [B, T]
                - pitch: integer tensor with MIDI pitch values (0-127)
                - arrow: integer tensor with arrow indices (0-6)
        """
        # Embed pitch
        pitch = self.pitch_emb(past_tokens['pitch'])  # [B, T, dim]
        
        # PITCH HISTORY DROPOUT: During training, randomly zero out pitch embeddings
        # to force the model to rely more on arrow guidance.
        # A zero embedding vector is distinct from any learned pitch embedding,
        # so the model learns: "zero = unknown pitch, trust the arrow"
        if self.training and self.pitch_history_dropout > 0:
            # Create random mask: keep_prob of positions are kept (1), rest are zeroed (0)
            keep_prob = 1.0 - self.pitch_history_dropout
            mask_shape = (pitch.shape[0], pitch.shape[1], 1)  # [B, T, 1] for broadcasting
            keep_mask = (torch.rand(mask_shape, device=pitch.device) < keep_prob).float()
            pitch = pitch * keep_mask  # Zero out dropped positions
        
        # NEW: Embed arrows (Strong conditioning)
        # Cast to long to ensure it works with nn.Embedding
        arrow = self.arrow_emb(past_tokens['arrow'].long()) # [B, T, dim]
        
        # Combine by addition
        x = pitch + arrow
        
        # OLD: Treat arrow as continuous scalar (preserves ordinal relationship)
        # This matches the original Decoder_no_dtime approach for buttons
        # arrow = past_tokens['arrow'].float().unsqueeze(-1)  # [B, T, 1]
        
        # Concatenate pitch embedding with arrow scalar
        # concat_inputs = torch.cat([pitch, arrow], dim=-1)  # [B, T, dim+1]
        
        # Project to model dimension
        # x = self.input_proj(concat_inputs)  # [B, T, dim]
        
        # Apply dropout
        x = self.emb_dropout(x)
        
        # Pass through attention layers
        x, intermediates = self.attn_layers(
            x, 
            mask=mask, 
            mems=mems, 
            cache=cache, 
            return_hiddens=True, 
            seq_start_pos=seq_start_pos, 
            **kwargs
        )
        
        # Project to pitch logits
        logits = self.to_logits(x)  # [B, T, VOCAB_SIZE_PITCH]
        
        if return_intermediates:
            return logits, intermediates
        
        return logits


class AE_melody_w_coarse_arrows(Module):
    """
    Autoencoder for melody generation using deterministic arrow guidance.
    Instead of learning a latent button space, arrows are directly extracted
    from pitch differences and used to guide the decoder.
    
    Arrow mapping based on pitch differences (dPitch):
        a=0: dPitch <= -8 (large descending jump)
        a=1: -7 <= dPitch <= -3 (medium descending)
        a=2: -2 <= dPitch <= -1 (small descending)
        a=3: dPitch = 0 (stay)
        a=4: 1 <= dPitch <= 2 (small ascending)
        a=5: 3 <= dPitch <= 7 (medium ascending)
        a=6: dPitch >= 8 (large ascending jump)
    """
    def __init__(
        self,
        decoder: Decoder_melody,
        cfg: Optional[Dict] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        # No encoder needed - arrows are deterministically extracted
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def soft_pitch_to_arrow(self, pitch_seq: Tensor, temperature: float = 1.0) -> Tensor:
        """
        Differentiable version of pitch_to_arrow using soft sigmoid boundaries.
        Returns soft arrow probabilities [B, T-1, 7] instead of hard indices.
        
        Arrow mapping (same thresholds as pitch_to_arrow):
            a=0: dPitch <= -8
            a=1: -7 <= dPitch <= -3
            a=2: -2 <= dPitch <= -1
            a=3: dPitch = 0
            a=4: 1 <= dPitch <= 2
            a=5: 3 <= dPitch <= 7
            a=6: dPitch >= 8
        
        Args:
            pitch_seq: Tensor of shape [B, T] containing pitch values
            temperature: Controls sharpness of boundaries (lower = sharper)
        
        Returns:
            soft_arrows: Tensor of shape [B, T-1, 7] with probability distribution over arrows
        """
        # 1. Ensure input is a float tensor and add a dimension for broadcasting
        # We need to compare every single pitch difference against every single threshold.
        d = (pitch_seq[:, 1:] - pitch_seq[:, :-1]).float()  # [B, T-1] pitch differences
        d = d.unsqueeze(-1)  # [B, T-1, 1]
        
        # 2. Define the boundaries (Thresholds)
        # These are the "thresholds" between the arrow bins.
        # Note: -7.5 is the midpoint between -8 (Large Down) and -7 (Medium Down).
        # Arrow boundaries: ..., -8, -3, -1, 0, 1, 3, 8, ...
        # Midpoints:        -7.5, -2.5, -0.5, 0.5, 2.5, 7.5
        thresholds = torch.tensor([-7.5, -2.5, -0.5, 0.5, 2.5, 7.5], device=d.device, dtype=d.dtype)
        
        # Compute soft membership using sigmoids
        # 3. Compute the "Soft Greater Than" probabilities (The Sigmoid)
        # This asks: "What is the probability that d is greater than this threshold?"
        # If d is far above the threshold, result is ~1.0. If far below, result is ~0.0.
        soft_geq = torch.sigmoid((d - thresholds) / temperature)  # [B, T-1, 6]
        
       
        
        # 4. Add the "Infinity" boundaries
        # The probability of being > -infinity is always 1.0 (All numbers are > -inf)
        # The probability of being > +infinity is always 0.0 (No numbers are > +inf)
        ones = torch.ones(d.shape[0], d.shape[1], 1, device=d.device, dtype=d.dtype) # Represents boundary at -infinity
        zeros = torch.zeros(d.shape[0], d.shape[1], 1, device=d.device, dtype=d.dtype) # Represents boundary at +infinity

        # 5. Combine boundaries with soft probabilities
        # This creates a "probability distribution" over the 7 arrow bins.
        # The first bin (arrow 0) has probability 1.0 for all differences.
        # The last bin (arrow 6) has probability 0.0 for all differences.
        # The intermediate bins have probabilities based on how far above/below their threshold the difference is.
        # We stack them: [1.0,  prob_>_T1,  prob_>_T2, ... , 0.0]
        soft_geq_extended = torch.cat([ones, soft_geq, zeros], dim=-1)  # [B, T-1, 8]

        # 6. Calculate the "probability of being in each arrow bin"
        # This is the difference between the probabilities of being greater than or equal to each threshold.
        # Probability(Arrow i) = Prob(d > Lower_Wall) - Prob(d > Upper_Wall)
        # ex. probability of Arrow 1 = Probability we are between threshold 1 and threshold 2 = (Probability we are above threshold 1) minus (Probability we are above threshold 2)
        soft_arrows = soft_geq_extended[..., :-1] - soft_geq_extended[..., 1:]  # [B, T-1, 7]
        
        return soft_arrows  # Probability distribution over 7 arrows

    def soft_arrow_consistency_loss(self, input_pitch: Tensor, predicted_logits: Tensor, 
                                soft_temp: float = 2.0) -> Tensor:
        """
        Loss that encourages predicted pitches to follow the same arrow pattern as input.
        Uses soft arrows and KL divergence for differentiability.
        
        Args:
            input_pitch: [B, T+1] - input pitch sequence
            predicted_logits: [B, T, vocab_size] - predicted pitch logits from decoder
            soft_temp: Temperature for soft arrow computation
        
        Returns:
            loss: Scalar tensor with arrow consistency loss
        """
        device = predicted_logits.device
        
        # Get input arrows (soft) from the target pitch sequence
        # input_pitch[:, 1:] are the target pitches, so differences are input_pitch[:, 1:] - input_pitch[:, :-1]
        input_soft_arrows = self.soft_pitch_to_arrow(input_pitch, temperature=soft_temp)  # [B, T, 7]
        
        # Get predicted pitch probabilities
        pred_probs = F.softmax(predicted_logits, dim=-1)  # [B, T, vocab_size]
        
        # Compute expected predicted pitch at each position
        vocab_size = pred_probs.shape[-1]
        pitch_values = torch.arange(vocab_size, device=device, dtype=torch.float)
        expected_pred_pitch = (pred_probs * pitch_values).sum(dim=-1)  # [B, T]
        
        # Previous pitches (from input sequence)
        prev_pitch = input_pitch[:, :-1].float()  # [B, T]
        
        # Predicted pitch difference: expected_pred_pitch - previous_input_pitch
        pred_diff = expected_pred_pitch - prev_pitch  # [B, T]
        pred_diff = pred_diff.unsqueeze(-1)  # [B, T, 1]
        
        # Compute soft arrows for predicted differences
        thresholds = torch.tensor([-8.5, -2.5, -0.5, 0.5, 2.5, 7.5], device=device, dtype=pred_diff.dtype)
        soft_geq = torch.sigmoid((pred_diff - thresholds) / soft_temp)  # [B, T, 6]
        
        ones = torch.ones(pred_diff.shape[0], pred_diff.shape[1], 1, device=device, dtype=pred_diff.dtype)
        zeros = torch.zeros(pred_diff.shape[0], pred_diff.shape[1], 1, device=device, dtype=pred_diff.dtype)
        
        soft_geq_extended = torch.cat([ones, soft_geq, zeros], dim=-1)  # [B, T, 8]
        pred_soft_arrows = soft_geq_extended[..., :-1] - soft_geq_extended[..., 1:]  # [B, T, 7]
        
        # KL divergence: KL(input || pred)
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        pred_soft_arrows_log = (pred_soft_arrows + eps).log()
        
        # F.kl_div expects log-probabilities as input and probabilities as target
        loss = F.kl_div(
            pred_soft_arrows_log,
            input_soft_arrows,
            reduction='batchmean'
        )
        
        return loss

    def arrow_consistency_loss(self, input_arrows: Tensor, predicted_arrows: Tensor) -> Tensor:
        """
        Compute arrow consistency loss between input arrows and predicted arrows.
        
        Simple comparison: fraction of positions where arrows don't match.
        
        Args:
            input_arrows: [B, T] arrows from ground truth pitch sequence
            predicted_arrows: [B, T] arrows from predicted pitch sequence
        
        Returns:
            loss: Scalar tensor with arrow consistency loss (fraction of mismatches)
        """
        matches = (input_arrows == predicted_arrows)
        total_positions = input_arrows.numel()
        
        if total_positions > 0:
            accuracy = matches.sum().float() / total_positions
            loss = 1.0 - accuracy
        else:
            loss = torch.tensor(0.0, device=input_arrows.device)
        
        return loss

    def forward(self, note_tokens: Dict[str, Tensor]):
        """
        Training forward pass.
        
        Args:
            note_tokens: Dict with 'pitch' [B, T+1] - ground truth pitch sequence
        
        Returns:
            Dictionary with loss components
        
        Training alignment:
            - Input pitch: [p0, p1, ..., pT]  (T+1 pitches)
            - Arrows: [a0, a1, ..., aT-1] where ai = p(i+1) - pi (T arrows)
            - Decoder input: pitch[0:T] and arrows[0:T]
            - Target: pitch[1:T+1]
            
            At position i, the decoder sees pitch[i] and arrow[i].
            Arrow[i] encodes the direction FROM pitch[i] TO pitch[i+1].
            The model learns to predict pitch[i+1] given pitch[i] and arrow[i].
        
        Coarse Arrow Training:
            With coarse_arrow_ratio > 0, some contiguous spans of the sequence
            will use coarse arrows (7=down, 8=up) instead of fine arrows (0-6).
            This teaches the model to handle both fine and coarse guidance,
            mimicking real player behavior where they switch between modes.
        """
        # Extract arrows from pitch differences (ground truth arrows for training)
        # note_tokens['pitch'] is [B, T+1], arrows will be [B, T]
        # coarse_arrow_ratio determines fraction of sequence using coarse arrows
        coarse_ratio = self.cfg.get('coarse_arrow_ratio', 0.0)
        
        # Generate coarse masks for all batch elements at once [B, T]
        # T is the arrow sequence length (pitch sequence length - 1)
        B, T_plus_1 = note_tokens['pitch'].shape
        T = T_plus_1 - 1  # Arrow sequence length
        device = note_tokens['pitch'].device
        
        coarse_masks = self.create_coarse_spans_mask(B, T, coarse_ratio, device=device)  # [B, T]

        # Compute input arrows from ground truth pitch sequence
        arrows = self.pitch_to_arrow(note_tokens['pitch'], coarse_masks=coarse_masks, coarse_ratio=coarse_ratio)  # [B, T]
        
        # Create decoder context
        # At position i: pitch[i] + arrow[i] -> predict pitch[i+1]
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],  # [B, T] - pitch[0:T] avoid pitch[T+1]
            'arrow': arrows                          # [B, T] - direction for each transition
        }
        
        # Get logits from decoder
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]
        
        # Target is the current pitch (shifted by 1)
        target = note_tokens['pitch'][:, 1:]  # [B, T]
        
        # Compute reconstruction loss
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        # Convert logits to predicted pitches (argmax for discrete prediction)
        predicted_pitches = torch.argmax(logits, dim=-1)  # [B, T]
        
        # Prepend the first input pitch to create a full pitch sequence [B, T+1]
        # This allows computing pitch differences for arrows
        first_pitch = note_tokens['pitch'][:, :1]  # [B, 1]
        predicted_pitch_seq = torch.cat([first_pitch, predicted_pitches], dim=1)  # [B, T+1]
        
        # Compute predicted arrows using the same coarse_masks
        predicted_arrows = self.pitch_to_arrow(predicted_pitch_seq, coarse_masks=coarse_masks, coarse_ratio=coarse_ratio)  # [B, T]

        # Compute arrow consistency loss
        # This encourages the model to generate pitches that follow the same arrow pattern
        loss_arrow_consistency = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_arrow_consistency = self.arrow_consistency_loss(
                arrows,
                predicted_arrows
            )
        
        # Compute total loss
        loss_total = loss_recons * self.cfg['loss_recons']
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_total = loss_total + self.cfg['loss_arrow_consistency'] * loss_arrow_consistency
        
        # Compute accuracy
        acc = self.compute_accuracy(logits, target)
        
        # Return loss dictionary (keeping structure for compatibility)
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_arrow_consistency': loss_arrow_consistency,
            # All other losses set to 0 since we don't use them
            'loss_margin': torch.tensor(0.0, device=loss_total.device),
            'loss_deviate': torch.tensor(0.0, device=loss_total.device),
            'loss_button_held': torch.tensor(0.0, device=loss_total.device),
            'loss_norm_pos': torch.tensor(0.0, device=loss_total.device),
            'loss_pitch_button': torch.tensor(0.0, device=loss_total.device),
            'loss_button_concentration': torch.tensor(0.0, device=loss_total.device),
            'loss_window_corr': torch.tensor(0.0, device=loss_total.device),
            'loss_contour': torch.tensor(0.0, device=loss_total.device),
            'loss_contour_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_multi_step_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_interval_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_shape_perc': torch.tensor(0.0, device=loss_total.device),
        }
        return loss, acc

    def create_coarse_spans_mask(self, batch_size: int, seq_len: int, target_ratio: float = 0.3,
                                   min_span: int = 8, max_span: int = 64,
                                   device: torch.device = None) -> Tensor:
        """
        Create masks with contiguous spans for coarse arrows for all batch elements.
        Total coarse positions ≈ target_ratio * seq_len per batch element.
        
        This mimics real player behavior where they use coarse control for 
        entire musical phrases, not individual notes.
        
        Args:
            batch_size: Number of batch elements
            seq_len: Length of the sequence
            target_ratio: Target fraction of positions to be coarse (e.g., 0.3 = 30%)
            min_span: Minimum span length
            max_span: Maximum span length
            device: Torch device
        
        Returns:
            mask: Boolean tensor [B, seq_len] where True = use coarse arrow
        """
        masks = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        target_count = int(seq_len * target_ratio)
        
        if target_count == 0:
            return masks
        
        # Clamp span sizes to valid range
        actual_max_span = min(max_span, seq_len)
        actual_min_span = min(min_span, actual_max_span)
        
        # Estimate number of spans needed (with some buffer for overlap)
        avg_span = (actual_min_span + actual_max_span) / 2
        num_spans = max(1, int((target_count / avg_span) * 1.5))  # 1.5x buffer for overlap
        
        # Generate random span lengths for all batches and spans [B, num_spans]
        span_lens = torch.randint(actual_min_span, actual_max_span + 1, 
                                   (batch_size, num_spans), device=device)
        
        # Generate random start positions [B, num_spans]
        max_start = max(1, seq_len - actual_min_span + 1)
        starts = torch.randint(0, max_start, (batch_size, num_spans), device=device)
        
        # Create position indices [seq_len]
        positions = torch.arange(seq_len, device=device)
        
        # Apply spans using broadcasting: for each batch and span, mark positions
        # positions[None, None, :] is [1, 1, seq_len]
        # starts[:, :, None] is [B, num_spans, 1]
        # Check if position >= start AND position < start + span_len
        in_span = (positions[None, None, :] >= starts[:, :, None]) & \
                  (positions[None, None, :] < (starts + span_lens)[:, :, None])
        
        # Reduce over spans dimension: any span covering this position makes it True
        masks = in_span.any(dim=1)  # [B, seq_len]
        
        return masks

    #@torch.inference_mode()
    def pitch_to_arrow(self, pitch_seq: Tensor, coarse_masks: Optional[Tensor] = None, 
                       coarse_ratio: float = 0.0) -> Tensor:
        """
        Convert pitch sequence to arrow sequence based on pitch differences.
        
        Fine arrow mapping (0-6):
            a=0: dPitch <= -8 (descending more than 7 semitones)
            a=1: -7 <= dPitch <= -3 (descend between 3 and 7 semitones)
            a=2: -2 <= dPitch <= -1 (descends 1 or 2 semitones)
            a=3: dPitch = 0 (no change) - SHARED with coarse
            a=4: 1 <= dPitch <= 2 (increases 1 or 2 semitones)
            a=5: 3 <= dPitch <= 7 (increases between 3 and 7 semitones)
            a=6: dPitch >= 8 (increases more than 7 semitones)
        
        Coarse arrow mapping (7-8, plus shared 3):
            a=7: any negative dPitch (coarse down)
            a=3: dPitch = 0 (stay, shared with fine)
            a=8: any positive dPitch (coarse up)
        
        During training, coarse_ratio determines what fraction of the sequence
        uses coarse arrows. Coarse arrows are applied in contiguous spans to
        mimic real player behavior (using coarse control for entire phrases).
        
        Args:
            pitch_seq: Tensor of shape [B, T+1] containing pitch values
            coarse_masks: Optional[Tensor] of shape [B, T] boolean mask where True = coarse arrow
                          If None, only fine arrows are used (inference mode).
            coarse_ratio: Fraction of positions to use coarse arrows (0.0-1.0)
                          Only applied during training when coarse_masks is provided.
        
        Returns:
            arrows: Tensor of shape [B, T] containing arrow indices (0-8)
        """
        # Calculate pitch differences: d[t] = pitch[t+1] - pitch[t]
        d = pitch_seq[:, 1:] - pitch_seq[:, :-1]  # [B, T-1]
        
        # Initialize arrow tensor with zeros
        arrows = torch.zeros_like(d, dtype=torch.long)
        
        # Apply fine arrow mapping based on pitch difference ranges
        # Note: conditions are mutually exclusive, applied in sequence
        arrows = torch.where(d <= -8, torch.tensor(0, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= -7) & (d <= -3), torch.tensor(1, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= -2) & (d <= -1), torch.tensor(2, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where(d == 0, torch.tensor(3, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= 1) & (d <= 2), torch.tensor(4, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= 3) & (d <= 7), torch.tensor(5, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where(d >= 8, torch.tensor(6, dtype=torch.long, device=d.device), arrows)
        
        # Replace fine arrows with coarse arrows in contiguous spans during training
        if self.training and coarse_ratio > 0 and coarse_masks is not None:
            # Down arrows (0, 1, 2) → coarse down (7) - batched operation
            arrows = torch.where(
                coarse_masks & (arrows <= 2),
                torch.tensor(7, device=d.device, dtype=torch.long),
                arrows
            )
            # Arrow 3 (stay) remains 3 - it's shared between fine and coarse
            # Up arrows (4, 5, 6) → coarse up (8) - batched operation
            arrows = torch.where(
                coarse_masks & (arrows >= 4),
                torch.tensor(8, device=d.device, dtype=torch.long),
                arrows
            )
        
        return arrows
 
    @torch.inference_mode()
    def gen_pitch_token(
        self, 
            note_tokens: Dict[str, Tensor],
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        use_cache: bool = False
    ) -> int:
        """
        Generate next pitch token given previous pitches and USER-PROVIDED arrows.
        
        The model predicts pitch[T] given:
        - pitch[0:T]: generated pitches so far
        - arrow[0:T]: user-provided arrows, where arrow[i] indicates direction from pitch[i] to pitch[i+1]
        
        At the last position (T-1), arrow[T-1] tells us where to go FROM pitch[T-1],
        so the model predicts pitch[T].
        
        Args:
            note_tokens: Dict with:
                - 'pitch' [B, T]: generated pitches so far
                - 'arrow' [B, T]: user-provided arrows (arrow[-1] is direction for next pitch)
            temperature: Sampling temperature
        
        Returns:
            next_token: Integer pitch value (0-127)
        """
        # Arrows are USER-PROVIDED, not derived from pitches
        # note_tokens['arrow'][:, -1] is the current arrow guiding next pitch generation
        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -1:],
                'arrow': note_tokens['arrow'][:, -1:]
            }
        else:
            decoder_context = {
                'pitch': note_tokens['pitch'],   # [B, T] - generated pitches so far
                'arrow': note_tokens['arrow']    # [B, T] - user-provided arrows
            }

        logits, intermediates = self.decoder(
                decoder_context,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None
        )
        
        logits = logits[:, -1]  # [B, vocab_size] - get last token logits

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        if use_cache:
            return next_token, intermediates
        return next_token

    @torch.inference_mode()
    def gen_arrows(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        """
        Generate arrows from pitch sequence (deterministic extraction).
        
        Args:
            note_tokens: Dict with 'pitch' [B, T]
        
        Returns:
            arrows: Tensor [B, T-1] with arrow indices (0-6)
        """
        # B = batch size = 1
        # note_tokens supposed on gpu
        # Extract arrows deterministically from pitch differences
        arrows = self.pitch_to_arrow(note_tokens['pitch'])  # [B, T-1]
        
        return arrows

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc

class Decoder_melody_w_coarse_arrows_no_influence(nn.Module):
    """
    Decoder for melody generation using arrow guidance instead of learned buttons.
    Accepts previous pitches and arrow directions to predict next pitch.
    
    Arrows are treated as continuous scalar values (like buttons in Decoder_no_dtime)
    to preserve their ordinal relationship: 0 < 1 < 2 < 3 < 4 < 5 < 6
    (from "large down" to "large up").
    
    Pitch history dropout: During training, randomly zeros out pitch embeddings to force
    the model to rely more on arrow guidance. This prevents the model from ignoring arrows
    and just predicting autoregressively from pitch history alone.
    """
    def __init__(
        self,
        *,
        max_seq_len: int,  # SEQ_LEN
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        pitch_history_dropout: float = 0.0,  # Dropout rate for pitch embeddings (0.0-1.0)
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True  # True for decoder
    ):
        super().__init__()
        
        self.emb_dim = dim # 2048
        self.max_seq_len = max_seq_len
        self.pitch_history_dropout = pitch_history_dropout  # Store for use in forward()
        
        # Embedding for pitch only (arrows are treated as continuous scalars)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        
        # Arrow Embedding (Stronger conditioning)
        # 0-6: fine arrows (specific intervals)
        # 7: coarse down (any negative pitch change)
        # 8: coarse up (any positive pitch change)
        # 9: no influence (model decides freely)
        # Arrow 3 (stay) is shared between fine and coarse modes
        self.arrow_emb = nn.Embedding(10, dim)
        
        # OLD: No arrow_emb - arrows are continuous scalars like buttons in original
        # Input projection for concatenated features
        # pitch embedding (dim) + arrow scalar (1)
        # input_dim = dim + 1  # pitch_emb + arrow (continuous scalar)
        # self.input_proj = nn.Linear(input_dim, dim)
        
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )
        
        self.init_()
        
        # Output projection to pitch logits
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)        
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self):
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.arrow_emb.weight)
        
        # Option A: Initialize coarse arrows semantically
        # Make arrow 7 (coarse down) similar to fine down arrows (0,1,2)
        # Make arrow 8 (coarse up) similar to fine up arrows (4,5,6)
        # Arrow 9 (no influence) initialized to zeros - no conditioning
        with torch.no_grad():
            self.arrow_emb.weight[7] = self.arrow_emb.weight[0:3].mean(dim=0)
            self.arrow_emb.weight[8] = self.arrow_emb.weight[4:7].mean(dim=0)
            self.arrow_emb.weight[9] = torch.zeros_like(self.arrow_emb.weight[0])

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains 'pitch' and 'arrow'
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward pass.
        Returns logits of shape [B, T, VOCAB_SIZE_PITCH],
        predicting the pitch at every time step.
        
        Args:
            past_tokens: Dict with 'pitch' [B, T] and 'arrow' [B, T]
                - pitch: integer tensor with MIDI pitch values (0-127)
                - arrow: integer tensor with arrow indices (0-9)
        """
        # Embed pitch
        pitch = self.pitch_emb(past_tokens['pitch'])  # [B, T, dim]
        
        # PITCH HISTORY DROPOUT: During training, randomly zero out pitch embeddings
        # to force the model to rely more on arrow guidance.
        # A zero embedding vector is distinct from any learned pitch embedding,
        # so the model learns: "zero = unknown pitch, trust the arrow"
        if self.training and self.pitch_history_dropout > 0:
            # Create random mask: keep_prob of positions are kept (1), rest are zeroed (0)
            keep_prob = 1.0 - self.pitch_history_dropout
            mask_shape = (pitch.shape[0], pitch.shape[1], 1)  # [B, T, 1] for broadcasting
            keep_mask = (torch.rand(mask_shape, device=pitch.device) < keep_prob).float()
            pitch = pitch * keep_mask  # Zero out dropped positions
        
        # NEW: Embed arrows (Strong conditioning)
        # Cast to long to ensure it works with nn.Embedding
        arrow = self.arrow_emb(past_tokens['arrow'].long()) # [B, T, dim]
        
        # Combine by addition
        x = pitch + arrow
        
        # OLD: Treat arrow as continuous scalar (preserves ordinal relationship)
        # This matches the original Decoder_no_dtime approach for buttons
        # arrow = past_tokens['arrow'].float().unsqueeze(-1)  # [B, T, 1]
        
        # Concatenate pitch embedding with arrow scalar
        # concat_inputs = torch.cat([pitch, arrow], dim=-1)  # [B, T, dim+1]
        
        # Project to model dimension
        # x = self.input_proj(concat_inputs)  # [B, T, dim]
        
        # Apply dropout
        x = self.emb_dropout(x)
        
        # Pass through attention layers
        x, intermediates = self.attn_layers(
            x, 
            mask=mask, 
            mems=mems, 
            cache=cache, 
            return_hiddens=True, 
            seq_start_pos=seq_start_pos, 
            **kwargs
        )
        
        # Project to pitch logits
        logits = self.to_logits(x)  # [B, T, VOCAB_SIZE_PITCH]
        
        if return_intermediates:
            return logits, intermediates
        
        return logits


class AE_melody_w_coarse_arrows_no_influence(Module):
    """
    Autoencoder for melody generation using deterministic arrow guidance.
    Instead of learning a latent button space, arrows are directly extracted
    from pitch differences and used to guide the decoder.
    
    Arrow mapping based on pitch differences (dPitch):
        a=0: dPitch <= -8 (large descending jump)
        a=1: -7 <= dPitch <= -3 (medium descending)
        a=2: -2 <= dPitch <= -1 (small descending)
        a=3: dPitch = 0 (stay)
        a=4: 1 <= dPitch <= 2 (small ascending)
        a=5: 3 <= dPitch <= 7 (medium ascending)
        a=6: dPitch >= 8 (large ascending jump)
    """
    def __init__(
        self,
        decoder: Decoder_melody,
        cfg: Optional[Dict] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        # No encoder needed - arrows are deterministically extracted
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def arrow_to_direction(self, arrows: Tensor) -> Tensor:
        """
        Convert arrows to direction categories.
        
        Direction mapping:
            0 = down (arrows 0, 1, 2, 7)
            1 = stay (arrow 3)
            2 = up (arrows 4, 5, 6, 8)
            3 = no_influence (arrow 9) - special value for comparison exclusion
        
        Args:
            arrows: [B, T] arrow indices (0-9)
        
        Returns:
            directions: [B, T] direction indices (0, 1, 2, 3)
        """
        direction = torch.zeros_like(arrows)
        # Down: arrows 0, 1, 2 (fine down) or 7 (coarse down)
        direction = torch.where((arrows <= 2) | (arrows == 7), 
                                torch.tensor(0, device=arrows.device, dtype=arrows.dtype), direction)
        # Stay: arrow 3 (shared between fine and coarse)
        direction = torch.where(arrows == 3, 
                                torch.tensor(1, device=arrows.device, dtype=arrows.dtype), direction)
        # Up: arrows 4, 5, 6 (fine up) or 8 (coarse up)
        direction = torch.where((arrows >= 4) & (arrows <= 6) | (arrows == 8), 
                                torch.tensor(2, device=arrows.device, dtype=arrows.dtype), direction)
        # No influence: arrow 9
        direction = torch.where(arrows == 9, 
                                torch.tensor(3, device=arrows.device, dtype=arrows.dtype), direction)
        return direction

    def arrow_consistency_loss(self, input_arrows: Tensor, predicted_arrows: Tensor,
                                no_influence_masks: Optional[Tensor] = None) -> Tensor:
        """
        Compute arrow consistency loss between input arrows and predicted arrows.
        
        Simple comparison: fraction of positions where arrows don't match.
        Excludes no_influence positions (arrow 9) since they have no constraint.
        
        Args:
            input_arrows: [B, T] arrows from ground truth pitch sequence
            predicted_arrows: [B, T] arrows from predicted pitch sequence
            no_influence_masks: Optional[Tensor] [B, T] True where arrow=9 (excluded from loss)
        
        Returns:
            loss: Scalar tensor with arrow consistency loss (fraction of mismatches)
        """
        # Exclude no_influence positions from comparison
        if no_influence_masks is not None:
            valid_mask = ~no_influence_masks
            matches = (input_arrows == predicted_arrows) & valid_mask
            total_positions = valid_mask.sum().float()
        else:
            matches = (input_arrows == predicted_arrows)
            total_positions = float(input_arrows.numel())
        
        if total_positions > 0:
            accuracy = matches.sum().float() / total_positions
            loss = 1.0 - accuracy
        else:
            loss = torch.tensor(0.0, device=input_arrows.device)
        
        return loss

    def direction_consistency_loss(self, input_arrows: Tensor, predicted_arrows: Tensor) -> Tensor:
        """
        Option B: Compute arrow consistency loss comparing DIRECTIONS, not exact arrows.
        
        This ensures that coarse arrows (7=down, 8=up) are treated as equivalent to
        their fine counterparts (0,1,2=down and 4,5,6=up).
        
        Args:
            input_arrows: [B, T] arrows from ground truth pitch sequence
            predicted_arrows: [B, T] arrows from predicted pitch sequence
        
        Returns:
            loss: Scalar tensor with arrow consistency loss (fraction of direction mismatches)
        """
        # Convert arrows to directions (down=0, stay=1, up=2)
        input_dir = self.arrow_to_direction(input_arrows)
        pred_dir = self.arrow_to_direction(predicted_arrows)
        
        # Compare directions instead of exact arrows
        matches = (input_dir == pred_dir)
        total_positions = input_arrows.numel()
        
        if total_positions > 0:
            accuracy = matches.sum().float() / total_positions
            loss = 1.0 - accuracy
        else:
            loss = torch.tensor(0.0, device=input_arrows.device)
        
        return loss

    def compute_coarse_direction_loss(self, arrows: Tensor, predicted_pitches: Tensor, 
                                       prev_pitch: Tensor) -> Tensor:
        """
        Option D: Compute direction loss for coarse arrows.
        
        Explicitly supervises direction (up/down) for coarse arrow positions.
        Uses a margin-based loss that penalizes pitch differences in the wrong direction.
        
        Args:
            arrows: [B, T] arrow indices (0-9)
            predicted_pitches: [B, T] predicted pitch values from argmax
            prev_pitch: [B, T] previous pitch values (note_tokens['pitch'][:, :-1])
        
        Returns:
            loss: Scalar tensor with coarse direction loss
        """
        # Identify coarse arrow positions
        coarse_down_mask = (arrows == 7)  # Positions where model should go down
        coarse_up_mask = (arrows == 8)    # Positions where model should go up
        coarse_pos = coarse_down_mask | coarse_up_mask
        
        if not coarse_pos.any():
            return (torch.tensor(0.0, device=arrows.device))
        
        # Predicted pitch difference
        pred_diff = predicted_pitches.float() - prev_pitch.float()  # [B, T]
        
        # For down positions (arrow 7): penalize if pred_diff >= 0
        # For up positions (arrow 8): penalize if pred_diff <= 0
        # Use soft margin loss: encourage pred_diff to be in correct direction
        
        # Direction violations (margin of 1.0 semitone)
        down_violations = torch.clamp(pred_diff + 1.0, min=0) * coarse_down_mask.float()  # Should be negative
        up_violations = torch.clamp(-pred_diff + 1.0, min=0) * coarse_up_mask.float()    # Should be positive
        
        # Mean violation over coarse positions
        total_coarse = coarse_pos.sum().float().clamp(min=1)
        loss = (down_violations.sum() + up_violations.sum()) / total_coarse
        
        return loss

    def forward(self, note_tokens: Dict[str, Tensor]):
        """
        Training forward pass.
        
        Args:
            note_tokens: Dict with 'pitch' [B, T+1] - ground truth pitch sequence
        
        Returns:
            Dictionary with loss components
        
        Training alignment:
            - Input pitch: [p0, p1, ..., pT]  (T+1 pitches)
            - Arrows: [a0, a1, ..., aT-1] where ai = p(i+1) - pi (T arrows)
            - Decoder input: pitch[0:T] and arrows[0:T]
            - Target: pitch[1:T+1]
            
            At position i, the decoder sees pitch[i] and arrow[i].
            Arrow[i] encodes the direction FROM pitch[i] TO pitch[i+1].
            The model learns to predict pitch[i+1] given pitch[i] and arrow[i].
        
        Coarse Arrow Training:
            With coarse_arrow_ratio > 0, some contiguous spans of the sequence
            will use coarse arrows (7=down, 8=up) instead of fine arrows (0-6).
            This teaches the model to handle both fine and coarse guidance,
            mimicking real player behavior where they switch between modes.
        
        No Influence Training:
            With no_influence_ratio > 0, some contiguous spans use no conditioning (arrow 9).
            The model must predict purely from pitch history, learning to work with no guidance.
        """
        # Extract arrows from pitch differences (ground truth arrows for training)
        # note_tokens['pitch'] is [B, T+1], arrows will be [B, T]
        coarse_ratio = self.cfg.get('coarse_arrow_ratio', 0.0)
        no_influence_ratio = self.cfg.get('no_influence_ratio', 0.0)
        
        # Generate masks for all batch elements at once [B, T]
        # T is the arrow sequence length (pitch sequence length - 1)
        B, T_plus_1 = note_tokens['pitch'].shape
        T = T_plus_1 - 1  # Arrow sequence length
        device = note_tokens['pitch'].device
        
        # Generate coarse and no_influence masks (non-overlapping)
        # Priority: no_influence > coarse > fine
        coarse_masks = self.create_coarse_spans_mask(B, T, coarse_ratio, device=device)  # [B, T]
        no_influence_masks = self.create_coarse_spans_mask(B, T, no_influence_ratio, device=device)  # [B, T]
        
        # Ensure no overlap: no_influence takes priority
        coarse_masks = coarse_masks & ~no_influence_masks

        # Compute input arrows from ground truth pitch sequence
        arrows = self.pitch_to_arrow(
            note_tokens['pitch'], 
            coarse_masks=coarse_masks, 
            no_influence_masks=no_influence_masks,
            coarse_ratio=coarse_ratio
        )  # [B, T]
        
        # Create decoder context
        # At position i: pitch[i] + arrow[i] -> predict pitch[i+1]
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],  # [B, T] - pitch[0:T] avoid pitch[T+1]
            'arrow': arrows                          # [B, T] - direction for each transition
        }
        
        # Get logits from decoder
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]
        
        # Target is the current pitch (shifted by 1)
        target = note_tokens['pitch'][:, 1:]  # [B, T]
        
        # Compute reconstruction loss
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        # Convert logits to predicted pitches (argmax for discrete prediction)
        predicted_pitches = torch.argmax(logits, dim=-1)  # [B, T]
        
        # Prepend the first input pitch to create a full pitch sequence [B, T+1]
        # This allows computing pitch differences for arrows
        first_pitch = note_tokens['pitch'][:, :1]  # [B, 1]
        predicted_pitch_seq = torch.cat([first_pitch, predicted_pitches], dim=1)  # [B, T+1]
        
        # Compute predicted arrows using the same masks
        predicted_arrows = self.pitch_to_arrow(
            predicted_pitch_seq, 
            coarse_masks=coarse_masks, 
            no_influence_masks=no_influence_masks,
            coarse_ratio=coarse_ratio
        )  # [B, T]

        # Compute arrow consistency loss (excluding no_influence positions)
        # This encourages the model to generate pitches that follow the same arrow pattern
        loss_arrow_consistency = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_arrow_consistency = self.arrow_consistency_loss(
                arrows,
                predicted_arrows,
                no_influence_masks
            )
        
        # Option D: Compute direction loss for coarse arrows
        loss_coarse_direction = torch.tensor(0.0, device=logits.device)
        coarse_direction_acc = torch.tensor(0.0, device=logits.device)
        
        if self.cfg.get('loss_coarse_direction', 0) > 0 and coarse_ratio > 0:
            prev_pitch = note_tokens['pitch'][:, :-1]  # [B, T]
            loss_coarse_direction = self.compute_coarse_direction_loss(
                arrows, predicted_pitches, prev_pitch
            )
        
        # Compute total loss
        loss_total = loss_recons * self.cfg['loss_recons']
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_total = loss_total + self.cfg['loss_arrow_consistency'] * loss_arrow_consistency
        if self.cfg.get('loss_coarse_direction', 0) > 0:
            loss_total = loss_total + self.cfg['loss_coarse_direction'] * loss_coarse_direction
        
        # Compute accuracy
        acc = self.compute_accuracy(logits, target)
        
        # Return loss dictionary (keeping structure for compatibility)
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_arrow_consistency': loss_arrow_consistency,
            'loss_coarse_direction': loss_coarse_direction,
            'coarse_direction_acc': coarse_direction_acc,
            # All other losses set to 0 since we don't use them
            'loss_margin': torch.tensor(0.0, device=loss_total.device),
            'loss_deviate': torch.tensor(0.0, device=loss_total.device),
            'loss_button_held': torch.tensor(0.0, device=loss_total.device),
            'loss_norm_pos': torch.tensor(0.0, device=loss_total.device),
            'loss_pitch_button': torch.tensor(0.0, device=loss_total.device),
            'loss_button_concentration': torch.tensor(0.0, device=loss_total.device),
            'loss_window_corr': torch.tensor(0.0, device=loss_total.device),
            'loss_contour': torch.tensor(0.0, device=loss_total.device),
            'loss_contour_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_multi_step_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_interval_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_shape_perc': torch.tensor(0.0, device=loss_total.device),
        }
        return loss, acc

    def create_coarse_spans_mask(self, batch_size: int, seq_len: int, target_ratio: float = 0.3,
                                   min_span: int = 8, max_span: int = 64,
                                   device: torch.device = None) -> Tensor:
        """
        Create masks with contiguous spans for coarse arrows for all batch elements.
        Total coarse positions ≈ target_ratio * seq_len per batch element.
        
        This mimics real player behavior where they use coarse control for 
        entire musical phrases, not individual notes.
        
        Args:
            batch_size: Number of batch elements
            seq_len: Length of the sequence
            target_ratio: Target fraction of positions to be coarse (e.g., 0.3 = 30%)
            min_span: Minimum span length
            max_span: Maximum span length
            device: Torch device
        
        Returns:
            mask: Boolean tensor [B, seq_len] where True = use coarse arrow
        """
        masks = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        target_count = int(seq_len * target_ratio)
        
        if target_count == 0:
            return masks
        
        # Clamp span sizes to valid range
        actual_max_span = min(max_span, seq_len)
        actual_min_span = min(min_span, actual_max_span)
        
        # Estimate number of spans needed (with some buffer for overlap)
        avg_span = (actual_min_span + actual_max_span) / 2
        num_spans = max(1, int((target_count / avg_span) * 1.5))  # 1.5x buffer for overlap
        
        # Generate random span lengths for all batches and spans [B, num_spans]
        span_lens = torch.randint(actual_min_span, actual_max_span + 1, 
                                   (batch_size, num_spans), device=device)
        
        # Generate random start positions [B, num_spans]
        max_start = max(1, seq_len - actual_min_span + 1)
        starts = torch.randint(0, max_start, (batch_size, num_spans), device=device)
        
        # Create position indices [seq_len]
        positions = torch.arange(seq_len, device=device)
        
        # Apply spans using broadcasting: for each batch and span, mark positions
        # positions[None, None, :] is [1, 1, seq_len]
        # starts[:, :, None] is [B, num_spans, 1]
        # Check if position >= start AND position < start + span_len
        in_span = (positions[None, None, :] >= starts[:, :, None]) & \
                  (positions[None, None, :] < (starts + span_lens)[:, :, None])
        
        # Reduce over spans dimension: any span covering this position makes it True
        masks = in_span.any(dim=1)  # [B, seq_len]
        
        return masks

    #@torch.inference_mode()
    def pitch_to_arrow(self, pitch_seq: Tensor, coarse_masks: Optional[Tensor] = None, 
                       no_influence_masks: Optional[Tensor] = None,
                       coarse_ratio: float = 0.0) -> Tensor:
        """
        Convert pitch sequence to arrow sequence based on pitch differences.
        
        Fine arrow mapping (0-6):
            a=0: dPitch <= -8 (descending more than 7 semitones)
            a=1: -7 <= dPitch <= -3 (descend between 3 and 7 semitones)
            a=2: -2 <= dPitch <= -1 (descends 1 or 2 semitones)
            a=3: dPitch = 0 (no change) - SHARED with coarse
            a=4: 1 <= dPitch <= 2 (increases 1 or 2 semitones)
            a=5: 3 <= dPitch <= 7 (increases between 3 and 7 semitones)
            a=6: dPitch >= 8 (increases more than 7 semitones)
        
        Coarse arrow mapping (7-8, plus shared 3):
            a=7: any negative dPitch (coarse down)
            a=3: dPitch = 0 (stay, shared with fine)
            a=8: any positive dPitch (coarse up)
        
        No influence (9):
            a=9: model decides freely, no conditioning
        
        During training, coarse_ratio determines what fraction of the sequence
        uses coarse arrows. Coarse arrows are applied in contiguous spans to
        mimic real player behavior (using coarse control for entire phrases).
        
        Args:
            pitch_seq: Tensor of shape [B, T+1] containing pitch values
            coarse_masks: Optional[Tensor] of shape [B, T] boolean mask where True = coarse arrow
                          If None, only fine arrows are used (inference mode).
            no_influence_masks: Optional[Tensor] of shape [B, T] boolean mask where True = no influence
            coarse_ratio: Fraction of positions to use coarse arrows (0.0-1.0)
                          Only applied during training when coarse_masks is provided.
        
        Returns:
            arrows: Tensor of shape [B, T] containing arrow indices (0-9)
        """
        # Calculate pitch differences: d[t] = pitch[t+1] - pitch[t]
        d = pitch_seq[:, 1:] - pitch_seq[:, :-1]  # [B, T-1]
        
        # Initialize arrow tensor with zeros
        arrows = torch.zeros_like(d, dtype=torch.long)
        
        # Apply fine arrow mapping based on pitch difference ranges
        # Note: conditions are mutually exclusive, applied in sequence
        arrows = torch.where(d <= -8, torch.tensor(0, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= -7) & (d <= -3), torch.tensor(1, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= -2) & (d <= -1), torch.tensor(2, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where(d == 0, torch.tensor(3, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= 1) & (d <= 2), torch.tensor(4, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where((d >= 3) & (d <= 7), torch.tensor(5, dtype=torch.long, device=d.device), arrows)
        arrows = torch.where(d >= 8, torch.tensor(6, dtype=torch.long, device=d.device), arrows)
        
        # Replace fine arrows with coarse arrows in contiguous spans during training
        if self.training and coarse_ratio > 0 and coarse_masks is not None:
            # Down arrows (0, 1, 2) → coarse down (7) - batched operation
            arrows = torch.where(
                coarse_masks & (arrows <= 2),
                torch.tensor(7, device=d.device, dtype=torch.long),
                arrows
            )
            # Arrow 3 (stay) remains 3 - it's shared between fine and coarse
            # Up arrows (4, 5, 6) → coarse up (8) - batched operation
            arrows = torch.where(
                coarse_masks & (arrows >= 4),
                torch.tensor(8, device=d.device, dtype=torch.long),
                arrows
            )
        
        # Apply no_influence arrows (arrow 9) - overrides everything
        if self.training and no_influence_masks is not None:
            arrows = torch.where(
                no_influence_masks,
                torch.tensor(9, device=d.device, dtype=torch.long),
                arrows
            )
        
        return arrows
 
    @torch.inference_mode()
    def gen_pitch_token(
        self, 
            note_tokens: Dict[str, Tensor],
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        use_cache: bool = False
    ) -> int:
        """
        Generate next pitch token given previous pitches and USER-PROVIDED arrows.
        
        The model predicts pitch[T] given:
        - pitch[0:T]: generated pitches so far
        - arrow[0:T]: user-provided arrows, where arrow[i] indicates direction from pitch[i] to pitch[i+1]
        
        At the last position (T-1), arrow[T-1] tells us where to go FROM pitch[T-1],
        so the model predicts pitch[T].
        
        Args:
            note_tokens: Dict with:
                - 'pitch' [B, T]: generated pitches so far
                - 'arrow' [B, T]: user-provided arrows (arrow[-1] is direction for next pitch)
            temperature: Sampling temperature
        
        Returns:
            next_token: Integer pitch value (0-127)
        """
        # Arrows are USER-PROVIDED, not derived from pitches
        # note_tokens['arrow'][:, -1] is the current arrow guiding next pitch generation
        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -1:],
                'arrow': note_tokens['arrow'][:, -1:]
            }
        else:
            decoder_context = {
                'pitch': note_tokens['pitch'],   # [B, T] - generated pitches so far
                'arrow': note_tokens['arrow']    # [B, T] - user-provided arrows
            }

        logits, intermediates = self.decoder(
                decoder_context,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None
        )
        
        logits = logits[:, -1]  # [B, vocab_size] - get last token logits

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        if use_cache:
            return next_token, intermediates
        return next_token

    @torch.inference_mode()
    def gen_arrows(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        """
        Generate arrows from pitch sequence (deterministic extraction).
        
        Args:
            note_tokens: Dict with 'pitch' [B, T]
        
        Returns:
            arrows: Tensor [B, T-1] with arrow indices (0-6)
        """
        # B = batch size = 1
        # note_tokens supposed on gpu
        # Extract arrows deterministically from pitch differences
        arrows = self.pitch_to_arrow(note_tokens['pitch'])  # [B, T-1]
        
        return arrows

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc
    
class Decoder_no_dtime_harmony(nn.Module):
    """
    Decoder with harmony conditioning (Tonnetz bins) for harmony-conditioned autoencoder.
    Extends Decoder_no_dtime by adding harmony embeddings (harm_x, harm_y, harm_r).
    """
    def __init__(
        self,
        *,
        max_seq_len: int,  # SEQ_LEN
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True,  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim  # 2048
        self.max_seq_len = max_seq_len  # 1024

        # Embeddings
        # Token embeddings for pitch
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)

        # Global Key Embedding (0-11 major keys, 12-23 minor kerys, 24 unknown)
        # Provides the "Anchor" for the absolute coordinates
        self.key_emb = nn.Embedding(25, dim)

        # Input: 3 continuous values (x, y, r)
        # Output: Vector of size n_embd (same as token embeddings)
        self.harmony_projector = nn.Sequential(
            nn.Linear(4, 128),          # Intermediate layer for feature mixing
            nn.GELU(),                  # Non-linearity
            nn.Linear(128, dim) # Project to model dimension
        )

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features: pitch_emb + harm_emb + button (continuous)
        input_dim = dim + 1  # pitch embedding + (1) button (continuous) + (3) harmony continuous (x, y, r)
        self.input_proj = nn.Linear(input_dim, dim)

        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)

        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )

        self.init_()

        # Linear layer
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.key_emb.weight)
        # Initialize Linear layers inside harmony_projector Sequential
        for layer in self.harmony_projector:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains pitch, button, harm_x, harm_y, harm_r
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        
        Args:
            past_tokens: Dict with keys:
                - 'pitch': LongTensor[B, T] - pitch tokens (0..127)
                - 'button': FloatTensor[B, T] - continuous button values
                - 'harmony': FloatTensor[B, T, 3] - Tonnetz X, Y, R bins (fifths axis, 0..127)
        """
        # Embed pitch
        pitch = self.pitch_emb(past_tokens['pitch'])

        # Handle button as continuous value
        button = past_tokens['button'].float().unsqueeze(-1)

        # Get Harmony features (Expected shape: [B, T, 3])
        # We use .float() to ensure it matches the linear layer
        harmony = past_tokens['harmony'].float()

        # Embed key information
        key = self.key_emb(past_tokens['key'])

        # Combine pitch + key embeddings
        x = pitch + key
        # Concatenate with harmony features: [pitch+key embedding, harm_x, harm_y, harm_r, harm_active]
        #concat_inputs = torch.cat([x, harmony], dim=-1)  # [B, T, dim+4]

        # Additive Conditioning: The core of Strategy 4.3
        harm_emb = self.harmony_projector(harmony)
        x = x + harm_emb
        
        # Concatenate all features: pitch embedding + button + harmony embedding 
        concat_inputs = torch.cat([x, button], dim=-1)

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs)

        # embedding dropout
        x = self.emb_dropout(x)

        # Attention layers (positional embeddings are inside via rotary)
        x, intermediates = self.attn_layers(
            x, mask=mask, mems=mems, cache=cache,
            return_hiddens=True, seq_start_pos=seq_start_pos, **kwargs
        )

        logits = self.to_logits(x)  # (B, T, VOCAB_SIZE_PITCH)

        if return_intermediates:
            return logits, intermediates

        return logits


class AutoregressiveAutoencoder_no_dtime_harmony(Module):
    """
    Autoencoder with harmony conditioning (decoder-only).
    
    The decoder receives Tonnetz harmony bins (harm_x, harm_y, harm_r) as additional
    conditioning. The dataset filters out harmony pseudo-events, so all positions
    are note events and standard loss computation is used.
    """
    def __init__(
        self,
        encoder: nn.Module,  # Should be Encoder_no_dtime
        decoder: nn.Module,  # Should be Decoder_no_dtime_harmony
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg if cfg is not None else {}
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(self.cfg.get('num_buttons', 12))
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training forward pass.
        
        Args:
            note_tokens: Dict with keys:
                - 'pitch': LongTensor[B, T+1] - pitch tokens (0..127), note-only sequence
                - 'harmony': FloatTensor[B, T+1, 3] - Tonnetz X, Y, R bins (fifths axis, 0..127)
        
        Returns:
            Tuple of (loss_dict, accuracy)
        """
        # Create encoder context (excluding the first position)
        # Encoder sees pitch[1:] to produce buttons for current positions
        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],  # (B, T)
        }
        e = self.encoder(encoder_context)  # encoder output (B, T)
        b = self.quantizer(e)  # generate buttons (B, T), continuous values

        # Create decoder context
        # Decoder sees pitch[:-1] (history) + button[:] (current) + harmony[:,1:] (aligned to target)
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],  # (B, T) - no current pitch
            'button': b[:, :],  # (B, T) - includes current button
            'harmony': note_tokens['harmony'][:, 1:],  # (B, T, 4) - aligned to target positions
            'key': note_tokens['key'][:, 1:],  # (B, T)
        }

        logits = self.decoder(decoder_context)  # (B, T, VOCAB_SIZE_PITCH)

        # Target is pitch at positions [1:]
        target = note_tokens['pitch'][:, 1:]  # (B, T)

        # Standard reconstruction loss (all positions are notes)
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        # Calculate contour penalty losses
        loss_contour_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_contour_perc', 0) > 0:
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'],
                e
            ).mean()
           
        loss_margin = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = margin_loss(e)

        loss_multi_step_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_multi_step_perc', 0) > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:, 1:],
                e,
                max_steps=5
            ).mean()

        loss_interval_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_interval_perc', 0) > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:, 1:],
                e,
                max_steps=5
            ).mean()

        loss_shape_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_shape_perc', 0) > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:, 1:],
                e,
                window_size=5
            ).mean()

        loss_deviate = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_deviate', 0) > 0:
             loss_deviate = deviate_loss(
                note_tokens['pitch'],
                e
            )          
 
        loss_button_held = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:, 1:],
                e,
                self.cfg.get('num_buttons', 12)
            )

        loss_norm_pos = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:, 1:],
                e,
                num_buttons=self.cfg.get('num_buttons', 12),
                window_size=5,
            )

        loss_pitch_button = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:, 1:],
                e,
                window_size=5
            )

        loss_button_concentration = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_button_concentration = button_concentration_loss(
                e,
                note_tokens,
                self.cfg.get('num_buttons', 12)
            )

        loss_window_corr = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:, 1:],
                e
            )

        loss_saturated_contour = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'],
                e,
                self.cfg.get('num_buttons', 12)
            )

        loss_pitch_extreme_anchoring = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'],
                e
            )

        loss_nonlinear_compression = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = non_linear_compression_loss_vectorized(
                note_tokens['pitch'],
                e
            )

        # Latent velocity loss (makes buttons control pitch direction like LSTM)
        loss_latent_velocity = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'],
                e
            )

        # Drift regularization loss (rewards cumulative pitch motion in latent direction)
        loss_drift = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'],
                e
            )

        # Combine losses with appropriate weights
        loss_total = loss_recons * self.cfg.get('loss_recons', 1.0)
        
        loss_contour = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg.get('loss_contour_perc', 0) * loss_contour_perc +
                self.cfg.get('loss_multi_step_perc', 0) * loss_multi_step_perc +
                self.cfg.get('loss_interval_perc', 0) * loss_interval_perc +
                self.cfg.get('loss_shape_perc', 0) * loss_shape_perc
            )
            loss_total = loss_total + loss_contour

        if self.cfg.get('loss_margin', 0) > 0:
            loss_total = loss_total + self.cfg['loss_margin'] * loss_margin

        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total = loss_total + self.cfg['loss_deviate'] * loss_deviate

        if self.cfg.get('loss_button_held', 0) > 0:
            loss_total = loss_total + self.cfg['loss_button_held'] * loss_button_held

        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_total = loss_total + self.cfg['loss_norm_pos'] * loss_norm_pos

        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_total = loss_total + self.cfg['loss_pitch_button'] * loss_pitch_button

        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_total = loss_total + self.cfg['loss_button_concentration'] * loss_button_concentration

        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_total = loss_total + self.cfg['loss_window_corr'] * loss_window_corr

        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total = loss_total + self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression

        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total = loss_total + self.cfg['loss_latent_velocity'] * loss_latent_velocity

        if self.cfg.get('loss_drift', 0) > 0:
            loss_total = loss_total + self.cfg['loss_drift'] * loss_drift

        # Compute accuracy
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,                        
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,
            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc
    
    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0
            ):

        device = note_tokens['pitch'].device
        b = self.quantizer.discrete_to_real( note_tokens['button'])

        # B = batch size = 1
        # note_tokens suposed on gpu
        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        decoder_context = {
            #'dtime': note_tokens['dtime'][:, 1:],
            'pitch': note_tokens['pitch'][:, :-1],
            #'dur': note_tokens['dur'][:, :-1],
            'button': b[:, 1:],
            'harmony': note_tokens['harmony'][:, 1:],  # (B, T, 4) - aligned to target positions
            'key': note_tokens['key'][:, 1:],  # (B, T)
        } # (B, T)

        logits, _ = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = None,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        return next_token

    @torch.inference_mode()
    def real_to_discrete(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        return self.quantizer.real_to_discrete(x, eps)

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        """
        Generate buttons for given pitch sequence.
        
        Args:
            note_tokens: Dict with 'pitch' key, shape (B=1, T)
        
        Returns:
            Tensor of discrete button indices, shape (B=1, T)
        """
        e = self.encoder(note_tokens)
        b = self.real_to_discrete(e)
        return b

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Compute accuracy."""
        out = torch.argmax(logits, dim=-1)
        out = out.flatten()
        labels = labels.flatten()

        mask = (labels != self.ignore_index)
        out = out[mask]
        labels = labels[mask]

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)
        return acc

class Decoder_just_harmony(nn.Module):
    """
    Decoder with harmony conditioning (Tonnetz bins) for harmony-conditioned autoencoder.
    Extends Decoder_just_harmony by adding harmony embeddings (harm_x, harm_y, harm_r).
    """
    def __init__(
        self,
        *,
        max_seq_len: int,  # SEQ_LEN
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True,  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim  # 2048
        self.max_seq_len = max_seq_len  # 1024

        # Embeddings
        # Token embeddings for pitch
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)

        # Global Key Embedding (0-11 major keys, 12-23 minor kerys, 24 unknown)
        # Provides the "Anchor" for the absolute coordinates
        self.key_emb = nn.Embedding(25, dim)

        # Input: 3 continuous values (x, y, r)
        # Output: Vector of size n_embd (same as token embeddings)
        self.harmony_projector = nn.Sequential(
            nn.Linear(4, 128),          # Intermediate layer for feature mixing
            nn.GELU(),                  # Non-linearity
            nn.Linear(128, dim) # Project to model dimension
        )

        # For the concatenation approach - concatenate all embeddings separately
        # Input: pitch + key + harmony (4 floats: harm_x, harm_y, harm_r, harm_active)
        # testing Alex, with no harmony
        #input_dim = dim + 4
        # testing Alex, with no harmony
        input_dim = dim

        self.input_proj = nn.Linear(input_dim, dim)

        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)

        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )

        self.init_()

        # Linear layer
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.key_emb.weight)
        # Initialize Linear layers inside harmony_projector Sequential
        for layer in self.harmony_projector:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains pitch, harm_x, harm_y, harm_r, key_root, key_mode
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        
        Args:
            past_tokens: Dict with keys:
                - 'pitch': LongTensor[B, T] - pitch tokens (0..127)
                - 'harmony': FloatTensor[B, T, 4] - [harm_x, harm_y, harm_r, harm_active]
                  Values scaled to [-1, 1], harm_active is presence bit (1.0=present, 0.0=unknown)
                - 'key': LongTensor[B, T] - Key (0-24)
        """
        # Embed pitch
        pitch = self.pitch_emb(past_tokens['pitch'])

        # harmony is already continuous [B, T, 4] = [harm_x, harm_y, harm_r, harm_active]
        harmony = past_tokens['harmony'].float()
        
        # Embed key information
        key = self.key_emb(past_tokens['key'])

        # Combine pitch + key embeddings
        x = pitch + key
        # Concatenate with harmony features: [pitch+key embedding, harm_x, harm_y, harm_r, harm_active]
        #concat_inputs = torch.cat([x, harmony], dim=-1)  # [B, T, dim+4]

        # Additive Conditioning: The core of Strategy 4.3
        harm_emb = self.harmony_projector(harmony)
        x = x + harm_emb
        
        # testing Alex, with no harmony
        #concat_inputs = pitch
        # Project concatenated inputs to embedding dimension
        x = self.input_proj(x)

        # embedding dropout
        x = self.emb_dropout(x)

        # Attention layers (positional embeddings are inside via rotary)
        x, intermediates = self.attn_layers(
            x, mask=mask, mems=mems, cache=cache,
            return_hiddens=True, seq_start_pos=seq_start_pos, **kwargs
        )

        logits = self.to_logits(x)  # (B, T, VOCAB_SIZE_PITCH)

        if return_intermediates:
            return logits, intermediates

        return logits


class AutoregressiveAutoencoder_just_harmony(Module):
    """
    Autoencoder with harmony conditioning (decoder-only). no buttons
    
    The decoder receives Tonnetz harmony bins (harm_x, harm_y, harm_r) as additional
    conditioning. harmony features are encoded as embeddings and concatenated with the pitch embeddings.
    No buttons are used. No encoder is needed
    Standard loss computation is used.
    """
    def __init__(
        self,
        decoder: nn.Module,  # Should be Decoder_just_harmony
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg if cfg is not None else {}
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training forward pass.
        
        Args:
            note_tokens: Dict with keys:
                - 'pitch': LongTensor[B, T+1] - pitch tokens (0..127), note-only sequence
                - 'harmony': FloatTensor[B, T+1, 4] - [harm_x, harm_y, harm_r, harm_active]
                - 'key': LongTensor[B, T+1] - Key (0-24)
        
        Returns:
            Tuple of (loss_dict, accuracy)
        """
        # Create decoder context
        # Decoder sees pitch[:-1] (history) + harmony/key[:,1:] (aligned to target)
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],  # (B, T) - no current pitch
            'harmony': note_tokens['harmony'][:, 1:],  # (B, T, 4) - aligned to target positions
            'key': note_tokens['key'][:, 1:],  # (B, T)
        }

        logits = self.decoder(decoder_context)  # (B, T, VOCAB_SIZE_PITCH)

        # Target is pitch at positions [1:]
        target = note_tokens['pitch'][:, 1:]  # (B, T)

        # Standard reconstruction loss (all positions are notes)
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        # Combine losses with appropriate weights
        loss_total = loss_recons * self.cfg.get('loss_recons', 1.0)

        # Compute accuracy
        acc = self.compute_accuracy(logits, target)

        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_margin':torch.tensor(0.0, device=loss_total.device),
            'loss_deviate': torch.tensor(0.0, device=loss_total.device),
            'loss_button_held': torch.tensor(0.0, device=loss_total.device),
            'loss_norm_pos': torch.tensor(0.0, device=loss_total.device),
            'loss_pitch_button': torch.tensor(0.0, device=loss_total.device),
            'loss_button_concentration': torch.tensor(0.0, device=loss_total.device),
            'loss_window_corr': torch.tensor(0.0, device=loss_total.device),
            'loss_contour': torch.tensor(0.0, device=loss_total.device),
            'loss_contour_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_multi_step_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_interval_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_shape_perc': torch.tensor(0.0, device=loss_total.device),
        }
        return loss, acc

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Compute accuracy."""
        out = torch.argmax(logits, dim=-1)
        out = out.flatten()
        labels = labels.flatten()

        mask = (labels != self.ignore_index)
        out = out[mask]
        labels = labels[mask]

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)
        return acc
    
    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0
            ):

        device = note_tokens['pitch'].device

        # B = batch size = 1
        # note_tokens supposed on gpu
        # Create decoder context
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],
            'harmony': note_tokens['harmony'][:, 1:],
            'key': note_tokens['key'][:, 1:],
        } # (B, T)

        logits, _ = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = None,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        return next_token

class Decoder_arrows_and_buttons(nn.Module):
    """
    Decoder for fused melody+accompaniment generation using role-gated conditioning.
    
    Melody events (role=0): conditioned by fine arrows (pitch interval guidance)
    Accompaniment events (role=1): conditioned by buttons (compressed representation from encoder)
    
    Arrow vocabulary (fine arrows only):
        0: dPitch <= -8 (large descending)
        1: -7 <= dPitch <= -3 (medium descending)
        2: -2 <= dPitch <= -1 (small descending)
        3: dPitch = 0 (stay)
        4: 1 <= dPitch <= 2 (small ascending)
        5: 3 <= dPitch <= 7 (medium ascending)
        6: dPitch >= 8 (large ascending)
        7: ARROW_NA (not applicable - for accompaniment events)
    
    Button conditioning:
        Continuous values from encoder via STE quantization, projected with valid flag.
        button_value: float in [-1, 1]
        button_valid: 0 (invalid/melody) or 1 (valid/accomp)
    
    Role-gated combination:
        x = e_pitch + e_role + mel_mask * e_arrow + acc_mask * e_button
    """
    # Constants for roles and arrow tokens
    ROLE_MELODY: int = 0
    ROLE_ACCOMP: int = 1
    ARROW_NA: int = 7  # Not applicable (for accompaniment events)
    
    def __init__(
        self,
        *,
        max_seq_len: int,  # SEQ_LEN
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        pitch_history_dropout: float = 0.0,  # Dropout rate for pitch embeddings (0.0-1.0)
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True  # True for decoder
    ):
        super().__init__()
        
        self.emb_dim = dim  # 2048
        self.max_seq_len = max_seq_len
        self.pitch_history_dropout = pitch_history_dropout
        
        # Pitch embedding
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        
        # Role embedding: MELODY=0, ACCOMP=1
        self.role_emb = nn.Embedding(2, dim)
        
        # Arrow Embedding (8 tokens: 0-6 fine arrows + 7=ARROW_NA)
        self.arrow_emb = nn.Embedding(8, dim)
        
        # Button projection: maps (button_value, button_valid) -> dim
        # button_value: continuous [-1, 1] from quantizer
        # button_valid: 0 or 1 indicating if button applies to this event
        self.button_proj = nn.Linear(2, dim)
        
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )
        
        self.init_()
        
        # Output projection to pitch logits
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)        
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.role_emb.weight)
        nn.init.kaiming_normal_(self.arrow_emb.weight)
        nn.init.kaiming_normal_(self.button_proj.weight)
        
        # Initialize ARROW_NA (7) to zeros - no conditioning for accompaniment events
        with torch.no_grad():
            self.arrow_emb.weight[7] = torch.zeros_like(self.arrow_emb.weight[0])

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Full-sequence forward pass with role-gated conditioning.
        Returns logits of shape [B, T, VOCAB_SIZE_PITCH].
        
        Args:
            past_tokens: Dict with:
                - 'pitch': LongTensor [B, T] - MIDI pitch values (0-127)
                - 'role': LongTensor [B, T] - role (0=melody, 1=accomp)
                - 'arrow': LongTensor [B, T] - arrow indices (0-10)
                - 'button_value': FloatTensor [B, T] - continuous button values [-1, 1]
                - 'button_valid': FloatTensor [B, T] - validity flag (0 or 1)
        
        Returns:
            logits: Tensor [B, T, VOCAB_SIZE_PITCH]
        """
        B, T = past_tokens['pitch'].shape
        device = past_tokens['pitch'].device
        
        # Embed pitch
        e_pitch = self.pitch_emb(past_tokens['pitch'])  # [B, T, dim]
        
        # PITCH HISTORY DROPOUT: zero out pitch embeddings to force control reliance
        if self.training and self.pitch_history_dropout > 0:
            keep_prob = 1.0 - self.pitch_history_dropout
            keep_mask = (torch.rand(B, T, 1, device=device) < keep_prob).float()
            e_pitch = e_pitch * keep_mask
        
        # Embed role
        e_role = self.role_emb(past_tokens['role'].long())  # [B, T, dim]
        
        # Embed arrows
        e_arrow = self.arrow_emb(past_tokens['arrow'].long())  # [B, T, dim]
        
        # Project buttons: stack (value, valid) -> project to dim
        button_value = past_tokens['button_value'].float()  # [B, T]
        button_valid = past_tokens['button_valid'].float()  # [B, T]
        button_features = torch.stack([button_value, button_valid], dim=-1)  # [B, T, 2]
        e_button = self.button_proj(button_features)  # [B, T, dim]
        
        # Compute role masks for gating
        mel_mask = (past_tokens['role'] == self.ROLE_MELODY).float().unsqueeze(-1)  # [B, T, 1]
        acc_mask = (past_tokens['role'] == self.ROLE_ACCOMP).float().unsqueeze(-1)  # [B, T, 1]
        
        # Role-gated combination:
        # Melody events get arrow conditioning, accompaniment events get button conditioning
        x = e_pitch + e_role + mel_mask * e_arrow + acc_mask * e_button
        
        # Apply dropout
        x = self.emb_dropout(x)
        
        # Pass through attention layers
        x, intermediates = self.attn_layers(
            x, 
            mask=mask, 
            mems=mems, 
            cache=cache, 
            return_hiddens=True, 
            seq_start_pos=seq_start_pos, 
            **kwargs
        )
        
        # Project to pitch logits
        logits = self.to_logits(x)  # [B, T, VOCAB_SIZE_PITCH]
        
        if return_intermediates:
            return logits, intermediates
        
        return logits


class AE_arrows_and_buttons(Module):
    """
    Fused Autoencoder for interleaved melody+accompaniment generation.
    
    Melody events: controlled by fine arrows (deterministic from pitch differences)
    Accompaniment events: controlled by buttons (learned via encoder + STE quantization)
    
    The input is a single interleaved event stream with:
        - pitch: MIDI pitch for each event
        - channel: MIDI channel (0=melody, 10=accompaniment)
    
    Training:
        - For melody events: arrows are extracted from melody-to-melody pitch differences
        - For accomp events: buttons are learned via encoder compression + contour loss
    
    Arrow vocabulary (fine arrows only):
        0: dPitch <= -8 (large descending)
        1: -7 <= dPitch <= -3 (medium descending)
        2: -2 <= dPitch <= -1 (small descending)
        3: dPitch = 0 (stay)
        4: 1 <= dPitch <= 2 (small ascending)
        5: 3 <= dPitch <= 7 (medium ascending)
        6: dPitch >= 8 (large ascending)
        7: ARROW_NA (not applicable - for accomp events)
    
    Button conditioning:
        Continuous values [-1, 1] from encoder via STE quantization.
        Only applied to accompaniment events.
    """
    # Constants (same as Decoder)
    ROLE_MELODY: int = 0
    ROLE_ACCOMP: int = 1
    ARROW_NA: int = 7
    # Channel constants (MIDI channel numbers)
    CHAN_MELODY: int = 0
    CHAN_ACCOMP: int = 10
    
    def __init__(
        self,
        encoder: nn.Module,  # Encoder for accompaniment (e.g., Encoder_no_dtime)
        decoder: Decoder_arrows_and_buttons,
        cfg: Optional[Dict] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(cfg.get('num_buttons', 12))
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def extract_melody_arrows(self, pitch: Tensor, role: Tensor) -> Tensor:
        """
        Extract fine arrows from melody-to-melody pitch differences.
        
        Pitch differences are computed only between consecutive melody tokens,
        treating melody as its own stream (like compute_contour_loss for accompaniment).
        
        Arrow mapping (fine arrows only):
            0: dPitch <= -8 (large descending)
            1: -7 <= dPitch <= -3 (medium descending)
            2: -2 <= dPitch <= -1 (small descending)
            3: dPitch = 0 (stay)
            4: 1 <= dPitch <= 2 (small ascending)
            5: 3 <= dPitch <= 7 (medium ascending)
            6: dPitch >= 8 (large ascending)
            7: ARROW_NA (accompaniment events)
        
        Args:
            pitch: [B, T+1] pitch sequence
            role: [B, T+1] role sequence (0=melody, 1=accomp)
        
        Returns:
            arrows: [B, T] arrow indices (0-6 for melody, 7 for accomp)
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Initialize arrows with ARROW_NA (for accomp events)
        arrows = torch.full((B, T), self.ARROW_NA, dtype=torch.long, device=device)
        
        # Work with target positions (role[:, 1:] and pitch[:, 1:])
        target_role = role[:, 1:]    # [B, T]
        target_pitch = pitch[:, 1:]  # [B, T]
        
        # Flatten for vectorized processing (same pattern as compute_contour_loss)
        target_role_flat = target_role.flatten()      # [B*T]
        target_pitch_flat = target_pitch.flatten()    # [B*T]
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T).flatten()  # [B*T]
        pos_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T).flatten()  # [B*T]
        
        # Mask for melody tokens only
        mel_mask = (target_role_flat == self.ROLE_MELODY)
        
        if mel_mask.sum() < 2:
            # Set all melody tokens to "stay" (3) if less than 2
            arrows.flatten()[mel_mask] = 3
            return arrows
        
        # Extract melody tokens
        mel_pitch = target_pitch_flat[mel_mask]  # [num_mel_total]
        mel_batch = batch_idx[mel_mask]          # [num_mel_total]
        mel_pos = pos_idx[mel_mask]              # [num_mel_total]
        
        # Identify consecutive melody pairs within the same batch
        same_batch_mask = (mel_batch[1:] == mel_batch[:-1])  # [num_mel_total - 1]
        
        if not same_batch_mask.any():
            # Only first melody tokens in each batch, use "stay" (3) for all
            arrows.flatten()[mel_mask] = 3
            return arrows
        
        # Compute pitch differences between consecutive melody tokens
        mel_diff = (mel_pitch[1:] - mel_pitch[:-1]).long()  # [num_mel_total - 1]
        
        # Map differences to fine arrows (0-6)
        mel_arrows = torch.full_like(mel_diff, 3, dtype=torch.long)  # default: stay
        mel_arrows = torch.where(mel_diff <= -8, torch.tensor(0, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= -7) & (mel_diff <= -3), torch.tensor(1, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= -2) & (mel_diff <= -1), torch.tensor(2, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= 1) & (mel_diff <= 2), torch.tensor(4, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= 3) & (mel_diff <= 7), torch.tensor(5, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where(mel_diff >= 8, torch.tensor(6, device=device, dtype=torch.long), mel_arrows)
        
        # For pairs crossing batch boundaries, use "stay"
        mel_arrows = torch.where(same_batch_mask, mel_arrows, torch.tensor(3, device=device, dtype=torch.long))
        
        # Scatter arrows back to original positions
        arrows_flat = arrows.flatten()  # [B*T]
        
        # First melody token in each batch gets "stay" (3)
        first_mel_mask = torch.cat([torch.tensor([True], device=device), ~same_batch_mask])
        arrows_flat[mel_mask] = torch.where(
            first_mel_mask,
            torch.tensor(3, device=device, dtype=torch.long),
            torch.tensor(0, device=device, dtype=torch.long)  # placeholder
        )
        
        # Scatter computed arrows to positions of "second" melody tokens
        scatter_positions = mel_pos[1:][same_batch_mask] + mel_batch[1:][same_batch_mask] * T
        arrows_flat[scatter_positions] = mel_arrows[same_batch_mask]
        
        return arrows_flat.view(B, T)

    def encode_accompaniment(
        self,
        pitch: Tensor,
        role: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Encode accompaniment pitches to button values via encoder + STE quantization.
        
        Args:
            pitch: [B, T+1] full pitch sequence
            role: [B, T+1] role sequence (0=melody, 1=accomp)
        
        Returns:
            button_values: [B, T] continuous button values [-1, 1] (quantized via STE)
            button_valid: [B, T] validity flag (1 for accomp, 0 for melody)
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Create packed accompaniment sequence per batch
        # For simplicity, we run encoder on full sequence but only use accomp positions
        # (Alternative: pack accomp, run encoder, scatter back)
        
        # Run encoder on the target pitch sequence (pitch[:, 1:])
        encoder_context = {'pitch': pitch[:, 1:]}  # [B, T]
        # Self-attention Mask for accompaniment tokens
        acc_mask = (role[:, 1:] == self.ROLE_ACCOMP)  # bool [B, T]

        e = self.encoder(encoder_context, mask=acc_mask)  # [B, T] continuous values
        
        # Quantize via STE
        b = self.quantizer(e)  # [B, T] continuous values in [-1, 1]
        
        # Create validity mask: 1 for accomp events, 0 for melody
        button_valid = (role[:, 1:] == self.ROLE_ACCOMP).float()  # [B, T]
        
        return b, button_valid, e

    def compute_contour_deviate_losses(
        self,
        pitch: Tensor,
        encoder_output: Tensor,
        role: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute both contour loss and deviate loss for accompaniment button learning.
        
        Contour loss: Encourages button intervals to match pitch intervals in direction.
        Deviate loss: Penalizes button changes when consecutive pitches are the same (held notes).
        
        We extract only accompaniment tokens and compute their losses,
        treating the accompaniment as its own melodic stream independent
        of interleaved melody events.
        
        Args:
            pitch: [B, T] target pitch sequence
            encoder_output: [B, T] continuous button values (encoder output)
            role: [B, T] role sequence
        
        Returns:
            loss_contour: Scalar contour loss
            loss_deviate: Scalar deviate loss
        """
        B, T = pitch.shape
        device = pitch.device
        
        # Flatten tensors for vectorized processing
        pitch_flat = pitch.float().flatten()      # [B*T]
        encoder_output_flat = encoder_output.flatten()          # [B*T]
        role_flat = role.flatten()                # [B*T]
        
        # Create batch indices to track which batch each token belongs to
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T).flatten()  # [B*T]
        
        # Mask for accompaniment tokens
        acc_mask = (role_flat == self.ROLE_ACCOMP)
        
        if acc_mask.sum() < 2:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        
        # Extract only accompaniment values
        acc_pitch = pitch_flat[acc_mask]      # [num_acc_total]
        acc_buttons = encoder_output_flat[acc_mask]  # [num_acc_total]
        acc_batch = batch_idx[acc_mask]       # [num_acc_total]
        
        # Compute differences between consecutive accompaniment tokens
        # Only valid if consecutive tokens belong to the same batch
        same_batch_mask = (acc_batch[1:] == acc_batch[:-1])  # [num_acc_total - 1]
        
        if not same_batch_mask.any():
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        
        # Compute differences within accompaniment stream
        pitch_diff = acc_pitch[1:] - acc_pitch[:-1]      # [num_acc_total - 1]
        button_diff = acc_buttons[1:] - acc_buttons[:-1]  # [num_acc_total - 1]
        
        # ===== CONTOUR LOSS (SIGN-ONLY VERSION) =====
        # Sign-only contour loss: count matches between pitch_diff and button_diff signs
        # Compare signs: [-1, 0, 1] for each difference
        pitch_sign = torch.sign(pitch_diff)  # [num_acc_total - 1]
        button_sign = torch.sign(button_diff)  # [num_acc_total - 1]
        
        # Count matches: same sign means agreement (match)
        sign_matches = (pitch_sign == button_sign).float()  # [num_acc_total - 1]
        
        # Apply same_batch_mask to only consider valid pairs (consecutive tokens in same batch)
        masked_matches = sign_matches * same_batch_mask.float()  # [num_acc_total - 1]
        
        # Compute match rate: number of matches / number of valid pairs
        num_valid_pairs = same_batch_mask.float().sum().clamp(min=1)
        match_rate = masked_matches.sum() / num_valid_pairs
        
        # Loss = 1 - match_rate (we want to minimize when signs don't match)
        loss_contour = 1.0 - match_rate
        
        # ===== DEVIATE LOSS =====
        # Identify held notes: where consecutive pitches are the same
        # In the flattened accompaniment stream, check if acc_pitch[i+1] == acc_pitch[i]
        notes_held = (pitch_diff == 0).float()  # [num_acc_total - 1]
        
        if notes_held.sum() > 0:
            # Penalize button changes when notes are held
            # button_diff already contains the button changes
            held_button_changes = button_diff * notes_held * same_batch_mask.float()
            loss_deviate = torch.square(held_button_changes).sum() / (notes_held * same_batch_mask.float()).sum().clamp(min=1e-6)
        else:
            # If no held notes, add small penalty to encourage stability
            loss_deviate = 0.01 * torch.square(button_diff * same_batch_mask.float()).mean()
        
        return loss_contour, loss_deviate

    def compute_margin_loss(self, encoder_output: Tensor, role: Tensor) -> Tensor:
        """
        Regularize buttons to stay in [-1, 1] range.
        Only computed for accompaniment events.
        
        Args:
            buttons: [B, T] continuous button values
            role: [B, T] role sequence
        
        Returns:
            loss: Scalar margin loss
        """
        acc_mask = (role == self.ROLE_ACCOMP).float()
        
        if acc_mask.sum() == 0:
            return torch.tensor(0.0, device=encoder_output.device)
        
        # Extract only accompaniment encoder outputs
        acc_encoder_output = encoder_output * acc_mask  # [B, T]
        
        # Margin penalty: penalize values outside [-1, 1]
        margin_penalty = torch.square(
            torch.maximum(torch.abs(acc_encoder_output) - 1, torch.zeros_like(acc_encoder_output))
        )
        
        # Add range utilization term (encourage using full range, prevent collapse to center)
        # Compute variance only over accompaniment positions
        acc_values = encoder_output[acc_mask.bool()]  # Flatten to [num_acc]
        if acc_values.numel() > 1:
            range_utilization = 1.0 - torch.var(acc_values)  # Penalize low variance
        else:
            range_utilization = torch.tensor(0.0, device=encoder_output.device)
        
        # Compute mean margin penalty over accompaniment positions
        margin_loss_value = margin_penalty.sum() / acc_mask.sum().clamp(min=1)
        
        # Combine with range utilization (matching loss_funcs.py structure)
        loss_margin = margin_loss_value + 0.1 * range_utilization
        
        return loss_margin

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training forward pass for interleaved melody+accompaniment.
        
        Args:
            note_tokens: Dict with:
                - 'pitch': [B, T+1] pitch sequence
                - 'channel': [B, T+1] MIDI channel sequence (0=melody, 10=accomp)
        
        Returns:
            loss: Dict with loss components
            acc: Accuracy tensor
        
        Training alignment:
            - Input: pitch[0:T], role[0:T], arrows[0:T], buttons[0:T]
            - Target: pitch[1:T+1]
            
            For melody events at position t:
                arrow[t] = direction from previous melody pitch to pitch[t+1]
            For accomp events at position t:
                button[t] = encoded representation of accomp context
        """
        pitch = note_tokens['pitch']      # [B, T+1]
        channel = note_tokens['channel']  # [B, T+1] (0=melody, 10=accomp)
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Build role from channel: CHAN_MELODY (0) -> ROLE_MELODY (0), CHAN_ACCOMP (10) -> ROLE_ACCOMP (1)
        role = (channel == self.CHAN_ACCOMP).long()  # [B, T+1] (0=melody, 1=accomp)
        
        # Extract fine arrows for melody events (accomp events get ARROW_NA)
        arrows = self.extract_melody_arrows(pitch, role)  # [B, T+1], [B, T+1] -> [B, T]
        
        # Encode accompaniment to buttons
        button_values, button_valid, encoder_output = self.encode_accompaniment(pitch, role)  # [B, T+1], [B, T+1] -> [B, T], [B, T], [B, T]
        
        # Create decoder context
        decoder_context = {
            'pitch': pitch[:, :-1],           # [B, T]
            'role': role[:, :-1],             # [B, T]
            'arrow': arrows,                   # [B, T]
            'button_value': button_values,     # [B, T]
            'button_valid': button_valid,      # [B, T]
        }
        
        # Get logits from decoder
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]
        
        # Target is the next pitch (ground truth)
        target = pitch[:, 1:]  # [B, T]
        
        # Compute reconstruction loss
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        # Compute contour and deviate losses for accompaniment button learning
        loss_contour = torch.tensor(0.0, device=device)
        loss_deviate = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_contour', 0) > 0 or self.cfg.get('loss_deviate', 0) > 0:
            loss_contour, loss_deviate = self.compute_contour_deviate_losses(
                pitch[:, 1:], encoder_output, role[:, 1:] # contour similarity between pitch ground truth and encoder output
            )
        
        # Compute margin loss for button regularization
        loss_margin = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = self.compute_margin_loss(encoder_output, role[:, 1:]) 
        # Compute arrow consistency loss for melody
        loss_arrow_consistency = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            predicted_pitches = torch.argmax(logits, dim=-1)  # [B, T]
            # Create predicted pitch sequence for arrow extraction
            first_pitch = pitch[:, :1]
            predicted_pitch_seq = torch.cat([first_pitch, predicted_pitches], dim=1)
            predicted_arrows = self.extract_melody_arrows(predicted_pitch_seq, role)
            
            # Only compare melody positions (exclude ARROW_NA)
            melody_mask = (role[:, 1:] == self.ROLE_MELODY) & (arrows != self.ARROW_NA)
            if melody_mask.any():
                matches = (arrows == predicted_arrows) & melody_mask
                accuracy = matches.sum().float() / melody_mask.sum().float()
                loss_arrow_consistency = 1.0 - accuracy
        
        # Compute total loss
        loss_total = loss_recons * self.cfg.get('loss_recons', 1.0)
        
        if self.cfg.get('loss_contour', 0) > 0:
            loss_total = loss_total + self.cfg['loss_contour'] * loss_contour
        
        if self.cfg.get('loss_margin', 0) > 0:
            loss_total = loss_total + self.cfg['loss_margin'] * loss_margin
        
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_total = loss_total + self.cfg['loss_arrow_consistency'] * loss_arrow_consistency
        
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total = loss_total + self.cfg['loss_deviate'] * loss_deviate
        
        # Compute accuracy
        acc = self.compute_accuracy(logits, target)
        
        # Return loss dictionary
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_contour': loss_contour,
            'loss_margin': loss_margin,
            'loss_arrow_consistency': loss_arrow_consistency,
            # Placeholders for compatibility
            'loss_coarse_direction': torch.tensor(0.0, device=device),
            'loss_deviate': torch.tensor(0.0, device=device),
            'loss_button_held': torch.tensor(0.0, device=device),
            'loss_norm_pos': torch.tensor(0.0, device=device),
            'loss_pitch_button': torch.tensor(0.0, device=device),
            'loss_button_concentration': torch.tensor(0.0, device=device),
            'loss_window_corr': torch.tensor(0.0, device=device),
            'loss_contour_perc': torch.tensor(0.0, device=device),
            'loss_multi_step_perc': torch.tensor(0.0, device=device),
            'loss_interval_perc': torch.tensor(0.0, device=device),
            'loss_shape_perc': torch.tensor(0.0, device=device),
        }
        return loss, acc
 
    @torch.inference_mode()
    def gen_pitch_token(
        self, 
            note_tokens: Dict[str, Tensor],
        temperature: float = 1.0
    ) -> int:
        """
        Generate next pitch token given interleaved context.
        
        Args:
            note_tokens: Dict with:
                - 'pitch': [B, T] pitches so far
                - 'role': [B, T] roles for each position
                - 'arrow': [B, T] user-provided arrows (for melody) or ARROW_NA (for accomp)
                - 'button_value': [B, T] button values (for accomp)
                - 'button_valid': [B, T] button validity flags
            temperature: Sampling temperature
        
        Returns:
            next_token: Integer pitch value (0-127)
        """
        logits, _ = self.decoder(
            note_tokens,
            return_intermediates=True,
            cache=None,
            seq_start_pos=None
        )
        
        logits = logits[:, -1]  # [B, vocab_size]
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
            
        return next_token.item()

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels).sum().float()
        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)

        return acc
    
 
class Decoder_arrows_and_buttons_simpler(nn.Module):
    """
    Fused Decoder that accepts either Arrows (discrete) or Buttons (continuous)
    based on the note channel.
    """
    def __init__(
        self,
        *,
        max_seq_len,
        dim,
        depth,
        heads,
        rotary_pos_emb=True,
        attn_flash=True,
        causal=True,
        emb_dropout=0.1
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        
        # 1. Pitch Embedding (Base Input)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)

        # 2. Arrow Embedding (For Melody)
        # Discrete lookup for 7 arrow types
        self.arrow_emb = nn.Embedding(VOCAB_SIZE_ARROWS, dim)

        # 3. Button Projection (For Accompaniment)
        # Maps continuous scalar [-1, 1] to a dense vector of size 'dim'.
        # We use an MLP to allow non-linear mappings, similar to how an 
        # Embedding table allows arbitrary vectors for indices.
        self.button_proj = nn.Sequential(
            nn.Linear(1, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim)
        )

        # Role Embedding (The "Instruction Manual")
        # Tells the Transformer: "Interpret the control vector as Relative (Arrow) or Absolute (Button)"
        self.role_emb = nn.Embedding(2, dim) # 0=Melody, 1=Accomp

        self.emb_dropout = nn.Dropout(emb_dropout)

        # Attention Layers (Standard)
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )

        self.init_()

        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)

    def init_(self):
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.arrow_emb.weight)
        nn.init.kaiming_normal_(self.role_emb.weight)
        #nn.init.kaiming_normal_(self.to_logits.weight)
        for layer in self.button_proj:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)


    def forward(
        self,
        decoder_context: Dict[str, Tensor], # Contains 'pitch', 'arrow', 'button', 'is_melody'
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        # Unpack inputs
        pitch_seq = decoder_context['pitch']     # [B, T]
        arrow_seq = decoder_context['arrow']     # [B, T] (Indices 0-6)
        button_seq = decoder_context['button']   # [B, T] (Continuous -1 to 1)
        role_seq = decoder_context['role']   # [B, T] 

        # --- 1. Compute Embeddings ---
        
        # A. Base Pitch Embedding
        x_pitch = self.pitch_emb(pitch_seq)

        # Melody Path: Lookup Arrow Embedding
        x_arrow = self.arrow_emb(arrow_seq.long()) # [B, T, dim]

        x_role = self.arrow_emb(role_seq.long()) # [B, T, dim]

        # Accomp Path: Project Continuous Button
        # button_seq is [B, T] -> needs [B, T, 1] for Linear layer
        x_button = self.button_proj(button_seq.unsqueeze(-1)) # [B, T, dim]

        # MULTIPLEXING (The Critical Fix)
        # Create the Unified Control Vector based on the Role
        # If role==0 (Melody): Pick Arrow Vector
        # If role==1 (Accomp): Pick Button Vector
        is_accomp = (role_seq == 1).unsqueeze(-1) # [B, T, 1]
        
        # Soft-switch (or hard switch using where)
        # Since these are mutually exclusive, we can just mask and sum
        control_vec = torch.where(is_accomp.bool(), x_button, x_arrow)

        # Add Control to Pitch (Additive Conditioning)
        x = x_pitch + control_vec + x_role

        x = self.emb_dropout(x)
        
        x, intermediates = self.attn_layers(
            x, 
            mask=mask, 
            mems=mems, 
            cache=cache, 
            return_hiddens=True, 
            seq_start_pos=seq_start_pos, 
            **kwargs
        )   
        # Project to pitch logits
        logits = self.to_logits(x)

        if return_intermediates:
            return logits, intermediates
        return logits

class AE_arrows_and_buttons_simpler(nn.Module):
    """
    Main Architecture fusing:
    1. Encoder_no_dtime (running on accompaniment)
    2. Deterministic Arrow Logic (running on melody)
    3. FusionDecoder (combining them)
    """
    def __init__(self, encoder, decoder, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder      # Your existing Encoder_no_dtime
        self.quantizer = IntegerQuantizer(cfg['num_buttons'])
        self.decoder = decoder      # The new FusionDecoder
        self.ignore_index = PAD_IDX # or whatever your pad index is

    def get_melody_mask(self, note_tokens):
        # Assuming channel 0 is melody, others are accompaniment
        # Adjust logic based on your specific dataset format
        return (note_tokens['channel'] == 0).float()

    def encode_to_buttons(self, pitch: Tensor, role: Tensor) -> Tensor:
        """
        Encode only accompaniment pitches to button indices via encoder + quantizer.
        Processes each batch sequence independently, extracting and encoding only accomp tokens.
        
        Returns button indices in range [num_arrows+1, num_arrows+num_buttons] for accompaniment,
        0 (NA) for melody positions.
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Target pitch and role
        target_pitch = pitch[:, 1:]  # [B, T]
        target_role = role[:, 1:]    # [B, T]
        
        # Initialize outputs
        button_keys = torch.zeros(B, T, dtype=torch.long, device=device)  # Will hold button indices
        encoder_output = torch.zeros(B, T, dtype=torch.float, device=device)  # For loss computation
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract accompaniment mask for this sequence
            acc_mask_b = (target_role[b] == self.ROLE_ACCOMP)  # [T]
            num_acc = acc_mask_b.sum().item()
            
            if num_acc == 0:
                # No accompaniment in this sequence, skip
                continue
            
            # Extract accompaniment pitches
            acc_pitches = target_pitch[b][acc_mask_b]  # [num_acc]
            
            # Encode accompaniment sequence
            encoder_context = {'pitch': acc_pitches.unsqueeze(0)}  # [1, num_acc]
            e_acc = self.encoder(encoder_context)  # [1, num_acc] continuous values
            e_acc = e_acc.squeeze(0)  # [num_acc]
            
            # Quantize to discrete button indices (0 to num_buttons-1)
            button_discrete = self.quantizer.real_to_discrete(e_acc)  # [num_acc]
            
            # Shift to mixed vocabulary range
            button_values = button_discrete + self.num_arrows + 1  # +1 because 0 is NA, 1-7 are arrows
            
            # Scatter back to original positions
            acc_indices = torch.where(acc_mask_b)[0]  # Indices where acc_mask_b is True
            button_keys[b, acc_indices] = button_values
            encoder_output[b, acc_indices] = e_acc.float()
        
        return button_keys, encoder_output

    def pitch_to_arrow(self, pitch_seq: Tensor) -> Tensor:
        """
        Convert pitch differences to arrow indices (1-7).
        Arrow 0 is reserved for NA, so we add 1 to standard arrow indices.
        
        Returns arrows in range [1, 7] (shifted by 1 from standard 0-6).
        """
        d = pitch_seq[:, 1:] - pitch_seq[:, :-1]  # [B, T]
        
        arrows = torch.zeros_like(d)
        arrows[d <= -8] = 1   # large descending (was 0, now 1)
        arrows[(d >= -7) & (d <= -3)] = 2   # medium descending
        arrows[(d >= -2) & (d <= -1)] = 3   # small descending
        arrows[d == 0] = 4   # stay
        arrows[(d >= 1) & (d <= 2)] = 5   # small ascending
        arrows[(d >= 3) & (d <= 7)] = 6   # medium ascending
        arrows[d >= 8] = 7   # large ascending
        
        return arrows.long()

    def extract_melody_arrows(self, pitch: Tensor, role: Tensor) -> Tensor:
        """
        Extract arrows only from consecutive melody notes.
        Processes each batch sequence independently, extracting and computing arrows only for melody.
        Returns arrow indices (1-7) for melody, 0 for accompaniment.
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Initialize with 0 (NA)
        arrows = torch.zeros(B, T, dtype=torch.long, device=device)
        
        # Target role and pitch
        target_role = role[:, 1:]  # [B, T]
        target_pitch = pitch[:, 1:]  # [B, T]
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract melody mask for this sequence
            mel_mask_b = (target_role[b] == self.ROLE_MELODY)  # [T]
            num_mel = mel_mask_b.sum().item()
            
            if num_mel < 2:
                # Need at least 2 melody notes to compute arrows
                continue
            
            # Extract melody pitches (consecutive melody-only sequence)
            mel_pitches = target_pitch[b][mel_mask_b]  # [num_mel]
            
            # Compute arrows for this melody sequence using pitch_to_arrow
            # pitch_to_arrow expects [B, T] and returns [B, T-1]
            mel_pitch_seq = mel_pitches.unsqueeze(0)  # [1, num_mel]
            mel_arrows = self.pitch_to_arrow(mel_pitch_seq)  # [1, num_mel-1]
            mel_arrows = mel_arrows.squeeze(0)  # [num_mel-1]
            
            # Scatter back to original positions
            # Arrow at position i indicates transition FROM melody[i] TO melody[i+1]
            # So mel_arrows[i] should be placed at the position of melody[i+1] in the original sequence
            mel_indices = torch.where(mel_mask_b)[0]  # Indices where mel_mask_b is True
            
            if len(mel_indices) > 1:
                # Place arrows at positions [1:] (skip first melody note, it has no incoming arrow)
                target_positions = mel_indices[1:]  # Positions of melody notes 1, 2, ..., num_mel-1
                arrows[b, target_positions] = mel_arrows
        
        return arrows

    def build_keys(self, pitch: Tensor, channel: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Build unified 'key' sequence from pitch and channel.
        
        Returns:
            keys: [B, T] mixed vocabulary (1-7 for arrows, 8-31 for buttons, 0 for NA)
            encoder_output: [B, T] continuous encoder output (for losses)
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Build role from channel
        role = (channel != self.CHAN_MELODY).long()  # 0=melody, 1=accomp
        
        # Get buttons for accompaniment (8-31, 0 for melody positions)
        buttons, encoder_output = self.encode_to_buttons(pitch, role)  # [B, T], [B, T]
        
        # Get arrows for melody (1-7, 0 for accomp positions)
        arrows = self.extract_melody_arrows(pitch, role)  # [B, T]
        
        
        return buttons, encoder_output, arrows, role

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training Forward Pass with Fully Vectorized "Filter-then-Diff"
        """
        # 1. Setup Data & Masks
        pitch = note_tokens['pitch'] # [B, T+1]
        channel = note_tokens['channel']
        batch_size, seq_len_plus_1 = pitch.shape
        device = pitch.device
        
                # Build keys and get encoder output
        buttons, arrows, encoder_output, role = self.build_keys(pitch, channel)  # [B, T], [B, T], [B, T+1]

        # Decoder context
        decoder_context = {
            'pitch': pitch[:, :-1],  # [B, T]
            'button': buttons,  
            'arrow': arrows,         # [B, T]
            'role': role[:, :-1]     # [B, T]
        }
        
        # Get logits
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]
      
        # Target
        target = pitch[:, 1:]  # [B, T]
        
        # Reconstruction loss
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )
        
        # Contour loss for accompaniment buttons
        loss_contour = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.compute_contour_loss(pitch[:, 1:], encoder_output, role[:, 1:])
        
        # Deviate loss for accompaniment
        loss_deviate = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_deviate = self.compute_deviate_loss(pitch[:, 1:], encoder_output, role[:, 1:])

        # Arrow consistency loss for melody
        loss_arrow_consistency = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_arrow_consistency = self.compute_arrow_consistency_loss(
                pitch,           # [B, T+1] full pitch sequence
                logits,          # [B, T, vocab_size] predicted logits
                arrows,            # [B, T] input keys (arrows for melody)
                role             # [B, T+1] role sequence
            )
        
        # Placeholder
        #loss_button_held = torch.tensor(0.0, device=device)
        
        # Total loss
        loss_total = loss_recons * self.cfg.get('loss_recons', 1.0)
        if self.cfg.get('loss_contour', 0) > 0:
            loss_total = loss_total + self.cfg['loss_contour'] * loss_contour
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total = loss_total + self.cfg['loss_deviate'] * loss_deviate
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_total = loss_total + self.cfg['loss_arrow_consistency'] * loss_arrow_consistency
        
        # Accuracy
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_contour': loss_contour,
            # Placeholders for compatibility
            'loss_margin': torch.tensor(0.0, device=device),
            'loss_arrow_consistency': loss_arrow_consistency,
            'loss_deviate': loss_deviate,
            'loss_coarse_direction': torch.tensor(0.0, device=device),
            'loss_button_held': torch.tensor(0.0, device=device), # Placeholder for compatibility
            'loss_norm_pos': torch.tensor(0.0, device=device),
            'loss_pitch_button': torch.tensor(0.0, device=device),
            'loss_button_concentration': torch.tensor(0.0, device=device),
            'loss_window_corr': torch.tensor(0.0, device=device),
            'loss_contour_perc': torch.tensor(0.0, device=device),
            'loss_multi_step_perc': torch.tensor(0.0, device=device),
            'loss_interval_perc': torch.tensor(0.0, device=device),
            'loss_shape_perc': torch.tensor(0.0, device=device),
        }
        return loss, acc

    def compute_contour_loss(self, pitch: Tensor, encoder_output: Tensor, role: Tensor) -> Tensor:
        """
        Contour loss for accompaniment only (using multi-step contour loss).
        Processes each batch sequence independently, extracting only accompaniment tokens.
        """
        B, T = pitch.shape
        device = pitch.device
        
        # Import the loss function
        from loss_funcs import multi_step_contour_loss
        
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract accompaniment mask for this sequence
            acc_mask_b = (role[b] == self.ROLE_ACCOMP)  # [T]
            num_acc = acc_mask_b.sum().item()
            
            if num_acc < 2:
                # Need at least 2 accompaniment notes for contour loss
                continue
            
            # Extract accompaniment pitches and buttons (consecutive accomp-only sequence)
            acc_pitches = pitch[b][acc_mask_b]  # [num_acc]
            acc_buttons = encoder_output[b][acc_mask_b]  # [num_acc]
            
            # Compute multi-step contour loss for this accompaniment sequence
            # multi_step_contour_loss expects [batch, seq_len]
            acc_pitch_seq = acc_pitches.unsqueeze(0)  # [1, num_acc]
            acc_button_seq = acc_buttons.unsqueeze(0)  # [1, num_acc]
            
            batch_loss = multi_step_contour_loss(
                acc_pitch_seq, 
                acc_button_seq, 
                max_steps=self.cfg.get('contour_max_steps', 5)
            )
            
            total_loss = total_loss + batch_loss
            valid_batches += 1
        
        # Average over valid batches
        if valid_batches > 0:
            return total_loss / valid_batches
        else:
            return torch.tensor(0.0, device=device)

    def compute_deviate_loss(self, pitch: Tensor, encoder_output: Tensor, role: Tensor) -> Tensor:
        """
        Deviate loss for accompaniment only (using multi-step contour loss).
        Processes each batch sequence independently, extracting only accompaniment tokens.
        """
        B, T = pitch.shape
        device = pitch.device
        
        # Import the loss function
        from loss_funcs import deviate_loss
        
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract accompaniment mask for this sequence
            acc_mask_b = (role[b] == self.ROLE_ACCOMP)  # [T]
            num_acc = acc_mask_b.sum().item()
            
            if num_acc < 2:
                # Need at least 2 accompaniment notes for contour loss
                continue
            
            # Extract accompaniment pitches and buttons (consecutive accomp-only sequence)
            acc_pitches = pitch[b][acc_mask_b]  # [num_acc]
            acc_buttons = encoder_output[b][acc_mask_b]  # [num_acc]
            
            # Compute multi-step contour loss for this accompaniment sequence
            # multi_step_contour_loss expects [batch, seq_len]
            acc_pitch_seq = acc_pitches.unsqueeze(0)  # [1, num_acc]
            acc_button_seq = acc_buttons.unsqueeze(0)[:, :-1]  # [1, num_acc]
            
            if acc_button_seq.shape[1] >= 1:
                batch_loss = deviate_loss(
                    acc_pitch_seq, 
                    acc_button_seq, 
                )
            
            total_loss = total_loss + batch_loss
            valid_batches += 1
        
        # Average over valid batches
        if valid_batches > 0:
            return total_loss / valid_batches
        else:
            return torch.tensor(0.0, device=device)

    def compute_arrow_consistency_loss(
        self, 
        input_pitch: Tensor,      # [B, T+1] ground truth pitch sequence
        predicted_logits: Tensor, # [B, T, vocab_size] predicted pitch logits
        input_arrows: Tensor,     # [B, T] input arrows 
        role: Tensor              # [B, T+1] role sequence
    ) -> Tensor:
        """
        Arrow consistency loss for melody only.
        Processes each batch sequence independently, extracting only melody tokens.
        
        Compares input arrows with arrows derived from predicted pitches.
        """
        B, T_plus_1 = input_pitch.shape
        T = T_plus_1 - 1
        device = input_pitch.device
        
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract melody mask for target positions [1:]
            mel_mask_b = (role[b, 1:] == self.ROLE_MELODY)  # [T]
            num_mel = mel_mask_b.sum().item()
            
            if num_mel < 2:
                # Need at least 2 melody notes to compute arrows
                continue
            
            # Extract melody positions
            mel_indices = torch.where(mel_mask_b)[0]  # Indices of melody notes
            
            # Extract input arrows for melody positions
            # Keys contain arrows (1-7) for melody, buttons (8+) for accomp
            input_keys_b = input_arrows[b]  # [T]
            input_arrows_mel = input_keys_b[mel_indices]  # [num_mel] - arrows at melody positions
            
            # Extract ground truth melody pitches (for computing expected arrows)
            mel_mask_full = (role[b] == self.ROLE_MELODY)  # [T+1]
            mel_indices_full = torch.where(mel_mask_full)[0]
            input_pitch_mel = input_pitch[b][mel_indices_full]  # [num_mel] ground truth melody
            
            # Extract predicted logits for melody positions
            predicted_logits_mel = predicted_logits[b, mel_indices, :]  # [num_mel, vocab_size]
            
            # Get predicted pitches from logits (argmax for discrete prediction)
            predicted_pitch_mel = torch.argmax(predicted_logits_mel, dim=-1)  # [num_mel]
            
            # Build predicted pitch sequence: first pitch from input, rest from predictions
            # This matches the decoder's autoregressive structure
            predicted_pitch_seq = torch.cat([
                input_pitch_mel[:1],      # First melody pitch (from input)
                predicted_pitch_mel       # Predicted melody pitches
            ])  # [num_mel+1]
            
            # Compute arrows from predicted pitch sequence
            predicted_arrows_mel = self.pitch_to_arrow(predicted_pitch_seq.unsqueeze(0))  # [1, num_mel]
            predicted_arrows_mel = predicted_arrows_mel.squeeze(0)  # [num_mel]
            
            # Compare with input arrows
            # input_arrows_mel has shape [num_mel], representing arrows at each melody position
            # predicted_arrows_mel has shape [num_mel], arrows from predicted pitches
            
            # Compute accuracy: how many arrows match?
            matches = (input_arrows_mel == predicted_arrows_mel).float()
            match_rate = matches.mean()
            
            # Loss = 1 - match_rate (minimize when arrows don't match)
            batch_loss = 1.0 - match_rate
            
            total_loss = total_loss + batch_loss
            valid_batches += 1
        
        # Average over valid batches
        if valid_batches > 0:
            return total_loss / valid_batches
        else:
            return torch.tensor(0.0, device=device)

    def pitch_to_arrow(self, note_tokens: dict) -> torch.Tensor:
        """
        Derives arrows from pitch differences ONLY between melody tokens.
        
        Logic:
           1. Extract only Melody tokens from the batch.
           2. Calculate diff = Melody[i] - Melody[i-1].
           3. Map diff to Arrow ID.
           4. Place Arrow ID at the position corresponding to Melody[i].
              (This ensures that when the model is at step i-1 predicting Melody[i],
               it sees the arrow describing the jump to Melody[i]).
               
        Returns:
           arrows: [B, T] tensor aligned with Decoder inputs (pitch[:, :-1])
        """
        pitch = note_tokens['pitch'] # [B, T+1]
        device = pitch.device
        B, seq_len_plus_1 = pitch.shape
        
        # 1. Get Masks
        # melody_mask: 1 where token is Melody, 0 where Accompaniment
        melody_mask = self.get_melody_mask(note_tokens).bool() # [B, T+1]
        
        # 2. Prepare for Vectorized Ops
        # We need original indices to scatter results back later
        flat_indices = torch.arange(pitch.numel(), device=device)
        
        # Batch indices to ensure we don't diff across samples
        batch_indices = torch.arange(B, device=device).unsqueeze(-1).expand_as(pitch).reshape(-1)
        
        # Flatten pitch
        flat_pitch = pitch.reshape(-1)
        
        # 3. Filter: Select ONLY Melody Tokens
        # m_pitch: [Total_Melody_Notes]
        m_pitch = torch.masked_select(flat_pitch, melody_mask.reshape(-1))
        m_batch = torch.masked_select(batch_indices, melody_mask.reshape(-1))
        m_indices = torch.masked_select(flat_indices, melody_mask.reshape(-1))
        
        # 4. Compute Differences (Melody[i] - Melody[i-1])
        # We need at least 2 notes to have a diff
        if m_pitch.numel() < 2:
            return torch.zeros(B, seq_len_plus_1 - 1, device=device, dtype=torch.long)

        d_pitch = m_pitch[1:] - m_pitch[:-1] # [Total_Melody - 1]
        
        # 5. Validate Diffs (Check Batch Boundaries)
        # Check if index i and i-1 belong to the same batch
        valid_transition = (m_batch[1:] == m_batch[:-1])
        
        # Filter invalid transitions (jumps between batches)
        valid_diffs = d_pitch[valid_transition]
        
        # We need the indices of the TARGET notes (Melody[i]) to place the arrows
        # m_indices[1:] corresponds to the "destination" note of the diff
        target_indices = m_indices[1:][valid_transition]
        
        # 6. Map Differences to Discrete Arrows [0-6]
        # Initialize with a default (e.g., 3 for stay, or a specific PAD token)
        # We use a temporary tensor for the values
        arrow_vals = torch.zeros_like(valid_diffs, dtype=torch.long)
        
        # Apply thresholds (Vectorized)
        arrow_vals = torch.where(valid_diffs <= -8, torch.tensor(0, device=device), arrow_vals)
        arrow_vals = torch.where((valid_diffs >= -7) & (valid_diffs <= -3), torch.tensor(1, device=device), arrow_vals)
        arrow_vals = torch.where((valid_diffs >= -2) & (valid_diffs <= -1), torch.tensor(2, device=device), arrow_vals)
        arrow_vals = torch.where(valid_diffs == 0, torch.tensor(3, device=device), arrow_vals)
        arrow_vals = torch.where((valid_diffs >= 1) & (valid_diffs <= 2), torch.tensor(4, device=device), arrow_vals)
        arrow_vals = torch.where((valid_diffs >= 3) & (valid_diffs <= 7), torch.tensor(5, device=device), arrow_vals)
        arrow_vals = torch.where(valid_diffs >= 8, torch.tensor(6, device=device), arrow_vals)

        # 7. Scatter back to Full Tensor
        # Create full-sized arrow tensor [B, T+1] (flattened first)
        arrows_full = torch.zeros(pitch.numel(), device=device, dtype=torch.long)
        
        # Scatter values at the TARGET indices
        # If pitch[k] is a melody note, arrows_full[k] now holds the arrow to reach it
        arrows_full.scatter_(0, target_indices, arrow_vals)
        
        # Reshape back to [B, T+1]
        arrows_full = arrows_full.view(B, seq_len_plus_1)
        
        # 8. Align with Decoder Context
        # Decoder Context 'pitch' is pitch[:, :-1] (indices 0 to T-1)
        # We use context[t] to predict target[t] (which is pitch[t+1])
        # Therefore, if we want the arrow to guide prediction of pitch[t+1], 
        # we need the arrow to be present at context position t.
        # Since arrows_full[k] holds the arrow for pitch[k],
        # arrows_full[t+1] holds the arrow for pitch[t+1].
        # So we want output[t] = arrows_full[t+1].
        # This corresponds to slicing arrows_full[:, 1:]
        
        arrows_out = arrows_full[:, 1:] # [B, T]
        
        # Mask out accompaniment arrows (Optional, but cleaner)
        # (The FusionDecoder applies masking anyway, but this zeros out unused slots)
        # Note: arrows_out corresponds to targets pitch[:, 1:]. 
        # So we use melody_mask[:, 1:]
        target_melody_mask = melody_mask[:, 1:]
        arrows_out = arrows_out * target_melody_mask.long()
        
        return arrows_out

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels).sum().float()
        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)

        return acc

#===================================================================================================
# MIXED VOCABULARY APPROACH
# Arrows (melody) and Buttons (accompaniment) share a single vocabulary:
#   0: NA (not applicable / padding)
#   1-7: fine arrows (melody pitch intervals)
#   8 to 8+num_buttons-1: buttons (accompaniment control)
#===================================================================================================

class Decoder_mixed_vocab(nn.Module):
    """
    Simple decoder using mixed vocabulary for arrows and buttons.
    
    Key vocabulary:
        0: KEY_NA (not applicable)
        1-7: arrows (fine pitch intervals for melody)
        8 to 8+num_buttons-1: buttons (for accompaniment)
    
    Architecture: Simple embedding addition (like Decoder_melody)
        x = pitch_emb + key_emb
    """
    # Constants
    KEY_NA: int = 0
    ARROW_OFFSET: int = 1  # arrows are 1-7
    BUTTON_OFFSET: int = 8  # buttons start at 8
    
    def __init__(
        self,
        *,
        max_seq_len: int,
        dim: int,
        depth: int,
        heads: int,
        num_buttons: int = 12,  # Number of button values (vocab will be 8 + num_buttons)
        num_arrows: int = 7,  # Number of arrow values (vocab will be 1-7)
        emb_dropout: float = 0.,
        pitch_history_dropout: float = 0.0,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        causal: bool = True
    ):
        super().__init__()
        
        self.emb_dim = dim
        self.max_seq_len = max_seq_len
        self.pitch_history_dropout = pitch_history_dropout
        self.num_buttons = num_buttons
        self.num_arrows = num_arrows
        
        # Vocabulary size: 0 (NA) + 7 (arrows) + num_buttons
        self.key_vocab_size = self.num_arrows + 1 + self.num_buttons  # 0=NA, 1-7=arrows, 8-31=buttons (for 24 buttons)
        
        # Embeddings
        self.role_emb = nn.Embedding(2, dim) # role embedding: 0=Melody, 1=Accomp
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        self.key_emb = nn.Embedding(self.key_vocab_size, dim)
        
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )
        
        self.init_()
        
        # Output projection to pitch logits
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.key_emb.weight)
        # Initialize KEY_NA (0) to zeros - no conditioning
        with torch.no_grad():
            self.key_emb.weight[0] = torch.zeros_like(self.key_emb.weight[0])

        # --- ORDERED INITIALIZATION FOR BUTTONS ---
        # Mimic the continuous scalar behavior of the pre-trained model. This gives the Decoder a "head start," making "Button 19" mathematically "greater" than "Button 8" right from step 0.
        # We want Button 8 to be "Vector * -1" and Button 19 to be "Vector * +1"
        with torch.no_grad():
            # 1. Pick a random "Direction" in the high-dimensional space
            direction_vector = torch.randn(1, self.emb_dim)
            direction_vector = F.normalize(direction_vector, dim=1)
            
            # 2. Create a Linear Ramp from -1 to 1
            # shape: [num_buttons, 1]
            ramp = torch.linspace(-1, 1, self.num_buttons).unsqueeze(1)
            
            # 3. Project the ramp along the direction
            # This creates a set of vectors that are collinear and ordered
            ordered_embeddings = ramp * direction_vector
            
            # 4. Assign to the button section of the embedding table
            start = self.BUTTON_OFFSET # e.g., 8
            end = start + self.num_buttons
            self.key_emb.weight[start:end] = ordered_embeddings
            
            # 5. Initialize NA (0) to zero
            self.key_emb.weight[0].zero_()     

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Forward pass with simple embedding addition.
        
        Args:
            past_tokens: Dict with:
                - 'pitch': [B, T] MIDI pitch values
                - 'key': [B, T] mixed vocabulary indices (0=NA, 1-7=arrows, 8+=buttons)
        
        Returns:
            logits: [B, T, VOCAB_SIZE_PITCH]
        """
        B, T = past_tokens['pitch'].shape
        device = past_tokens['pitch'].device
        
        role = past_tokens['role']  # [B, T]
        # Embed pitch
        e_pitch = self.pitch_emb(past_tokens['pitch'])  # [B, T, dim]
        
        # Role-conditional pitch history dropout (only for accompaniment)
        if self.training and self.pitch_history_dropout > 0:
            keep_prob = 1.0 - self.pitch_history_dropout
            keep_mask = (torch.rand(B, T, 1, device=device) < keep_prob).float()
            
            # Only apply dropout to accompaniment positions (role == 1)
            accomp_mask = (role == 1).unsqueeze(-1).float()  # [B, T, 1]
            # keep_mask=1 for melody, random for accomp
            keep_mask = 1.0 - accomp_mask * (1.0 - keep_mask)
            
            e_pitch = e_pitch * keep_mask
        
        # Embed key (mixed arrows/buttons)
        e_key = self.key_emb(past_tokens['key'].long())  # [B, T, dim]
        # Simple addition (like Decoder_melody)
        x = e_pitch + e_key

        # Embed role
        e_role = self.role_emb(role.long())  # [B, T, dim]
        x = x + e_role # Pitch + Key + Role
        
        # Dropout
        x = self.emb_dropout(x)
        
        # Attention layers
        x, intermediates = self.attn_layers(
            x,
            mask=mask,
            mems=mems,
            cache=cache,
            return_hiddens=True,
            seq_start_pos=seq_start_pos,
            **kwargs
        )
        
        # Output logits
        logits = self.to_logits(x)
        
        if return_intermediates:
            return logits, intermediates
        return logits


class AE_mixed_vocab(Module):
    """
    Autoencoder with mixed vocabulary for arrows and buttons.
    
    Uses a single 'key' sequence where:
        - Melody notes get arrow values (1-7)
        - Accompaniment notes get button values (8-31)
        - 0 is NA/padding
    
    The pre-trained encoder generates button indices for accompaniment.
    Arrows are computed deterministically from melody pitch differences.
    """
    # Role constants
    ROLE_MELODY: int = 0
    ROLE_ACCOMP: int = 1
    # Channel constants
    CHAN_MELODY: int = 0
    
    def __init__(
        self,
        encoder: nn.Module,  # Pre-trained Encoder_no_dtime
        decoder: Decoder_mixed_vocab,
        cfg: Optional[Dict] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(cfg.get('num_buttons', 12))
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len
        self.num_buttons = cfg.get('num_buttons', 12)
        self.num_arrows = cfg.get('num_arrows', 7)

    def encode_to_buttons(self, pitch: Tensor, role: Tensor) -> Tensor:
        """
        Encode only accompaniment pitches to button indices via encoder + quantizer.
        Processes each batch sequence independently, extracting and encoding only accomp tokens.
        
        Returns button indices in range [num_arrows+1, num_arrows+num_buttons] for accompaniment,
        0 (NA) for melody positions.
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Target pitch and role
        target_pitch = pitch[:, 1:]  # [B, T]
        target_role = role[:, 1:]    # [B, T]
        
        # Initialize outputs
        button_keys = torch.zeros(B, T, dtype=torch.long, device=device)  # Will hold button indices
        encoder_output = torch.zeros(B, T, dtype=torch.float, device=device)  # For loss computation
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract accompaniment mask for this sequence
            acc_mask_b = (target_role[b] == self.ROLE_ACCOMP)  # [T]
            num_acc = acc_mask_b.sum().item()
            
            if num_acc == 0:
                # No accompaniment in this sequence, skip
                continue
            
            # Extract accompaniment pitches
            acc_pitches = target_pitch[b][acc_mask_b]  # [num_acc]
            
            # Encode accompaniment sequence
            encoder_context = {'pitch': acc_pitches.unsqueeze(0)}  # [1, num_acc]
            e_acc = self.encoder(encoder_context)  # [1, num_acc] continuous values
            e_acc = e_acc.squeeze(0)  # [num_acc]
            
            # Quantize to discrete button indices (0 to num_buttons-1)
            button_discrete = self.quantizer.real_to_discrete(e_acc)  # [num_acc]
            
            # Shift to mixed vocabulary range
            button_values = button_discrete + self.num_arrows + 1  # +1 because 0 is NA, 1-7 are arrows
            
            # Scatter back to original positions
            acc_indices = torch.where(acc_mask_b)[0]  # Indices where acc_mask_b is True
            button_keys[b, acc_indices] = button_values
            encoder_output[b, acc_indices] = e_acc.float()
        
        return button_keys, encoder_output

    def pitch_to_arrow(self, pitch_seq: Tensor) -> Tensor:
        """
        Convert pitch differences to arrow indices (1-7).
        Arrow 0 is reserved for NA, so we add 1 to standard arrow indices.
        
        Returns arrows in range [1, 7] (shifted by 1 from standard 0-6).
        """
        d = pitch_seq[:, 1:] - pitch_seq[:, :-1]  # [B, T]
        
        arrows = torch.zeros_like(d)
        arrows[d <= -8] = 1   # large descending (was 0, now 1)
        arrows[(d >= -7) & (d <= -3)] = 2   # medium descending
        arrows[(d >= -2) & (d <= -1)] = 3   # small descending
        arrows[d == 0] = 4   # stay
        arrows[(d >= 1) & (d <= 2)] = 5   # small ascending
        arrows[(d >= 3) & (d <= 7)] = 6   # medium ascending
        arrows[d >= 8] = 7   # large ascending
        
        return arrows.long()

    def extract_melody_arrows(self, pitch: Tensor, role: Tensor) -> Tensor:
        """
        Extract arrows only from consecutive melody notes.
        Processes each batch sequence independently, extracting and computing arrows only for melody.
        Returns arrow indices (1-7) for melody, 0 for accompaniment.
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Initialize with 0 (NA)
        arrows = torch.zeros(B, T, dtype=torch.long, device=device)
        
        # Target role and pitch
        target_role = role[:, 1:]  # [B, T]
        target_pitch = pitch[:, 1:]  # [B, T]
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract melody mask for this sequence
            mel_mask_b = (target_role[b] == self.ROLE_MELODY)  # [T]
            num_mel = mel_mask_b.sum().item()
            
            if num_mel < 2:
                # Need at least 2 melody notes to compute arrows
                continue
            
            # Extract melody pitches (consecutive melody-only sequence)
            mel_pitches = target_pitch[b][mel_mask_b]  # [num_mel]
            
            # Compute arrows for this melody sequence using pitch_to_arrow
            # pitch_to_arrow expects [B, T] and returns [B, T-1]
            mel_pitch_seq = mel_pitches.unsqueeze(0)  # [1, num_mel]
            mel_arrows = self.pitch_to_arrow(mel_pitch_seq)  # [1, num_mel-1]
            mel_arrows = mel_arrows.squeeze(0)  # [num_mel-1]
            
            # Scatter back to original positions
            # Arrow at position i indicates transition FROM melody[i] TO melody[i+1]
            # So mel_arrows[i] should be placed at the position of melody[i+1] in the original sequence
            mel_indices = torch.where(mel_mask_b)[0]  # Indices where mel_mask_b is True
            
            if len(mel_indices) > 1:
                # Place arrows at positions [1:] (skip first melody note, it has no incoming arrow)
                target_positions = mel_indices[1:]  # Positions of melody notes 1, 2, ..., num_mel-1
                arrows[b, target_positions] = mel_arrows
        
        return arrows

    def build_keys(self, pitch: Tensor, channel: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Build unified 'key' sequence from pitch and channel.
        
        Returns:
            keys: [B, T] mixed vocabulary (1-7 for arrows, 8-31 for buttons, 0 for NA)
            encoder_output: [B, T] continuous encoder output (for losses)
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Build role from channel
        role = (channel != self.CHAN_MELODY).long()  # 0=melody, 1=accomp
        
        # Get buttons for accompaniment (8-31, 0 for melody positions)
        button_keys, encoder_output = self.encode_to_buttons(pitch, role)  # [B, T], [B, T]
        
        # Get arrows for melody (1-7, 0 for accomp positions)
        arrows = self.extract_melody_arrows(pitch, role)  # [B, T]
        
        # Combine: arrows for melody, buttons for accompaniment
        keys = arrows + button_keys  # arrows are 1-7 where melody, buttons are 8-19 where accomp
        
        return keys, encoder_output, role

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training forward pass.
        
        Args:
            note_tokens: Dict with:
                - 'pitch': [B, T+1] pitch sequence
                - 'channel': [B, T+1] MIDI channel (0=melody, >0=accomp)
        """
        pitch = note_tokens['pitch']
        channel = note_tokens['channel']
        device = pitch.device
        
        # Build keys and get encoder output
        keys, encoder_output, role = self.build_keys(pitch, channel)  # [B, T], [B, T], [B, T+1]
        
        # Decoder context
        decoder_context = {
            'pitch': pitch[:, :-1],  # [B, T]
            'key': keys,              # [B, T]
            'role': role[:, :-1]     # [B, T]
        }
        
        # Get logits
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]
        
        # Target
        target = pitch[:, 1:]  # [B, T]
        
        # Reconstruction loss
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )
        
        # Contour loss for accompaniment buttons
        loss_contour = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.compute_contour_loss(pitch[:, 1:], encoder_output, role[:, 1:])
        
        # Deviate loss for accompaniment
        loss_deviate = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_deviate = self.compute_deviate_loss(pitch[:, 1:], encoder_output, role[:, 1:])
        
        # Predicted contour loss: decoder predictions vs button controls (for accompaniment)
        loss_pred_contour = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_pred_contour', 0) > 0:
            loss_pred_contour = self.compute_predicted_contour_loss(
                logits,          # [B, T, vocab_size]
                keys,            # [B, T] button values (8-19 for accomp)
                role[:, 1:]      # [B, T] target role
            )
        
        # Arrow consistency loss for melody
        loss_arrow_consistency = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_arrow_consistency = self.compute_arrow_consistency_loss(
                pitch,           # [B, T+1] full pitch sequence
                logits,          # [B, T, vocab_size] predicted logits
                keys,            # [B, T] input keys (arrows for melody)
                role             # [B, T+1] role sequence
            )
        
        # Placeholder
        #loss_button_held = torch.tensor(0.0, device=device)
        
        # Total loss
        loss_total = loss_recons * self.cfg.get('loss_recons', 1.0)
        if self.cfg.get('loss_contour', 0) > 0:
            loss_total = loss_total + self.cfg['loss_contour'] * loss_contour
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total = loss_total + self.cfg['loss_deviate'] * loss_deviate
        if self.cfg.get('loss_pred_contour', 0) > 0:
            loss_total = loss_total + self.cfg['loss_pred_contour'] * loss_pred_contour
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_total = loss_total + self.cfg['loss_arrow_consistency'] * loss_arrow_consistency
        
        # Accuracy
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_contour': loss_contour,
            'loss_pred_contour': loss_pred_contour,
            # Placeholders for compatibility
            'loss_margin': torch.tensor(0.0, device=device),
            'loss_arrow_consistency': loss_arrow_consistency,
            'loss_deviate': loss_deviate,
            'loss_coarse_direction': torch.tensor(0.0, device=device),
            'loss_button_held': torch.tensor(0.0, device=device), # Placeholder for compatibility
            'loss_norm_pos': torch.tensor(0.0, device=device),
            'loss_pitch_button': torch.tensor(0.0, device=device),
            'loss_button_concentration': torch.tensor(0.0, device=device),
            'loss_window_corr': torch.tensor(0.0, device=device),
            'loss_contour_perc': torch.tensor(0.0, device=device),
            'loss_multi_step_perc': torch.tensor(0.0, device=device),
            'loss_interval_perc': torch.tensor(0.0, device=device),
            'loss_shape_perc': torch.tensor(0.0, device=device),
        }
        return loss, acc

    def compute_contour_loss(self, pitch: Tensor, encoder_output: Tensor, role: Tensor) -> Tensor:
        """
        Contour loss for accompaniment only (using multi-step contour loss).
        Processes each batch sequence independently, extracting only accompaniment tokens.
        """
        B, T = pitch.shape
        device = pitch.device
        
        # Import the loss function
        from loss_funcs import multi_step_contour_loss
        
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract accompaniment mask for this sequence
            acc_mask_b = (role[b] == self.ROLE_ACCOMP)  # [T]
            num_acc = acc_mask_b.sum().item()
            
            if num_acc < 2:
                # Need at least 2 accompaniment notes for contour loss
                continue
            
            # Extract accompaniment pitches and buttons (consecutive accomp-only sequence)
            acc_pitches = pitch[b][acc_mask_b]  # [num_acc]
            acc_buttons = encoder_output[b][acc_mask_b]  # [num_acc]
            
            # Compute multi-step contour loss for this accompaniment sequence
            # multi_step_contour_loss expects [batch, seq_len]
            acc_pitch_seq = acc_pitches.unsqueeze(0)  # [1, num_acc]
            acc_button_seq = acc_buttons.unsqueeze(0)  # [1, num_acc]
            
            batch_loss = multi_step_contour_loss(
                acc_pitch_seq, 
                acc_button_seq, 
                max_steps=self.cfg.get('contour_max_steps', 5)
            )
            
            total_loss = total_loss + batch_loss
            valid_batches += 1
        
        # Average over valid batches
        if valid_batches > 0:
            return total_loss / valid_batches
        else:
            return torch.tensor(0.0, device=device)

    def compute_deviate_loss(self, pitch: Tensor, encoder_output: Tensor, role: Tensor) -> Tensor:
        """
        Deviate loss for accompaniment only (using multi-step contour loss).
        Processes each batch sequence independently, extracting only accompaniment tokens.
        """
        B, T = pitch.shape
        device = pitch.device
        
        # Import the loss function
        from loss_funcs import deviate_loss
        
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract accompaniment mask for this sequence
            acc_mask_b = (role[b] == self.ROLE_ACCOMP)  # [T]
            num_acc = acc_mask_b.sum().item()
            
            if num_acc < 2:
                # Need at least 2 accompaniment notes for contour loss
                continue
            
            # Extract accompaniment pitches and buttons (consecutive accomp-only sequence)
            acc_pitches = pitch[b][acc_mask_b]  # [num_acc]
            acc_buttons = encoder_output[b][acc_mask_b]  # [num_acc]
            
            # Compute multi-step contour loss for this accompaniment sequence
            # multi_step_contour_loss expects [batch, seq_len]
            acc_pitch_seq = acc_pitches.unsqueeze(0)  # [1, num_acc]
            acc_button_seq = acc_buttons.unsqueeze(0)[:, :-1]  # [1, num_acc]
            
            if acc_button_seq.shape[1] >= 1:
                batch_loss = deviate_loss(
                    acc_pitch_seq, 
                    acc_button_seq, 
                )
            
            total_loss = total_loss + batch_loss
            valid_batches += 1
        
        # Average over valid batches
        if valid_batches > 0:
            return total_loss / valid_batches
        else:
            return torch.tensor(0.0, device=device)

    def compute_arrow_consistency_loss(
        self, 
        input_pitch: Tensor,      # [B, T+1] ground truth pitch sequence
        predicted_logits: Tensor, # [B, T, vocab_size] predicted pitch logits
        input_keys: Tensor,       # [B, T] input keys (includes arrows for melody)
        role: Tensor              # [B, T+1] role sequence
    ) -> Tensor:
        """
        Arrow consistency loss for melody only.
        Processes each batch sequence independently, extracting only melody tokens.
        
        Compares input arrows with arrows derived from predicted pitches.
        """
        B, T_plus_1 = input_pitch.shape
        T = T_plus_1 - 1
        device = input_pitch.device
        
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract melody mask for target positions [1:]
            mel_mask_b = (role[b, 1:] == self.ROLE_MELODY)  # [T]
            num_mel = mel_mask_b.sum().item()
            
            if num_mel < 2:
                # Need at least 2 melody notes to compute arrows
                continue
            
            # Extract melody positions
            mel_indices = torch.where(mel_mask_b)[0]  # Indices of melody notes
            
            # Extract input arrows for melody positions
            # Keys contain arrows (1-7) for melody, buttons (8+) for accomp
            input_keys_b = input_keys[b]  # [T]
            input_arrows_mel = input_keys_b[mel_indices]  # [num_mel] - arrows at melody positions
            
            # Extract ground truth melody pitches (for computing expected arrows)
            mel_mask_full = (role[b] == self.ROLE_MELODY)  # [T+1]
            mel_indices_full = torch.where(mel_mask_full)[0]
            input_pitch_mel = input_pitch[b][mel_indices_full]  # [num_mel] ground truth melody
            
            # Extract predicted logits for melody positions
            predicted_logits_mel = predicted_logits[b, mel_indices, :]  # [num_mel, vocab_size]
            
            # Get predicted pitches from logits (argmax for discrete prediction)
            predicted_pitch_mel = torch.argmax(predicted_logits_mel, dim=-1)  # [num_mel]
            
            # Build predicted pitch sequence: first pitch from input, rest from predictions
            # This matches the decoder's autoregressive structure
            predicted_pitch_seq = torch.cat([
                input_pitch_mel[:1],      # First melody pitch (from input)
                predicted_pitch_mel       # Predicted melody pitches
            ])  # [num_mel+1]
            
            # Compute arrows from predicted pitch sequence
            predicted_arrows_mel = self.pitch_to_arrow(predicted_pitch_seq.unsqueeze(0))  # [1, num_mel]
            predicted_arrows_mel = predicted_arrows_mel.squeeze(0)  # [num_mel]
            
            # Compare with input arrows
            # input_arrows_mel has shape [num_mel], representing arrows at each melody position
            # predicted_arrows_mel has shape [num_mel], arrows from predicted pitches
            
            # Compute accuracy: how many arrows match?
            matches = (input_arrows_mel == predicted_arrows_mel).float()
            match_rate = matches.mean()
            
            # Loss = 1 - match_rate (minimize when arrows don't match)
            batch_loss = 1.0 - match_rate
            
            total_loss = total_loss + batch_loss
            valid_batches += 1
        
        # Average over valid batches
        if valid_batches > 0:
            return total_loss / valid_batches
        else:
            return torch.tensor(0.0, device=device)

    def compute_predicted_contour_loss(
        self,
        predicted_logits: Tensor,  # [B, T, vocab_size]
        keys: Tensor,               # [B, T] mixed keys (arrows 1-7, buttons 8-19)
        role: Tensor                # [B, T] role sequence
    ) -> Tensor:
        """
        Contour loss on predicted accompaniment pitches vs button controls.
        This makes the decoder sensitive to button shape by penalizing when
        predicted pitch intervals don't follow button intervals in direction.
        """
        from loss_funcs import expected_pitch_from_logits, predicted_contour_loss
        
        B, T, vocab_size = predicted_logits.shape
        device = predicted_logits.device
        
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0
        
        # Process each batch sequence individually
        for b in range(B):
            # Extract accompaniment mask
            acc_mask_b = (role[b] == self.ROLE_ACCOMP)  # [T]
            num_acc = acc_mask_b.sum().item()
            
            if num_acc < 2:
                # Need at least 2 accompaniment notes for contour
                continue
            
            # Extract accompaniment positions
            acc_indices = torch.where(acc_mask_b)[0]
            
            # Extract button values for accompaniment (keys 8-19)
            keys_b = keys[b]  # [T]
            button_keys_acc = keys_b[acc_indices]  # [num_acc]
            
            # Convert button keys to continuous values (8-19 -> 0-11 normalized)
            button_values = (button_keys_acc.float() - (self.num_arrows + 1)) / (self.num_buttons - 1)
            
            # Extract predicted logits for accompaniment positions
            logits_acc = predicted_logits[b, acc_indices, :]  # [num_acc, vocab_size]
            
            # Compute expected pitch values (differentiable soft argmax)
            predicted_pitch_acc = expected_pitch_from_logits(logits_acc.unsqueeze(0))  # [1, num_acc]
            
            # Compute contour loss
            batch_loss = predicted_contour_loss(
                predicted_pitch_acc,  # [1, num_acc]
                button_values.unsqueeze(0)  # [1, num_acc]
            )
            
            total_loss = total_loss + batch_loss
            valid_batches += 1
        
        # Average over valid batches
        if valid_batches > 0:
            return total_loss / valid_batches
        else:
            return torch.tensor(0.0, device=device)

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1).flatten()
        labels = labels.flatten()
        mask = (labels != self.ignore_index)
        out = out[mask]
        labels = labels[mask]
        if len(labels) == 0:
            return torch.tensor(0.0)
        return (out == labels).float().sum() / len(labels)

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        use_cache: bool = False
    ) -> int:
        """
        Generate next pitch token.
        
        Args:
            note_tokens: Dict with:
                - 'pitch': [B, T] pitches so far
                - 'key': [B, T] key indices (1-7 for arrows, 8-31 for buttons)
        """
        if cache is not None:
            cached_tokens: Dict[str, Tensor] = {}
            for k_name, v_tensor in note_tokens.items():
                cached_tokens[k_name] = v_tensor[:, -1:]
            decoder_input = cached_tokens
        else:
            decoder_input = note_tokens

        logits, intermediates = self.decoder(
            decoder_input,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None
        )
        
        logits = logits[:, -1]  # [B, vocab_size]
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        
        if use_cache:
            return next_token.item(), intermediates
        return next_token.item()




class Decoder_no_dtime_tester(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Decoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = True  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Token embeddings for each feature type
        #self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.dur_emb = nn.Embedding(VOCAB_SIZE_DUR, dim)
        #self.button_emb = nn.Embedding(VOCAB_SIZE_BUTTONS, dim)        

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        input_dim = dim + 1  # one-hot pitch + dur + button (all continuous)
        self.input_proj = nn.Linear(input_dim, dim)
 
       # positional embeddings is inside the attention layers
        #self.pos_emb = nn.Embedding(seq_len, d_model) if rotary_pos_emb else None

        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal
                         )

        self.init_()

        #logits_dim = default(logits_dim, num_tokens) # 385
        # Linear layer
        #self.to_logits = nn.Linear(dim, logits_dim) # if not tie_embedding else lambda t: t @ self.token_emb.emb.weight.t()
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
#       nn.init.kaiming_normal_(self.token_emb.emb.weight)
        #nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        #nn.init.kaiming_normal_(self.dur_emb.weight)
        #nn.init.kaiming_normal_(self.button_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains past dtime, vel, pitch, dur, button
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        # One-hot encode pitch for concatenation
        #pitch_onehot = F.one_hot(past_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        pitch = self.pitch_emb(past_tokens['pitch'])
        #dtime = self.dtime_emb(past_tokens['dtime'])
        # Handle button, dtime, dur as continuous values
        #dtime= past_tokens['dtime'].float().unsqueeze(-1)
        #dur= past_tokens['dur'].float().unsqueeze(-1)
        button= past_tokens['button'].float().unsqueeze(-1)
        
        # Concatenate all features as in original Piano Genie
        concat_inputs = torch.cat([pitch, button], dim=-1)

        # Project concatenated inputs to embedding dimension
        x = self.input_proj(concat_inputs)
        

        '''
        # Embed past notes, sum all embedding values, 
        x = ( # (1,4,768)
            self.dtime_emb(past_tokens['dtime']) + # past_notes['dtime'] (1,1024) [1:]
            self.pitch_emb(past_tokens['pitch']) + # [:-1]
            self.dur_emb(past_tokens['dur']) + # [:-1]
            self.button_emb(past_tokens['button']) # [:]
        )  # [B, T, emb_dim] (dtime_emb + pitch_emb + dur_emb + but_emb) -> note embeddings
        '''
    
        # embedding dropout
        x = self.emb_dropout(x)

        # positional embeddings is inside the attention layers
        # x = x + self.pos_emb(positions)  # [B, T, d_model]

        # ¿? Create a causal mask or supply your custom mask if needed
        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        logits = self.to_logits(x) # (B, T (seq_len), Pitch_Vocab_size) (20, 1024, 128)

        if return_intermediates:
            return logits, intermediates

        return logits


# autoregressive wrapper class
class AutoregressiveAutoencoder_no_dtime_tester(Module):
    def __init__(
        self,
        encoder,
        decoder,
        cfg = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(self.cfg['num_buttons'])
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)
        encoder_context = {
            #'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, 1:], # includes current pitch
        } # (B, T)
        e = self.encoder(encoder_context) # encoder output (batch, seq_len) (2, 1024)
        b = self.quantizer(e) # generate buttons (batch, seq_len) (2, 1024), continuous values

        # Get current tokens (the last note_token)
        #current_dtime = note_tokens['dtime'][:,-1].unsqueeze(1)
        #current_button = b[:,-1].unsqueeze(1)
        #e = e.unsqueeze(1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        decoder_context = {
            #'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, :-1], # no current pitch 
            #'dur': note_tokens['dur'][:, :-1], # no current dur
            'button': b[:, :] # b.shape = (B, T) # includes current button
        } # (B, T)

        logits = self.decoder(decoder_context) # (B, T (seq_len), VOCAB_SIZE_PITCH) (2, 1024, 128)

        # Target should be the pitch at the current (last) position
        target = note_tokens['pitch'][:,1:]

        # Compute reconstruction loss (cross entropy between predicted and true pitches)
        #loss_recons = loss.forward(y, tgt)
        # Compute losses and update params
        # loss_recons = cross entropy loss between predicted pitch sample list and true pitch sample list
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index # 128 vocab_pitch_size
        )
        
        # flat all batches ??
        #loss_recons = F.cross_entropy(y.view(-1, PIANO_NUM_KEYS), tgt.view(-1)) 

        
        # Calculate contour penalty
        #"We also contribute a musically motivated regularization strategy which gives the model an 
        # awareness of melodic contour. By comparing the finite differences (musical intervals in semitones) 
        # of the input ∆x to the finite differences of the real-valued encoder output ∆encs(x), 
        # the Lcontour term encourages the encoder to produce "button contours" that match the shape 
        # of the input melodic contours."
            
        # This implements Lcontour = Σ max(1 − ∆x∆encs(x), 0)²:
        # Encourages button intervals to match piano note intervals in direction

        # Calculate differences between consecutive notes/latents
        # torch.diff(e, dim=1) = ∆encs(x) = e[:, 1:] - e[:, :-1]  # Button intervals
        # torch.diff(k, dim=1) = ∆x = (k[:, 1:] - k[:, :-1]).float()  # Piano note intervals
        
        # Penalizes when the product/quotient is less than the margin
        loss_contour_perc = 0
        if self.cfg['loss_contour_perc'] > 0: 
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'],
                e
            ).mean()
           
        loss_margin = 0
        if self.cfg['loss_margin'] > 0:
            loss_margin = margin_loss( e)

        loss_multi_step_perc = 0
        if self.cfg['loss_multi_step_perc'] > 0:
            # Add multi-step contour losses
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:,1:], 
                e,
                max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg['loss_interval_perc'] > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:,1:],
                e,
                max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg['loss_shape_perc'] > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            ).mean()

       # Improved Deviate Penalty
        loss_deviate = 0
        if self.cfg['loss_deviate'] > 0:
             loss_deviate = deviate_loss(
                note_tokens['pitch'],
                e
            )          
 
        loss_button_held = 0
        if self.cfg['loss_button_held'] > 0:
            # Soft button-held penalty using continuous e (keeps gradients)
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:,1:],
                e,
                self.cfg['num_buttons']
            )

        # Calculate normalized position loss
        loss_norm_pos = 0
        if self.cfg['loss_norm_pos'] > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:,1:],
                e,
                num_buttons=self.cfg['num_buttons'],
                window_size=5,
            )

        # Calculate pitch-button correlation loss
        loss_pitch_button = 0
        if self.cfg['loss_pitch_button'] > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:,1:],
                e,
                window_size=5
            )

        # Calculate button concentration loss
        loss_button_concentration = 0
        if self.cfg['loss_button_concentration'] > 0:
            loss_button_concentration = button_concentration_loss(
                e,
                note_tokens,
                self.cfg['num_buttons']
            )

        # Windowed Pearson correlation between local pitch shape and e
        loss_window_corr = 0
        if self.cfg['loss_window_corr'] > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:,1:],
                e
            )

        # Saturated contour loss (allows button saturation at extremes)
        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'],
                e,
                self.cfg['num_buttons']
            )

        # Pitch extreme anchoring loss (ties high pitches to high buttons, low to low)
        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'],
                e
            )

        # Non-linear compression loss (more control in middle, less at extremes)
        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = non_linear_compression_loss_vectorized(
                note_tokens['pitch'],
                e
            )

        # Latent velocity loss (makes buttons control pitch direction like LSTM)
        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'],
                e
            )

        # Drift regularization loss (rewards cumulative pitch motion in latent direction)
        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'],
                e
            )

        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg['loss_recons'] 
        
        loss_contour = 0
        if self.cfg['loss_contour'] > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg['loss_contour_perc'] * loss_contour_perc +
                self.cfg['loss_multi_step_perc'] * loss_multi_step_perc +
                self.cfg['loss_interval_perc'] * loss_interval_perc +
                self.cfg['loss_shape_perc'] * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg['loss_margin'] > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
            # Total loss
        
        if self.cfg['loss_deviate'] > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        
        if self.cfg['loss_button_held'] > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held

        # Add normalized position loss
        if self.cfg['loss_norm_pos'] > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos

        # Add pitch-button correlation loss
        if self.cfg['loss_pitch_button'] > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button


        # Add button concentration loss
        if self.cfg['loss_button_concentration'] > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration

        # Add windowed correlation loss (maximize corr -> minimize 1-corr)
        if self.cfg['loss_window_corr'] > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr

        # Add saturated contour loss
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour

        # Add pitch extreme anchoring loss
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring

        # Add non-linear compression loss
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression

        # Add latent velocity loss
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity

        # Add drift regularization loss
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        #loss_total = loss_recons
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,

            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,                        
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,

            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

        #return loss_total, acc
 
    @torch.inference_mode()
    def real_to_discrete(self, x, eps=1e-6):
        return self.quantizer.real_to_discrete(x, eps)
    
    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0,
            cache: Optional[LayerIntermediates] = None,
            use_cache: bool = False
            ):

        device = note_tokens['pitch'].device
        b = self.quantizer.discrete_to_real( note_tokens['button'])

        # B = batch size = 1
        # note_tokens suposed on gpu
        # Create encoder context (excluding the first position)
        # as note_tokens['dtime'] (B, T+1)

        # Create decoder context
        # note_tokens['dtime'][:,-1] is the current dtime
        # b[:,-1] is the current button 
        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -2:-1],
                'button': b[:, -1:]
            }
        else:
            decoder_context = {
                #'dtime': note_tokens['dtime'][:, 1:],
                'pitch': note_tokens['pitch'][:, :-1],
                #'dur': note_tokens['dur'][:, :-1],
                'button': b[:, 1:]
            } # (B, T)

        logits, intermediates = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        if use_cache:
            return next_token, intermediates
        return next_token

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor])  -> Tensor:
        
        # B = batch size = 1
        # note_tokens suposed on gpu
        # get:
        #    'dtime': note_tokens['dtime'][:, :] -> (B=1, T)
        #    'pitch': note_tokens['pitch'][:, :] -> (B=1, T)
                
        e = self.encoder(note_tokens) # encoder output (batch, seq_len)
        b = self.real_to_discrete(e) # generate buttons (batch, seq_len)

        #b = b[:, -1] # (B=1, 1)
        #b = b.unsqueeze(1).item()
        return b

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc

class Decoder_no_conditioning(nn.Module):
    def __init__(
        self,
        *,
        max_seq_len, # SEQ_LEN
        dim,
        depth,
        heads,
        #attn_layers, # Decoder(dim, depth, heads, rotary_pos_emb = True, attn_flash = True)
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        rotary_pos_emb = True,
        attn_flash = True,
        logits_dim = None,
        causal = True  # True for decoder
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        super().__init__()

        self.emb_dim = dim # 2048

        self.max_seq_len = max_seq_len # 1024

        # Embeddings
        # Token embeddings for each feature type
        #self.dtime_emb = nn.Embedding(VOCAB_SIZE_DTIME, dim)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        #self.dur_emb = nn.Embedding(VOCAB_SIZE_DUR, dim)
        #self.button_emb = nn.Embedding(VOCAB_SIZE_BUTTONS, dim)        

        # For the concatenation approach (like original Piano Genie)
        # Input projection for concatenated features (pitch one-hot + continuous values)
        #input_dim = dim + 1  # one-hot pitch + dur + button (all continuous)
        #self.input_proj = nn.Linear(input_dim, dim)
 
       # positional embeddings is inside the attention layers
        #self.pos_emb = nn.Embedding(seq_len, d_model) if rotary_pos_emb else None

        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout) # Dropout function

        # Attention layers
        self.attn_layers  = AttentionLayers(
                          dim = dim,
                          depth = depth,
                          heads = heads,
                          rotary_pos_emb = rotary_pos_emb,
                          attn_flash = attn_flash,
                          causal = causal
                         )

        self.init_()

        #logits_dim = default(logits_dim, num_tokens) # 385
        # Linear layer
        #self.to_logits = nn.Linear(dim, logits_dim) # if not tie_embedding else lambda t: t @ self.token_emb.emb.weight.t()
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len


 
    def init_(self):
#       nn.init.kaiming_normal_(self.token_emb.emb.weight)
        #nn.init.kaiming_normal_(self.dtime_emb.weight)
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        #nn.init.kaiming_normal_(self.dur_emb.weight)
        #nn.init.kaiming_normal_(self.button_emb.weight)
        #nn.init.kaiming_normal_(self.input_proj.weight)

    def pitch_embeddings(self, past_tokens: Dict[str, Tensor]) -> Tensor:
        return self.pitch_emb(past_tokens['pitch'])

    def forward(
        self,
        past_tokens: Dict[str, Tensor],  # Contains past dtime, vel, pitch, dur, button
        return_intermediates = False,
        mask = None,
        mems = None,
        seq_start_pos = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ):
        """
        Full-sequence forward:
        Returns logits of shape [B, T, vocab_size_pitch],
        predicting the pitch at every time step.
        """
        # One-hot encode pitch for concatenation
        #pitch_onehot = F.one_hot(past_tokens['pitch'], VOCAB_SIZE_PITCH).float()
        x = self.pitch_embeddings(past_tokens)
        #dtime = self.dtime_emb(past_tokens['dtime'])
        # Handle button, dtime, dur as continuous values
        #dtime= past_tokens['dtime'].float().unsqueeze(-1)
        #dur= past_tokens['dur'].float().unsqueeze(-1)
        #button= past_tokens['button'].float().unsqueeze(-1)
        
        # Concatenate all features as in original Piano Genie
        #concat_inputs = torch.cat([pitch, button], dim=-1)

        # Project concatenated inputs to embedding dimension
        #x = self.input_proj(concat_inputs)
        
    
        # embedding dropout
        x = self.emb_dropout(x)

        # positional embeddings is inside the attention layers
        # x = x + self.pos_emb(positions)  # [B, T, d_model]

        # ¿? Create a causal mask or supply your custom mask if needed
        x, intermediates = self.attn_layers(x, mask = mask, mems = mems, cache = cache, return_hiddens = True, seq_start_pos = seq_start_pos, **kwargs)

        logits = self.to_logits(x) # (B, T (seq_len), Pitch_Vocab_size) (20, 1024, 128)

        if return_intermediates:
            return logits, intermediates

        return logits


# autoregressive wrapper class
class D_Base(Module):
    def __init__(
        self,
        decoder,
        cfg = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def forward(self, note_tokens: Dict[str, Tensor]):
        ''' only used for training'''
        #seq, ignore_index = x.shape[1], self.ignore_index

        decoder_context = {
            #'dtime': note_tokens['dtime'][:, 1:], # includes current dtime
            'pitch': note_tokens['pitch'][:, :-1], # no current pitch 
        } # (B, T)

        logits = self.decoder(decoder_context) # (B, T (seq_len), VOCAB_SIZE_PITCH) (2, 1024, 128)

        # Target should be the pitch at the current (last) position
        target = note_tokens['pitch'][:,1:]

        # Compute reconstruction loss (cross entropy between predicted and true pitches)
        #loss_recons = loss.forward(y, tgt)
        # Compute losses and update params
        # loss_recons = cross entropy loss between predicted pitch sample list and true pitch sample list
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index = self.ignore_index # 128 vocab_pitch_size
        )
        
        # Combine losses with appropriate weights
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg['loss_recons'] 
        
        #loss_total = loss_recons
        acc = self.compute_accuracy(logits, target)
        
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,

            'loss_margin': torch.tensor(0.0, device=loss_total.device),
            'loss_deviate': torch.tensor(0.0, device=loss_total.device),
            'loss_button_held': torch.tensor(0.0, device=loss_total.device),
            'loss_norm_pos': torch.tensor(0.0, device=loss_total.device),
            'loss_pitch_button': torch.tensor(0.0, device=loss_total.device),
            'loss_button_concentration': torch.tensor(0.0, device=loss_total.device),                        
            'loss_window_corr': torch.tensor(0.0, device=loss_total.device),
            'loss_contour': torch.tensor(0.0, device=loss_total.device),

            'loss_contour_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_multi_step_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_interval_perc': torch.tensor(0.0, device=loss_total.device),
            'loss_shape_perc': torch.tensor(0.0, device=loss_total.device),
        }
        return loss, acc

    @torch.inference_mode()
    def gen_pitch_token(self, 
            note_tokens: Dict[str, Tensor],
            temperature = 1.0,
            cache: Optional[LayerIntermediates] = None,
            use_cache: bool = False
            ):

        device = note_tokens['pitch'].device
        #b = self.quantizer.discrete_to_real( note_tokens['button'])

        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -2:-1],
            }
        else:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, :-1],
            } # (B, T)

        logits, intermediates = self.decoder(
                decoder_context,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = None
        )

        logits = logits[:, -1]  # [B, 1, vocab_size]

        probs = F.softmax(logits / temperature, dim=-1)

        # Use multinomial sampling for all devices, including MPS
        next_token = torch.multinomial(probs, 1)
            
        next_token = next_token.item()
        
        if use_cache:
            return next_token, intermediates
        return next_token

    def compute_accuracy(self, logits, labels): 
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index) # can also be self.pad_value (your choice)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels)
        num_right = torch.sum(num_right).type(torch.float32)

        acc = num_right / len(labels) 
        return acc



class Decoder_arrows_and_buttons_concatenated(nn.Module):
    """
    Decoder for fused melody+accompaniment generation using CONCATENATION conditioning.
    
    Unlike additive conditioning which can "wash out" control signals, concatenation
    explicitly preserves all embeddings and lets a learned projection combine them.
    
    Melody events (role=0): conditioned by fine arrows (pitch interval guidance)
    Accompaniment events (role=1): conditioned by buttons (compressed representation from encoder)
    
    Arrow vocabulary (fine arrows only):
        0: dPitch <= -8 (large descending)
        1: -7 <= dPitch <= -3 (medium descending)
        2: -2 <= dPitch <= -1 (small descending)
        3: dPitch = 0 (stay)
        4: 1 <= dPitch <= 2 (small ascending)
        5: 3 <= dPitch <= 7 (medium ascending)
        6: dPitch >= 8 (large ascending)
        7: ARROW_NA (not applicable - for accompaniment events)
    
    Button conditioning:
        Continuous values from encoder via STE quantization, projected with valid flag.
        button_value: float in [-1, 1]
        button_valid: 0 (invalid/melody) or 1 (valid/accomp)
    
    Concatenation combination:
        control_vector = mel_mask * e_arrow + acc_mask * e_button
        x_concat = cat([e_pitch, e_role, control_vector], dim=-1)  # [B, T, dim*3]
        x = fuse_proj(x_concat)  # [B, T, dim]
    """
    # Constants for roles and arrow tokens
    ROLE_MELODY: int = 0
    ROLE_ACCOMP: int = 1
    ARROW_NA: int = 7  # Not applicable (for accompaniment events)
    
    def __init__(
        self,
        *,
        max_seq_len: int,  # SEQ_LEN
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        pitch_history_dropout: float = 0.0,  # Dropout rate for pitch embeddings (0.0-1.0)
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True  # True for decoder
    ):
        super().__init__()
        
        self.emb_dim = dim  # 2048
        self.max_seq_len = max_seq_len
        self.pitch_history_dropout = pitch_history_dropout
        
        # Pitch embedding
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        
        # Role embedding: MELODY=0, ACCOMP=1
        self.role_emb = nn.Embedding(2, dim)
        
        # Arrow Embedding (8 tokens: 0-6 fine arrows + 7=ARROW_NA)
        self.arrow_emb = nn.Embedding(8, dim)
        
        # Button projection: maps (button_value, button_valid) -> dim
        # button_value: continuous [-1, 1] from quantizer
        # button_valid: 0 or 1 indicating if button applies to this event
        self.button_proj = nn.Linear(2, dim)
        
        # Fusion projection: concatenated embeddings -> dim
        # e_pitch (dim) + e_role (dim) + control_vector (dim) = dim * 3
        self.fuse_proj = nn.Linear(dim * 3, dim)
        
        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )
        
        self.init_()
        
        # Output projection to pitch logits
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)        
        # whether can do cached kv decoding
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.role_emb.weight)
        nn.init.kaiming_normal_(self.arrow_emb.weight)
        nn.init.kaiming_normal_(self.button_proj.weight)
        nn.init.kaiming_normal_(self.fuse_proj.weight)
        
        # Initialize ARROW_NA (7) to zeros - no conditioning for accompaniment events
        with torch.no_grad():
            self.arrow_emb.weight[7] = torch.zeros_like(self.arrow_emb.weight[0])

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[Tensor] = None,
        seq_start_pos: Optional[int] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Full-sequence forward pass with CONCATENATION conditioning.
        Returns logits of shape [B, T, VOCAB_SIZE_PITCH].
        
        Args:
            past_tokens: Dict with:
                - 'pitch': LongTensor [B, T] - MIDI pitch values (0-127)
                - 'role': LongTensor [B, T] - role (0=melody, 1=accomp)
                - 'arrow': LongTensor [B, T] - arrow indices (0-7)
                - 'button_value': FloatTensor [B, T] - continuous button values [-1, 1]
                - 'button_valid': FloatTensor [B, T] - validity flag (0 or 1)
        
        Returns:
            logits: Tensor [B, T, VOCAB_SIZE_PITCH]
        """
        B, T = past_tokens['pitch'].shape
        device = past_tokens['pitch'].device
        
        # Embed pitch
        e_pitch = self.pitch_emb(past_tokens['pitch'])  # [B, T, dim]
        
        # PITCH HISTORY DROPOUT: zero out pitch embeddings to force control reliance
        if self.training and self.pitch_history_dropout > 0:
            keep_prob = 1.0 - self.pitch_history_dropout
            keep_mask = (torch.rand(B, T, 1, device=device) < keep_prob).float()
            e_pitch = e_pitch * keep_mask
        
        # Embed role
        e_role = self.role_emb(past_tokens['role'].long())  # [B, T, dim]
        
        # Embed arrows
        e_arrow = self.arrow_emb(past_tokens['arrow'].long())  # [B, T, dim]
        
        # Project buttons: stack (value, valid) -> project to dim
        button_value = past_tokens['button_value'].float()  # [B, T]
        button_valid = past_tokens['button_valid'].float()  # [B, T]
        button_features = torch.stack([button_value, button_valid], dim=-1)  # [B, T, 2]
        e_button = self.button_proj(button_features)  # [B, T, dim]
        
        # Compute role masks for gating control vector
        mel_mask = (past_tokens['role'] == self.ROLE_MELODY).float().unsqueeze(-1)  # [B, T, 1]
        acc_mask = (past_tokens['role'] == self.ROLE_ACCOMP).float().unsqueeze(-1)  # [B, T, 1]
        
        # Role-gated control vector: arrow for melody, button for accomp
        control_vector = mel_mask * e_arrow + acc_mask * e_button  # [B, T, dim]
        
        # CONCATENATION: Explicitly preserve all signals for the model to learn how to combine
        # This prevents the control signal from being "washed out" by dominant pitch features
        x_concat = torch.cat([e_pitch, e_role, control_vector], dim=-1)  # [B, T, dim*3]
        x = self.fuse_proj(x_concat)  # [B, T, dim]
        
        # Apply dropout
        x = self.emb_dropout(x)
        
        # Pass through attention layers
        x, intermediates = self.attn_layers(
            x, 
            mask=mask, 
            mems=mems, 
            cache=cache, 
            return_hiddens=True, 
            seq_start_pos=seq_start_pos, 
            **kwargs
        )
        
        # Project to pitch logits
        logits = self.to_logits(x)  # [B, T, VOCAB_SIZE_PITCH]
        
        if return_intermediates:
            return logits, intermediates
        
        return logits


class AE_arrows_and_buttons_concatenated(Module):
    """
    Fused Autoencoder for interleaved melody+accompaniment generation.
    
    Melody events: controlled by fine arrows (deterministic from pitch differences)
    Accompaniment events: controlled by buttons (learned via encoder + STE quantization)
    
    The input is a single interleaved event stream with:
        - pitch: MIDI pitch for each event
        - channel: MIDI channel (0=melody, 10=accompaniment)
    
    Training:
        - For melody events: arrows are extracted from melody-to-melody pitch differences
        - For accomp events: buttons are learned via encoder compression + contour loss
    
    Arrow vocabulary (fine arrows only):
        0: dPitch <= -8 (large descending)
        1: -7 <= dPitch <= -3 (medium descending)
        2: -2 <= dPitch <= -1 (small descending)
        3: dPitch = 0 (stay)
        4: 1 <= dPitch <= 2 (small ascending)
        5: 3 <= dPitch <= 7 (medium ascending)
        6: dPitch >= 8 (large ascending)
        7: ARROW_NA (not applicable - for accomp events)
    
    Button conditioning:
        Continuous values [-1, 1] from encoder via STE quantization.
        Only applied to accompaniment events.
    """
    # Constants (same as Decoder)
    ROLE_MELODY: int = 0
    ROLE_ACCOMP: int = 1
    ARROW_NA: int = 7
    # Channel constants (MIDI channel numbers)
    CHAN_MELODY: int = 0
    CHAN_ACCOMP: int = 10
    
    def __init__(
        self,
        encoder: nn.Module,  # Encoder for accompaniment (e.g., Encoder_no_dtime)
        decoder: Decoder_arrows_and_buttons,
        cfg: Optional[Dict] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(cfg.get('num_buttons', 12))
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len

    def extract_melody_arrows(self, pitch: Tensor, role: Tensor) -> Tensor:
        """
        Extract fine arrows from melody-to-melody pitch differences.
        
        Pitch differences are computed only between consecutive melody tokens,
        treating melody as its own stream (like compute_contour_loss for accompaniment).
        
        Arrow mapping (fine arrows only):
            0: dPitch <= -8 (large descending)
            1: -7 <= dPitch <= -3 (medium descending)
            2: -2 <= dPitch <= -1 (small descending)
            3: dPitch = 0 (stay)
            4: 1 <= dPitch <= 2 (small ascending)
            5: 3 <= dPitch <= 7 (medium ascending)
            6: dPitch >= 8 (large ascending)
            7: ARROW_NA (accompaniment events)
        
        Args:
            pitch: [B, T+1] pitch sequence
            role: [B, T+1] role sequence (0=melody, 1=accomp)
        
        Returns:
            arrows: [B, T] arrow indices (0-6 for melody, 7 for accomp)
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Initialize arrows with ARROW_NA (for accomp events)
        arrows = torch.full((B, T), self.ARROW_NA, dtype=torch.long, device=device)
        
        # Work with target positions (role[:, 1:] and pitch[:, 1:])
        target_role = role[:, 1:]    # [B, T]
        target_pitch = pitch[:, 1:]  # [B, T]
        
        # Flatten for vectorized processing (same pattern as compute_contour_loss)
        target_role_flat = target_role.flatten()      # [B*T]
        target_pitch_flat = target_pitch.flatten()    # [B*T]
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T).flatten()  # [B*T]
        pos_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T).flatten()  # [B*T]
        
        # Mask for melody tokens only
        mel_mask = (target_role_flat == self.ROLE_MELODY)
        
        if mel_mask.sum() < 2:
            # Set all melody tokens to "stay" (3) if less than 2
            arrows.flatten()[mel_mask] = 3
            return arrows
        
        # Extract melody tokens
        mel_pitch = target_pitch_flat[mel_mask]  # [num_mel_total]
        mel_batch = batch_idx[mel_mask]          # [num_mel_total]
        mel_pos = pos_idx[mel_mask]              # [num_mel_total]
        
        # Identify consecutive melody pairs within the same batch
        same_batch_mask = (mel_batch[1:] == mel_batch[:-1])  # [num_mel_total - 1]
        
        if not same_batch_mask.any():
            # Only first melody tokens in each batch, use "stay" (3) for all
            arrows.flatten()[mel_mask] = 3
            return arrows
        
        # Compute pitch differences between consecutive melody tokens
        mel_diff = (mel_pitch[1:] - mel_pitch[:-1]).long()  # [num_mel_total - 1]
        
        # Map differences to fine arrows (0-6)
        mel_arrows = torch.full_like(mel_diff, 3, dtype=torch.long)  # default: stay
        mel_arrows = torch.where(mel_diff <= -8, torch.tensor(0, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= -7) & (mel_diff <= -3), torch.tensor(1, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= -2) & (mel_diff <= -1), torch.tensor(2, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= 1) & (mel_diff <= 2), torch.tensor(4, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where((mel_diff >= 3) & (mel_diff <= 7), torch.tensor(5, device=device, dtype=torch.long), mel_arrows)
        mel_arrows = torch.where(mel_diff >= 8, torch.tensor(6, device=device, dtype=torch.long), mel_arrows)
        
        # For pairs crossing batch boundaries, use "stay"
        mel_arrows = torch.where(same_batch_mask, mel_arrows, torch.tensor(3, device=device, dtype=torch.long))
        
        # Scatter arrows back to original positions
        arrows_flat = arrows.flatten()  # [B*T]
        
        # First melody token in each batch gets "stay" (3)
        first_mel_mask = torch.cat([torch.tensor([True], device=device), ~same_batch_mask])
        arrows_flat[mel_mask] = torch.where(
            first_mel_mask,
            torch.tensor(3, device=device, dtype=torch.long),
            torch.tensor(0, device=device, dtype=torch.long)  # placeholder
        )
        
        # Scatter computed arrows to positions of "second" melody tokens
        scatter_positions = mel_pos[1:][same_batch_mask] + mel_batch[1:][same_batch_mask] * T
        arrows_flat[scatter_positions] = mel_arrows[same_batch_mask]
        
        return arrows_flat.view(B, T)

    def encode_accompaniment(
        self,
        pitch: Tensor,
        role: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Encode accompaniment pitches to button values via encoder + STE quantization.
        
        Args:
            pitch: [B, T+1] full pitch sequence
            role: [B, T+1] role sequence (0=melody, 1=accomp)
        
        Returns:
            button_values: [B, T] continuous button values [-1, 1] (quantized via STE)
            button_valid: [B, T] validity flag (1 for accomp, 0 for melody)
        """
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
        
        # Create packed accompaniment sequence per batch
        # For simplicity, we run encoder on full sequence but only use accomp positions
        # (Alternative: pack accomp, run encoder, scatter back)
        
        # Run encoder on the target pitch sequence (pitch[:, 1:])
        encoder_context = {'pitch': pitch[:, 1:]}  # [B, T]
        # Self-attention Mask for accompaniment tokens
        acc_mask = (role[:, 1:] == self.ROLE_ACCOMP)  # bool [B, T]

        e = self.encoder(encoder_context, mask=acc_mask)  # [B, T] continuous values
        
        # Quantize via STE
        b = self.quantizer(e)  # [B, T] continuous values in [-1, 1]
        
        # Create validity mask: 1 for accomp events, 0 for melody
        button_valid = (role[:, 1:] == self.ROLE_ACCOMP).float()  # [B, T]
        
        return b, button_valid, e

    def compute_contour_deviate_losses(
        self,
        pitch: Tensor,
        encoder_output: Tensor,
        role: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute both contour loss and deviate loss for accompaniment button learning.
        
        Contour loss: Encourages button intervals to match pitch intervals in direction.
        Deviate loss: Penalizes button changes when consecutive pitches are the same (held notes).
        
        We extract only accompaniment tokens and compute their losses,
        treating the accompaniment as its own melodic stream independent
        of interleaved melody events.
        
        Args:
            pitch: [B, T] target pitch sequence
            encoder_output: [B, T] continuous button values (encoder output)
            role: [B, T] role sequence
        
        Returns:
            loss_contour: Scalar contour loss
            loss_deviate: Scalar deviate loss
        """
        B, T = pitch.shape
        device = pitch.device
        
        # Flatten tensors for vectorized processing
        pitch_flat = pitch.float().flatten()      # [B*T]
        encoder_output_flat = encoder_output.flatten()          # [B*T]
        role_flat = role.flatten()                # [B*T]
        
        # Create batch indices to track which batch each token belongs to
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T).flatten()  # [B*T]
        
        # Mask for accompaniment tokens
        acc_mask = (role_flat == self.ROLE_ACCOMP)
        
        if acc_mask.sum() < 2:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        
        # Extract only accompaniment values
        acc_pitch = pitch_flat[acc_mask]      # [num_acc_total]
        acc_buttons = encoder_output_flat[acc_mask]  # [num_acc_total]
        acc_batch = batch_idx[acc_mask]       # [num_acc_total]
        
        # Compute differences between consecutive accompaniment tokens
        # Only valid if consecutive tokens belong to the same batch
        same_batch_mask = (acc_batch[1:] == acc_batch[:-1])  # [num_acc_total - 1]
        
        if not same_batch_mask.any():
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        
        # Compute differences within accompaniment stream
        pitch_diff = acc_pitch[1:] - acc_pitch[:-1]      # [num_acc_total - 1]
        button_diff = acc_buttons[1:] - acc_buttons[:-1]  # [num_acc_total - 1]
        
        # ===== CONTOUR LOSS (SIGN-ONLY VERSION) =====
        # Sign-only contour loss: count matches between pitch_diff and button_diff signs
        # Compare signs: [-1, 0, 1] for each difference
        pitch_sign = torch.sign(pitch_diff)  # [num_acc_total - 1]
        button_sign = torch.sign(button_diff)  # [num_acc_total - 1]
        
        # Count matches: same sign means agreement (match)
        sign_matches = (pitch_sign == button_sign).float()  # [num_acc_total - 1]
        
        # Apply same_batch_mask to only consider valid pairs (consecutive tokens in same batch)
        masked_matches = sign_matches * same_batch_mask.float()  # [num_acc_total - 1]
        
        # Compute match rate: number of matches / number of valid pairs
        num_valid_pairs = same_batch_mask.float().sum().clamp(min=1)
        match_rate = masked_matches.sum() / num_valid_pairs
        
        # Loss = 1 - match_rate (we want to minimize when signs don't match)
        loss_contour = 1.0 - match_rate
        
        # ===== DEVIATE LOSS =====
        # Identify held notes: where consecutive pitches are the same
        # In the flattened accompaniment stream, check if acc_pitch[i+1] == acc_pitch[i]
        notes_held = (pitch_diff == 0).float()  # [num_acc_total - 1]
        
        if notes_held.sum() > 0:
            # Penalize button changes when notes are held
            # button_diff already contains the button changes
            held_button_changes = button_diff * notes_held * same_batch_mask.float()
            loss_deviate = torch.square(held_button_changes).sum() / (notes_held * same_batch_mask.float()).sum().clamp(min=1e-6)
        else:
            # If no held notes, add small penalty to encourage stability
            loss_deviate = 0.01 * torch.square(button_diff * same_batch_mask.float()).mean()
        
        return loss_contour, loss_deviate

    def compute_margin_loss(self, encoder_output: Tensor, role: Tensor) -> Tensor:
        """
        Regularize buttons to stay in [-1, 1] range.
        Only computed for accompaniment events.
        
        Args:
            buttons: [B, T] continuous button values
            role: [B, T] role sequence
        
        Returns:
            loss: Scalar margin loss
        """
        acc_mask = (role == self.ROLE_ACCOMP).float()
        
        if acc_mask.sum() == 0:
            return torch.tensor(0.0, device=encoder_output.device)
        
        # Extract only accompaniment encoder outputs
        acc_encoder_output = encoder_output * acc_mask  # [B, T]
        
        # Margin penalty: penalize values outside [-1, 1]
        margin_penalty = torch.square(
            torch.maximum(torch.abs(acc_encoder_output) - 1, torch.zeros_like(acc_encoder_output))
        )
        
        # Add range utilization term (encourage using full range, prevent collapse to center)
        # Compute variance only over accompaniment positions
        acc_values = encoder_output[acc_mask.bool()]  # Flatten to [num_acc]
        if acc_values.numel() > 1:
            range_utilization = 1.0 - torch.var(acc_values)  # Penalize low variance
        else:
            range_utilization = torch.tensor(0.0, device=encoder_output.device)
        
        # Compute mean margin penalty over accompaniment positions
        margin_loss_value = margin_penalty.sum() / acc_mask.sum().clamp(min=1)
        
        # Combine with range utilization (matching loss_funcs.py structure)
        loss_margin = margin_loss_value + 0.1 * range_utilization
        
        return loss_margin

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training forward pass for interleaved melody+accompaniment.
        
        Args:
            note_tokens: Dict with:
                - 'pitch': [B, T+1] pitch sequence
                - 'channel': [B, T+1] MIDI channel sequence (0=melody, 10=accomp)
        
        Returns:
            loss: Dict with loss components
            acc: Accuracy tensor
        
        Training alignment:
            - Input: pitch[0:T], role[0:T], arrows[0:T], buttons[0:T]
            - Target: pitch[1:T+1]
            
            For melody events at position t:
                arrow[t] = direction from previous melody pitch to pitch[t+1]
            For accomp events at position t:
                button[t] = encoded representation of accomp context
        """
        pitch = note_tokens['pitch']      # [B, T+1]
        channel = note_tokens['channel']  # [B, T+1] (0=melody, 10=accomp)
        B, T_plus_1 = pitch.shape
        T = T_plus_1 - 1
        device = pitch.device
                
        # Build role from channel: CHAN_MELODY (0) -> ROLE_MELODY (0), CHAN_ACCOMP (10) -> ROLE_ACCOMP (1)
        role = (channel > self.CHAN_MELODY).long()  # [B, T+1] (0=melody, 1=accomp)
        
        # Extract fine arrows for melody events (accomp events get ARROW_NA)
        arrows = self.extract_melody_arrows(pitch, role)  # [B, T+1], [B, T+1] -> [B, T]
        
        # Encode accompaniment to buttons
        button_values, button_valid, encoder_output = self.encode_accompaniment(pitch, role)  # [B, T+1], [B, T+1] -> [B, T], [B, T], [B, T]
        
        # Create decoder context
        decoder_context = {
            'pitch': pitch[:, :-1],           # [B, T]
            'role': role[:, :-1],             # [B, T]
            'arrow': arrows,                   # [B, T]
            'button_value': button_values,     # [B, T]
            'button_valid': button_valid,      # [B, T]
        }
        
        # Get logits from decoder
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]
        
        # Target is the next pitch (ground truth)
        target = pitch[:, 1:]  # [B, T]
        
        # Compute reconstruction loss
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        # Compute contour and deviate losses for accompaniment button learning
        loss_contour = torch.tensor(0.0, device=device)
        loss_deviate = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_contour', 0) > 0 or self.cfg.get('loss_deviate', 0) > 0:
            loss_contour, loss_deviate = self.compute_contour_deviate_losses(
                pitch[:, 1:], encoder_output, role[:, 1:] # contour similarity between pitch ground truth and encoder output
            )
        
        # Compute margin loss for button regularization
        loss_margin = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = self.compute_margin_loss(encoder_output, role[:, 1:]) 
        # Compute arrow consistency loss for melody
        loss_arrow_consistency = torch.tensor(0.0, device=device)
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            predicted_pitches = torch.argmax(logits, dim=-1)  # [B, T]
            # Create predicted pitch sequence for arrow extraction
            first_pitch = pitch[:, :1]
            predicted_pitch_seq = torch.cat([first_pitch, predicted_pitches], dim=1)
            predicted_arrows = self.extract_melody_arrows(predicted_pitch_seq, role)
            
            # Only compare melody positions (exclude ARROW_NA)
            melody_mask = (role[:, 1:] == self.ROLE_MELODY) & (arrows != self.ARROW_NA)
            if melody_mask.any():
                matches = (arrows == predicted_arrows) & melody_mask
                accuracy = matches.sum().float() / melody_mask.sum().float()
                loss_arrow_consistency = 1.0 - accuracy
        
        # Compute total loss
        loss_total = loss_recons * self.cfg.get('loss_recons', 1.0)
        
        if self.cfg.get('loss_contour', 0) > 0:
            loss_total = loss_total + self.cfg['loss_contour'] * loss_contour
        
        if self.cfg.get('loss_margin', 0) > 0:
            loss_total = loss_total + self.cfg['loss_margin'] * loss_margin
        
        if self.cfg.get('loss_arrow_consistency', 0) > 0:
            loss_total = loss_total + self.cfg['loss_arrow_consistency'] * loss_arrow_consistency
        
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total = loss_total + self.cfg['loss_deviate'] * loss_deviate
        
        # Compute accuracy
        acc = self.compute_accuracy(logits, target)
        
        # Return loss dictionary
        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_contour': loss_contour,
            'loss_margin': loss_margin,
            'loss_arrow_consistency': loss_arrow_consistency,
            # Placeholders for compatibility
            'loss_coarse_direction': torch.tensor(0.0, device=device),
            'loss_deviate': torch.tensor(0.0, device=device),
            'loss_button_held': torch.tensor(0.0, device=device),
            'loss_norm_pos': torch.tensor(0.0, device=device),
            'loss_pitch_button': torch.tensor(0.0, device=device),
            'loss_button_concentration': torch.tensor(0.0, device=device),
            'loss_window_corr': torch.tensor(0.0, device=device),
            'loss_contour_perc': torch.tensor(0.0, device=device),
            'loss_multi_step_perc': torch.tensor(0.0, device=device),
            'loss_interval_perc': torch.tensor(0.0, device=device),
            'loss_shape_perc': torch.tensor(0.0, device=device),
        }
        return loss, acc
 
    @torch.inference_mode()
    def gen_pitch_token(
        self, 
            note_tokens: Dict[str, Tensor],
        temperature: float = 1.0
    ) -> int:
        """
        Generate next pitch token given interleaved context.
        
        Args:
            note_tokens: Dict with:
                - 'pitch': [B, T] pitches so far
                - 'role': [B, T] roles for each position
                - 'arrow': [B, T] user-provided arrows (for melody) or ARROW_NA (for accomp)
                - 'button_value': [B, T] button values (for accomp)
                - 'button_valid': [B, T] button validity flags
            temperature: Sampling temperature
        
        Returns:
            next_token: Integer pitch value (0-127)
        """

        pitch = note_tokens['pitch']      # [B, T+1]
        channel = note_tokens['channel']  # [B, T+1] (0=melody, 10=accomp)

        # Build role from channel: CHAN_MELODY (0) -> ROLE_MELODY (0), CHAN_ACCOMP (10) -> ROLE_ACCOMP (1)
        role = (channel > self.CHAN_MELODY).long()  # [B, T+1] (0=melody, 1=accomp)
        
        # Extract fine arrows for melody events (accomp events get ARROW_NA)
        arrows = self.extract_melody_arrows(pitch, role)  # [B, T+1], [B, T+1] -> [B, T]
        
        # Encode accompaniment to buttons
        button_values, button_valid, encoder_output = self.encode_accompaniment(pitch, role)  # [B, T+1], [B, T+1] -> [B, T], [B, T], [B, T]
        
        # Create decoder context
        decoder_context = {
            'pitch': pitch[:, :-1],           # [B, T]
            'role': role[:, :-1],             # [B, T]
            'arrow': arrows,                   # [B, T]
            'button_value': button_values,     # [B, T]
            'button_valid': button_valid,      # [B, T]
        }
        
        # Get logits from decoder
        logits = self.decoder(decoder_context)  # [B, T, VOCAB_SIZE_PITCH]

        logits, _ = self.decoder(
            note_tokens,
            return_intermediates=True,
            cache=None,
            seq_start_pos=None
        )
        
        logits = logits[:, -1]  # [B, vocab_size]
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
            
        return next_token.item()

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1) 
        out = out.flatten() 
        labels = labels.flatten() 

        mask = (labels != self.ignore_index)
        out = out[mask] 
        labels = labels[mask] 

        num_right = (out == labels).sum().float()
        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)

        return acc


#===================================================================================================
# Dual-conditioned model: melodic shape buttons + harmony movement with exponential decay
#===================================================================================================

class Decoder_no_dtime_dual(nn.Module):
    """
    Decoder with dual conditioning:
    - Melodic shape buttons (continuous scalar, concatenated — same as Decoder_no_dtime)
    - Harmony movement regime (discrete categorical, additive with strength scaling)
    
    Harmony movements use exponential decay: harm_regime_emb is scaled by harm_strength
    (1.0 at onset, decaying toward 0.0). When strength=0, regime has no effect (unguided).
    """
    def __init__(
        self,
        *,
        max_seq_len: int,
        dim: int,
        depth: int,
        heads: int,
        num_harmony_movements: int = 8,
        emb_dropout: float = 0.,
        post_emb_norm: bool = False,
        num_memory_tokens: Optional[int] = None,
        memory_tokens_interspersed_every: Optional[int] = None,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        logits_dim: Optional[int] = None,
        causal: bool = True,
    ):
        super().__init__()

        self.emb_dim = dim
        self.max_seq_len = max_seq_len

        # Pitch embedding (same as Decoder_no_dtime)
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)

        # Harmony movement regime embedding (discrete categorical, concatenated with pitch)
        # Vocabulary: 0=STAY, 1=TENSION, 2=STABILIZE, 3=COLORIZE, ...
        self.harm_regime_emb = nn.Embedding(num_harmony_movements, dim)

        # Concatenation: pitch(dim) + regime(dim) + button(1) + harm_strength(1) = 2*dim + 2
        input_dim = dim * 2 + 2
        self.input_proj = nn.Linear(input_dim, dim)

        # Dropout
        self.emb_dropout = nn.Dropout(emb_dropout)

        # Attention layers
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal
        )

        self.init_()

        # Output projection
        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.harm_regime_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Args:
            past_tokens: Dict with keys:
                - 'pitch': LongTensor[B, T] - pitch tokens (0..127)
                - 'button': FloatTensor[B, T] - continuous button values
                - 'harm_regime': LongTensor[B, T] - harmony movement type (0..num_movements-1)
                - 'harm_strength': FloatTensor[B, T] - decay strength (1.0 at onset, decaying to 0.0)
        """
        # Embed pitch
        pitch = self.pitch_emb(past_tokens['pitch'])

        # Button as continuous scalar (same pattern as Decoder_no_dtime)
        button = past_tokens['button'].float().unsqueeze(-1)  # [B, T, 1]

        # Harmony strength for concatenation (lets the model see the raw strength value)
        harm_strength_scalar = past_tokens['harm_strength'].float().unsqueeze(-1)  # [B, T, 1]

        # Harmony regime: concatenated (own dimensions, not drowned by pitch)
        regime_emb = self.harm_regime_emb(past_tokens['harm_regime'])  # [B, T, dim]
        regime_emb = regime_emb * harm_strength_scalar  # scale by decay strength

        # Concatenate all: pitch + regime + button + strength
        x = torch.cat([pitch, regime_emb, button, harm_strength_scalar], dim=-1)  # [B, T, 2*dim+2]

        # Project to model dimension
        x = self.input_proj(x)

        # Embedding dropout
        x = self.emb_dropout(x)

        # Attention layers
        x, intermediates = self.attn_layers(
            x, mask=mask, mems=mems, cache=cache,
            return_hiddens=True, seq_start_pos=seq_start_pos, **kwargs
        )

        logits = self.to_logits(x)  # [B, T, VOCAB_SIZE_PITCH]

        if return_intermediates:
            return logits, intermediates

        return logits


class AutoregressiveAutoencoder_no_dtime_dual(Module):
    """
    Autoencoder with dual conditioning:
    - Melodic shape buttons (encoder -> quantizer -> decoder, same as base)
    - Harmony movement regime with exponential decay (decoder-only conditioning)
    
    During training, entire harmony movement spans are randomly dropped (strength set to 0)
    to simulate the sporadic performer interface.
    """
    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg if cfg is not None else {}
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(self.cfg.get('num_buttons', 12))
        self.decoder = decoder
        self.max_seq_len = decoder.max_seq_len
        self.harmony_span_dropout = self.cfg.get('harmony_span_dropout', 0.6)

    def _mask_harmony_spans(
        self,
        harm_regime: Tensor,
        harm_strength: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        Drop entire harmony movement spans during training (tensor ops only, no for loops).
        Replaces dropped spans with strength=0 (effectively unguided).
        harm_regime values are kept unchanged (irrelevant when strength=0).
        """
        B, T = harm_strength.shape
        strength_out = harm_strength.clone()

        # Find onset positions (strength close to 1.0 = new movement event)
        onsets = (harm_strength > 0.95)  # [B, T]
        if not onsets.any():
            return harm_regime, strength_out

        # Group each position by its owning span via cumsum (group 0 = before any onset = unguided)
        harm_group = torch.cumsum(onsets.long(), dim=1)  # [B, T]
        num_groups = int(harm_group.max().item()) + 1

        # Random drop decision per onset (no per-batch loop)
        onset_b, onset_t = torch.where(onsets)
        onset_groups = harm_group[onset_b, onset_t]
        drop_decisions = (torch.rand(onset_b.shape[0], device=harm_strength.device) < self.harmony_span_dropout)

        # Build per-group drop flag and broadcast to all positions via gather
        group_dropped = torch.zeros(B, num_groups, dtype=torch.bool, device=harm_strength.device)
        group_dropped[onset_b, onset_groups] = drop_decisions
        span_dropped = group_dropped.gather(1, harm_group)  # [B, T]

        strength_out = strength_out.masked_fill(span_dropped, 0.0)

        return harm_regime, strength_out

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training forward pass.
        
        Args:
            note_tokens: Dict with keys:
                - 'pitch': LongTensor[B, T+1]
                - 'harm_regime': LongTensor[B, T+1] - forward-filled movement type
                - 'harm_strength': FloatTensor[B, T+1] - exponential decay strength
        """
        # --- Encoder: pitch -> buttons (unchanged from base) ---
        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],  # (B, T)
        }
        e = self.encoder(encoder_context)
        b = self.quantizer(e)

        # --- Harmony: apply span dropout during training ---
        harm_regime = note_tokens['harm_regime'][:, 1:]    # (B, T)
        harm_strength = note_tokens['harm_strength'][:, 1:]  # (B, T)

        if self.training:
            harm_regime, harm_strength = self._mask_harmony_spans(harm_regime, harm_strength)

        # --- Decoder context ---
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],     # (B, T) - history, no current pitch
            'button': b[:, :],                           # (B, T) - includes current button
            'harm_regime': harm_regime,                   # (B, T) - forward-filled, possibly masked
            'harm_strength': harm_strength,               # (B, T) - decay strength, possibly masked
        }

        logits = self.decoder(decoder_context)  # (B, T, VOCAB_SIZE_PITCH)

        # Target is pitch at positions [1:]
        target = note_tokens['pitch'][:, 1:]

        # --- Losses ---
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        # Contour losses (same as AutoregressiveAutoencoder_no_dtime)
        loss_contour_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_contour_perc', 0) > 0:
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'], e
            ).mean()

        loss_margin = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = margin_loss(e)

        loss_multi_step_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_multi_step_perc', 0) > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_interval_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_interval_perc', 0) > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_shape_perc = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_shape_perc', 0) > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            ).mean()

        loss_deviate = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_deviate = deviate_loss(note_tokens['pitch'], e)

        loss_button_held = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:, 1:], e,
                self.cfg.get('num_buttons', 12)
            )

        loss_norm_pos = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:, 1:], e,
                num_buttons=self.cfg.get('num_buttons', 12),
                window_size=5,
            )

        loss_pitch_button = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            )

        loss_button_concentration = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_button_concentration = button_concentration_loss(
                e, note_tokens, self.cfg.get('num_buttons', 12)
            )

        loss_window_corr = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:, 1:], e
            )

        loss_saturated_contour = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'], e, self.cfg.get('num_buttons', 12)
            )

        loss_pitch_extreme_anchoring = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'], e
            )

        loss_nonlinear_compression = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = non_linear_compression_loss_vectorized(
                note_tokens['pitch'], e
            )

        loss_latent_velocity = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'], e
            )

        loss_drift = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'], e
            )

        # --- Combine losses ---
        loss_total = loss_recons * self.cfg.get('loss_recons', 1.0)

        loss_contour = torch.tensor(0.0, device=logits.device)
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg.get('loss_contour_perc', 0) * loss_contour_perc +
                self.cfg.get('loss_multi_step_perc', 0) * loss_multi_step_perc +
                self.cfg.get('loss_interval_perc', 0) * loss_interval_perc +
                self.cfg.get('loss_shape_perc', 0) * loss_shape_perc
            )
            loss_total = loss_total + loss_contour

        if self.cfg.get('loss_margin', 0) > 0:
            loss_total = loss_total + self.cfg['loss_margin'] * loss_margin
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total = loss_total + self.cfg['loss_deviate'] * loss_deviate
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_total = loss_total + self.cfg['loss_button_held'] * loss_button_held
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_total = loss_total + self.cfg['loss_norm_pos'] * loss_norm_pos
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_total = loss_total + self.cfg['loss_pitch_button'] * loss_pitch_button
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_total = loss_total + self.cfg['loss_button_concentration'] * loss_button_concentration
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_total = loss_total + self.cfg['loss_window_corr'] * loss_window_corr
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total = loss_total + self.cfg['loss_saturated_contour'] * loss_saturated_contour
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total = loss_total + self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total = loss_total + self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total = loss_total + self.cfg['loss_latent_velocity'] * loss_latent_velocity
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total = loss_total + self.cfg['loss_drift'] * loss_drift

        acc = self.compute_accuracy(logits, target)

        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,
            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

    @torch.inference_mode()
    def real_to_discrete(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        return self.quantizer.real_to_discrete(x, eps)

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        use_cache: bool = False
    ) -> int:
        """
        Generate next pitch token during inference.
        
        Args:
            note_tokens: Dict with keys:
                - 'pitch': LongTensor[B=1, T] - pitch history
                - 'button': LongTensor[B=1, T] - discrete button values
                - 'harm_regime': LongTensor[B=1, T] - forward-filled movement type
                - 'harm_strength': FloatTensor[B=1, T] - decay strength
        """
        b = self.quantizer.discrete_to_real(note_tokens['button'])

        if cache is not None:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, -2:-1],
                'button': b[:, -1:],
                'harm_regime': note_tokens['harm_regime'][:, -1:],
                'harm_strength': note_tokens['harm_strength'][:, -1:],
            }
        else:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, :-1],
                'button': b[:, 1:],
                'harm_regime': note_tokens['harm_regime'][:, 1:],
                'harm_strength': note_tokens['harm_strength'][:, 1:],
            }

        logits, intermediates = self.decoder(
            decoder_context,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None
        )

        logits = logits[:, -1]
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)

        if use_cache:
            return next_token.item(), intermediates
        return next_token.item()

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        e = self.encoder(note_tokens)
        b = self.real_to_discrete(e)
        return b

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1)
        out = out.flatten()
        labels = labels.flatten()

        mask = (labels != self.ignore_index)
        out = out[mask]
        labels = labels[mask]

        num_right = (out == labels).sum().float()
        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)
        return acc


#===================================================================================================
# Style-conditioned generation via cross-attention
#===================================================================================================

class StyleEncoder(nn.Module):
    """
    Bidirectional encoder that converts a style-reference MIDI pitch sequence
    into a sequence of hidden states [B, S, dim] for cross-attention conditioning.
    """
    def __init__(
        self,
        *,
        max_seq_len: int,
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        causal: bool = False,
    ):
        super().__init__()
        self.emb_dim = dim
        self.max_seq_len = max_seq_len

        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        self.emb_dropout = nn.Dropout(emb_dropout)

        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal,
        )

        self.init_()

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)

    def forward(
        self,
        pitch: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            pitch: LongTensor[B, S] — style reference pitch tokens (0..127)
            mask:  BoolTensor[B, S] — True where valid, False for padding
        Returns:
            Tensor[B, S, dim] — contextualised style representations
        """
        x = self.pitch_emb(pitch)       # [B, S, dim]
        x = self.emb_dropout(x)
        x, _ = self.attn_layers(x, mask=mask, return_hiddens=True)
        return x                        # [B, S, dim]


class Decoder_no_dtime_style(nn.Module):
    """
    Same as Decoder_no_dtime (pitch + button concatenation) but with cross-attention
    layers for style conditioning.
    Layer structure per block: self-attn → cross-attn → feedforward  ('a', 'c', 'f')
    """
    def __init__(
        self,
        *,
        max_seq_len: int,
        dim: int,
        depth: int,
        heads: int,
        emb_dropout: float = 0.,
        rotary_pos_emb: bool = True,
        attn_flash: bool = True,
        causal: bool = True,
    ):
        super().__init__()

        self.emb_dim = dim
        self.max_seq_len = max_seq_len

        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)

        # pitch(dim) + button(1)
        input_dim = dim + 1
        self.input_proj = nn.Linear(input_dim, dim)

        self.emb_dropout = nn.Dropout(emb_dropout)

        # cross_attend=True → ('a', 'c', 'f') blocks
        self.attn_layers = AttentionLayers(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            attn_flash=attn_flash,
            causal=causal,
            cross_attend=True,
        )

        self.init_()

        self.to_logits = nn.Linear(dim, VOCAB_SIZE_PITCH, bias=False)
        self.can_cache_kv = True
        self.attn_layers.max_cache_len = self.max_seq_len

    def init_(self) -> None:
        nn.init.kaiming_normal_(self.pitch_emb.weight)
        nn.init.kaiming_normal_(self.input_proj.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Args:
            past_tokens: Dict with 'pitch' [B, T] and 'button' [B, T] (continuous)
            style_context: [B, S, dim] — encoded style reference (from StyleEncoder)
            style_context_mask: [B, S] — padding mask for style reference
        """
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)  # [B, T, 1]

        concat_inputs = torch.cat([pitch, button], dim=-1)  # [B, T, dim+1]
        x = self.input_proj(concat_inputs)

        x = self.emb_dropout(x)

        x, intermediates = self.attn_layers(
            x,
            context=style_context,
            context_mask=style_context_mask,
            mask=mask,
            mems=mems,
            cache=cache,
            return_hiddens=True,
            seq_start_pos=seq_start_pos,
            **kwargs
        )

        logits = self.to_logits(x)

        if return_intermediates:
            return logits, intermediates

        return logits


class Decoder_no_dtime_style_jokerParam(Decoder_no_dtime_style):
    """Style decoder with a learnable, categorical joker-mode parameter.

    Normal buttons retain the base decoder's scalar ``[-1, 1]`` input.  Joker
    positions use the neutral scalar ``0.0`` and add ``joker_mode`` to the pitch
    embedding.  The parameter is created *after* the base constructor has run
    its ``init_()`` method, so it cannot be swept into the base Kaiming
    initialisation and is guaranteed to start at exactly zero.
    """

    def __init__(self, timing_enabled: bool = False, **kwargs):
        # Decoder_no_dtime_style.__init__ calls self.init_().  Do not override
        # init_ in this subclass: the joker parameter must be created only after
        # all inherited initialisation has completed.
        super().__init__(**kwargs)
        self.joker_mode = nn.Parameter(torch.zeros(self.emb_dim))
        # Disabled presets register no timing parameters, keeping their original
        # checkpoint keys. Enabled presets add features without extra tokens.
        self.timing_mlp = None
        if timing_enabled:
            self.timing_mlp = nn.Sequential(
                nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, self.emb_dim)
            )
            # Start with exactly the base decoder's input and logits. Initially
            # the final projection learns first; upstream gradients follow once
            # its weights become nonzero.
            nn.init.zeros_(self.timing_mlp[-1].weight)
            nn.init.zeros_(self.timing_mlp[-1].bias)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)

        joker_mask: Optional[Tensor] = past_tokens.get('joker_mask')
        if joker_mask is None:
            joker_mask = torch.zeros_like(past_tokens['pitch'], dtype=torch.bool)
        if joker_mask.shape != past_tokens['pitch'].shape:
            raise ValueError(
                "joker_mask must have the same [B, T] shape as pitch; "
                f"got {tuple(joker_mask.shape)} and {tuple(past_tokens['pitch'].shape)}"
            )

        joker_signal = joker_mask.to(dtype=pitch.dtype).unsqueeze(-1)
        pitch = pitch + joker_signal * self.joker_mode.view(1, 1, -1)

        concat_inputs = torch.cat([pitch, button], dim=-1)
        x = self.input_proj(concat_inputs)
        if self.timing_mlp is not None:
            self.timing_contribution_ratio = x.new_zeros(())
            features = past_tokens.get('timing_features')
            if features is not None:
                valid = past_tokens.get('timing_mask')
                if (features.shape != (*x.shape[:2], 4) or valid is None
                        or valid.shape != x.shape[:2]):
                    raise ValueError('Timing needs features [B,T,4] and mask [B,T] aligned with pitch')
                valid = valid.to(device=x.device, dtype=torch.bool).unsqueeze(-1)
                # Clear unknown inputs before the MLP (including NaNs), and its
                # output afterwards because learned biases need not be zero.
                features = features.to(device=x.device, dtype=x.dtype).masked_fill(~valid, 0)
                contribution = self.timing_mlp(features).masked_fill(~valid, 0)
                if self.training:
                    with torch.no_grad():
                        # RMS contribution relative to the pitch/button input,
                        # measured only at positions with observed timing.
                        self.timing_contribution_ratio = (
                            contribution.float().square().sum()
                            / x.float().masked_fill(~valid, 0).square().sum().clamp_min(1e-12)
                        ).sqrt()
                # Attention receives timing in the same position as each note,
                # after pitch/button projection and before the decoder blocks.
                x = x + contribution
        x = self.emb_dropout(x)

        x, intermediates = self.attn_layers(
            x,
            context=style_context,
            context_mask=style_context_mask,
            mask=mask,
            mems=mems,
            cache=cache,
            return_hiddens=True,
            seq_start_pos=seq_start_pos,
            **kwargs
        )

        logits = self.to_logits(x)
        if return_intermediates:
            return logits, intermediates
        return logits


class Decoder_no_dtime_antic_style(Decoder_no_dtime_style):
    """
    Decoder_no_dtime_style + anticipation support for user-injected MIDI notes.

    Merges the style cross-attention of Decoder_no_dtime_style with the
    anticipated-pitch embedding (separate from the regular pitch embedding,
    analogous to the CONTROL_OFFSET vocabulary in the Anticipatory Music
    Transformer) and the mode embedding (AR=0 / ANTIC=1) of
    Decoder_no_dtime_anticipation.

    When antic_mask is all zeros the behaviour degrades to Decoder_no_dtime_style.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        dim: int = self.emb_dim
        self.antic_pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        self.mode_emb = nn.Embedding(2, dim)
        nn.init.kaiming_normal_(self.antic_pitch_emb.weight)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """
        Args:
            past_tokens: Dict with 'pitch' [B, T], 'button' [B, T] (continuous),
                'antic_pitch' [B, T], 'antic_mask' [B, T], 'mode' [B]
            style_context: [B, S, dim] — encoded style reference (from StyleEncoder)
            style_context_mask: [B, S] — padding mask for style reference
        """
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)  # [B, T, 1]

        # Anticipated pitch signal (additive, zeroed where antic_mask == 0)
        antic_emb = self.antic_pitch_emb(past_tokens['antic_pitch'])       # [B, T, dim]
        antic_mask_val = past_tokens['antic_mask'].float().unsqueeze(-1)   # [B, T, 1]
        pitch = pitch + antic_emb * antic_mask_val

        # Mode embedding broadcast to all positions
        mode_signal = self.mode_emb(past_tokens['mode']).unsqueeze(1)      # [B, 1, dim]
        pitch = pitch + mode_signal

        concat_inputs = torch.cat([pitch, button], dim=-1)  # [B, T, dim+1]
        x = self.input_proj(concat_inputs)

        x = self.emb_dropout(x)

        x, intermediates = self.attn_layers(
            x,
            context=style_context,
            context_mask=style_context_mask,
            mask=mask,
            mems=mems,
            cache=cache,
            return_hiddens=True,
            seq_start_pos=seq_start_pos,
            **kwargs
        )

        logits = self.to_logits(x)

        if return_intermediates:
            return logits, intermediates

        return logits


class AE_style(Module):
    """
    AutoregressiveAutoencoder_no_dtime + style cross-attention conditioning.
    No harmony processing. The decoder cross-attends to a style reference
    encoded once by a bidirectional StyleEncoder.
    """
    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        style_encoder: nn.Module,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg if cfg is not None else {}
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(self.cfg.get('num_buttons', 12))
        self.decoder = decoder
        self.style_encoder = style_encoder
        self.max_seq_len = decoder.max_seq_len

    # ------------------------------------------------------------------ #
    #  Training                                                            #
    # ------------------------------------------------------------------ #

    def _augment_buttons(
        self,
        buttons: Tensor,
        note_tokens: Dict[str, Tensor],
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Optional button/control augmentation hook for subclasses.

        The base style model is unchanged: it passes quantized buttons through
        and adds no decoder inputs.  Joker variants can replace selected button
        values and return an aligned control tensor without duplicating the
        complete AE_style loss implementation.
        """
        return buttons, {}

    def _additional_reconstruction_metrics(
        self,
        logits: Tensor,
        target: Tensor,
        decoder_context: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Return unweighted diagnostic metrics for subclass control modes."""
        return {}

    def _decode_with_conditioning(self, decoder_context, style_context,
                                  style_context_mask, note_tokens):
        """Run the decoder. Base implementation has no extra conditioning and
        returns an empty dict of additional loss terms. Subclasses (e.g.
        AE_style_harm) override this to inject harmony FiLM and return extra
        weighted loss terms {name: (weight, value_tensor)}."""
        logits = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
        )
        return logits, {}

    def forward(self, note_tokens: Dict[str, Tensor]):
        """
        Training forward pass.

        note_tokens must contain:
            - 'pitch': LongTensor[B, T+1]
            - 'style_pitch': LongTensor[B, S]
            - 'style_mask': BoolTensor[B, S]
        """
        # --- Style encoder (run once, bidirectional) ---
        style_context = self.style_encoder(
            note_tokens['style_pitch'],
            mask=note_tokens.get('style_mask', None),
        )  # [B, S, dim]
        style_context_mask = note_tokens.get('style_mask', None)

        # --- Button encoder ---
        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],
        }
        encoder_mask = None
        if self.cfg.get('timing_enabled', False):
            # Padding is a loss sentinel, not a valid embedding index. Feed a
            # safe pitch value and mask padded positions in the frozen encoder.
            encoder_mask = encoder_context['pitch'] != self.ignore_index
            encoder_context['pitch'] = encoder_context['pitch'].masked_fill(~encoder_mask, 0)
        e = self.encoder(encoder_context, mask=encoder_mask)
        b = self.quantizer(e)
        b, extra_decoder_context = self._augment_buttons(b, note_tokens)

        # --- Decoder with style cross-attention ---
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],
            'button': b[:, :],
            **extra_decoder_context,
        }
        if self.cfg.get('timing_enabled', False):
            decoder_context['pitch'] = decoder_context['pitch'].masked_fill(
                decoder_context['pitch'] == self.ignore_index, 0
            )

        # Decode (overridable hook): subclasses may inject extra conditioning and
        # return additional weighted loss terms {name: (weight, value)}. Base
        # AE_style returns no extras, preserving its behavior exactly.
        logits, harm_loss_terms = self._decode_with_conditioning(
            decoder_context, style_context, style_context_mask, note_tokens)

        target = note_tokens['pitch'][:, 1:]

        # --- Losses (same as AutoregressiveAutoencoder_no_dtime) ---
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index,
            reduction='sum' if self.cfg.get('timing_enabled', False) else 'mean',
        )
        if self.cfg.get('timing_enabled', False):
            # Sum then normalize explicitly, including an all-padding excerpt
            # where a mean reduction would have no valid denominator.
            loss_recons = loss_recons / (target != self.ignore_index).sum().clamp_min(1)

        loss_contour_perc = 0
        if self.cfg.get('loss_contour_perc', 0) > 0:
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'], e
            ).mean()

        loss_margin = 0
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = margin_loss(e)

        loss_multi_step_perc = 0
        if self.cfg.get('loss_multi_step_perc', 0) > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_direction_perc = 0
        if self.cfg.get('loss_direction_perc', 0) > 0:
            loss_direction_perc = direction_loss(
                note_tokens['pitch'][:, 1:], e,
                self.cfg.get('num_buttons', 12), max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg.get('loss_interval_perc', 0) > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg.get('loss_shape_perc', 0) > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            ).mean()

        loss_deviate = 0
        if self.cfg.get('loss_deviate', 0) > 0:
            # e encodes pitch[:, 1:]. Until 2026-11-11 the call passed the whole pitch, so the mask
            # was one note early and the note after a repeat was asked to keep the button.
            # Stage 1 of docs/2026-11-11_Button_loss_repair_plan.md aligned the call for every preset. On 2026-11-12
            # stage 1 was reverted: the old call is the default again, and only its presets keep the
            # aligned one (deviate_aligned), to explore its drawbacks later.
            if self.cfg.get('deviate_aligned', False):
                loss_deviate = deviate_loss(note_tokens['pitch'][:, 1:], e[:, :-1])
            else:
                loss_deviate = deviate_loss(note_tokens['pitch'], e)

        loss_range = 0
        if self.cfg.get('loss_range', 0) > 0:
            loss_range = range_loss(e)

        loss_tonic = 0
        tonic_metrics = {}
        if self.cfg.get('loss_tonic', 0) > 0:
            # docs/2026-11-11_Button_loss_repair_plan.md, stage 2: the reference pitch (the tonic of the passage's key in the
            # Reins layout's octave, from the dataset) on button tonic_button. reference_pitch is aligned with pitch.
            reference = note_tokens['reference_pitch'][:, 1:]
            tonic_button = self.cfg.get('tonic_button', 7)
            loss_tonic = tonic_loss(note_tokens['pitch'][:, 1:], e, reference,
                                    self.cfg.get('num_buttons', 12), tonic_button,
                                    two_sided=self.cfg.get('tonic_two_sided', False))
            with torch.no_grad():
                # Share of the reference notes that already round to that button, to watch in training.
                is_reference = note_tokens['pitch'][:, 1:] == reference
                on_button = self.quantizer.real_to_discrete(e.detach()) == tonic_button
                tonic_metrics['tonic_on_button'] = (on_button & is_reference).sum() / is_reference.sum().clamp(min=1)
                # Share of that button's notes (in windows with a key) that are the reference pitch: what the decoder
                # can learn to play on it. About 18 % for AE_style_tester_tonic_v1 on the unseen test pieces.
                on_button = on_button & (reference >= 0)
                tonic_metrics['tonic_share_of_button'] = (on_button & is_reference).sum() / on_button.sum().clamp(min=1)

        loss_button_held = 0
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:, 1:], e,
                self.cfg.get('num_buttons', 12)
            )

        loss_norm_pos = 0
        if self.cfg.get('loss_norm_pos', 0) > 0:
            # norm_pos_window and norm_pos_tolerance (2026-11-14) make it the frame loss of AE_style_tester_frame_v1;
            # without them it is the loss of earlier presets, on a 5-note window.
            # norm_pos_past_only (2026-11-20, AE_style_tester_frame_v2): the same frame loss with a target that uses
            # only the norm_pos_window notes before each note.
            if self.cfg.get('norm_pos_past_only', False):
                loss_norm_pos = recent_frame_loss(
                    note_tokens['pitch'][:, 1:], e,
                    num_buttons=self.cfg.get('num_buttons', 12),
                    window_size=self.cfg['norm_pos_window'],
                    tolerance=self.cfg['norm_pos_tolerance'],
                )
            else:
                loss_norm_pos = normalized_position_loss(
                    note_tokens['pitch'][:, 1:], e,
                    num_buttons=self.cfg.get('num_buttons', 12),
                    window_size=self.cfg.get('norm_pos_window', 5),
                    tolerance=self.cfg.get('norm_pos_tolerance', None),
                )

        loss_order = 0
        if self.cfg.get('loss_order', 0) > 0:
            # 2026-11-22 (AE_style_tester_frame_v2_order): the height order of notes up to 5 apart, on the pairs where
            # the pitches and the past-only frame target of norm_pos_window notes agree on it.
            loss_order = agreed_order_loss(
                note_tokens['pitch'][:, 1:], e,
                num_buttons=self.cfg.get('num_buttons', 12),
                window_size=self.cfg['norm_pos_window'],
            )

        loss_pitch_button = 0
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            )

        loss_button_concentration = 0
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_button_concentration = button_concentration_loss(
                e, note_tokens, self.cfg.get('num_buttons', 12)
            )

        loss_window_corr = 0
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:, 1:], e
            )

        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'], e, self.cfg.get('num_buttons', 12)
            )

        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'], e
            )

        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = companded_warp_loss(
                note_tokens['pitch'], e
            )

        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'], e
            )

        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'], e
            )

        # --- Combine losses ---
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg.get('loss_recons', 1.0)

        loss_contour = 0
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg.get('loss_contour_perc', 0) * loss_contour_perc +
                self.cfg.get('loss_multi_step_perc', 0) * loss_multi_step_perc +
                self.cfg.get('loss_direction_perc', 0) * loss_direction_perc +
                self.cfg.get('loss_interval_perc', 0) * loss_interval_perc +
                self.cfg.get('loss_shape_perc', 0) * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg.get('loss_margin', 0) > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
        if self.cfg.get('loss_range', 0) > 0:
            loss_total += self.cfg['loss_range'] * loss_range
        if self.cfg.get('loss_tonic', 0) > 0:
            loss_total += self.cfg['loss_tonic'] * loss_tonic
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos
        if self.cfg.get('loss_order', 0) > 0:
            loss_total += self.cfg['loss_order'] * loss_order
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        acc = self.compute_accuracy(logits, target)

        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,
            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_direction_perc': loss_direction_perc,
            'loss_range': loss_range,
            'loss_tonic': loss_tonic,
            'loss_order': loss_order,
            **tonic_metrics,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        loss.update(self._additional_reconstruction_metrics(
            logits, target, decoder_context
        ))
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def encode_style(self, style_pitch: Tensor, style_mask: Optional[Tensor] = None) -> Tensor:
        """Pre-compute style context once before generation loop."""
        return self.style_encoder(style_pitch, mask=style_mask)

    @torch.inference_mode()
    def real_to_discrete(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        return self.quantizer.real_to_discrete(x, eps)

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        logit_bias: Optional[Tensor] = None,
    ) -> Tuple[int, LayerIntermediates]:
        """
        Generate next pitch token during inference with KV cache support.

        Args:
            note_tokens: Dict with 'pitch' [B=1, T] and 'button' [B=1, T] (discrete)
            style_context: [B=1, S, dim] — pre-computed via encode_style()
            style_context_mask: [B=1, S]
            temperature: sampling temperature
            cache: KV cache from the previous step (None on first call)
            logit_bias: optional [V] or [B, V] additive bias on the next-pitch
                logits (soft nudge, entries may be negative). Used by the
                zero-training Tonnetz-step baseline; None = unchanged behavior.
        Returns:
            (next_token, updated_cache) — pass cache back on the next call
        """
        b = self.quantizer.discrete_to_real(note_tokens['button'])

        if cache is not None:
            # Cached: only embed + attend the new position
            decoder_context: Dict[str, Tensor] = {
                'pitch': note_tokens['pitch'][:, -2:-1],
                'button': b[:, -1:],
            }
        else:
            # First call: full sequence
            decoder_context = {
                'pitch': note_tokens['pitch'][:, :-1],
                'button': b[:, 1:],
            }

        logits, intermediates = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None,
        )

        logits = logits[:, -1]
        if logit_bias is not None:
            logits = logits + logit_bias.float().to(logits.device)
        probs: Tensor = F.softmax(logits / temperature, dim=-1)
        next_token: Tensor = torch.multinomial(probs, 1)
        return next_token.item(), intermediates

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        e = self.encoder(note_tokens)
        b = self.real_to_discrete(e)
        return b

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1)
        out = out.flatten()
        labels = labels.flatten()

        mask = (labels != self.ignore_index)
        out = out[mask]
        labels = labels[mask]

        num_right = (out == labels).sum().float()
        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)
        return acc


class AE_style_jokerParam(AE_style):
    """AE_style with a zero-initialised, learnable joker-mode parameter.

    All notes in the collapsed polyphonic training stream are eligible for
    joker augmentation.  Normal buttons remain ordinal scalars in ``[-1, 1]``.
    A joker uses scalar ``0.0`` plus the decoder's categorical
    ``joker_mode`` parameter; no out-of-range scalar sentinel is used.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: Decoder_no_dtime_style_jokerParam,
        style_encoder: nn.Module,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(encoder, decoder, style_encoder, cfg)
        self.joker_ratio: float = float(self.cfg.get('joker_ratio', 0.25))
        if not 0.0 <= self.joker_ratio <= 1.0:
            raise ValueError(f"joker_ratio must be in [0, 1], got {self.joker_ratio}")
        self.joker_button_idx: int = int(self.cfg['num_buttons'])

    def make_joker_mask(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        deterministic: bool = False,
    ) -> Tensor:
        """Create all-note joker spans with approximately ``joker_ratio`` density.

        Training masks use smoothed random noise so selected positions form
        natural blocks.  Deterministic masks use one centred block and are
        intended for stable validation metrics.
        """
        if seq_len <= 0 or self.joker_ratio <= 0.0:
            return torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        if self.joker_ratio >= 1.0:
            return torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

        target_count = max(1, min(seq_len, int(round(seq_len * self.joker_ratio))))
        if deterministic:
            mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
            start = (seq_len - target_count) // 2
            mask[:, start:start + target_count] = True
            return mask

        noise = torch.rand(batch_size, seq_len, device=device)
        kernel_size = max(3, seq_len // 20)
        kernel_size = min(kernel_size, seq_len if seq_len % 2 == 1 else max(1, seq_len - 1))
        kernel_size = max(1, kernel_size)
        kernel = torch.ones(1, 1, kernel_size, device=device) / kernel_size
        pad_left = kernel_size // 2
        pad_right = kernel_size - 1 - pad_left
        pad_mode = 'reflect' if seq_len > max(pad_left, pad_right) else 'replicate'
        noise_padded = F.pad(
            noise.unsqueeze(1), (pad_left, pad_right), mode=pad_mode
        )
        smoothed = F.conv1d(noise_padded, kernel).squeeze(1).float()

        # topk gives an exact per-sample count while smoothing makes the chosen
        # positions cluster into spans.
        selected = torch.topk(smoothed, k=target_count, dim=1).indices
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        mask.scatter_(1, selected, True)
        return mask

    def _resolve_joker_mask(
        self,
        buttons: Tensor,
        note_tokens: Dict[str, Tensor],
    ) -> Tensor:
        explicit_mask: Optional[Tensor] = note_tokens.get('joker_mask')
        if explicit_mask is not None:
            explicit_mask = explicit_mask.to(device=buttons.device, dtype=torch.bool)
            if explicit_mask.shape != buttons.shape:
                raise ValueError(
                    "Training joker_mask must align with target buttons [B, T]; "
                    f"got {tuple(explicit_mask.shape)} and {tuple(buttons.shape)}"
                )
            return explicit_mask
        if self.training:
            return self.make_joker_mask(
                buttons.shape[0], buttons.shape[1], buttons.device
            )
        return torch.zeros_like(buttons, dtype=torch.bool)

    def _augment_buttons(
        self,
        buttons: Tensor,
        note_tokens: Dict[str, Tensor],
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        joker_mask = self._resolve_joker_mask(buttons, note_tokens)
        neutral_buttons = torch.where(
            joker_mask, torch.zeros_like(buttons), buttons
        )
        extra = {'joker_mask': joker_mask}
        if self.decoder.timing_mlp is not None:
            # Position t predicts pitch[t+1] from pitch[t]. Its current button
            # and timing therefore come from row t+1, rather than the past pitch.
            for key in ('timing_features', 'timing_mask'):
                if key in note_tokens:
                    extra[key] = note_tokens[key][:, 1:]
        return neutral_buttons, extra

    def _additional_reconstruction_metrics(
        self,
        logits: Tensor,
        target: Tensor,
        decoder_context: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        joker_mask = decoder_context['joker_mask'].bool()
        valid = target != self.ignore_index
        joker_valid = joker_mask & valid
        guided_valid = (~joker_mask) & valid

        per_token_loss = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index,
            reduction='none',
        )
        predicted = torch.argmax(logits, dim=-1)
        zero = logits.sum() * 0.0

        def masked_mean(values: Tensor, selected: Tensor) -> Tensor:
            selected_values = selected.to(dtype=values.dtype)
            count = selected_values.sum()
            return (values * selected_values).sum() / count.clamp_min(1.0) + zero

        correct = (predicted == target).float()
        valid_count = valid.sum().clamp_min(1)
        metrics = {
            'loss_recons_guided': masked_mean(per_token_loss, guided_valid),
            'loss_recons_joker': masked_mean(per_token_loss, joker_valid),
            'acc_guided': masked_mean(correct, guided_valid),
            'acc_joker': masked_mean(correct, joker_valid),
            'joker_fraction': joker_valid.sum().float() / valid_count.float(),
        }
        if self.decoder.timing_mlp is not None:
            metrics['timing_contribution_ratio'] = self.decoder.timing_contribution_ratio
        return metrics

    @torch.inference_mode()
    def _buttons_discrete_to_inputs(
        self,
        button_discrete: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        joker_mask = button_discrete == self.joker_button_idx
        safe_buttons = torch.where(
            joker_mask, torch.zeros_like(button_discrete), button_discrete
        )
        button_real = self.quantizer.discrete_to_real(safe_buttons)
        button_real = torch.where(
            joker_mask, torch.zeros_like(button_real), button_real
        )
        return button_real, joker_mask

    def _uncached_decoder_context(self, note_tokens: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The decoder inputs of gen_pitch_token's uncached branch, without timing. The chord models'
        next_pitch_logits add their FiLM inputs to them (AE_style_combined has its own)."""
        button_real, joker_mask = self._buttons_discrete_to_inputs(note_tokens['button'])
        return {'pitch': note_tokens['pitch'][:, :-1], 'button': button_real[:, 1:], 'joker_mask': joker_mask[:, 1:]}

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        logit_bias: Optional[Tensor] = None,
    ) -> Tuple[int, LayerIntermediates]:
        button_real, joker_mask = self._buttons_discrete_to_inputs(
            note_tokens['button']
        )

        if cache is not None:
            decoder_context: Dict[str, Tensor] = {
                'pitch': note_tokens['pitch'][:, -2:-1],
                'button': button_real[:, -1:],
                'joker_mask': joker_mask[:, -1:],
            }
        else:
            decoder_context = {
                'pitch': note_tokens['pitch'][:, :-1],
                'button': button_real[:, 1:],
                'joker_mask': joker_mask[:, 1:],
            }

        if self.decoder.timing_mlp is not None:
            # Cached decoding needs only the newest target's timing; rebuilding
            # the context uses every target row after the initial primer pitch.
            for key in ('timing_features', 'timing_mask'):
                if key in note_tokens:
                    decoder_context[key] = note_tokens[key][:, -1:] if cache is not None else note_tokens[key][:, 1:]

        logits, intermediates = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None,
        )
        logits = logits[:, -1]
        # The model's own most probable pitch [B], before logit_bias restricts it (shown by the visualizer).
        self.last_top_pitch = logits.argmax(dim=-1)
        if logit_bias is not None:
            logits = logits + logit_bias.float().to(logits.device)
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item(), intermediates


# 2026-11-28, combined model: the fine arrows of AE_melody_w_coarse_arrows. Arrow a is the step in semitones from its
# reference note: 0: -8 or less, 1: -7 to -3, 2: -2 to -1, 3: 0, 4: 1 to 2, 5: 3 to 7, 6: 8 or more.
FINE_ARROW_STARTS = (-7, -2, 0, 1, 3, 8)  # the lowest step of arrows 1 to 6
NUM_FINE_ARROWS = len(FINE_ARROW_STARTS) + 1


def fine_arrow(step: Tensor) -> Tensor:
    """Fine arrow 0-6 of every step in semitones, an integer tensor of any shape."""
    return torch.bucketize(step, step.new_tensor(FINE_ARROW_STARTS), right=True)


class Decoder_no_dtime_style_combined(Decoder_no_dtime_style_jokerParam):
    """Style decoder of the combined model (docs/2026-11-28_Combined_conditioning_training_plan.md, step 2).

    Each predicted note has one control: a button (the base's scalar in [-1, 1]), the joker (scalar 0 plus
    joker_mode) or a fine arrow 0-6 (scalar 0 plus its row of arrow_mode). Each note already played that came from
    the arrow and joker hand also adds melody_flag_mode to its pitch embedding. The new parameters start at zero, so
    on button notes the decoder starts exactly as its base, and joker and arrow notes start as button 9 (scalar 0).
    """

    def __init__(self, **kwargs):
        # As joker_mode in the parent: created after the inherited init_(), so they start at exactly zero.
        super().__init__(**kwargs)
        self.melody_flag_mode = nn.Parameter(torch.zeros(self.emb_dim))
        self.arrow_mode = nn.Parameter(torch.zeros(NUM_FINE_ARROWS, self.emb_dim))

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        return_intermediates: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        **kwargs
    ) -> Tensor:
        """past_tokens: 'pitch' [B, T], the notes just played; 'melody_flag' [B, T], whether each came from the arrow
        and joker hand; and the control of the next note: 'button' [B, T] scalars, 'joker_mask' [B, T] and 'arrow'
        [B, T] (0-6, -1 for none)."""
        pitch = self.pitch_emb(past_tokens['pitch'])
        pitch = pitch + past_tokens['melody_flag'].to(pitch.dtype).unsqueeze(-1) * self.melody_flag_mode
        pitch = pitch + past_tokens['joker_mask'].to(pitch.dtype).unsqueeze(-1) * self.joker_mode
        arrow = past_tokens['arrow']
        pitch = pitch + (arrow >= 0).to(pitch.dtype).unsqueeze(-1) * self.arrow_mode[arrow.clamp(min=0)]
        button = past_tokens['button'].float().unsqueeze(-1)

        x = self.input_proj(torch.cat([pitch, button], dim=-1))
        x = self.emb_dropout(x)
        x, intermediates = self.attn_layers(
            x,
            context=style_context,
            context_mask=style_context_mask,
            mask=mask,
            mems=mems,
            cache=cache,
            return_hiddens=True,
            seq_start_pos=seq_start_pos,
            **kwargs
        )
        logits = self.to_logits(x)
        if return_intermediates:
            return logits, intermediates
        return logits


class AE_style_combined(AE_style_jokerParam):
    """AE_style with a button, the joker or a fine arrow per note (docs/2026-11-28_Combined_conditioning_training_plan.md,
    step 2). The player plays buttons with one hand, melody or accompaniment alike, and melody with arrows or the
    joker with the other. The notes of that hand are flagged; button notes are not, whatever their channel.

    An arrow is the step from its reference note: the last flagged note before it, or the note just before it when
    none is flagged yet. Training takes 'melody' [B, T+1] (channel 0 of the chord pickles) and 'joker_mask' and
    'arrow_mask' [B, T], aligned with the target pitches; the joker and arrows act on melody notes only. The encoder
    and the style encoder are frozen by train_style.py.
    """

    def _augment_buttons(
        self,
        buttons: Tensor,
        note_tokens: Dict[str, Tensor],
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        is_melody = note_tokens['melody'][:, 1:].bool()
        no_mask = torch.zeros_like(is_melody)
        joker_mask = note_tokens.get('joker_mask', no_mask).bool() & is_melody
        arrow_mask = note_tokens.get('arrow_mask', no_mask).bool() & is_melody
        hand = joker_mask | arrow_mask  # [B, T] target notes played by the arrow and joker hand
        melody_flag = torch.cat([torch.zeros_like(hand[:, :1]), hand], dim=1)  # [B, T+1]; the first note has no control

        # Reference note of every target: the last flagged note before it, else the note just before it.
        pitch = note_tokens['pitch']
        before = torch.arange(pitch.shape[1] - 1, device=pitch.device).expand_as(hand)  # [B, T] the note before each target
        last_flagged = torch.where(melody_flag[:, :-1], before, -1).cummax(dim=1).values
        reference_pitch = pitch.gather(1, torch.where(last_flagged >= 0, last_flagged, before))
        arrow = torch.where(arrow_mask, fine_arrow(pitch[:, 1:] - reference_pitch), -1)

        neutral_buttons = torch.where(hand, torch.zeros_like(buttons), buttons)
        # reference_pitch is not a decoder input: it rides along for _additional_reconstruction_metrics.
        return neutral_buttons, {'joker_mask': joker_mask, 'arrow': arrow, 'melody_flag': melody_flag[:, :-1],
                                 'reference_pitch': reference_pitch}

    def _additional_reconstruction_metrics(
        self,
        logits: Tensor,
        target: Tensor,
        decoder_context: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Unweighted cross-entropy and accuracy on button, joker and arrow notes, and on arrow notes the share of
        probability on the pitches inside the arrow's range from its reference note."""
        joker_mask = decoder_context['joker_mask']
        arrow = decoder_context['arrow']
        arrow_mask = arrow >= 0
        per_token_loss = F.cross_entropy(rearrange(logits, 'b n c -> b c n'), target, reduction='none')
        correct = (logits.argmax(dim=-1) == target).float()
        candidates = torch.arange(logits.shape[-1], device=logits.device)
        in_range = fine_arrow(candidates - decoder_context['reference_pitch'].unsqueeze(-1)) == arrow.unsqueeze(-1)
        arrow_in_range = (F.softmax(logits.float(), dim=-1) * in_range).sum(dim=-1)  # [B, T]

        def masked_mean(values: Tensor, selected: Tensor) -> Tensor:
            return (values * selected).sum() / selected.sum().clamp_min(1)

        metrics = {'arrow_in_range': masked_mean(arrow_in_range, arrow_mask)}
        for name, selected in (('button', ~(joker_mask | arrow_mask)), ('joker', joker_mask), ('arrow', arrow_mask)):
            metrics[f'loss_recons_{name}'] = masked_mean(per_token_loss, selected)
            metrics[f'acc_{name}'] = masked_mean(correct, selected)
        return metrics

    def _uncached_decoder_context(self, note_tokens: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The decoder inputs over the whole window, from one control per note in note_tokens['button'] [B, n]:
        buttons 0-18, the joker 19 (num_buttons), and the fine arrows 0-6 as 20-26 (num_buttons + 1 + arrow). The notes
        with the joker or an arrow are the flagged notes, so no other input is needed."""
        control = note_tokens['button']
        joker_mask = control == self.joker_button_idx
        arrow = torch.where(control > self.joker_button_idx, control - self.joker_button_idx - 1, -1)
        melody_flag = control >= self.joker_button_idx
        button_real = self.quantizer.discrete_to_real(control.clamp(max=self.joker_button_idx - 1))
        button_real = torch.where(melody_flag, torch.zeros_like(button_real), button_real)
        return {'pitch': note_tokens['pitch'][:, :-1], 'melody_flag': melody_flag[:, :-1],
                'button': button_real[:, 1:], 'joker_mask': joker_mask[:, 1:], 'arrow': arrow[:, 1:]}

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        logit_bias: Optional[Tensor] = None,
    ) -> Tuple[int, LayerIntermediates]:
        """As AE_style_jokerParam.gen_pitch_token, with one control per note in note_tokens['button'] [B, n]
        (_uncached_decoder_context)."""
        decoder_context = self._uncached_decoder_context(note_tokens)
        if cache is not None:
            # Only the newest step: the last note played and the control of the next one.
            decoder_context = {key: value[:, -1:] for key, value in decoder_context.items()}

        logits, intermediates = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None,
        )
        logits = logits[:, -1]
        # The model's own most probable pitch [B], before logit_bias restricts it (shown by the visualizer).
        self.last_top_pitch = logits.argmax(dim=-1)
        if logit_bias is not None:
            logits = logits + logit_bias.float().to(logits.device)
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item(), intermediates


class AE_antic_style(AE_style):
    """
    Merge of AE_antic and AE_style.

    Combines style cross-attention conditioning (bidirectional StyleEncoder,
    from AE_style) with Anticipatory-Music-Transformer-style anticipation for
    user-injected MIDI notes (from AE_antic).

    The decoder cross-attends to a style reference AND receives an
    anticipated-pitch signal `delta` positions before each designated control,
    so the model learns to steer toward upcoming injected notes while matching
    the style reference.

    See AE_antic for the anticipation-augmentation
    strategy details and AE_style for the style-conditioning details.
    """

    MIN_DELTA: int = 4

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,   # Decoder_no_dtime_antic_style
        style_encoder: nn.Module,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(encoder, decoder, style_encoder, cfg)
        self.delta: int = int(self.cfg.get('anticipation_delta', 4))
        assert self.delta >= self.MIN_DELTA, (
            f"anticipation_delta must be >= {self.MIN_DELTA}, got {self.delta}"
        )
        self.control_rate: float = float(self.cfg.get('anticipation_rate', 0.15))
        # Per-strategy probabilities (must sum to 1.0)
        self.ar_prob: float = float(self.cfg.get('ar_prob', 0.5))
        self.random_prob: float = float(self.cfg.get('random_prob', 0.25))
        # span_prob is implicit: 1.0 - ar_prob - random_prob
        # Span anticipation parameters
        self.min_span: int = int(self.cfg.get('anticipation_min_span', 5))
        self.max_span: int = int(self.cfg.get('anticipation_max_span', 20))

    # ------------------------------------------------------------------ #
    #  Training augmentation (identical to                                 #
    #  AE_antic._build_anticipation)         #
    # ------------------------------------------------------------------ #

    def _build_anticipation(
        self,
        target: Tensor,     # [B, T]  target pitches
        B: int,
        T: int,
        device: torch.device,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Build anticipation tensors for one training batch (pure tensor ops).

        Three augmentation strategies are selected per batch element:
          0 – No anticipation  (pure AR, probability = ar_prob)
          1 – Random controls  (each position independently, probability = random_prob)
          2 – Span controls    (contiguous phrase, probability = 1 − ar_prob − random_prob)

        For each control at target index j (j >= delta) the anticipated
        pitch is placed at decoder index j − delta so the model sees it
        delta steps before the control position.

        Returns
        -------
        antic_pitch      : LongTensor  [B, T]  anticipated pitch values (0 where inactive)
        antic_mask_tensor: FloatTensor  [B, T]  1.0 at positions carrying an anticipation signal
        mode             : LongTensor  [B]      0 = autoregressive, 1 = anticipation
        """
        roll: Tensor = torch.rand(B, device=device)
        # strategy: 0 = AR, 1 = random, 2 = span
        strategy: Tensor = torch.where(
            roll < self.ar_prob,
            torch.zeros(B, dtype=torch.long, device=device),
            torch.where(
                roll < self.ar_prob + self.random_prob,
                torch.ones(B, dtype=torch.long, device=device),
                2 * torch.ones(B, dtype=torch.long, device=device),
            )
        )                                                                      # [B]
        mode: Tensor = (strategy > 0).long()                                   # [B]

        control_mask: Tensor = torch.zeros(B, T, dtype=torch.bool, device=device)

        # ── Strategy 1: random controls ──
        random_ctrl: Tensor = (torch.rand(B, T, device=device) < self.control_rate)
        is_random: Tensor = (strategy == 1).unsqueeze(1)                       # [B, 1]
        control_mask = control_mask | (random_ctrl & is_random)

        # ── Strategy 2: span controls (one contiguous span per element) ──
        safe_hi: int = max(T - self.min_span, self.delta + 1)
        span_start: Tensor = torch.randint(
            self.delta, safe_hi, (B,), device=device
        )                                                                      # [B]
        span_len: Tensor = torch.randint(
            self.min_span, self.max_span + 1, (B,), device=device
        )                                                                      # [B]
        positions: Tensor = torch.arange(T, device=device).unsqueeze(0)        # [1, T]
        span_ctrl: Tensor = (
            (positions >= span_start.unsqueeze(1)) &
            (positions < (span_start + span_len).unsqueeze(1))
        )                                                                      # [B, T]
        is_span: Tensor = (strategy == 2).unsqueeze(1)                         # [B, 1]
        control_mask = control_mask | (span_ctrl & is_span)

        # ── Common: positions < delta can't be anticipated ──
        control_mask[:, :self.delta] = False

        # ── Build antic_pitch / antic_mask from control_mask ──
        antic_pitch: Tensor = torch.zeros(B, T, dtype=torch.long, device=device)
        antic_mask_tensor: Tensor = torch.zeros(B, T, device=device)

        if self.delta < T:
            antic_len: int = T - self.delta
            # Controls at target positions [delta, T) → antic at positions [0, T−delta)
            ctrl_slice: Tensor = control_mask[:, self.delta:]      # [B, antic_len]
            pitch_slice: Tensor = target[:, self.delta:]           # [B, antic_len]

            antic_pitch[:, :antic_len] = torch.where(
                ctrl_slice, pitch_slice, torch.zeros_like(pitch_slice)
            )
            antic_mask_tensor[:, :antic_len] = ctrl_slice.float()

        return antic_pitch, antic_mask_tensor, mode

    # ------------------------------------------------------------------ #
    #  Training forward (AE_style.forward + anticipation channels)        #
    # ------------------------------------------------------------------ #

    def forward(self, note_tokens: Dict[str, Tensor]):
        """
        Training forward pass.

        note_tokens must contain:
            - 'pitch': LongTensor[B, T+1]
            - 'style_pitch': LongTensor[B, S]
            - 'style_mask': BoolTensor[B, S]
        """
        B: int = note_tokens['pitch'].shape[0]
        T: int = note_tokens['pitch'].shape[1] - 1
        device: torch.device = note_tokens['pitch'].device

        # --- Style encoder (run once, bidirectional) ---
        style_context = self.style_encoder(
            note_tokens['style_pitch'],
            mask=note_tokens.get('style_mask', None),
        )  # [B, S, dim]
        style_context_mask = note_tokens.get('style_mask', None)

        # --- Button encoder ---
        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],
        }
        e = self.encoder(encoder_context)
        b = self.quantizer(e)

        # --- Anticipation augmentation ---
        target = note_tokens['pitch'][:, 1:]  # [B, T]
        antic_pitch, antic_mask_tensor, mode = self._build_anticipation(
            target, B, T, device
        )

        # --- Decoder with style cross-attention + anticipation ---
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],
            'button': b[:, :],
            'antic_pitch': antic_pitch,
            'antic_mask': antic_mask_tensor,
            'mode': mode,
        }

        logits = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
        )

        # --- Losses (same as AE_style) ---
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        loss_contour_perc = 0
        if self.cfg.get('loss_contour_perc', 0) > 0:
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'], e
            ).mean()

        loss_margin = 0
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = margin_loss(e)

        loss_multi_step_perc = 0
        if self.cfg.get('loss_multi_step_perc', 0) > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg.get('loss_interval_perc', 0) > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg.get('loss_shape_perc', 0) > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            ).mean()

        loss_deviate = 0
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_deviate = deviate_loss(note_tokens['pitch'], e)

        loss_button_held = 0
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:, 1:], e,
                self.cfg.get('num_buttons', 12)
            )

        loss_norm_pos = 0
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:, 1:], e,
                num_buttons=self.cfg.get('num_buttons', 12),
                window_size=5,
            )

        loss_pitch_button = 0
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            )

        loss_button_concentration = 0
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_button_concentration = button_concentration_loss(
                e, note_tokens, self.cfg.get('num_buttons', 12)
            )

        loss_window_corr = 0
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:, 1:], e
            )

        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'], e, self.cfg.get('num_buttons', 12)
            )

        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'], e
            )

        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = companded_warp_loss(
                note_tokens['pitch'], e
            )

        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'], e
            )

        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'], e
            )

        # --- Combine losses ---
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg.get('loss_recons', 1.0)

        loss_contour = 0
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg.get('loss_contour_perc', 0) * loss_contour_perc +
                self.cfg.get('loss_multi_step_perc', 0) * loss_multi_step_perc +
                self.cfg.get('loss_interval_perc', 0) * loss_interval_perc +
                self.cfg.get('loss_shape_perc', 0) * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg.get('loss_margin', 0) > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        acc = self.compute_accuracy(logits, target)

        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,
            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
    ) -> int:
        """
        Generate next pitch token during inference, conditioned on a style
        reference and (optionally) anticipated user-injected notes.

        note_tokens must contain 'pitch' and 'button' (discrete). It may also
        contain 'antic_pitch' [B, N], 'antic_mask' [B, N] and 'mode' [B]; if
        absent, pure autoregressive (no-anticipation) mode is used.
        style_context is pre-computed once via encode_style().
        """
        device: torch.device = note_tokens['pitch'].device
        B: int = note_tokens['pitch'].shape[0]
        b: Tensor = self.quantizer.discrete_to_real(note_tokens['button'])

        # Anticipation tensors (default to no-anticipation when absent)
        T_dec: int = note_tokens['pitch'].shape[1] - 1
        if 'antic_pitch' in note_tokens:
            antic_pitch: Tensor = note_tokens['antic_pitch'][:, :-1]
            antic_mask: Tensor  = note_tokens['antic_mask'][:, :-1]
            mode: Tensor        = note_tokens['mode']
        else:
            antic_pitch = torch.zeros(B, T_dec, dtype=torch.long, device=device)
            antic_mask  = torch.zeros(B, T_dec, device=device)
            mode        = torch.zeros(B, dtype=torch.long, device=device)

        decoder_context: Dict[str, Tensor] = {
            'pitch':       note_tokens['pitch'][:, :-1],
            'button':      b[:, 1:],
            'antic_pitch': antic_pitch,
            'antic_mask':  antic_mask,
            'mode':        mode,
        }

        logits, _ = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
            return_intermediates=True,
            cache=None,
            seq_start_pos=None,
        )

        logits = logits[:, -1]  # [B, vocab_size]
        probs: Tensor = F.softmax(logits / temperature, dim=-1)
        next_token: Tensor = torch.multinomial(probs, 1)
        return next_token.item()

    @torch.inference_mode()
    def gen_anticipation_bridge_step(
        self,
        context_pitch: Tensor,      # [1, L]  = [history(N), g_1..g_{k-1}]
        context_button: Tensor,     # [1, L]  discrete buttons for those positions
        injected_pitch: int,        # anticipation target (first injected note); < 0 → plain AR
        antic_pos: int,             # index carrying the anticipation signal (= N-1)
        cond_button: int,           # conditioning button for THIS bridge position
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
        antic_strength: float = 2.0, # to increase the strength of the injected pitch notes over future generated notes
    ) -> int:
        """
        Generate ONE bridge pitch for *incremental* gap filling (single
        forward pass), so the per-keypress latency during a button →
        injection transition stays at one inference instead of the
        `delta + 1` passes spent by the batched `gen_anticipation_gap`.

        This reproduces a single iteration of `gen_anticipation_gap`'s
        Phase-1 loop:
          • the anticipation of `injected_pitch` is broadcast at `antic_pos`
            (the last original-context position), exactly as in the batched
            version (causal attention exposes it to every later bridge);
          • `cond_button` replaces the held last-user button so the gap can
            follow the melodic-shape tendency from the last generated note
            toward the first injected note instead of a flat held button.

        The caller maintains the growing context (`[history, g_1..g_{k-1}]`)
        and the interpolated button trajectory, appending the returned pitch
        after each call.  Once `delta` bridges have been produced the caller
        lays out `[history, g_1..g_delta, X_1..X_m]` and recomputes coherent
        buttons with the encoder (see `gen_buttons`).

        Parameters
        ----------
        context_pitch  : LongTensor [1, L]  history + bridges generated so far
        context_button : LongTensor [1, L]  discrete buttons for `context_pitch`
        injected_pitch : int                anticipation target (< 0 disables it)
        antic_pos      : int                position of the anticipation signal
        cond_button    : int                discrete button for the new bridge
        style_context  : Tensor             pre-computed via encode_style()
        style_context_mask : optional mask for style_context
        temperature    : float              sampling temperature
        antic_strength : float              side-channel scale for injected pitch (>1.0 boosts)

        Returns
        -------
        next_pitch : int   the generated bridge pitch (unplayed)
        """
        device: torch.device = context_pitch.device

        # Extend by one placeholder position + its conditioning button.
        cur_pitch: Tensor = torch.cat(
            [context_pitch, torch.zeros(1, 1, dtype=torch.long, device=device)], dim=1
        )
        cur_button: Tensor = torch.cat(
            [
                context_button,
                torch.full((1, 1), cond_button, dtype=torch.long, device=device),
            ],
            dim=1,
        )

        L: int = cur_pitch.shape[1]

        # Build anticipation tensors (same length as cur_pitch).
        antic_pitch_t: Tensor = torch.zeros(1, L, dtype=torch.long, device=device)
        antic_mask_t: Tensor = torch.zeros(1, L, device=device)
        if injected_pitch >= 0:
            antic_pitch_t[0, antic_pos] = injected_pitch
            antic_mask_t[0, antic_pos] = antic_strength
        mode_t: Tensor = torch.ones(1, dtype=torch.long, device=device)

        gen_tokens: Dict[str, Tensor] = {
            'pitch':       cur_pitch,
            'button':      cur_button,
            'antic_pitch': antic_pitch_t,
            'antic_mask':  antic_mask_t,
            'mode':        mode_t,
        }

        next_p: int = self.gen_pitch_token(
            gen_tokens,
            style_context=style_context,
            style_context_mask=style_context_mask,
            temperature=temperature,
        )
        return next_p

class AE_antic_style_joker(AE_style):
    """
    Merge of AE_antic and AE_style.

    Combines style cross-attention conditioning (bidirectional StyleEncoder,
    from AE_style) with Anticipatory-Music-Transformer-style anticipation for
    user-injected MIDI notes (from AE_antic).

    The decoder cross-attends to a style reference AND receives an
    anticipated-pitch signal `delta` positions before each designated control,
    so the model learns to steer toward upcoming injected notes while matching
    the style reference.

    See AE_antic for the anticipation-augmentation
    strategy details and AE_style for the style-conditioning details.
    
    with a joker button that teaches the decoder to predict without guidance.
    """

    JOKER_REAL_VALUE: float = 2.0  # Outside the normal [-1, 1] button range
    MIN_DELTA: int = 4

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,   # Decoder_no_dtime_antic_style
        style_encoder: nn.Module,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(encoder, decoder, style_encoder, cfg)
        self.delta: int = int(self.cfg.get('anticipation_delta', 4))
        assert self.delta >= self.MIN_DELTA, (
            f"anticipation_delta must be >= {self.MIN_DELTA}, got {self.delta}"
        )
        self.control_rate: float = float(self.cfg.get('anticipation_rate', 0.15))
        # Per-strategy probabilities (must sum to 1.0)
        self.ar_prob: float = float(self.cfg.get('ar_prob', 0.5))
        self.random_prob: float = float(self.cfg.get('random_prob', 0.25))
        # span_prob is implicit: 1.0 - ar_prob - random_prob
        # Span anticipation parameters
        self.min_span: int = int(self.cfg.get('anticipation_min_span', 5))
        self.max_span: int = int(self.cfg.get('anticipation_max_span', 20))

        self.joker_ratio: float = float(self.cfg.get('joker_ratio', 0.15))
        self.joker_button_idx: int = int(self.cfg['num_buttons'])

    # ------------------------------------------------------------------ #
    #  Training augmentation (identical to                                 #
    #  AE_antic._build_anticipation)         #
    # ------------------------------------------------------------------ #

    def _make_joker_mask(
        self,
        B: int,
        T: int,
        device: torch.device,
        melody_eligible: Optional[Tensor] = None,
    ) -> Tensor:
        """Create a boolean mask with consecutive blocks of joker positions
        covering approximately self.joker_ratio of the sequence length
        (among eligible timesteps, if `melody_eligible` is given).
        Uses smoothed random noise + quantile thresholding to produce
        natural contiguous blocks (fully tensorized, no loops)."""
        noise = torch.rand(B, T, device=device)
        kernel_size: int = max(3, T // 20)
        kernel = torch.ones(1, 1, kernel_size, device=device) / kernel_size
        pad_left: int = kernel_size // 2
        pad_right: int = kernel_size - 1 - pad_left
        noise_padded = F.pad(noise.unsqueeze(1), (pad_left, pad_right), mode='reflect')
        smoothed = F.conv1d(noise_padded, kernel).squeeze(1).float()  # (B, T)
        if melody_eligible is not None:
            # Bias the quantile so ~joker_ratio of *melody* steps can become joker
            # (ineligible timesteps are forced low before thresholding)
            ineligible: Tensor = ~melody_eligible
            neg_fill: float = -1.0e9
            smoothed_for_q: Tensor = torch.where(
                ineligible, torch.full_like(smoothed, neg_fill, dtype=smoothed.dtype, device=smoothed.device), smoothed
            )
            threshold = torch.quantile(
                smoothed_for_q, 1.0 - self.joker_ratio, dim=1, keepdim=True
            )
            mask = (smoothed >= threshold) & melody_eligible
        else:
            threshold = torch.quantile(smoothed, 1.0 - self.joker_ratio, dim=1, keepdim=True)
            mask = smoothed >= threshold
        return mask

    def _buttons_discrete_to_real(self, button_discrete: Tensor) -> Tensor:
        """Convert discrete button indices to real values, mapping joker
        button (index = num_buttons) to JOKER_REAL_VALUE."""
        joker_mask = (button_discrete == self.joker_button_idx)
        safe_buttons = torch.where(joker_mask, torch.zeros_like(button_discrete), button_discrete)
        b = self.quantizer.discrete_to_real(safe_buttons)
        b = torch.where(joker_mask, torch.full_like(b, self.JOKER_REAL_VALUE), b)
        return b

    def _build_anticipation(
        self,
        target: Tensor,     # [B, T]  target pitches
        B: int,
        T: int,
        device: torch.device,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Build anticipation tensors for one training batch (pure tensor ops).

        Three augmentation strategies are selected per batch element:
          0 – No anticipation  (pure AR, probability = ar_prob)
          1 – Random controls  (each position independently, probability = random_prob)
          2 – Span controls    (contiguous phrase, probability = 1 − ar_prob − random_prob)

        For each control at target index j (j >= delta) the anticipated
        pitch is placed at decoder index j − delta so the model sees it
        delta steps before the control position.

        Returns
        -------
        antic_pitch      : LongTensor  [B, T]  anticipated pitch values (0 where inactive)
        antic_mask_tensor: FloatTensor  [B, T]  1.0 at positions carrying an anticipation signal
        mode             : LongTensor  [B]      0 = autoregressive, 1 = anticipation
        """
        roll: Tensor = torch.rand(B, device=device)
        # strategy: 0 = AR, 1 = random, 2 = span
        strategy: Tensor = torch.where(
            roll < self.ar_prob,
            torch.zeros(B, dtype=torch.long, device=device),
            torch.where(
                roll < self.ar_prob + self.random_prob,
                torch.ones(B, dtype=torch.long, device=device),
                2 * torch.ones(B, dtype=torch.long, device=device),
            )
        )                                                                      # [B]
        mode: Tensor = (strategy > 0).long()                                   # [B]

        control_mask: Tensor = torch.zeros(B, T, dtype=torch.bool, device=device)

        # ── Strategy 1: random controls ──
        random_ctrl: Tensor = (torch.rand(B, T, device=device) < self.control_rate)
        is_random: Tensor = (strategy == 1).unsqueeze(1)                       # [B, 1]
        control_mask = control_mask | (random_ctrl & is_random)

        # ── Strategy 2: span controls (one contiguous span per element) ──
        safe_hi: int = max(T - self.min_span, self.delta + 1)
        span_start: Tensor = torch.randint(
            self.delta, safe_hi, (B,), device=device
        )                                                                      # [B]
        span_len: Tensor = torch.randint(
            self.min_span, self.max_span + 1, (B,), device=device
        )                                                                      # [B]
        positions: Tensor = torch.arange(T, device=device).unsqueeze(0)        # [1, T]
        span_ctrl: Tensor = (
            (positions >= span_start.unsqueeze(1)) &
            (positions < (span_start + span_len).unsqueeze(1))
        )                                                                      # [B, T]
        is_span: Tensor = (strategy == 2).unsqueeze(1)                         # [B, 1]
        control_mask = control_mask | (span_ctrl & is_span)

        # ── Common: positions < delta can't be anticipated ──
        control_mask[:, :self.delta] = False

        # ── Build antic_pitch / antic_mask from control_mask ──
        antic_pitch: Tensor = torch.zeros(B, T, dtype=torch.long, device=device)
        antic_mask_tensor: Tensor = torch.zeros(B, T, device=device)

        if self.delta < T:
            antic_len: int = T - self.delta
            # Controls at target positions [delta, T) → antic at positions [0, T−delta)
            ctrl_slice: Tensor = control_mask[:, self.delta:]      # [B, antic_len]
            pitch_slice: Tensor = target[:, self.delta:]           # [B, antic_len]

            antic_pitch[:, :antic_len] = torch.where(
                ctrl_slice, pitch_slice, torch.zeros_like(pitch_slice)
            )
            antic_mask_tensor[:, :antic_len] = ctrl_slice.float()

        return antic_pitch, antic_mask_tensor, mode

    # ------------------------------------------------------------------ #
    #  Training forward (AE_style.forward + anticipation channels)        #
    # ------------------------------------------------------------------ #

    def forward(self, note_tokens: Dict[str, Tensor]):
        """
        Training forward pass.

        note_tokens must contain:
            - 'pitch': LongTensor[B, T+1]
            - 'style_pitch': LongTensor[B, S]
            - 'style_mask': BoolTensor[B, S]
        """
        B: int = note_tokens['pitch'].shape[0]
        T: int = note_tokens['pitch'].shape[1] - 1
        device: torch.device = note_tokens['pitch'].device

        # --- Style encoder (run once, bidirectional) ---
        style_context = self.style_encoder(
            note_tokens['style_pitch'],
            mask=note_tokens.get('style_mask', None),
        )  # [B, S, dim]
        style_context_mask = note_tokens.get('style_mask', None)

        # --- Button encoder ---
        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],
        }
        e = self.encoder(encoder_context)
        b = self.quantizer(e)

        # During training, replace ~joker_ratio of buttons with joker value
        # in consecutive blocks to teach the decoder to predict without guidance.
        # When `channel` is in note_tokens, only steps aligned with
        # MELODY_CHANNEL (same indexing as `pitch[:, 1:]` for encoder) get joker.
        if self.training:
            melody_eligible: Optional[Tensor] = None
            ch: Optional[Tensor] = note_tokens.get('channel')
            if ch is not None:
                # Same length as b: one label per "current" note in encoder view (aligned with `pitch[:, 1:]`)
                melody_eligible = (ch[:, 1:] == MELODY_CHANNEL)
                T_b: int = b.shape[1]
                if melody_eligible.shape[1] < T_b:
                    pad_w: int = T_b - int(melody_eligible.shape[1])
                    melody_eligible = F.pad(melody_eligible, (0, pad_w), value=False)
                elif melody_eligible.shape[1] > T_b:
                    melody_eligible = melody_eligible[:, :T_b]
                melody_eligible = melody_eligible.to(device=b.device, dtype=torch.bool)
            joker_mask = self._make_joker_mask(
                b.shape[0], b.shape[1], b.device, melody_eligible
            )
            b = torch.where(joker_mask, torch.full_like(b, self.JOKER_REAL_VALUE), b)

        # --- Anticipation augmentation ---
        target = note_tokens['pitch'][:, 1:]  # [B, T]
        antic_pitch, antic_mask_tensor, mode = self._build_anticipation(
            target, B, T, device
        )

        # --- Decoder with style cross-attention + anticipation ---
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],
            'button': b[:, :],
            'antic_pitch': antic_pitch,
            'antic_mask': antic_mask_tensor,
            'mode': mode,
        }

        logits = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
        )

        # --- Losses (same as AE_style) ---
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        loss_contour_perc = 0
        if self.cfg.get('loss_contour_perc', 0) > 0:
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'], e
            ).mean()

        loss_margin = 0
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = margin_loss(e)

        loss_multi_step_perc = 0
        if self.cfg.get('loss_multi_step_perc', 0) > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg.get('loss_interval_perc', 0) > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg.get('loss_shape_perc', 0) > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            ).mean()

        loss_deviate = 0
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_deviate = deviate_loss(note_tokens['pitch'], e)

        loss_button_held = 0
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:, 1:], e,
                self.cfg.get('num_buttons', 12)
            )

        loss_norm_pos = 0
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:, 1:], e,
                num_buttons=self.cfg.get('num_buttons', 12),
                window_size=5,
            )

        loss_pitch_button = 0
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            )

        loss_button_concentration = 0
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_button_concentration = button_concentration_loss(
                e, note_tokens, self.cfg.get('num_buttons', 12)
            )

        loss_window_corr = 0
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:, 1:], e
            )

        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'], e, self.cfg.get('num_buttons', 12)
            )

        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'], e
            )

        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = companded_warp_loss(
                note_tokens['pitch'], e
            )

        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'], e
            )

        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'], e
            )

        # --- Combine losses ---
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg.get('loss_recons', 1.0)

        loss_contour = 0
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg.get('loss_contour_perc', 0) * loss_contour_perc +
                self.cfg.get('loss_multi_step_perc', 0) * loss_multi_step_perc +
                self.cfg.get('loss_interval_perc', 0) * loss_interval_perc +
                self.cfg.get('loss_shape_perc', 0) * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg.get('loss_margin', 0) > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        acc = self.compute_accuracy(logits, target)

        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,
            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
    ) -> int:
        """
        Generate next pitch token during inference, conditioned on a style
        reference and (optionally) anticipated user-injected notes.

        note_tokens must contain 'pitch' and 'button' (discrete). It may also
        contain 'antic_pitch' [B, N], 'antic_mask' [B, N] and 'mode' [B]; if
        absent, pure autoregressive (no-anticipation) mode is used.
        style_context is pre-computed once via encode_style().
        """
        device: torch.device = note_tokens['pitch'].device
        B: int = note_tokens['pitch'].shape[0]
        b: Tensor = self._buttons_discrete_to_real(note_tokens['button'])

        # Anticipation tensors (default to no-anticipation when absent)
        T_dec: int = note_tokens['pitch'].shape[1] - 1
        if 'antic_pitch' in note_tokens:
            antic_pitch: Tensor = note_tokens['antic_pitch'][:, :-1]
            antic_mask: Tensor  = note_tokens['antic_mask'][:, :-1]
            mode: Tensor        = note_tokens['mode']
        else:
            antic_pitch = torch.zeros(B, T_dec, dtype=torch.long, device=device)
            antic_mask  = torch.zeros(B, T_dec, device=device)
            mode        = torch.zeros(B, dtype=torch.long, device=device)

        decoder_context: Dict[str, Tensor] = {
            'pitch':       note_tokens['pitch'][:, :-1],
            'button':      b[:, 1:],
            'antic_pitch': antic_pitch,
            'antic_mask':  antic_mask,
            'mode':        mode,
        }

        logits, _ = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
            return_intermediates=True,
            cache=None,
            seq_start_pos=None,
        )

        logits = logits[:, -1]  # [B, vocab_size]
        probs: Tensor = F.softmax(logits / temperature, dim=-1)
        next_token: Tensor = torch.multinomial(probs, 1)
        return next_token.item()

    @torch.inference_mode()
    def gen_anticipation_bridge_step(
        self,
        context_pitch: Tensor,      # [1, L]  = [history(N), g_1..g_{k-1}]
        context_button: Tensor,     # [1, L]  discrete buttons for those positions
        injected_pitch: int,        # anticipation target (first injected note); < 0 → plain AR
        antic_pos: int,             # index carrying the anticipation signal (= N-1)
        cond_button: int,           # conditioning button for THIS bridge position
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
        antic_strength: float = 2.0,
    ) -> int:
        """
        Generate ONE bridge pitch for *incremental* gap filling (single
        forward pass), so the per-keypress latency during a button →
        injection transition stays at one inference instead of the
        `delta + 1` passes spent by the batched `gen_anticipation_gap`.

        This reproduces a single iteration of `gen_anticipation_gap`'s
        Phase-1 loop:
          • the anticipation of `injected_pitch` is broadcast at `antic_pos`
            (the last original-context position), exactly as in the batched
            version (causal attention exposes it to every later bridge);
          • `cond_button` replaces the held last-user button so the gap can
            follow the melodic-shape tendency from the last generated note
            toward the first injected note instead of a flat held button.

        The caller maintains the growing context (`[history, g_1..g_{k-1}]`)
        and the interpolated button trajectory, appending the returned pitch
        after each call.  Once `delta` bridges have been produced the caller
        lays out `[history, g_1..g_delta, X_1..X_m]` and recomputes coherent
        buttons with the encoder (see `gen_buttons`).

        Parameters
        ----------
        context_pitch  : LongTensor [1, L]  history + bridges generated so far
        context_button : LongTensor [1, L]  discrete buttons for `context_pitch`
        injected_pitch : int                anticipation target (< 0 disables it)
        antic_pos      : int                position of the anticipation signal
        cond_button    : int                discrete button for the new bridge
        style_context  : Tensor             pre-computed via encode_style()
        style_context_mask : optional mask for style_context
        temperature    : float              sampling temperature
        antic_strength : float              side-channel scale for injected pitch (>1.0 boosts)

        Returns
        -------
        next_pitch : int   the generated bridge pitch (unplayed)
        """
        device: torch.device = context_pitch.device

        # Extend by one placeholder position + its conditioning button.
        cur_pitch: Tensor = torch.cat(
            [context_pitch, torch.zeros(1, 1, dtype=torch.long, device=device)], dim=1
        )
        cur_button: Tensor = torch.cat(
            [
                context_button,
                torch.full((1, 1), cond_button, dtype=torch.long, device=device),
            ],
            dim=1,
        )

        L: int = cur_pitch.shape[1]

        # Build anticipation tensors (same length as cur_pitch).
        antic_pitch_t: Tensor = torch.zeros(1, L, dtype=torch.long, device=device)
        antic_mask_t: Tensor = torch.zeros(1, L, device=device)
        if injected_pitch >= 0:
            antic_pitch_t[0, antic_pos] = injected_pitch
            antic_mask_t[0, antic_pos] = antic_strength
        mode_t: Tensor = torch.ones(1, dtype=torch.long, device=device)

        gen_tokens: Dict[str, Tensor] = {
            'pitch':       cur_pitch,
            'button':      cur_button,
            'antic_pitch': antic_pitch_t,
            'antic_mask':  antic_mask_t,
            'mode':        mode_t,
        }

        next_p: int = self.gen_pitch_token(
            gen_tokens,
            style_context=style_context,
            style_context_mask=style_context_mask,
            temperature=temperature,
        )
        return next_p



class AE_style_joker(Module):
    """
    AutoregressiveAutoencoder_no_dtime + style cross-attention conditioning.
    No harmony processing. The decoder cross-attends to a style reference
    encoded once by a bidirectional StyleEncoder.
    with a joker button that teaches the decoder to predict without guidance.
    """
    JOKER_REAL_VALUE: float = 2.0  # Outside the normal [-1, 1] button range

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        style_encoder: nn.Module,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.ignore_index = PAD_IDX
        self.cfg = cfg if cfg is not None else {}
        self.encoder = encoder
        self.quantizer = IntegerQuantizer(self.cfg.get('num_buttons', 12))
        self.decoder = decoder
        self.style_encoder = style_encoder
        self.max_seq_len = decoder.max_seq_len
        self.joker_ratio: float = float(self.cfg.get('joker_ratio', 0.15))
        self.joker_button_idx: int = int(self.cfg['num_buttons'])

    def _make_joker_mask(
        self,
        B: int,
        T: int,
        device: torch.device,
        melody_eligible: Optional[Tensor] = None,
    ) -> Tensor:
        """Create a boolean mask with consecutive blocks of joker positions
        covering approximately self.joker_ratio of the sequence length
        (among eligible timesteps, if `melody_eligible` is given).
        Uses smoothed random noise + quantile thresholding to produce
        natural contiguous blocks (fully tensorized, no loops)."""
        noise = torch.rand(B, T, device=device)
        kernel_size: int = max(3, T // 20)
        kernel = torch.ones(1, 1, kernel_size, device=device) / kernel_size
        pad_left: int = kernel_size // 2
        pad_right: int = kernel_size - 1 - pad_left
        noise_padded = F.pad(noise.unsqueeze(1), (pad_left, pad_right), mode='reflect')
        smoothed = F.conv1d(noise_padded, kernel).squeeze(1).float()  # (B, T)
        if melody_eligible is not None:
            # Bias the quantile so ~joker_ratio of *melody* steps can become joker
            # (ineligible timesteps are forced low before thresholding)
            ineligible: Tensor = ~melody_eligible
            neg_fill: float = -1.0e9
            smoothed_for_q: Tensor = torch.where(
                ineligible, torch.full_like(smoothed, neg_fill, dtype=smoothed.dtype, device=smoothed.device), smoothed
            )
            threshold = torch.quantile(
                smoothed_for_q, 1.0 - self.joker_ratio, dim=1, keepdim=True
            )
            mask = (smoothed >= threshold) & melody_eligible
        else:
            threshold = torch.quantile(smoothed, 1.0 - self.joker_ratio, dim=1, keepdim=True)
            mask = smoothed >= threshold
        return mask

    def _buttons_discrete_to_real(self, button_discrete: Tensor) -> Tensor:
        """Convert discrete button indices to real values, mapping joker
        button (index = num_buttons) to JOKER_REAL_VALUE."""
        joker_mask = (button_discrete == self.joker_button_idx)
        safe_buttons = torch.where(joker_mask, torch.zeros_like(button_discrete), button_discrete)
        b = self.quantizer.discrete_to_real(safe_buttons)
        b = torch.where(joker_mask, torch.full_like(b, self.JOKER_REAL_VALUE), b)
        return b

    # ------------------------------------------------------------------ #
    #  Training                                                            #
    # ------------------------------------------------------------------ #

    def forward(self, note_tokens: Dict[str, Tensor]):
        """
        Training forward pass.

        note_tokens must contain:
            - 'pitch': LongTensor[B, T+1]
            - 'style_pitch': LongTensor[B, S]
            - 'style_mask': BoolTensor[B, S]
        """
        # --- Style encoder (run once, bidirectional) ---
        style_context = self.style_encoder(
            note_tokens['style_pitch'],
            mask=note_tokens.get('style_mask', None),
        )  # [B, S, dim]
        style_context_mask = note_tokens.get('style_mask', None)

        # --- Button encoder ---
        encoder_context = {
            'pitch': note_tokens['pitch'][:, 1:],
        }
        e = self.encoder(encoder_context)
        b = self.quantizer(e)

        # During training, replace ~joker_ratio of buttons with joker value
        # in consecutive blocks to teach the decoder to predict without guidance.
        # When `channel` is in note_tokens, only steps aligned with
        # MELODY_CHANNEL (same indexing as `pitch[:, 1:]` for encoder) get joker.
        if self.training:
            melody_eligible: Optional[Tensor] = None
            ch: Optional[Tensor] = note_tokens.get('channel')
            if ch is not None:
                # Same length as b: one label per "current" note in encoder view (aligned with `pitch[:, 1:]`)
                melody_eligible = (ch[:, 1:] == MELODY_CHANNEL)
                T_b: int = b.shape[1]
                if melody_eligible.shape[1] < T_b:
                    pad_w: int = T_b - int(melody_eligible.shape[1])
                    melody_eligible = F.pad(melody_eligible, (0, pad_w), value=False)
                elif melody_eligible.shape[1] > T_b:
                    melody_eligible = melody_eligible[:, :T_b]
                melody_eligible = melody_eligible.to(device=b.device, dtype=torch.bool)
            joker_mask = self._make_joker_mask(
                b.shape[0], b.shape[1], b.device, melody_eligible
            )
            b = torch.where(joker_mask, torch.full_like(b, self.JOKER_REAL_VALUE), b)

        # --- Decoder with style cross-attention ---
        decoder_context = {
            'pitch': note_tokens['pitch'][:, :-1],
            'button': b[:, :],
        }

        logits = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
        )

        target = note_tokens['pitch'][:, 1:]

        # --- Losses (same as AutoregressiveAutoencoder_no_dtime) ---
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index
        )

        loss_contour_perc = 0
        if self.cfg.get('loss_contour_perc', 0) > 0:
            loss_contour_perc = simple_contour_loss(
                note_tokens['pitch'], e
            ).mean()

        loss_margin = 0
        if self.cfg.get('loss_margin', 0) > 0:
            loss_margin = margin_loss(e)

        loss_multi_step_perc = 0
        if self.cfg.get('loss_multi_step_perc', 0) > 0:
            loss_multi_step_perc = multi_step_contour_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_interval_perc = 0
        if self.cfg.get('loss_interval_perc', 0) > 0:
            loss_interval_perc = interval_preservation_loss(
                note_tokens['pitch'][:, 1:], e, max_steps=5
            ).mean()

        loss_shape_perc = 0
        if self.cfg.get('loss_shape_perc', 0) > 0:
            loss_shape_perc = melodic_shape_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            ).mean()

        loss_deviate = 0
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_deviate = deviate_loss(note_tokens['pitch'], e)

        loss_button_held = 0
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_button_held = button_held_loss(
                note_tokens['pitch'][:, 1:], e,
                self.cfg.get('num_buttons', 12)
            )

        loss_norm_pos = 0
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_norm_pos = normalized_position_loss(
                note_tokens['pitch'][:, 1:], e,
                num_buttons=self.cfg.get('num_buttons', 12),
                window_size=5,
            )

        loss_pitch_button = 0
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_pitch_button = pitch_button_correlation_loss(
                note_tokens['pitch'][:, 1:], e, window_size=5
            )

        loss_button_concentration = 0
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_button_concentration = button_concentration_loss(
                e, note_tokens, self.cfg.get('num_buttons', 12)
            )

        loss_window_corr = 0
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_window_corr = windowed_correlation_loss(
                note_tokens['pitch'][:, 1:], e
            )

        loss_saturated_contour = 0
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_saturated_contour = saturated_contour_loss(
                note_tokens['pitch'], e, self.cfg.get('num_buttons', 12)
            )

        loss_pitch_extreme_anchoring = 0
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_pitch_extreme_anchoring = pitch_extreme_anchoring_loss(
                note_tokens['pitch'], e
            )

        loss_nonlinear_compression = 0
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_nonlinear_compression = companded_warp_loss(
                note_tokens['pitch'], e
            )

        loss_latent_velocity = 0
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_latent_velocity = latent_velocity_loss(
                note_tokens['pitch'], e
            )

        loss_drift = 0
        if self.cfg.get('loss_drift', 0) > 0:
            loss_drift = drift_regularization_loss(
                note_tokens['pitch'], e
            )

        # --- Combine losses ---
        loss_total = torch.zeros_like(loss_recons)
        loss_total += loss_recons * self.cfg.get('loss_recons', 1.0)

        loss_contour = 0
        if self.cfg.get('loss_contour', 0) > 0:
            loss_contour = self.cfg['loss_contour'] * (
                self.cfg.get('loss_contour_perc', 0) * loss_contour_perc +
                self.cfg.get('loss_multi_step_perc', 0) * loss_multi_step_perc +
                self.cfg.get('loss_interval_perc', 0) * loss_interval_perc +
                self.cfg.get('loss_shape_perc', 0) * loss_shape_perc
            )
            loss_total += loss_contour

        if self.cfg.get('loss_margin', 0) > 0:
            loss_total += self.cfg['loss_margin'] * loss_margin
        if self.cfg.get('loss_deviate', 0) > 0:
            loss_total += self.cfg['loss_deviate'] * loss_deviate
        if self.cfg.get('loss_button_held', 0) > 0:
            loss_total += self.cfg['loss_button_held'] * loss_button_held
        if self.cfg.get('loss_norm_pos', 0) > 0:
            loss_total += self.cfg['loss_norm_pos'] * loss_norm_pos
        if self.cfg.get('loss_pitch_button', 0) > 0:
            loss_total += self.cfg['loss_pitch_button'] * loss_pitch_button
        if self.cfg.get('loss_button_concentration', 0) > 0:
            loss_total += self.cfg['loss_button_concentration'] * loss_button_concentration
        if self.cfg.get('loss_window_corr', 0) > 0:
            loss_total += self.cfg['loss_window_corr'] * loss_window_corr
        if self.cfg.get('loss_saturated_contour', 0) > 0:
            loss_total += self.cfg['loss_saturated_contour'] * loss_saturated_contour
        if self.cfg.get('loss_pitch_extreme_anchoring', 0) > 0:
            loss_total += self.cfg['loss_pitch_extreme_anchoring'] * loss_pitch_extreme_anchoring
        if self.cfg.get('loss_nonlinear_compression', 0) > 0:
            loss_total += self.cfg['loss_nonlinear_compression'] * loss_nonlinear_compression
        if self.cfg.get('loss_latent_velocity', 0) > 0:
            loss_total += self.cfg['loss_latent_velocity'] * loss_latent_velocity
        if self.cfg.get('loss_drift', 0) > 0:
            loss_total += self.cfg['loss_drift'] * loss_drift

        acc = self.compute_accuracy(logits, target)

        loss = {
            'loss_total': loss_total,
            'loss_recons': loss_recons,
            'loss_margin': loss_margin,
            'loss_deviate': loss_deviate,
            'loss_button_held': loss_button_held,
            'loss_norm_pos': loss_norm_pos,
            'loss_pitch_button': loss_pitch_button,
            'loss_button_concentration': loss_button_concentration,
            'loss_window_corr': loss_window_corr,
            'loss_saturated_contour': loss_saturated_contour,
            'loss_pitch_extreme_anchoring': loss_pitch_extreme_anchoring,
            'loss_nonlinear_compression': loss_nonlinear_compression,
            'loss_latent_velocity': loss_latent_velocity,
            'loss_drift': loss_drift,
            'loss_contour': loss_contour,
            'loss_contour_perc': loss_contour_perc,
            'loss_multi_step_perc': loss_multi_step_perc,
            'loss_interval_perc': loss_interval_perc,
            'loss_shape_perc': loss_shape_perc,
        }
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def encode_style(self, style_pitch: Tensor, style_mask: Optional[Tensor] = None) -> Tensor:
        """Pre-compute style context once before generation loop."""
        return self.style_encoder(style_pitch, mask=style_mask)

    @torch.inference_mode()
    def real_to_discrete(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        return self.quantizer.real_to_discrete(x, eps)

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
    ) -> Tuple[int, LayerIntermediates]:
        """
        Generate next pitch token during inference with KV cache support.

        Args:
            note_tokens: Dict with 'pitch' [B=1, T] and 'button' [B=1, T] (discrete)
            style_context: [B=1, S, dim] — pre-computed via encode_style()
            style_context_mask: [B=1, S]
            temperature: sampling temperature
            cache: KV cache from the previous step (None on first call)
        Returns:
            (next_token, updated_cache) — pass cache back on the next call
        """
        b = self._buttons_discrete_to_real(note_tokens['button'])

        if cache is not None:
            # Cached: only embed + attend the new position
            decoder_context: Dict[str, Tensor] = {
                'pitch': note_tokens['pitch'][:, -2:-1],
                'button': b[:, -1:],
            }
        else:
            # First call: full sequence
            decoder_context = {
                'pitch': note_tokens['pitch'][:, :-1],
                'button': b[:, 1:],
            }

        logits, intermediates = self.decoder(
            decoder_context,
            style_context=style_context,
            style_context_mask=style_context_mask,
            return_intermediates=True,
            cache=cache,
            seq_start_pos=None,
        )

        logits = logits[:, -1]
        probs: Tensor = F.softmax(logits / temperature, dim=-1)
        next_token: Tensor = torch.multinomial(probs, 1)
        return next_token.item(), intermediates

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        e = self.encoder(note_tokens)
        b = self.real_to_discrete(e)
        return b

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1)
        out = out.flatten()
        labels = labels.flatten()

        mask = (labels != self.ignore_index)
        out = out[mask]
        labels = labels[mask]

        num_right = (out == labels).sum().float()
        acc = num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)
        return acc



class AE_buttons_p_residual(Module):
    """
    Chord-conditioned residual adapter on top of a frozen base autoencoder.

    The base model (AutoregressiveAutoencoder_no_dtime) is fully frozen and produces
    hidden states h_t from pitch + buttons.  A small MLP adapter takes (h_t, z_t)
    where z_t is a chord embedding from a 12-dim pitch-class multi-hot, and produces
    a residual correction to the hidden state:

        z_t        = pcs_proj(chord_pcs_t) [+ bass_emb(bass_t)]
        delta_h    = adapter_mlp(cat[h_t, z_t])
        h_cond     = h_t + lambda_scale * delta_h
        logits     = to_logits(h_cond)

    When chord_pcs is all-zero (no active chord), z_t ≈ 0 and the adapter learns to
    produce near-zero correction, preserving the base model output.  Only the chord
    encoder + adapter parameters are trained; the base model is never updated.
    """

    def __init__(
        self,
        base_model: Module,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else {}
        self.ignore_index = PAD_IDX

        # ---- frozen base model ----
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad = False
        self.base_model.eval()

        self.max_seq_len = base_model.max_seq_len
        base_dim: int = base_model.decoder.emb_dim

        # ---- chord encoder ----
        chord_dim: int = self.cfg.get('chord_emb_dim', 64)
        self.use_bass: bool = self.cfg.get('use_bass', True)

        self.pcs_proj = nn.Linear(12, chord_dim)
        if self.use_bass:
            self.bass_emb = nn.Embedding(12, chord_dim)

        # ---- residual adapter MLP (hidden-state path) ----
        adapter_hidden: int = self.cfg.get('adapter_hidden', 256)
        self.adapter = nn.Sequential(
            nn.Linear(base_dim + chord_dim, adapter_hidden),
            nn.GELU(),
            nn.LayerNorm(adapter_hidden),
            nn.Linear(adapter_hidden, adapter_hidden),
            nn.GELU(),
            nn.Linear(adapter_hidden, base_dim),
        )
        self.lambda_scale: float = self.cfg.get('adapter_lambda', 1.0)
        self.chord_dropout: float = self.cfg.get('chord_dropout', 0.3)

        # Zero-init last adapter layer so model starts as identity
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

        # ---- direct chord → logit bias (top-layer injection) ----
        # Gives the chord a direct, unmediated path to influence predictions
        self.logit_bias_scale: float = self.cfg.get('logit_bias_scale', 1.0)
        self.chord_logit_head = nn.Sequential(
            nn.Linear(chord_dim, chord_dim),
            nn.GELU(),
            nn.Linear(chord_dim, VOCAB_SIZE_PITCH),
        )
        nn.init.zeros_(self.chord_logit_head[-1].weight)
        nn.init.zeros_(self.chord_logit_head[-1].bias)

    # -------------------------------------------------------------- #
    #  Base model helpers                                              #
    # -------------------------------------------------------------- #

    def _run_base_decoder_hidden(
        self,
        pitch: Tensor,
        button: Tensor,
    ) -> Tensor:
        """Run the frozen base decoder and return hidden state h_t (detached).
        Shape: [B, T, base_dim]."""
        dec = self.base_model.decoder
        p = dec.pitch_emb(pitch)
        b = button.float().unsqueeze(-1)
        x = dec.input_proj(torch.cat([p, b], dim=-1))
        x = dec.emb_dropout(x)
        x, _ = dec.attn_layers(x, return_hiddens=True)
        return x.detach()

    # -------------------------------------------------------------- #
    #  Chord encoder + adapter                                         #
    # -------------------------------------------------------------- #

    def _encode_chord(
        self,
        chord_pcs: Tensor,
        bass_pc: Tensor,
    ) -> Tensor:
        """Encode chord inputs into a chord embedding z.

        Args:
            chord_pcs:   [B, T, 12] float — pitch-class multi-hot
            bass_pc:     [B, T] long      — bass pitch class (0-11)

        Returns:
            z:           [B, T, chord_dim]
        """
        z = self.pcs_proj(chord_pcs)                                  # [B, T, chord_dim]
        if self.use_bass:
            z = z + self.bass_emb(bass_pc)                            # [B, T, chord_dim]
        return z

    def _chord_residual(
        self,
        z: Tensor,
        base_hidden: Tensor,
    ) -> Tensor:
        """Compute the residual correction delta_h from the chord adapter.

        Args:
            z:           [B, T, chord_dim] — chord embedding
            base_hidden: [B, T, dim]      — detached hidden state

        Returns:
            h_cond:      [B, T, dim]      — conditioned hidden state
        """
        adapter_in = torch.cat([base_hidden, z], dim=-1)              # [B, T, dim+chord_dim]
        delta_h = self.adapter(adapter_in)                            # [B, T, dim]
        h_cond = base_hidden + self.lambda_scale * delta_h            # [B, T, dim]
        return h_cond

    # -------------------------------------------------------------- #
    #  Training forward                                                #
    # -------------------------------------------------------------- #

    def forward(
        self,
        note_tokens: Dict[str, Tensor],
    ) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Training forward pass.

        note_tokens keys:
            - 'pitch':     LongTensor  [B, T+1]
            - 'chord_pcs': FloatTensor [B, T+1, 12]  pitch-class multi-hot
            - 'bass_pc':   LongTensor  [B, T+1]      bass pitch class (0-11)
        """
        # ---- encoder: pitch → buttons (frozen) ----
        with torch.no_grad():
            encoder_ctx = {'pitch': note_tokens['pitch'][:, 1:]}
            e = self.base_model.encoder(encoder_ctx)
            b = self.base_model.quantizer(e)

        # ---- chord inputs ----
        chord_pcs = note_tokens['chord_pcs'][:, 1:]                   # [B, T, 12]
        bass_pc = note_tokens['bass_pc'][:, 1:]                       # [B, T]

        # Chord dropout: zero out chord conditioning for random segments
        if self.training and self.chord_dropout > 0:
            B = chord_pcs.shape[0]
            drop_mask = (torch.rand(B, 1, device=chord_pcs.device) < self.chord_dropout)
            chord_pcs = chord_pcs.masked_fill(drop_mask.unsqueeze(-1), 0.0)
            bass_pc = bass_pc.masked_fill(drop_mask, 0)

        # ---- base decoder hidden state (frozen, detached) ----
        pitch_hist = note_tokens['pitch'][:, :-1]
        base_hidden = self._run_base_decoder_hidden(pitch_hist, b)

        # ---- chord encoder (trainable) ----
        z = self._encode_chord(chord_pcs, bass_pc)

        # ---- chord adapter: hidden-state residual (trainable) ----
        h_cond = self._chord_residual(z, base_hidden)

        # ---- logits: base projection + direct chord→logit bias ----
        logits = self.base_model.decoder.to_logits(h_cond)
        logit_bias = self.chord_logit_head(z)                         # [B, T, vocab]
        logits = logits + self.logit_bias_scale * logit_bias

        # ---- loss ----
        target = note_tokens['pitch'][:, 1:]
        loss_recons = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            target,
            ignore_index=self.ignore_index,
        )

        acc = self.compute_accuracy(logits, target)

        loss = {'loss_total': loss_recons, 'loss_recons': loss_recons}
        return loss, acc

    # -------------------------------------------------------------- #
    #  Inference                                                       #
    # -------------------------------------------------------------- #

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        temperature: float = 1.0,
    ) -> int:
        """
        Generate next pitch token.

        note_tokens keys:
            - 'pitch':     [B=1, T+1]
            - 'button':    [B=1, T+1]  discrete button values
            - 'chord_pcs': [B=1, T+1, 12]
            - 'bass_pc':   [B=1, T+1]
        """
        b_real = self.base_model.quantizer.discrete_to_real(note_tokens['button'])

        pitch_hist = note_tokens['pitch'][:, :-1]
        button_hist = b_real[:, 1:]
        chord_pcs = note_tokens['chord_pcs'][:, 1:]
        bass_pc = note_tokens['bass_pc'][:, 1:]

        base_hidden = self._run_base_decoder_hidden(pitch_hist, button_hist)
        z = self._encode_chord(chord_pcs, bass_pc)
        h_cond = self._chord_residual(z, base_hidden)
        logits = self.base_model.decoder.to_logits(h_cond)
        logit_bias = self.chord_logit_head(z)
        logits = logits + self.logit_bias_scale * logit_bias 

        logits_last = logits[:, -1]
        probs = F.softmax(logits_last / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item()

    @torch.inference_mode()
    def real_to_discrete(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        return self.base_model.quantizer.real_to_discrete(x, eps)

    @torch.inference_mode()
    def gen_buttons(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        e = self.base_model.encoder(note_tokens)
        b = self.real_to_discrete(e)
        return b

    def compute_accuracy(self, logits: Tensor, labels: Tensor) -> Tensor:
        out = torch.argmax(logits, dim=-1).flatten()
        labels = labels.flatten()
        mask = (labels != self.ignore_index)
        out = out[mask]
        labels = labels[mask]
        num_right = (out == labels).sum().float()
        return num_right / len(labels) if len(labels) > 0 else torch.tensor(0.0)


#===================================================================================================================
#  STAGE 2: Harmony movement conditioning (hidden chord planner + AdaLN-Zero FiLM)
#
#  Adds a third conditioning channel (harmonic movement) on top of AE_style's
#  button (concat) + style (cross-attention) channels:
#    movement (+ chord factors) -> HarmonyConditioner -> per-layer AdaLN-Zero FiLM
#  FiLM modulates the self-attn / feed-forward branches of the UPPER decoder
#  blocks only, gated by `intensity` so that intensity=0 exactly recovers the base
#  style model (classifier-free guidance / null-harmony safe). A separate causal
#  ChordPlanner predicts chord factors from pitch history + movement so the model
#  can be driven at inference from a movement command alone, and auxiliary heads
#  predict chord factors from the decoder hidden states to force the representation
#  to encode harmony. All modulator/aux projections are zero-initialised so the
#  model is identical to AE_style at start and is resumable from an AE_style_v2
#  checkpoint (strict=False).
#
#  NOTE: movement-compatibility-constrained planner sampling and the soft
#  pitch-class logit bias are deferred to stage 3.
#===================================================================================================================

class HarmonyConditioner(nn.Module):
    """Embed the per-note harmony fields into a single per-timestep conditioning
    vector consumed by HarmonyFiLM."""
    def __init__(self, d_cond: int, dim: int):
        super().__init__()
        self.move_emb = nn.Embedding(NUM_MOVEMENTS, d_cond)
        self.root_emb = nn.Embedding(PC_UNKNOWN + 1, d_cond)      # 0..11 + 12=unknown
        self.quality_emb = nn.Embedding(NUM_QUALITIES, d_cond)
        self.function_emb = nn.Embedding(NUM_FUNCTIONS, d_cond)
        self.key_emb = nn.Embedding(PC_UNKNOWN + 1, d_cond)       # 0..11 + 12=unknown
        self.mode_emb = nn.Embedding(3, d_cond)                   # maj/min/unknown
        self.chroma_proj = nn.Linear(12, d_cond)
        self.scalar_proj = nn.Linear(2, d_cond)                   # transition_phase, intensity
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, d_cond))
        # Rec 3: normalise the conditioning vector so a non-neutral chord (which
        # activates many embeddings at once) cannot produce an ~8x larger ||c||
        # than the neutral state. Keeps the FiLM projection input scale stable.
        self.norm = nn.LayerNorm(d_cond)

    def forward(self, h: Dict[str, Tensor]) -> Tensor:
        c = (self.move_emb(h['harm_movement'])
             + self.root_emb(h['root_pc'])
             + self.quality_emb(h['quality_id'])
             + self.function_emb(h['function_id'])
             + self.key_emb(h['key_pc'])
             + self.mode_emb(h['mode'])
             + self.chroma_proj(h['chroma'].float()))
        scal = torch.stack([h['transition_phase'].float(), h['intensity'].float()], dim=-1)
        c = c + self.scalar_proj(scal)
        return self.norm(self.out(c))


class HarmonyFiLM(nn.Module):
    """Produce per-sub-layer (scale, shift) AdaLN-Zero modulation parameters from
    the harmony condition. Zero-initialised => identity modulation at start.

    Rec 1: scale/shift are bounded with tanh * limit so a non-neutral chord cannot
    drive an unbounded modulation that pushes the residual stream off-manifold
    (the observed 1-pitch collapse). tanh(0)=0 keeps the zero-init identity.
    Rec 2: the mean squared (bounded) modulation magnitude of the most recent
    forward is exposed via `last_penalty` so training can regularise it.
    """
    def __init__(self, d_cond: int, dim: int, mod_inds: List[int],
                 scale_limit: float = 1.0, shift_limit: float = 1.0):
        super().__init__()
        self.mod_inds: List[int] = list(mod_inds)
        self.dim = dim
        self.n = len(self.mod_inds)
        self.scale_limit = float(scale_limit)
        self.shift_limit = float(shift_limit)
        self.proj = nn.Linear(d_cond, max(1, self.n) * 2 * dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        # Rec 2: magnitude penalty from the most recent forward (training term).
        self.last_penalty: Tensor = torch.zeros(())

    def forward(self, c: Tensor,
                intensity: Optional[Tensor] = None) -> Dict[int, Tuple[Tensor, Tensor]]:
        table: Dict[int, Tuple[Tensor, Tensor]] = {}
        if self.n == 0:
            return table
        B, T, _ = c.shape
        params = self.proj(c).view(B, T, self.n, 2, self.dim)
        # Rec 1: bound the modulation (tanh * limit).
        scale = self.scale_limit * torch.tanh(params[:, :, :, 0, :])      # [B,T,n,dim]
        shift = self.shift_limit * torch.tanh(params[:, :, :, 1, :])      # [B,T,n,dim]
        # Rec 2: store mean squared modulation magnitude for the training penalty.
        # Only in training to avoid an attribute side-effect on the compiled
        # inference path (the penalty is unused at inference).
        # When a per-position `intensity` [B,T,1] is given (sparse conditioning
        # patterns), the penalty is the intensity-weighted mean, i.e. the mean
        # squared modulation over the positions where FiLM is actually applied
        # — otherwise most of the penalty mass would regularise positions whose
        # modulation is gated off and never used.
        if self.training:
            if intensity is not None:
                w = intensity.float().view(B, T, 1, 1)
                denom = w.mean().clamp_min(1e-6)
                self.last_penalty = ((scale.pow(2) * w).mean()
                                     + (shift.pow(2) * w).mean()) / denom
            else:
                self.last_penalty = scale.pow(2).mean() + shift.pow(2).mean()
        for j, ind in enumerate(self.mod_inds):
            table[ind] = (scale[:, :, j, :], shift[:, :, j, :])
        return table


class TensionTargetConditioner(nn.Module):
    """Home key is part of the gated control, never an always-on pitch input."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.target_emb = nn.Embedding(NUM_TENSION_LEVELS + 1, dim, padding_idx=TENSION_NULL)
        self.home_emb = nn.Embedding(HOME_KEY_UNKNOWN + 1, dim, padding_idx=HOME_KEY_UNKNOWN)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, target: Tensor, home_key: Tensor) -> Tensor:
        return self.out(self.target_emb(target) + self.home_emb(home_key).unsqueeze(1))


class Decoder_tension_joker(Decoder_no_conditioning):
    """Frozen pitch decoder with zero-initialized, bounded tension FiLM."""

    def __init__(self, *, tens_cond_dim: int = 128, tens_film_start_frac: float = 0.5,
                 tens_film_scale_limit: float = 0.5, tens_film_shift_limit: float = 0.5,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        if not 0.0 <= tens_film_start_frac < 1.0:
            raise ValueError('tens_film_start_frac must be in [0, 1)')
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.tension_conditioner = TensionTargetConditioner(tens_cond_dim)
        start = int(sum(t == 'a' for t in self.attn_layers.layer_types) * tens_film_start_frac)
        mod_inds: List[int] = []
        block = -1
        for index, layer_type in enumerate(self.attn_layers.layer_types):
            if layer_type == 'a':
                block += 1
            if layer_type in ('a', 'f') and block >= start:
                mod_inds.append(index)
        self.harm_film = HarmonyFiLM(tens_cond_dim, self.emb_dim, mod_inds,
                                     tens_film_scale_limit, tens_film_shift_limit)
        self.can_cache_kv = False

    def train(self, mode: bool = True) -> 'Decoder_tension_joker':
        super().train(mode)
        # Frozen weights alone do not disable dropout. Keep the original prior fixed.
        self.pitch_emb.eval()
        self.emb_dropout.eval()
        self.attn_layers.eval()
        self.to_logits.eval()
        return self

    def forward(self, past_tokens: Dict[str, Tensor],
                tension_target: Optional[Tensor] = None,
                home_key: Optional[Tensor] = None,
                cache: Optional[LayerIntermediates] = None,
                return_intermediates: bool = False):
        self.harm_film.last_penalty = self.pitch_emb.weight.new_zeros(())
        if tension_target is None:
            return super().forward(past_tokens, cache=cache,
                                   return_intermediates=return_intermediates)
        if home_key is None:
            home_key = tension_target.new_full((tension_target.size(0),), HOME_KEY_UNKNOWN)
        gate = (tension_target != TENSION_NULL).unsqueeze(-1).to(self.pitch_emb.weight.dtype)
        condition = self.tension_conditioner(tension_target, home_key)
        table = self.harm_film(condition, gate)
        return super().forward(past_tokens, film_table=table, film_intensity=gate,
                               cache=cache, return_intermediates=return_intermediates)


class D_Tension_Joker(D_Base):
    """Next-pitch conditioning; controls are aligned with targets, not input notes."""

    def pitch_logits(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        pitch = note_tokens['pitch']
        if pitch.size(1) < 2 or pitch.size(1) > self.max_seq_len + 1:
            raise ValueError('Expected 1..max_seq_len past pitches plus a target placeholder')
        target = note_tokens.get('tension_target')
        if target is not None and target.shape != pitch.shape:
            raise ValueError('tension_target and pitch must have the same [batch, time] shape')
        home = note_tokens.get('home_key')
        if home is not None and (home.ndim != 1 or home.size(0) != pitch.size(0)):
            raise ValueError('home_key must have shape [batch]')
        return self.decoder({'pitch': pitch[:, :-1]},
                            tension_target=None if target is None else target[:, 1:],
                            home_key=home)

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        logits = self.pitch_logits(note_tokens)
        labels = note_tokens['pitch'][:, 1:]
        active = (note_tokens['tension_target'][:, 1:] != TENSION_NULL) & (labels != self.ignore_index)
        weights = active.float()
        count = weights.sum().clamp_min(1.0)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=self.ignore_index,
                             reduction='none')
        reconstruction = (ce * weights).sum() / count
        penalty = self.decoder.harm_film.last_penalty if self.training else reconstruction.new_zeros(())
        loss = {'loss_recons': reconstruction, 'loss_film_reg': penalty,
                'loss_total': reconstruction + float(self.cfg.get('loss_film_reg', 0.01)) * penalty}
        accuracy = ((logits.argmax(-1) == labels) * weights).sum() / count
        return loss, accuracy

    @torch.inference_mode()
    def next_pitch_logits(self, note_tokens: Dict[str, Tensor], cfg_weight: float = 1.0) -> Tensor:
        if cfg_weight < 0 or not math.isfinite(cfg_weight):
            raise ValueError('cfg_weight must be finite and non-negative')
        target = note_tokens.get('tension_target')
        if target is None or cfg_weight == 0.0 or not bool(target[:, 1:].any()):
            return self.pitch_logits({'pitch': note_tokens['pitch']})[:, -1]
        if cfg_weight == 1.0:
            return self.pitch_logits(note_tokens)[:, -1]
        pitch = note_tokens['pitch']
        home = note_tokens.get('home_key', pitch.new_full((pitch.size(0),), HOME_KEY_UNKNOWN))
        # Same pitch history in both branches; NULL removes the entire control history.
        paired = {'pitch': torch.cat((pitch, pitch)),
                  'tension_target': torch.cat((torch.zeros_like(target), target)),
                  'home_key': torch.cat((home, home))}
        base, conditional = self.pitch_logits(paired)[:, -1].chunk(2)
        return base + cfg_weight * (conditional - base)

    @torch.inference_mode()
    def gen_pitch_token(self, note_tokens: Dict[str, Tensor], temperature: float = 1.0,
                        cfg_weight: float = 1.0) -> int:
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError('temperature must be finite and positive')
        if note_tokens['pitch'].size(0) != 1:
            raise ValueError('gen_pitch_token expects one performance')
        logits = self.next_pitch_logits(note_tokens, cfg_weight)
        return int(torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).item())


class ChordTargetConditioner(nn.Module):
    """Octave-independent chord tones plus the lowest exported pitch class."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.chroma_proj = nn.Linear(12, dim, bias=False)
        self.anchor_emb = nn.Embedding(12, dim)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, chroma: Tensor, anchor_pc: Tensor) -> Tensor:
        return self.out(self.chroma_proj(chroma.to(self.chroma_proj.weight.dtype))
                        + self.anchor_emb(anchor_pc))


class Decoder_chord_joker(Decoder_no_conditioning):
    """Frozen pitch prior with momentary, zero-initialized chord FiLM.

    The optional change adapter is a second FiLM over the same layers: it is told that a
    new chord starts at the press (and how many notes ago), never which chord.
    """

    def __init__(self, *, chord_cond_dim: int = 128, chord_film_start_frac: float = 0.5,
                 chord_film_scale_limit: float = 0.5, chord_film_shift_limit: float = 0.5,
                 chord_history_mask_enabled: bool = False, chord_change_enabled: bool = False,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        if not 0.0 <= chord_film_start_frac < 1.0:
            raise ValueError('chord_film_start_frac must be in [0, 1)')
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.chord_conditioner = ChordTargetConditioner(chord_cond_dim)
        start = int(sum(t == 'a' for t in self.attn_layers.layer_types) * chord_film_start_frac)
        mod_inds: List[int] = []
        block = -1
        for index, layer_type in enumerate(self.attn_layers.layer_types):
            if layer_type == 'a':
                block += 1
            if layer_type in ('a', 'f') and block >= start:
                mod_inds.append(index)
        self.harm_film = HarmonyFiLM(chord_cond_dim, self.emb_dim, mod_inds,
                                     chord_film_scale_limit, chord_film_shift_limit)
        # Input-only parameter: the frozen pitch vocabulary/output head stay intact.
        self.history_mask_embedding = (nn.Parameter(torch.zeros(self.emb_dim))
                                       if chord_history_mask_enabled else None)
        # Change adapter: notes since the change press (0..7, 8+) replace chroma and anchor.
        self.change_conditioner = nn.Embedding(9, chord_cond_dim) if chord_change_enabled else None
        self.change_film = (HarmonyFiLM(chord_cond_dim, self.emb_dim, mod_inds,
                                        chord_film_scale_limit, chord_film_shift_limit)
                            if chord_change_enabled else None)
        if chord_change_enabled:
            # The trained chord adapter stays fixed, so chord controls keep their strength.
            for parameter in (*self.chord_conditioner.parameters(), *self.harm_film.parameters()):
                parameter.requires_grad_(False)
        self.can_cache_kv = False

    def pitch_embeddings(self, past_tokens: Dict[str, Tensor]) -> Tensor:
        x = super().pitch_embeddings(past_tokens)
        history_mask = past_tokens.get('history_mask')
        if self.training and history_mask is not None:
            if self.history_mask_embedding is None:
                raise ValueError('History masking requires a learned mask embedding')
            if history_mask.shape != past_tokens['pitch'].shape or history_mask.dtype != torch.bool:
                raise ValueError('history_mask must be boolean and match the input pitches')
            # Replace pitches before the first attention layer, so their information
            # cannot leak through intermediate states into later visible notes.
            x = torch.where(history_mask.unsqueeze(-1), self.history_mask_embedding, x)
        return x

    def train(self, mode: bool = True) -> 'Decoder_chord_joker':
        super().train(mode)
        self.pitch_emb.eval()
        self.emb_dropout.eval()
        self.attn_layers.eval()
        self.to_logits.eval()
        return self

    def forward(self, past_tokens: Dict[str, Tensor],
                chord_chroma: Optional[Tensor] = None,
                chord_anchor_pc: Optional[Tensor] = None,
                chord_active: Optional[Tensor] = None,
                chord_change: Optional[Tensor] = None) -> Tensor:
        self.harm_film.last_penalty = self.pitch_emb.weight.new_zeros(())
        if chord_active is None:
            return super().forward(past_tokens)
        if chord_chroma is None or chord_anchor_pc is None:
            raise ValueError('Active chord inputs require chroma and anchor_pc')
        gate = chord_active.unsqueeze(-1).to(self.pitch_emb.weight.dtype)
        condition = self.chord_conditioner(chord_chroma, chord_anchor_pc)
        table = self.harm_film(condition, gate)
        if chord_change is not None:
            if self.change_film is None:
                raise ValueError('This preset has no chord-change adapter')
            # Notes since the press (0..7, 8+): count how many of the previous 8 notes are still
            # held without a gap. Shifts only, since cummax is not implemented on MPS.
            held = chord_change.long()
            since = torch.zeros_like(held)
            for _ in range(8):
                held = held * F.pad(held[:, :-1], (1, 0))
                since = since + held
            change_gate = chord_change.unsqueeze(-1).to(gate.dtype)
            change_table = self.change_film(self.change_conditioner(since), change_gate)
            # Chord and change controls never overlap: each position takes one modulation or none.
            table = {index: (scale * gate + change_table[index][0] * change_gate,
                             shift * gate + change_table[index][1] * change_gate)
                     for index, (scale, shift) in table.items()}
            gate = gate + change_gate
        return super().forward(past_tokens, film_table=table, film_intensity=gate)


class D_Chord_Joker(D_Base):
    """Chord controls describe targets; optional history masks affect training inputs only.

    Optional chord_change [batch, time] marks notes under the change control (a new chord
    the model chooses); there chord_active is False and chroma/anchor are ignored.
    """

    # Guidance raises notes only this many semitones around the last pitch, to avoid big jumps.
    guidance_range = 8

    def pitch_logits(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        pitch = note_tokens['pitch']
        if pitch.ndim != 2 or not 2 <= pitch.size(1) <= self.max_seq_len + 1:
            raise ValueError('Expected 1..max_seq_len past pitches plus a target placeholder')
        past_tokens = {'pitch': pitch[:, :-1]}
        if self.training and 'history_mask' in note_tokens:
            if note_tokens['history_mask'].shape != pitch.shape:
                raise ValueError('history_mask must match pitch [batch, time]')
            past_tokens['history_mask'] = note_tokens['history_mask'][:, :-1]
        chroma = note_tokens.get('chord_chroma')
        anchor = note_tokens.get('chord_anchor_pc')
        active = note_tokens.get('chord_active')
        change = note_tokens.get('chord_change')
        if chroma is None and anchor is None and active is None:
            return self.decoder(past_tokens)
        if chroma is None or anchor is None or active is None:
            raise ValueError('Supply all three chord inputs, or only pitch for free generation')
        if (anchor.shape != pitch.shape or active.shape != pitch.shape
                or chroma.shape != (*pitch.shape, 12)
                or (change is not None and change.shape != pitch.shape)):
            raise ValueError('Chord inputs must match pitch [batch, time], with chroma [batch, time, 12]')
        return self.decoder(past_tokens, chord_chroma=chroma[:, 1:],
                            chord_anchor_pc=anchor[:, 1:], chord_active=active[:, 1:],
                            chord_change=None if change is None else change[:, 1:])

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        # Each training window contains one press interval. Only its target notes
        # train the adapter; the unconditioned prefix/suffix retain the frozen prior.
        logits = self.pitch_logits(note_tokens)
        labels = note_tokens['pitch'][:, 1:]
        held = note_tokens['chord_active'][:, 1:].bool()
        if 'chord_change' in note_tokens:
            held = held | note_tokens['chord_change'][:, 1:].bool()
        active = held & (labels != self.ignore_index)
        weights = active.float()
        if 'chord_weight' in note_tokens:
            # Optional per-note weights from the training sampler: notes right after a chord
            # change count more. Loss and accuracy become weighted means; validation has none.
            weights = weights * note_tokens['chord_weight'][:, 1:].float()
        count = weights.sum().clamp_min(1.0)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=self.ignore_index,
                             reduction='none')
        reconstruction = (ce * weights).sum() / count
        penalty = self.decoder.harm_film.last_penalty if self.training else reconstruction.new_zeros(())
        if self.training and 'chord_change' in note_tokens:
            penalty = penalty + self.decoder.change_film.last_penalty
        losses = {'loss_recons': reconstruction, 'loss_film_reg': penalty,
                  'loss_total': reconstruction + float(self.cfg.get('loss_film_reg', 0.01)) * penalty}
        accuracy = ((logits.argmax(-1) == labels) * weights).sum() / count
        return losses, accuracy

    @torch.inference_mode()
    def next_pitch_logits(self, note_tokens: Dict[str, Tensor], guidance: float = 0.0,
                          range_limit: float = 0.0) -> Tensor:
        """Guidance pushes a held control further from free generation, without training:
        logits = control + guidance * (control - free), so guidance = w - 1 in
        free + w * (control - free), and 0 is the plain control. Free notes are never changed.
        Since 2026-11-04 it only raises, and only the chord's notes within guidance_range semitones
        of the last pitch (with the change control, which names no chord, any note in that range).
        Every other note keeps its control logit, so its probability can only fall.
        range_limit (0..1, also only under a held control) then scales the probability of notes
        further than guidance_range by 1 - range_limit: 0 allows them as they are, 1 forbids them.
        """
        active = note_tokens.get('chord_active')
        change = note_tokens.get('chord_change')
        # Held control per note: 0 free, 1 chord, 2 change (the two never overlap).
        kind = None if active is None else active.long() + (0 if change is None else 2 * change.long())
        if kind is None or not bool(kind[:, -1].any()):
            # Recompute the entire actual pitch history without any harmony input.
            return self.pitch_logits({'pitch': note_tokens['pitch']})[:, -1]
        # Forget controls before the last release or switch between chord and change,
        # including in mixed active/free batches. This never erases the pitches
        # produced during earlier guidance.
        switches = F.pad((kind[:, 1:] != kind[:, :-1]).long(), (1, 0)).cumsum(dim=1)
        current_episode = switches == switches[:, -1:]
        controls = dict(note_tokens)
        # Generation always uses actual pitches, even if a caller passes a
        # training batch while the module is still in train mode.
        controls.pop('history_mask', None)
        controls['chord_active'] = active.bool() & current_episode
        if change is not None:
            controls['chord_change'] = change.bool() & current_episode
        if guidance == 0.0 and range_limit == 0.0:
            return self.pitch_logits(controls)[:, -1]
        free = dict(controls)
        free['chord_active'] = torch.zeros_like(controls['chord_active'])
        if change is not None:
            free['chord_change'] = torch.zeros_like(controls['chord_change'])
        # Two rows per performance in one batch: [2 * batch, vocabulary] split back in two.
        paired = {key: torch.cat((controls[key], free[key])) for key in controls}
        control_logits, free_logits = self.pitch_logits(paired)[:, -1].chunk(2)
        pitches = torch.arange(control_logits.size(-1), device=control_logits.device)
        last_pitch = controls['pitch'][:, -2:-1]  # [batch, 1]; pitch ends with the target placeholder
        near = (pitches - last_pitch).abs() <= self.guidance_range  # [batch, vocabulary]
        raised = controls['chord_chroma'][:, -1][:, pitches % 12]  # [batch, vocabulary]
        if change is not None:
            raised = raised | controls['chord_change'][:, -1:]
        logits = control_logits + guidance * (control_logits - free_logits).clamp_min(0) * (near & raised)
        # A mix of the distribution as it is and the same one without far notes, so the total
        # probability of far notes is exactly 1 - range_limit of what it was, and near notes
        # share the rest in their own proportions. Free rows of a mixed batch stay untouched.
        only_near = logits.masked_fill(~near, float('-inf')).softmax(-1)
        mixed = (1 - range_limit) * logits.softmax(-1) + range_limit * only_near
        return torch.where(kind[:, -1:] > 0, mixed.log(), logits)

    @torch.inference_mode()
    def gen_pitch_token(self, note_tokens: Dict[str, Tensor], temperature: float = 1.0,
                        guidance: float = 0.0, range_limit: float = 0.0) -> int:
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError('temperature must be finite and positive')
        if note_tokens['pitch'].size(0) != 1:
            raise ValueError('gen_pitch_token expects one performance')
        logits = self.next_pitch_logits(note_tokens, guidance, range_limit)
        return int(torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).item())


class Decoder_no_dtime_style_jokerParam_chords(Decoder_no_dtime_style_jokerParam):
    """Frozen style joker decoder with the chord and optional change FiLM of Decoder_chord_joker.

    Same adapters and gates as Decoder_chord_joker, on the self-attention ('a') and feed-forward
    ('f') layers of the upper blocks; the style cross-attention ('c') is never modulated.
    Without chord inputs this is exactly the base decoder, so free generation and its KV cache
    are unchanged.
    """

    def __init__(self, *, chord_cond_dim: int = 128, chord_film_start_frac: float = 0.5,
                 chord_film_scale_limit: float = 0.5, chord_film_shift_limit: float = 0.5,
                 chord_change_enabled: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        if not 0.0 <= chord_film_start_frac < 1.0:
            raise ValueError('chord_film_start_frac must be in [0, 1)')
        # Freezes joker_mode too: the style joker model stays as trained.
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.chord_conditioner = ChordTargetConditioner(chord_cond_dim)
        start = int(sum(t == 'a' for t in self.attn_layers.layer_types) * chord_film_start_frac)
        mod_inds: List[int] = []
        block = -1
        for index, layer_type in enumerate(self.attn_layers.layer_types):
            if layer_type == 'a':
                block += 1
            if layer_type in ('a', 'f') and block >= start:
                mod_inds.append(index)
        self.harm_film = HarmonyFiLM(chord_cond_dim, self.emb_dim, mod_inds,
                                     chord_film_scale_limit, chord_film_shift_limit)
        # Change adapter: notes since the change press (0..7, 8+) replace chroma and anchor.
        self.change_conditioner = nn.Embedding(9, chord_cond_dim) if chord_change_enabled else None
        self.change_film = (HarmonyFiLM(chord_cond_dim, self.emb_dim, mod_inds,
                                        chord_film_scale_limit, chord_film_shift_limit)
                            if chord_change_enabled else None)
        if chord_change_enabled:
            # The trained chord adapter stays fixed, so chord controls keep their strength.
            for parameter in (*self.chord_conditioner.parameters(), *self.harm_film.parameters()):
                parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> 'Decoder_no_dtime_style_jokerParam_chords':
        super().train(mode)
        # Frozen weights alone do not disable dropout. Keep the original prior fixed.
        self.pitch_emb.eval()
        self.input_proj.eval()
        self.emb_dropout.eval()
        self.attn_layers.eval()
        self.to_logits.eval()
        return self

    def forward(self, past_tokens: Dict[str, Tensor],
                style_context: Optional[Tensor] = None,
                style_context_mask: Optional[Tensor] = None,
                chord_chroma: Optional[Tensor] = None,
                chord_anchor_pc: Optional[Tensor] = None,
                chord_active: Optional[Tensor] = None,
                chord_change: Optional[Tensor] = None,
                **kwargs):
        self.harm_film.last_penalty = self.pitch_emb.weight.new_zeros(())
        if chord_active is None:
            return super().forward(past_tokens, style_context, style_context_mask, **kwargs)
        if chord_chroma is None or chord_anchor_pc is None:
            raise ValueError('Active chord inputs require chroma and anchor_pc')
        # Gates and tables exactly as in Decoder_chord_joker.forward.
        gate = chord_active.unsqueeze(-1).to(self.pitch_emb.weight.dtype)
        condition = self.chord_conditioner(chord_chroma, chord_anchor_pc)
        table = self.harm_film(condition, gate)
        if chord_change is not None:
            if self.change_film is None:
                raise ValueError('This preset has no chord-change adapter')
            # Notes since the press (0..7, 8+): count how many of the previous 8 notes are still
            # held without a gap. Shifts only, since cummax is not implemented on MPS.
            held = chord_change.long()
            since = torch.zeros_like(held)
            for _ in range(8):
                held = held * F.pad(held[:, :-1], (1, 0))
                since = since + held
            change_gate = chord_change.unsqueeze(-1).to(gate.dtype)
            change_table = self.change_film(self.change_conditioner(since), change_gate)
            # Chord and change controls never overlap: each position takes one modulation or none.
            table = {index: (scale * gate + change_table[index][0] * change_gate,
                             shift * gate + change_table[index][1] * change_gate)
                     for index, (scale, shift) in table.items()}
            gate = gate + change_gate
        return super().forward(past_tokens, style_context, style_context_mask,
                               film_table=table, film_intensity=gate, **kwargs)


class AE_style_jokerParam_chords(AE_style_jokerParam):
    """Frozen AE_style_jokerParam with the chord and change FiLM adapters of D_Chord_Joker.

    Chord inputs (chord_chroma [B, T+1, 12], chord_anchor_pc / chord_active / chord_change
    [B, T+1]) are aligned with pitch and describe target notes, as in D_Chord_Joker. Buttons,
    joker positions and style work as in AE_style_jokerParam. Only the stage's adapter learns:
    the chord adapter, or the change adapter with the chord adapter frozen.
    """

    # The inputs, aligned with pitch, that pitch_logits passes to the decoder (AE_style_combined_plan has its own).
    control_keys = ('chord_chroma', 'chord_anchor_pc', 'chord_active', 'chord_change')

    def __init__(self, encoder: nn.Module, decoder: Decoder_no_dtime_style_jokerParam_chords,
                 style_encoder: nn.Module, cfg: Optional[Dict[str, Any]] = None):
        super().__init__(encoder, decoder, style_encoder, cfg)
        # The decoder freezes its own base weights.
        self.encoder.requires_grad_(False)
        self.style_encoder.requires_grad_(False)

    def train(self, mode: bool = True) -> 'AE_style_jokerParam_chords':
        super().train(mode)
        self.encoder.eval()
        self.style_encoder.eval()
        return self

    def pitch_logits(self, note_tokens: Dict[str, Tensor]) -> Tensor:
        """Logits [B, T, V] for pitch[:, 1:]. Without chord inputs this is the free style joker."""
        style_mask = note_tokens.get('style_mask')
        style_context = self.style_encoder(note_tokens['style_pitch'], mask=style_mask)
        buttons = self.quantizer(self.encoder({'pitch': note_tokens['pitch'][:, 1:]}))
        buttons, extra_decoder_context = self._augment_buttons(buttons, note_tokens)
        decoder_context = {'pitch': note_tokens['pitch'][:, :-1], 'button': buttons,
                           **extra_decoder_context}
        chord = {key: note_tokens[key][:, 1:] for key in self.control_keys if key in note_tokens}
        return self.decoder(decoder_context, style_context=style_context,
                            style_context_mask=style_mask, **chord)

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        # D_Chord_Joker's loss needs only pitch_logits, so both chord jokers train the same way:
        # pressed target notes only, optional onset weights and the FiLM magnitude penalty.
        return D_Chord_Joker.forward(self, note_tokens)

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        logit_bias: Optional[Tensor] = None,
    ) -> Tuple[int, Optional[LayerIntermediates]]:
        """AE_style_jokerParam.gen_pitch_token plus the held controls of D_Chord_Joker.

        Optional chord inputs (chord_chroma [B, T+1, 12], chord_anchor_pc / chord_active /
        chord_change [B, T+1]) are aligned with pitch and button. Without a control on the
        target note this is the free style joker, cache included. With one, the window is
        recomputed without a cache (None is returned for it) and the controls before the last
        release or chord/change switch are forgotten (next_pitch_logits, as in D_Chord_Joker).
        """
        active = note_tokens.get('chord_active')
        change = note_tokens.get('chord_change')
        # Held control per note: 0 free, 1 chord, 2 change (the two never overlap).
        kind = None if active is None else active.long() + (0 if change is None else 2 * change.long())
        if kind is None or not bool(kind[:, -1].any()):
            return super().gen_pitch_token(note_tokens, style_context, style_context_mask,
                                           temperature, cache, logit_bias)
        logits = self.next_pitch_logits(note_tokens, style_context, style_context_mask)
        self.last_top_pitch = logits.argmax(dim=-1)  # before logit_bias, as in the free path
        if logit_bias is not None:
            logits = logits + logit_bias.float().to(logits.device)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item(), None

    @torch.inference_mode()
    def next_pitch_logits(self, note_tokens: Dict[str, Tensor], style_context: Tensor,
                          style_context_mask: Optional[Tensor] = None) -> Tensor:
        """Next-pitch logits [B, V] recomputed over the whole window, without a KV cache.

        Same inputs as gen_pitch_token, also for batches that mix free and held rows (as
        D_Chord_Joker.next_pitch_logits): controls before the last release or chord/change
        switch are forgotten, and a row without a control on its target note is the free style joker.
        """
        active = note_tokens.get('chord_active')
        change = note_tokens.get('chord_change')
        kind = None if active is None else active.long() + (0 if change is None else 2 * change.long())
        # The base model's decoder inputs, as in its uncached gen_pitch_token (AE_style_jokerParam or AE_style_combined).
        decoder_context = self._uncached_decoder_context(note_tokens)
        chord: Dict[str, Tensor] = {}
        if kind is not None and bool(kind[:, -1].any()):
            switches = F.pad((kind[:, 1:] != kind[:, :-1]).long(), (1, 0)).cumsum(dim=1)
            current_episode = switches == switches[:, -1:]
            chord = {'chord_chroma': note_tokens['chord_chroma'][:, 1:],
                     'chord_anchor_pc': note_tokens['chord_anchor_pc'][:, 1:],
                     'chord_active': (active.bool() & current_episode)[:, 1:]}
            if change is not None:
                chord['chord_change'] = (change.bool() & current_episode)[:, 1:]
        return self.decoder(decoder_context, style_context=style_context,
                            style_context_mask=style_context_mask, **chord)[:, -1]


class Decoder_no_dtime_style_combined_chords(Decoder_no_dtime_style_jokerParam_chords, Decoder_no_dtime_style_combined):
    """The frozen combined decoder with the chord and optional change FiLM (2026-11-30,
    docs/2026-11-28_Combined_conditioning_training_plan.md, step 3). The chord class's init freezes everything built
    before its adapters, the melody flag and arrow parameters included; its forward hands the FiLM tables to the
    combined forward, which passes them on to the attention layers."""


class AE_style_combined_chords(AE_style_jokerParam_chords, AE_style_combined):
    """The frozen AE_style_combined with the chord adapters of AE_style_jokerParam_chords (2026-11-30, step 3 of
    docs/2026-11-28_Combined_conditioning_training_plan.md). pitch_logits and the loss come from the chord class; the
    buttons, joker, arrows and melody flags from the combined class, so windows need 'melody' [B, T+1].
    In play (since 2026-12-01), gen_pitch_token and next_pitch_logits come from the chord class too: without a held
    chord it is the combined model's gen_pitch_token, and with one the combined decoder inputs
    (AE_style_combined._uncached_decoder_context) get the chord FiLM."""


# The harmonic plan that the model reads ahead (2026-12-04, AE_style_combined_plan). Distances count notes from the
# predicted note, in buckets 0, 1, 2, 3, 4-5, 6-8, 9-16, 17-32, 33-64 and 65+: the bucket of a distance d is
# np.searchsorted(PLAN_DISTANCE_EDGES, d, side='right').
# Since 2026-12-05 the plan holds keys only: the current key, the next key and the notes until it starts. The first
# version also showed the next 3 chords and went through the chord adapter, but in the training data the pianist barely
# plays the next chord's notes before it starts (+1.3 points on the last note), while the next key's notes rise over
# the 64 notes before a key change. Chords now come only from the chord adapter, which stays as trained.
PLAN_DISTANCE_EDGES = (1, 2, 3, 4, 6, 9, 17, 33, 65)
PLAN_KEYS = ('plan_key', 'plan_key_distance')


def plan_without_future(tokens: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """The same inputs with only the current key of the plan: no next key."""
    key = tokens['plan_key'].clone()
    key[..., 1] = HOME_KEY_UNKNOWN
    return {**tokens, 'plan_key': key}


class Decoder_no_dtime_style_combined_plan(Decoder_no_dtime_style_combined_chords):
    """The frozen combined decoder with the frozen chord adapter and a key-plan FiLM adapter beside it (2026-12-05).

    For each predicted note the key plan gives the current key and the next key with the notes until it starts. It has
    its own encoder and FiLM (plan_film) on the chord adapter's layers; the FiLM starts at zero, so before training
    the model is AE_style_combined_v2_chords. The key gate is the current key: notes without a key label get no key
    modulation. The chord adapter works as before and can be on or off on any note: where both are on, their scales
    and shifts add.
    """

    def __init__(self, *, chord_cond_dim: int = 128, **kwargs) -> None:
        super().__init__(chord_cond_dim=chord_cond_dim, **kwargs)
        # The chord adapter, loaded from AE_style_combined_v2_chords, stays as trained (as for the change adapter).
        for parameter in (*self.chord_conditioner.parameters(), *self.harm_film.parameters()):
            parameter.requires_grad_(False)
        # Created after the base and the chord adapter were frozen, so only these train.
        self.plan_key_emb = nn.Embedding(HOME_KEY_UNKNOWN + 1, chord_cond_dim, padding_idx=HOME_KEY_UNKNOWN)
        self.plan_distance_emb = nn.Embedding(len(PLAN_DISTANCE_EDGES) + 1, chord_cond_dim)
        # Input: the current key, and the next key plus its distance. Not zero-initialised: plan_film already is, and
        # with both at zero neither would get a gradient.
        self.plan_proj = nn.Sequential(nn.Linear(2 * chord_cond_dim, chord_cond_dim), nn.SiLU(),
                                       nn.Linear(chord_cond_dim, chord_cond_dim))
        self.plan_film = HarmonyFiLM(chord_cond_dim, self.emb_dim, self.harm_film.mod_inds,
                                     self.harm_film.scale_limit, self.harm_film.shift_limit)

    def forward(self, past_tokens: Dict[str, Tensor],
                style_context: Optional[Tensor] = None,
                style_context_mask: Optional[Tensor] = None,
                chord_chroma: Optional[Tensor] = None,
                chord_anchor_pc: Optional[Tensor] = None,
                chord_active: Optional[Tensor] = None,
                plan_key: Optional[Tensor] = None,
                plan_key_distance: Optional[Tensor] = None,
                **kwargs):
        """Key plan for the predicted notes [B, T]: plan_key [B, T, 2] the current and next key (pitch class + 12 * mode,
        HOME_KEY_UNKNOWN for none) and plan_key_distance [B, T] the bucket until the next key. The chord inputs are those
        of the chord adapter. Without a key plan this is the combined chord model."""
        self.plan_film.last_penalty = self.pitch_emb.weight.new_zeros(())
        if plan_key is None:
            return super().forward(past_tokens, style_context, style_context_mask, chord_chroma=chord_chroma,
                                   chord_anchor_pc=chord_anchor_pc, chord_active=chord_active, **kwargs)
        dtype = self.pitch_emb.weight.dtype
        key_gate = (plan_key[..., 0] != HOME_KEY_UNKNOWN).unsqueeze(-1).to(dtype)  # [B, T, 1]
        has_next_key = (plan_key[..., 1] != HOME_KEY_UNKNOWN).unsqueeze(-1).to(dtype)  # [B, T, 1]
        next_key = self.plan_key_emb(plan_key[..., 1]) + self.plan_distance_emb(plan_key_distance) * has_next_key
        condition = self.plan_proj(torch.cat((self.plan_key_emb(plan_key[..., 0]), next_key), dim=-1))  # [B, T, dim]
        # Each modulation is multiplied by its own gate here, so the layers get intensity 1 everywhere.
        table = {index: (scale * key_gate, shift * key_gate)
                 for index, (scale, shift) in self.plan_film(condition, key_gate).items()}
        if chord_active is not None:
            # The chord adapter's table, as in Decoder_no_dtime_style_jokerParam_chords.forward.
            chord_gate = chord_active.unsqueeze(-1).to(dtype)
            chord_table = self.harm_film(self.chord_conditioner(chord_chroma, chord_anchor_pc), chord_gate)
            table = {index: (scale + chord_table[index][0] * chord_gate, shift + chord_table[index][1] * chord_gate)
                     for index, (scale, shift) in table.items()}
        # The chord class's forward would build its own table: the combined decoder applies this one.
        return Decoder_no_dtime_style_combined.forward(self, past_tokens, style_context, style_context_mask,
                                                       film_table=table, film_intensity=torch.ones_like(key_gate),
                                                       **kwargs)


class AE_style_combined_plan(AE_style_combined_chords):
    """AE_style_combined_chords with the key plan of Decoder_no_dtime_style_combined_plan (2026-12-05).

    The key plan (PLAN_KEYS) and the chord inputs are aligned with pitch [B, T+1] and describe the target notes. Every
    note whose current key is known trains the key adapter, with or without a chord. Play with a plan (gen_pitch_token)
    is not written yet.
    """

    control_keys = AE_style_jokerParam_chords.control_keys + PLAN_KEYS

    def forward(self, note_tokens: Dict[str, Tensor]) -> Tuple[Dict[str, Tensor], Tensor]:
        # D_Chord_Joker's loss and FiLM penalty, with the notes of known key in place of the held chord.
        logits = self.pitch_logits(note_tokens)
        labels = note_tokens['pitch'][:, 1:]
        weights = ((note_tokens['plan_key'][:, 1:, 0] != HOME_KEY_UNKNOWN) & (labels != self.ignore_index)).float()
        count = weights.sum().clamp_min(1.0)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=self.ignore_index, reduction='none')
        reconstruction = (ce * weights).sum() / count
        penalty = self.decoder.plan_film.last_penalty if self.training else reconstruction.new_zeros(())
        losses = {'loss_recons': reconstruction, 'loss_film_reg': penalty,
                  'loss_total': reconstruction + float(self.cfg.get('loss_film_reg', 0.01)) * penalty}
        accuracy = ((logits.argmax(-1) == labels) * weights).sum() / count
        return losses, accuracy


class ChordPlanner(nn.Module):
    """Causal module that predicts chord factors (root, quality, function, key,
    mode) from pitch history + the requested movement. Decoupled from the main
    decoder (no circular dependency); used at inference when the performer supplies
    only a movement command."""
    def __init__(self, dim: int, depth: int = 2, heads: int = 8, attn_flash: bool = True):
        super().__init__()
        self.pitch_emb = nn.Embedding(VOCAB_SIZE_PITCH, dim)
        self.move_emb = nn.Embedding(NUM_MOVEMENTS, dim)
        self.attn_layers = AttentionLayers(dim=dim, depth=depth, heads=heads,
                                           rotary_pos_emb=True, attn_flash=attn_flash,
                                           causal=True)
        self.to_root = nn.Linear(dim, PC_UNKNOWN + 1)
        self.to_quality = nn.Linear(dim, NUM_QUALITIES)
        self.to_function = nn.Linear(dim, NUM_FUNCTIONS)
        self.to_key = nn.Linear(dim, PC_UNKNOWN + 1)
        self.to_mode = nn.Linear(dim, 3)

    def forward(self, pitch: Tensor, movement: Tensor) -> Dict[str, Tensor]:
        x = self.pitch_emb(pitch) + self.move_emb(movement)
        x, _ = self.attn_layers(x, return_hiddens=True)
        return {
            'root_pc': self.to_root(x),
            'quality_id': self.to_quality(x),
            'function_id': self.to_function(x),
            'key_pc': self.to_key(x),
            'mode': self.to_mode(x),
        }


# Interval content (relative to root, pitch-class 0) per quality id, used to
# synthesise a chroma vector for a planned (root, quality) chord at inference.
# Rows 0 (unknown) and 12 (other) are intentionally empty (-> all-zero chroma).
_QUALITY_INTERVALS: List[List[int]] = [
    [],                 # 0  QUALITY_UNKNOWN
    [0, 4, 7],          # 1  MAJOR
    [0, 3, 7],          # 2  MINOR
    [0, 3, 6],          # 3  DIMINISHED
    [0, 4, 8],          # 4  AUGMENTED
    [0, 4, 7, 10],      # 5  DOMINANT_SEVENTH
    [0, 4, 7, 11],      # 6  MAJOR_SEVENTH
    [0, 3, 7, 10],      # 7  MINOR_SEVENTH
    [0, 3, 7, 11],      # 8  MINOR_MAJOR_SEVENTH
    [0, 3, 6, 9],       # 9  DIMINISHED_SEVENTH
    [0, 3, 6, 10],      # 10 HALF_DIMINISHED_SEVENTH
    [0, 2, 4, 7, 10],   # 11 DOMINANT_EXT (9/11/13)
    [],                 # 12 QUALITY_OTHER
]


def _build_quality_interval_mask() -> Tensor:
    m = torch.zeros(NUM_QUALITIES, 12)
    for q, ivals in enumerate(_QUALITY_INTERVALS):
        for iv in ivals:
            m[q, iv % 12] = 1.0
    return m


_QUALITY_INTERVAL_MASK = _build_quality_interval_mask()  # [NUM_QUALITIES, 12]


class MovementClassifier(nn.Module):
    """Learns the chord-transition -> harmonic-movement relation directly from the
    dataset labels (the same algorithmic relation that produced the channel-3
    movement events). Given the previous and candidate chord factors it predicts
    the movement category, so at inference the ChordPlanner's candidate chords can
    be reweighted to realise the performer's requested movement (JOKER bypasses
    the constraint, letting the model decide the movement)."""
    def __init__(self, dim: int = 128):
        super().__init__()
        self.root_emb = nn.Embedding(PC_UNKNOWN + 1, dim)
        self.quality_emb = nn.Embedding(NUM_QUALITIES, dim)
        self.function_emb = nn.Embedding(NUM_FUNCTIONS, dim)
        self.key_emb = nn.Embedding(PC_UNKNOWN + 1, dim)
        self.mode_emb = nn.Embedding(3, dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.to_move = nn.Linear(dim, NUM_MOVEMENTS)

    def _embed(self, f: Dict[str, Tensor]) -> Tensor:
        return (self.root_emb(f['root_pc']) + self.quality_emb(f['quality_id'])
                + self.function_emb(f['function_id']) + self.key_emb(f['key_pc'])
                + self.mode_emb(f['mode']))

    def forward(self, prev: Dict[str, Tensor], cur: Dict[str, Tensor]) -> Tensor:
        h = torch.cat([self._embed(prev), self._embed(cur)], dim=-1)
        return self.to_move(self.mlp(h))


class Decoder_no_dtime_style_harm(Decoder_no_dtime_style):
    """Decoder_no_dtime_style + harmony AdaLN-Zero FiLM.

    Self-attn ('a') and feed-forward ('f') sub-layers of the UPPER blocks are
    modulated by the harmony condition; the style cross-attention ('c') path keeps
    its normal LayerNorm. Identity at init (zero-init FiLM) and identity at
    intensity=0, so it is resumable from AE_style_v2 and CFG/null-safe.
    """
    def __init__(self, *, harm_cond_dim: int = 256, harm_film_start_frac: float = 0.5,
                 harm_film_scale_limit: float = 1.0, harm_film_shift_limit: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        dim = self.emb_dim
        self.harm_conditioner = HarmonyConditioner(harm_cond_dim, dim)
        layer_types = self.attn_layers.layer_types
        num_blocks = sum(1 for t in layer_types if t == 'a')
        start_block = int(num_blocks * harm_film_start_frac)
        mod_inds: List[int] = []
        block_idx = -1
        for ind, t in enumerate(layer_types):
            if t == 'a':
                block_idx += 1
            if t in ('a', 'f') and block_idx >= start_block:
                mod_inds.append(ind)
        self.harm_film = HarmonyFiLM(harm_cond_dim, dim, mod_inds,
                                     scale_limit=harm_film_scale_limit,
                                     shift_limit=harm_film_shift_limit)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        return_intermediates: bool = False,
        return_hidden: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
        **kwargs
    ):
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)
        x = self.input_proj(torch.cat([pitch, button], dim=-1))
        x = self.emb_dropout(x)

        film_table = None
        film_intensity = None
        if harm_fields is not None:
            c = self.harm_conditioner(harm_fields)                       # [B,T,d_cond]
            film_table = self.harm_film(c)                               # {ind:(scale,shift)}
            film_intensity = harm_fields['intensity'].float().unsqueeze(-1)  # [B,T,1]
            # Test 2: conditioner output norm at the conditioned (last) position.
            if film_debug:
                print(f"[film] ||c||={c[:, -1].norm().item():.3f} "
                      f"intensity_last={float(film_intensity[:, -1].mean().item()):.3f}")

        x, intermediates = self.attn_layers(
            x, context=style_context, context_mask=style_context_mask,
            mask=mask, mems=mems, cache=cache, return_hiddens=True,
            seq_start_pos=seq_start_pos,
            film_table=film_table, film_intensity=film_intensity,
            film_gain=film_gain, film_debug=film_debug, **kwargs
        )

        logits = self.to_logits(x)
        if return_hidden:
            return logits, x
        if return_intermediates:
            return logits, intermediates
        return logits


class AE_style_harm(AE_style):
    """AE_style + harmony conditioning (stage 2).

    Inherits the style cross-attention + button encoder unchanged. Adds:
      - per-note harmony AdaLN-Zero FiLM in the decoder (teacher-forced on the
        ground-truth chord factors during training);
      - harmony dropout (intensity -> 0) to train the unconditional branch for
        classifier-free guidance / harmony-release;
      - a JOKER movement augmentation ("move now, model decides which");
      - a hidden ChordPlanner trained to predict chord factors from pitch history
        + movement (used at inference for movement-only control);
      - auxiliary chord-factor heads off the decoder hidden states.
    """
    HARM_FIELDS = ('harm_movement', 'transition_phase', 'chroma', 'bass_pc',
                   'root_pc', 'quality_id', 'function_id', 'key_pc', 'mode', 'intensity')
    FACTOR_KEYS = ('root_pc', 'quality_id', 'function_id', 'key_pc', 'mode')

    def __init__(self, encoder: nn.Module, decoder: nn.Module,
                 style_encoder: nn.Module, cfg: Optional[Dict[str, Any]] = None):
        super().__init__(encoder, decoder, style_encoder, cfg)
        c = self.cfg
        self.planner = ChordPlanner(
            dim=c.get('planner_dim', 256),
            depth=c.get('planner_depth', 2),
            heads=c.get('planner_heads', 8),
            attn_flash=c.get('planner_attn_flash', True),
        )
        dim = decoder.emb_dim
        self.aux_root = nn.Linear(dim, PC_UNKNOWN + 1)
        self.aux_quality = nn.Linear(dim, NUM_QUALITIES)
        self.aux_function = nn.Linear(dim, NUM_FUNCTIONS)
        self.aux_key = nn.Linear(dim, PC_UNKNOWN + 1)
        self.aux_mode = nn.Linear(dim, 3)
        # zero-init aux heads so they start neutral (do not perturb resumed model)
        for head in (self.aux_root, self.aux_quality, self.aux_function, self.aux_key, self.aux_mode):
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

        # Stage 3: chord-transition -> movement compatibility model (learns the
        # dataset's chord->movement labelling so planner candidates can be
        # constrained to the requested movement at inference).
        self.movement_clf = MovementClassifier(dim=c.get('movement_clf_dim', 128))

        self.harmony_drop_prob = c.get('harmony_drop_prob', 0.3)
        self.joker_prob = c.get('joker_prob', 0.1)
        self.w_chord_plan = c.get('loss_chord_plan', 0.5)
        self.w_aux_chord = c.get('loss_aux_chord', 0.5)
        self.w_move_recover = c.get('loss_move_recover', 0.5)
        self.w_film_reg = c.get('loss_film_reg', 0.0)   # Rec 2: FiLM magnitude penalty
        self.pc_bias_weight = c.get('pc_bias_weight', 0.0)   # default soft PC-bias at inference
        self._factor_ignore = {
            'root_pc': PC_UNKNOWN, 'quality_id': QUALITY_UNKNOWN,
            'function_id': FUNC_UNKNOWN, 'key_pc': PC_UNKNOWN, 'mode': MODE_UNKNOWN,
        }
        self._last_harm_terms: Dict[str, Tuple[float, Tensor]] = {}

    # ------------------------------------------------------------------ #
    def _slice_harm(self, note_tokens: Dict[str, Tensor], sl) -> Dict[str, Tensor]:
        return {k: note_tokens[k][:, sl] for k in self.HARM_FIELDS if k in note_tokens}

    def _augment_harm(self, harm: Dict[str, Tensor]) -> Dict[str, Tensor]:
        harm = dict(harm)
        if not harm:
            return harm
        _ref: Tensor = next(iter(harm.values()))
        B: int = _ref.shape[0]
        device = _ref.device
        if 'intensity' in harm:
            if self.training and self.harmony_drop_prob > 0:
                keep = (torch.rand(B, 1, device=device) >= self.harmony_drop_prob).float()
                harm['intensity'] = harm['intensity'].float() * keep
        if self.training and self.joker_prob > 0 and 'harm_movement' in harm:
            mv = harm['harm_movement']
            relabel = (torch.rand(B, 1, device=device) < self.joker_prob) & (mv != MOVE_STABILIZE)
            harm['harm_movement'] = torch.where(relabel, torch.full_like(mv, MOVE_JOKER), mv)
        return harm

    def _factor_loss(self, logits_d: Dict[str, Tensor], gt_d: Dict[str, Tensor]) -> Tensor:
        total = None
        for k in self.FACTOR_KEYS:
            gt = gt_d[k]
            valid = (gt != self._factor_ignore[k])
            if valid.any():
                l = F.cross_entropy(rearrange(logits_d[k], 'b n c -> b c n'),
                                    gt, ignore_index=self._factor_ignore[k])
            else:
                l = logits_d[k].sum() * 0.0
            total = l if total is None else total + l
        return total / len(self.FACTOR_KEYS)

    # ------------------------------------------------------------------ #
    def _decode_with_conditioning(self, decoder_context, style_context,
                                  style_context_mask, note_tokens):
        """Harmony-conditioned decode: FiLM (teacher-forced on the ground-truth
        chord factors), plus chord-planner and auxiliary chord-factor supervision.
        Returns logits and the extra weighted loss terms folded in by forward()."""
        harm = self._augment_harm(self._slice_harm(note_tokens, slice(1, None)))
        logits, hidden = self.decoder(
            decoder_context, style_context=style_context,
            style_context_mask=style_context_mask, harm_fields=harm, return_hidden=True)

        gt = {k: note_tokens[k][:, 1:] for k in self.FACTOR_KEYS}

        planner_logits = self.planner(note_tokens['pitch'][:, :-1], harm['harm_movement'])
        loss_chord_plan = self._factor_loss(planner_logits, gt)

        aux_logits = {
            'root_pc': self.aux_root(hidden), 'quality_id': self.aux_quality(hidden),
            'function_id': self.aux_function(hidden), 'key_pc': self.aux_key(hidden),
            'mode': self.aux_mode(hidden),
        }
        loss_aux_chord = self._factor_loss(aux_logits, gt)

        # --- Movement-recovery: learn (prev chord -> cur chord) => movement ---
        # Uses the RAW (un-augmented) movement label so the classifier learns the
        # true chord->movement relation, restricted to chord-change positions.
        raw_move = note_tokens['harm_movement'][:, 1:]                     # [B,T]
        cur_f = {k: gt[k][:, 1:] for k in self.FACTOR_KEYS}               # [B,T-1]
        prev_f = {k: gt[k][:, :-1] for k in self.FACTOR_KEYS}            # [B,T-1]
        move_t = raw_move[:, 1:]                                          # [B,T-1]
        change = torch.zeros_like(move_t, dtype=torch.bool)
        for k in self.FACTOR_KEYS:
            change = change | (cur_f[k] != prev_f[k])
        valid = change & (move_t != MOVE_JOKER) & (cur_f['root_pc'] != PC_UNKNOWN)
        move_logits = self.movement_clf(prev_f, cur_f)                   # [B,T-1,NUM_MOVEMENTS]
        if valid.any():
            loss_move_recover = F.cross_entropy(move_logits[valid], move_t[valid])
        else:
            loss_move_recover = move_logits.sum() * 0.0

        terms = {
            'loss_chord_plan': (self.w_chord_plan, loss_chord_plan),
            'loss_aux_chord': (self.w_aux_chord, loss_aux_chord),
            'loss_move_recover': (self.w_move_recover, loss_move_recover),
        }
        # Rec 2: penalise the bounded FiLM modulation magnitude (from the decoder's
        # most recent forward) so the model keeps harmony modulation small instead
        # of growing it until it destabilises the residual stream.
        if self.w_film_reg > 0:
            terms['loss_film_reg'] = (self.w_film_reg, self.decoder.harm_film.last_penalty)
        self._last_harm_terms = terms
        return logits, terms

    def forward(self, note_tokens: Dict[str, Tensor]):
        # AE_style.forward runs the full style+button pipeline and calls our
        # _decode_with_conditioning hook (FiLM-conditioned decode). We then fold
        # the returned harmony loss terms into the total.
        loss, acc = super().forward(note_tokens)
        for name, (w, val) in self._last_harm_terms.items():
            loss['loss_total'] = loss['loss_total'] + w * val
            loss[name] = val
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def plan_factors(self, pitch: Tensor, movement: Tensor) -> Dict[str, Tensor]:
        """Predict chord factors (argmax) from pitch history + movement, for
        movement-only inference. Returns one factor tensor per key, shape [B, T]."""
        logits = self.planner(pitch, movement)
        return {k: logits[k].argmax(dim=-1) for k in logits}

    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        cfg_weight: float = 1.0,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        pc_bias_weight: Optional[float] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
    ) -> Tuple[int, LayerIntermediates]:
        """Generate the next pitch with optional classifier-free guidance and a
        soft pitch-class logit bias.

        cfg_weight > 1 amplifies harmony adherence via
        logits = logits_uncond + w * (logits_cond - logits_uncond).
        NOTE: CFG runs two decoder passes; use it with the KV cache disabled
        (cache=None) so the unconditional pass does not corrupt the cache.

        pc_bias_weight (defaults to cfg['pc_bias_weight']) adds a soft additive
        bias to the logits of MIDI pitches whose pitch class is in the target
        chord chroma, scaled by intensity. It nudges (does not mask) the sampler
        toward chord tones while leaving non-chord tones reachable.
        """
        b = self.quantizer.discrete_to_real(note_tokens['button'])
        if cache is not None:
            decoder_context = {'pitch': note_tokens['pitch'][:, -2:-1], 'button': b[:, -1:]}
            hsl = slice(-1, None)
        else:
            decoder_context = {'pitch': note_tokens['pitch'][:, :-1], 'button': b[:, 1:]}
            hsl = slice(1, None)

        harm = None
        if harm_fields is not None:
            harm = {k: harm_fields[k][:, hsl] for k in self.HARM_FIELDS if k in harm_fields}

        def run(h, c):
            logits, inter = self.decoder(
                decoder_context, style_context=style_context,
                style_context_mask=style_context_mask, harm_fields=h,
                return_intermediates=True, cache=c, seq_start_pos=None,
                film_gain=film_gain, film_debug=film_debug)
            return logits[:, -1], inter

        if harm is not None and cfg_weight != 1.0:
            logits_c, inter = run(harm, cache)
            h0 = dict(harm); h0['intensity'] = torch.zeros_like(harm['intensity'].float())
            logits_u, _ = run(h0, cache)
            logits = logits_u + cfg_weight * (logits_c - logits_u)
        else:
            logits, inter = run(harm, cache)

        # --- Soft pitch-class logit bias toward the target chord chroma ---
        w_pc = self.pc_bias_weight if pc_bias_weight is None else pc_bias_weight
        if harm is not None and w_pc != 0.0 and 'chroma' in harm:
            chroma = harm['chroma'][:, -1].float()                       # [B,12]
            inten = harm['intensity'][:, -1].float().unsqueeze(-1)        # [B,1]
            pc_idx = torch.arange(logits.shape[-1], device=logits.device) % 12  # [V]
            bias = chroma[:, pc_idx]                                      # [B,V] chord weight per MIDI pitch
            logits = logits + w_pc * inten * bias

        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item(), inter

    @staticmethod
    def chroma_from_factors(root_pc: Tensor, quality_id: Tensor) -> Tensor:
        """Synthesise a 12-d chroma vector from (root_pc, quality_id) so a planned
        chord can drive FiLM + the PC-bias. Returns [..., 12] (all-zero for
        unknown/other quality). Pure tensor ops."""
        mask = _QUALITY_INTERVAL_MASK.to(root_pc.device)                 # [NUM_QUALITIES,12]
        base = mask[quality_id]                                          # [...,12] (root at pc 0)
        flat_base = base.reshape(-1, 12)
        roots = root_pc.reshape(-1)
        pc = torch.arange(12, device=root_pc.device).view(1, 12)
        idx = (pc - roots.view(-1, 1)) % 12                              # [N,12]
        out = torch.gather(flat_base, 1, idx)                           # roll by root
        return out.reshape(root_pc.shape + (12,))

    @torch.inference_mode()
    def plan_factors_constrained(
        self,
        pitch: Tensor,                                   # [B, T] pitch history
        movement: Tensor,                                # [B, T] requested movement
        current_factors: Optional[Dict[str, Tensor]] = None,  # [B] current chord factors
        move_weight: float = 4.0,
        temperature: float = 1.0,
        sample: bool = False,
    ) -> Dict[str, Tensor]:
        """Plan the next chord factors for the LAST position, reweighting the
        ChordPlanner's root x quality candidates by the learned movement
        compatibility so the realised movement (current_factors -> candidate)
        matches the requested movement. JOKER leaves the planner unconstrained.

        Returns one factor tensor per key (shape [B]); use chroma_from_factors to
        obtain the chord chroma for FiLM / PC-bias.
        """
        logits = self.planner(pitch, movement)
        root_lp = F.log_softmax(logits['root_pc'][:, -1], dim=-1)        # [B,nr]
        qual_lp = F.log_softmax(logits['quality_id'][:, -1], dim=-1)     # [B,nq]
        B, nr = root_lp.shape
        nq = qual_lp.shape[-1]
        func = logits['function_id'][:, -1].argmax(-1)                   # [B]
        key = logits['key_pc'][:, -1].argmax(-1)
        mode = logits['mode'][:, -1].argmax(-1)

        cand_root = torch.arange(nr, device=root_lp.device).view(1, nr, 1).expand(B, nr, nq)
        cand_qual = torch.arange(nq, device=root_lp.device).view(1, 1, nq).expand(B, nr, nq)
        score = root_lp.unsqueeze(-1) + qual_lp.unsqueeze(1)             # [B,nr,nq]

        req = movement[:, -1]                                            # [B]
        if current_factors is not None:
            flat = nr * nq
            prev = {k: current_factors[k].reshape(B, 1).expand(B, flat) for k in self.FACTOR_KEYS}
            cur = {
                'root_pc': cand_root.reshape(B, flat),
                'quality_id': cand_qual.reshape(B, flat),
                'function_id': func.view(B, 1).expand(B, flat),
                'key_pc': key.view(B, 1).expand(B, flat),
                'mode': mode.view(B, 1).expand(B, flat),
            }
            move_lp = F.log_softmax(self.movement_clf(prev, cur), dim=-1)  # [B,flat,NUM_MOVEMENTS]
            req_lp = move_lp.gather(-1, req.view(B, 1, 1).expand(B, flat, 1)).squeeze(-1)
            req_lp = req_lp.view(B, nr, nq)
            joker = (req == MOVE_JOKER).view(B, 1, 1)
            score = torch.where(joker, score, score + move_weight * req_lp)

        flat_score = score.view(B, -1)
        if sample:
            idx = torch.multinomial(F.softmax(flat_score / temperature, dim=-1), 1).squeeze(-1)
        else:
            idx = flat_score.argmax(-1)
        chosen_root = (idx // nq)
        chosen_qual = (idx % nq)
        return {
            'root_pc': chosen_root, 'quality_id': chosen_qual,
            'function_id': func, 'key_pc': key, 'mode': mode,
        }


# =====================================================================================
#  AE_style_tensions — style + button + CONTINUOUS tonal-tension FiLM conditioning
# =====================================================================================
# Same base as AE_style_harm (style cross-attention + button quantizer + AdaLN-Zero
# FiLM on the upper decoder blocks), but the harmony channel is driven by a
# CONTINUOUS TIV/TIS tonal-tension feature vector (tension_extractor.py) instead of
# the discrete chord factors / movements. This follows
# docs/Tonal_tension_FiLM_architecture_plan.md (Modules 4-10): no chord labels, no
# bars/beats, no ChordPlanner/MovementClassifier — the conditioning is a single
# per-note real vector and is trained self-supervised (the feature is computed from
# the actual notes; the FiLM learns to realise it).


class TensionConditioner(nn.Module):
    """Embed the per-note continuous tonal-tension feature vector (+ intensity)
    into a single per-timestep conditioning vector consumed by HarmonyFiLM.

    This is the tension analogue of HarmonyConditioner: it does not predict
    anything, it only encodes whatever tension trajectory is given (the realised
    feature at training, the command-derived target at inference)."""
    def __init__(self, d_cond: int, dim: int):
        super().__init__()
        self.feat_proj = nn.Linear(TENSION_FEATURE_DIM, d_cond)
        self.scalar_proj = nn.Linear(1, d_cond)                   # intensity
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, d_cond))
        # Normalise the conditioning vector so the FiLM projection input scale
        # stays stable across very different tension magnitudes.
        self.norm = nn.LayerNorm(d_cond)

    def forward(self, h: Dict[str, Tensor]) -> Tensor:
        c = self.feat_proj(h['tension_feat'].float())
        c = c + self.scalar_proj(h['intensity'].float().unsqueeze(-1))
        return self.norm(self.out(c))


class Decoder_no_dtime_style_tensions(Decoder_no_dtime_style):
    """Decoder_no_dtime_style + tonal-tension AdaLN-Zero FiLM.

    Structurally identical to Decoder_no_dtime_style_harm (upper self-attn 'a' and
    feed-forward 'f' sub-layers are FiLM-modulated), but conditioned on the
    continuous tension feature vector via TensionConditioner. Identity at init
    (zero-init FiLM) and at intensity=0, so it is resumable from AE_style_v2 and
    CFG/null-safe.
    """
    def __init__(self, *, harm_cond_dim: int = 256, harm_film_start_frac: float = 0.5,
                 harm_film_scale_limit: float = 1.0, harm_film_shift_limit: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        dim = self.emb_dim
        self.tension_conditioner = TensionConditioner(harm_cond_dim, dim)
        layer_types = self.attn_layers.layer_types
        num_blocks = sum(1 for t in layer_types if t == 'a')
        start_block = int(num_blocks * harm_film_start_frac)
        mod_inds: List[int] = []
        block_idx = -1
        for ind, t in enumerate(layer_types):
            if t == 'a':
                block_idx += 1
            if t in ('a', 'f') and block_idx >= start_block:
                mod_inds.append(ind)
        self.harm_film = HarmonyFiLM(harm_cond_dim, dim, mod_inds,
                                     scale_limit=harm_film_scale_limit,
                                     shift_limit=harm_film_shift_limit)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        return_intermediates: bool = False,
        return_hidden: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
        **kwargs
    ):
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)
        x = self.input_proj(torch.cat([pitch, button], dim=-1))
        x = self.emb_dropout(x)

        film_table = None
        film_intensity = None
        if harm_fields is not None:
            c = self.tension_conditioner(harm_fields)                    # [B,T,d_cond]
            film_intensity = harm_fields['intensity'].float().unsqueeze(-1)  # [B,T,1]
            film_table = self.harm_film(c, film_intensity)               # {ind:(scale,shift)}
            if film_debug:
                print(f"[film] ||c||={c[:, -1].norm().item():.3f} "
                      f"intensity_last={float(film_intensity[:, -1].mean().item()):.3f}")

        x, intermediates = self.attn_layers(
            x, context=style_context, context_mask=style_context_mask,
            mask=mask, mems=mems, cache=cache, return_hiddens=True,
            seq_start_pos=seq_start_pos,
            film_table=film_table, film_intensity=film_intensity,
            film_gain=film_gain, film_debug=film_debug, **kwargs
        )

        logits = self.to_logits(x)
        if return_hidden:
            return logits, x
        if return_intermediates:
            return logits, intermediates
        return logits


class AE_style_tensions(AE_style):
    """AE_style + continuous tonal-tension conditioning.

    Inherits the style cross-attention + button encoder unchanged. Adds:
      - per-note tonal-tension AdaLN-Zero FiLM in the decoder (teacher-forced on
        the tension feature vector computed from the notes during training);
      - tension dropout (intensity -> 0) to train the unconditional branch for
        classifier-free guidance / tension-release;
      - an auxiliary tension-regression head off the decoder hidden states, so the
        decoder representation actually encodes the tension it is conditioned on.

    Unlike AE_style_harm there is no ChordPlanner / MovementClassifier: the tonal
    tension is a continuous self-supervised signal (plan Module 11), so control at
    inference comes from the command_to_target mapper (tension_extractor.py), not a
    discrete chord planner.
    """
    HARM_FIELDS = ('tension_feat', 'chroma', 'intensity')

    def __init__(self, encoder: nn.Module, decoder: nn.Module,
                 style_encoder: nn.Module, cfg: Optional[Dict[str, Any]] = None):
        super().__init__(encoder, decoder, style_encoder, cfg)
        c = self.cfg
        dim = decoder.emb_dim
        # Auxiliary tension-regression head (zero-init => neutral at start, does
        # not perturb a warm-started AE_style_v2 model).
        self.aux_tension = nn.Linear(dim, TENSION_FEATURE_DIM)
        nn.init.zeros_(self.aux_tension.weight)
        nn.init.zeros_(self.aux_tension.bias)

        self.tension_drop_prob = c.get('tension_drop_prob', 0.3)
        self.w_aux_tension = c.get('loss_aux_tension', 0.5)
        self.w_film_reg = c.get('loss_film_reg', 0.0)
        self.pc_bias_weight = c.get('pc_bias_weight', 0.0)
        self.tension_cond_horizon = int(c.get('tension_cond_horizon', 12))
        # Per-dim weights for the aux tension MSE: the near-constant key
        # posterior (24 dims) and the TIV (12 dims) otherwise take ~half the
        # MSE budget away from the command-relevant scalar dims (36:48).
        # Non-persistent: derived constant, keeps old checkpoints loadable.
        aux_w = torch.ones(TENSION_FEATURE_DIM)
        aux_w[0:36] = 0.5                       # TIV + key-posterior blocks
        self.register_buffer('aux_dim_w', aux_w, persistent=False)
        self._last_harm_terms: Dict[str, Tuple[float, Tensor]] = {}

    # ------------------------------------------------------------------ #
    def _slice_harm(self, note_tokens: Dict[str, Tensor], sl) -> Dict[str, Tensor]:
        return {k: note_tokens[k][:, sl] for k in self.HARM_FIELDS if k in note_tokens}

    def _augment_harm(self, harm: Dict[str, Tensor]) -> Dict[str, Tensor]:
        harm = dict(harm)
        if not harm or 'intensity' not in harm:
            return harm
        if self.training and self.tension_drop_prob > 0:
            _ref: Tensor = harm['intensity']
            B: int = _ref.shape[0]
            keep = (torch.rand(B, 1, device=_ref.device) >= self.tension_drop_prob).float()
            harm['intensity'] = harm['intensity'].float() * keep
        return harm

    # ------------------------------------------------------------------ #
    def _decode_with_conditioning(self, decoder_context, style_context,
                                  style_context_mask, note_tokens):
        """Tension-conditioned decode: FiLM (teacher-forced on the tension feature
        computed from the notes), plus an auxiliary tension-regression term.
        Returns logits and the extra weighted loss terms folded in by forward()."""
        harm = self._augment_harm(self._slice_harm(note_tokens, slice(1, None)))
        logits, hidden = self.decoder(
            decoder_context, style_context=style_context,
            style_context_mask=style_context_mask, harm_fields=harm, return_hidden=True)

        # Auxiliary regression: predict the future-aggregate tension trajectory
        # from the decoder hidden states (a planning auxiliary — on conditioned
        # positions it doubles as "encode what you're conditioned on").
        # Masked over the final tension_cond_horizon positions, where the
        # future window is truncated and the target degenerates toward the
        # leaky per-note feature; block-weighted so the near-constant
        # posterior/TIV dims don't dominate the command-relevant scalars.
        gt_feat = note_tokens['tension_feat'][:, 1:].float()             # [B,T,F]
        aux_pred = self.aux_tension(hidden)                              # [B,T,F]
        Tlen = gt_feat.shape[1]
        n_valid = max(1, Tlen - self.tension_cond_horizon)
        se = (aux_pred[:, :n_valid] - gt_feat[:, :n_valid]).pow(2)       # [B,Tv,F]
        w = self.aux_dim_w.to(se)
        loss_aux_tension = (se * w).sum(dim=-1).mean() / w.sum()

        terms: Dict[str, Tuple[float, Tensor]] = {
            'loss_aux_tension': (self.w_aux_tension, loss_aux_tension),
        }
        if self.w_film_reg > 0:
            terms['loss_film_reg'] = (self.w_film_reg, self.decoder.harm_film.last_penalty)
        self._last_harm_terms = terms
        return logits, terms

    def forward(self, note_tokens: Dict[str, Tensor]):
        loss, acc = super().forward(note_tokens)
        for name, (w, val) in self._last_harm_terms.items():
            loss['loss_total'] = loss['loss_total'] + w * val
            loss[name] = val
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        cfg_weight: float = 1.0,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        pc_bias_weight: Optional[float] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
        rerank_fn=None,
        rerank_topk: int = 8,
        rerank_weight: float = 0.0,
    ) -> Tuple[int, LayerIntermediates]:
        """Generate the next pitch with optional classifier-free guidance, a
        soft pitch-class logit bias toward the target chord/key tones, and an
        optional top-K candidate rerank.

        cfg_weight > 1 amplifies tension adherence via
        logits = logits_uncond + w * (logits_cond - logits_uncond).
        CFG runs two decoder passes; use it with the KV cache disabled
        (cache=None) so the unconditional pass does not corrupt the cache.

        rerank_fn(candidates: List[int]) -> Tensor[K] scores the top-K pitch
        candidates (higher = moves the realized tension closer to the target,
        e.g. via RealtimeTensionExtractor.peek_features). The scores are
        z-normalized and added to the candidates' log-probs with weight
        `rerank_weight` before sampling among the K. This is a greedy one-step
        version of the reference paper's tension beam search that costs ZERO
        extra decoder passes (the critic runs on the tension extractor only),
        so it is KV-cache-friendly — unlike CFG.
        """
        b = self.quantizer.discrete_to_real(note_tokens['button'])
        if cache is not None:
            decoder_context = {'pitch': note_tokens['pitch'][:, -2:-1], 'button': b[:, -1:]}
            hsl = slice(-1, None)
        else:
            decoder_context = {'pitch': note_tokens['pitch'][:, :-1], 'button': b[:, 1:]}
            hsl = slice(1, None)

        harm = None
        if harm_fields is not None:
            harm = {k: harm_fields[k][:, hsl] for k in self.HARM_FIELDS if k in harm_fields}

        def run(h, c):
            logits, inter = self.decoder(
                decoder_context, style_context=style_context,
                style_context_mask=style_context_mask, harm_fields=h,
                return_intermediates=True, cache=c, seq_start_pos=None,
                film_gain=film_gain, film_debug=film_debug)
            return logits[:, -1], inter

        if harm is not None and cfg_weight != 1.0:
            logits_c, inter = run(harm, cache)
            h0 = dict(harm); h0['intensity'] = torch.zeros_like(harm['intensity'].float())
            logits_u, _ = run(h0, cache)
            logits = logits_u + cfg_weight * (logits_c - logits_u)
        else:
            logits, inter = run(harm, cache)

        # --- Soft pitch-class logit bias toward the target chord/key tones ---
        w_pc = self.pc_bias_weight if pc_bias_weight is None else pc_bias_weight
        if harm is not None and w_pc != 0.0 and 'chroma' in harm:
            chroma = harm['chroma'][:, -1].float()                       # [B,12]
            inten = harm['intensity'][:, -1].float().unsqueeze(-1)        # [B,1]
            pc_idx = torch.arange(logits.shape[-1], device=logits.device) % 12  # [V]
            bias = chroma[:, pc_idx]                                      # [B,V]
            logits = logits + w_pc * inten * bias

        # --- Optional tension-critic rerank over the top-K candidates ---
        if rerank_fn is not None and rerank_weight != 0.0:
            k = min(int(rerank_topk), logits.shape[-1])
            logp = F.log_softmax(logits / temperature, dim=-1)
            top_logp, top_idx = logp.topk(k, dim=-1)                 # [B,K]
            cands = [int(p) for p in top_idx[0].tolist()]
            scores = rerank_fn(cands).to(top_logp)                   # [K]
            scores = (scores - scores.mean()) / scores.std().clamp_min(1e-6)
            combined = top_logp[0] + float(rerank_weight) * scores
            choice = torch.multinomial(F.softmax(combined, dim=-1), 1)
            return int(top_idx[0, choice].item()), inter

        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item(), inter


# =====================================================================================
#  AE_style_move — style + button + BINARY "move now" harmonic-step FiLM conditioning
# =====================================================================================
# Minimal harmony steering. Same base as AE_style_harm / AE_style_tensions (style
# cross-attention + button quantizer + AdaLN-Zero FiLM on the upper decoder blocks),
# but the conditioning collapses to a single binary channel:
#
#     move_flag = 1  ->  "a harmonic transition is happening right now"
#     move_flag = 0  ->  "inside a stable harmonic span"
#
# plus the transition_phase ramp (1.0 at boundary -> 0 over the first K notes) and
# the usual intensity gate (0 = unconditional branch, for CFG / release).
#
# Rationale (why this instead of AE_style_harm / AE_style_tensions):
#   - In the analyzer-labelled data the POSITIONS of chord boundaries are far more
#     reliable than the movement classes or the chord factors (root/quality/
#     function/key), whose errors compound. The move flag uses only the positions.
#   - The decoder is never asked to realise a specific (possibly wrong) chord or an
#     off-distribution tension trajectory: at move_flag=1 it just has to do what
#     the corpus does at chord boundaries, which keeps it in-distribution.
#   This is AE_style_harm's JOKER augmentation ("move now, model decides which")
#   promoted to the entire conditioning signal; ChordPlanner, MovementClassifier
#   and the aux chord-factor heads are deleted.


class MoveConditioner(nn.Module):
    """Embed the binary move flag (+ transition phase + intensity) into a single
    per-timestep conditioning vector consumed by HarmonyFiLM.

    The move-flag analogue of HarmonyConditioner / TensionConditioner: it does not
    predict anything, it only encodes the given command trajectory (the realised
    boundary flags at training, the performer/stuck-detector pulses at inference)."""
    def __init__(self, d_cond: int, dim: int):
        super().__init__()
        self.flag_emb = nn.Embedding(2, d_cond)           # 0 = stable span, 1 = move now
        self.scalar_proj = nn.Linear(2, d_cond)           # transition_phase, intensity
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, d_cond))
        # Keep the FiLM projection input scale stable across flag states.
        self.norm = nn.LayerNorm(d_cond)

    def forward(self, h: Dict[str, Tensor]) -> Tensor:
        c = self.flag_emb(h['move_flag'].long())
        scal = torch.stack([h['transition_phase'].float(), h['intensity'].float()], dim=-1)
        c = c + self.scalar_proj(scal)
        return self.norm(self.out(c))


class Decoder_no_dtime_style_move(Decoder_no_dtime_style):
    """Decoder_no_dtime_style + binary move-flag AdaLN-Zero FiLM.

    Structurally identical to Decoder_no_dtime_style_harm / _tensions (upper
    self-attn 'a' and feed-forward 'f' sub-layers are FiLM-modulated), but
    conditioned on the binary move flag via MoveConditioner. Identity at init
    (zero-init FiLM) and at intensity=0, so it is resumable from AE_style_v2 and
    CFG/null-safe.
    """
    def __init__(self, *, harm_cond_dim: int = 256, harm_film_start_frac: float = 0.5,
                 harm_film_scale_limit: float = 1.0, harm_film_shift_limit: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        dim = self.emb_dim
        self.move_conditioner = MoveConditioner(harm_cond_dim, dim)
        layer_types = self.attn_layers.layer_types
        num_blocks = sum(1 for t in layer_types if t == 'a')
        start_block = int(num_blocks * harm_film_start_frac)
        mod_inds: List[int] = []
        block_idx = -1
        for ind, t in enumerate(layer_types):
            if t == 'a':
                block_idx += 1
            if t in ('a', 'f') and block_idx >= start_block:
                mod_inds.append(ind)
        self.harm_film = HarmonyFiLM(harm_cond_dim, dim, mod_inds,
                                     scale_limit=harm_film_scale_limit,
                                     shift_limit=harm_film_shift_limit)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        return_intermediates: bool = False,
        return_hidden: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
        **kwargs
    ):
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)
        x = self.input_proj(torch.cat([pitch, button], dim=-1))
        x = self.emb_dropout(x)

        film_table = None
        film_intensity = None
        if harm_fields is not None:
            c = self.move_conditioner(harm_fields)                       # [B,T,d_cond]
            film_intensity = harm_fields['intensity'].float().unsqueeze(-1)  # [B,T,1]
            film_table = self.harm_film(c, film_intensity)               # {ind:(scale,shift)}
            if film_debug:
                print(f"[film] ||c||={c[:, -1].norm().item():.3f} "
                      f"flag_last={int(harm_fields['move_flag'][:, -1].max().item())} "
                      f"intensity_last={float(film_intensity[:, -1].mean().item()):.3f}")

        x, intermediates = self.attn_layers(
            x, context=style_context, context_mask=style_context_mask,
            mask=mask, mems=mems, cache=cache, return_hiddens=True,
            seq_start_pos=seq_start_pos,
            film_table=film_table, film_intensity=film_intensity,
            film_gain=film_gain, film_debug=film_debug, **kwargs
        )

        logits = self.to_logits(x)
        if return_hidden:
            return logits, x
        if return_intermediates:
            return logits, intermediates
        return logits


class AE_style_move(AE_style):
    """AE_style + binary "move now" harmonic-step conditioning.

    Inherits the style cross-attention + button encoder unchanged. Adds ONLY:
      - per-note binary move-flag AdaLN-Zero FiLM in the decoder (teacher-forced
        on chord-boundary positions during training);
      - intensity dropout (intensity -> 0) to train the unconditional branch for
        classifier-free guidance / release.

    No ChordPlanner, no MovementClassifier, no aux factor heads: the model itself
    decides WHERE the harmony goes; the flag only says WHEN to go. Losses are the
    base AE_style losses + the optional FiLM magnitude penalty.
    """
    HARM_FIELDS = ('move_flag', 'transition_phase', 'intensity')

    def __init__(self, encoder: nn.Module, decoder: nn.Module,
                 style_encoder: nn.Module, cfg: Optional[Dict[str, Any]] = None):
        super().__init__(encoder, decoder, style_encoder, cfg)
        c = self.cfg
        self.harmony_drop_prob = c.get('harmony_drop_prob', 0.3)
        self.w_film_reg = c.get('loss_film_reg', 0.0)
        self.pc_bias_weight = c.get('pc_bias_weight', 0.0)
        self._last_harm_terms: Dict[str, Tuple[float, Tensor]] = {}

    # ------------------------------------------------------------------ #
    def _slice_harm(self, note_tokens: Dict[str, Tensor], sl) -> Dict[str, Tensor]:
        return {k: note_tokens[k][:, sl] for k in self.HARM_FIELDS if k in note_tokens}

    def _augment_harm(self, harm: Dict[str, Tensor]) -> Dict[str, Tensor]:
        harm = dict(harm)
        if not harm or 'intensity' not in harm:
            return harm
        if self.training and self.harmony_drop_prob > 0:
            _ref: Tensor = harm['intensity']
            B: int = _ref.shape[0]
            keep = (torch.rand(B, 1, device=_ref.device) >= self.harmony_drop_prob).float()
            harm['intensity'] = harm['intensity'].float() * keep
        return harm

    # ------------------------------------------------------------------ #
    def _decode_with_conditioning(self, decoder_context, style_context,
                                  style_context_mask, note_tokens):
        """Move-flag-conditioned decode: FiLM teacher-forced on the binarized
        chord-boundary flag. The only extra loss term is the optional FiLM
        magnitude penalty."""
        harm = self._augment_harm(self._slice_harm(note_tokens, slice(1, None)))
        logits = self.decoder(
            decoder_context, style_context=style_context,
            style_context_mask=style_context_mask, harm_fields=harm)

        terms: Dict[str, Tuple[float, Tensor]] = {}
        if self.w_film_reg > 0:
            terms['loss_film_reg'] = (self.w_film_reg, self.decoder.harm_film.last_penalty)
        self._last_harm_terms = terms
        return logits, terms

    def forward(self, note_tokens: Dict[str, Tensor]):
        loss, acc = super().forward(note_tokens)
        for name, (w, val) in self._last_harm_terms.items():
            loss['loss_total'] = loss['loss_total'] + w * val
            loss[name] = val
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        cfg_weight: float = 1.0,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        pc_bias_chroma: Optional[Tensor] = None,
        pc_bias_weight: Optional[float] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
    ) -> Tuple[int, LayerIntermediates]:
        """Generate the next pitch with optional classifier-free guidance and an
        optional soft pitch-class logit bias.

        cfg_weight > 1 amplifies move-flag adherence via
        logits = logits_uncond + w * (logits_cond - logits_uncond)  — the knob
        that maps onto press depth / insistence in the reins metaphor.
        NOTE: CFG runs two decoder passes; use it with the KV cache disabled
        (cache=None) so the unconditional pass does not corrupt the cache.

        pc_bias_chroma [B,12] (or [12]) adds w_pc * chroma[pc(pitch)] to the
        logits. Entries may be negative (push AWAY from the stuck chord's own
        tones), so the Tonnetz-step baseline can be layered on top of the flag.
        Unlike AE_style_harm the bias is NOT scaled by intensity (the move model
        trains with intensity=1 everywhere, so intensity is not a per-note gate).
        """
        b = self.quantizer.discrete_to_real(note_tokens['button'])
        if cache is not None:
            decoder_context = {'pitch': note_tokens['pitch'][:, -2:-1], 'button': b[:, -1:]}
            hsl = slice(-1, None)
        else:
            decoder_context = {'pitch': note_tokens['pitch'][:, :-1], 'button': b[:, 1:]}
            hsl = slice(1, None)

        harm = None
        if harm_fields is not None:
            harm = {k: harm_fields[k][:, hsl] for k in self.HARM_FIELDS if k in harm_fields}

        def run(h, c):
            logits, inter = self.decoder(
                decoder_context, style_context=style_context,
                style_context_mask=style_context_mask, harm_fields=h,
                return_intermediates=True, cache=c, seq_start_pos=None,
                film_gain=film_gain, film_debug=film_debug)
            return logits[:, -1], inter

        if harm is not None and cfg_weight != 1.0:
            logits_c, inter = run(harm, cache)
            h0 = dict(harm); h0['intensity'] = torch.zeros_like(harm['intensity'].float())
            logits_u, _ = run(h0, cache)
            logits = logits_u + cfg_weight * (logits_c - logits_u)
        else:
            logits, inter = run(harm, cache)

        # --- Optional soft pitch-class logit bias (Tonnetz-step layering) ---
        w_pc = self.pc_bias_weight if pc_bias_weight is None else pc_bias_weight
        if pc_bias_chroma is not None and w_pc != 0.0:
            chroma = pc_bias_chroma.float().to(logits.device)
            if chroma.dim() == 1:
                chroma = chroma.unsqueeze(0)                              # [1,12]
            pc_idx = torch.arange(logits.shape[-1], device=logits.device) % 12  # [V]
            logits = logits + w_pc * chroma[:, pc_idx]

        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item(), inter


class ChordsConditioner(nn.Module):
    """Embed the per-note SOUNDING CHORD (channel-4 chroma + bass) + intensity into
    a single per-timestep conditioning vector consumed by HarmonyFiLM.

    The chord-only analogue of MoveConditioner / HarmonyConditioner: it encodes
    ONLY what channel 4 (CHORDS_CHANNEL) actually contains — the chord's
    pitch-class set (`chroma`) and its bass pitch class (`bass_pc`) — with no
    analyzer-derived movement / factor / function / key labels (those were the
    noisy signals that made AE_style_harm collapse). The chord tones are a
    reliable, directly-observed signal, so no ChordPlanner / aux supervision is
    needed: the conditioner just encodes the given chord trajectory (ground-truth
    chords at training, the performer's requested chord at inference)."""
    def __init__(self, d_cond: int, dim: int):
        super().__init__()
        self.chroma_proj = nn.Linear(12, d_cond)
        self.bass_emb = nn.Embedding(PC_UNKNOWN + 1, d_cond)   # 0..11 + 12 = no bass
        self.scalar_proj = nn.Linear(1, d_cond)                # intensity
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, d_cond))
        # Keep the FiLM projection input scale stable across chord states (a dense
        # chord activates chroma_proj much more than a rest); mirrors the LayerNorm
        # in HarmonyConditioner / MoveConditioner.
        self.norm = nn.LayerNorm(d_cond)

    def forward(self, h: Dict[str, Tensor]) -> Tensor:
        c = self.chroma_proj(h['chroma'].float()) + self.bass_emb(h['bass_pc'].long())
        c = c + self.scalar_proj(h['intensity'].float().unsqueeze(-1))
        return self.norm(self.out(c))


class Decoder_no_dtime_style_chords(Decoder_no_dtime_style):
    """Decoder_no_dtime_style + chord-tone AdaLN-Zero FiLM.

    Structurally identical to Decoder_no_dtime_style_move (upper self-attn 'a' and
    feed-forward 'f' sub-layers are FiLM-modulated), but conditioned on the
    sounding chord (channel-4 chroma + bass) via ChordsConditioner. Identity at
    init (zero-init FiLM) and at intensity=0, so it is resumable from AE_style_v2
    and CFG/null-safe.
    """
    def __init__(self, *, harm_cond_dim: int = 256, harm_film_start_frac: float = 0.5,
                 harm_film_scale_limit: float = 1.0, harm_film_shift_limit: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        dim = self.emb_dim
        self.chords_conditioner = ChordsConditioner(harm_cond_dim, dim)
        layer_types = self.attn_layers.layer_types
        num_blocks = sum(1 for t in layer_types if t == 'a')
        start_block = int(num_blocks * harm_film_start_frac)
        mod_inds: List[int] = []
        block_idx = -1
        for ind, t in enumerate(layer_types):
            if t == 'a':
                block_idx += 1
            if t in ('a', 'f') and block_idx >= start_block:
                mod_inds.append(ind)
        self.harm_film = HarmonyFiLM(harm_cond_dim, dim, mod_inds,
                                     scale_limit=harm_film_scale_limit,
                                     shift_limit=harm_film_shift_limit)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        return_intermediates: bool = False,
        return_hidden: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
        **kwargs
    ):
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)
        x = self.input_proj(torch.cat([pitch, button], dim=-1))
        x = self.emb_dropout(x)

        film_table = None
        film_intensity = None
        if harm_fields is not None:
            c = self.chords_conditioner(harm_fields)                     # [B,T,d_cond]
            film_intensity = harm_fields['intensity'].float().unsqueeze(-1)  # [B,T,1]
            film_table = self.harm_film(c, film_intensity)               # {ind:(scale,shift)}
            if film_debug:
                print(f"[film] ||c||={c[:, -1].norm().item():.3f} "
                      f"n_chord_pcs_last={int(harm_fields['chroma'][:, -1].sum(-1).max().item())} "
                      f"intensity_last={float(film_intensity[:, -1].mean().item()):.3f}")

        x, intermediates = self.attn_layers(
            x, context=style_context, context_mask=style_context_mask,
            mask=mask, mems=mems, cache=cache, return_hiddens=True,
            seq_start_pos=seq_start_pos,
            film_table=film_table, film_intensity=film_intensity,
            film_gain=film_gain, film_debug=film_debug, **kwargs
        )

        logits = self.to_logits(x)
        if return_hidden:
            return logits, x
        if return_intermediates:
            return logits, intermediates
        return logits


class AE_style_chords(AE_style):
    """AE_style + SOUNDING-CHORD conditioning (a simpler AE_style_harm).

    Inherits the style cross-attention + button encoder unchanged. Adds ONLY:
      - per-note chord-tone AdaLN-Zero FiLM in the decoder (teacher-forced on the
        channel-4 chroma + bass during training);
      - intensity dropout (intensity -> 0) to train the unconditional branch for
        classifier-free guidance / release.

    Unlike AE_style_harm there is NO ChordPlanner, NO MovementClassifier and NO
    auxiliary factor heads: the conditioning signal is the actual chord tones from
    channel 4 (reliable), not the noisy analyzer movement / factor labels, so the
    model is conditioned directly on the chord the performer supplies. Losses are
    the base AE_style losses + the optional FiLM magnitude penalty.
    """
    HARM_FIELDS = ('chroma', 'bass_pc', 'intensity')

    def __init__(self, encoder: nn.Module, decoder: nn.Module,
                 style_encoder: nn.Module, cfg: Optional[Dict[str, Any]] = None):
        super().__init__(encoder, decoder, style_encoder, cfg)
        c = self.cfg
        self.harmony_drop_prob = c.get('harmony_drop_prob', 0.3)
        self.w_film_reg = c.get('loss_film_reg', 0.0)
        self.pc_bias_weight = c.get('pc_bias_weight', 0.0)
        self._last_harm_terms: Dict[str, Tuple[float, Tensor]] = {}

    # ------------------------------------------------------------------ #
    def _slice_harm(self, note_tokens: Dict[str, Tensor], sl) -> Dict[str, Tensor]:
        return {k: note_tokens[k][:, sl] for k in self.HARM_FIELDS if k in note_tokens}

    def _augment_harm(self, harm: Dict[str, Tensor]) -> Dict[str, Tensor]:
        harm = dict(harm)
        if not harm or 'intensity' not in harm:
            return harm
        if self.training and self.harmony_drop_prob > 0:
            _ref: Tensor = harm['intensity']
            B: int = _ref.shape[0]
            keep = (torch.rand(B, 1, device=_ref.device) >= self.harmony_drop_prob).float()
            harm['intensity'] = harm['intensity'].float() * keep
        return harm

    # ------------------------------------------------------------------ #
    def _decode_with_conditioning(self, decoder_context, style_context,
                                  style_context_mask, note_tokens):
        """Chord-conditioned decode: FiLM teacher-forced on the channel-4 chroma +
        bass. The only extra loss term is the optional FiLM magnitude penalty."""
        harm = self._augment_harm(self._slice_harm(note_tokens, slice(1, None)))
        logits = self.decoder(
            decoder_context, style_context=style_context,
            style_context_mask=style_context_mask, harm_fields=harm)

        terms: Dict[str, Tuple[float, Tensor]] = {}
        if self.w_film_reg > 0:
            terms['loss_film_reg'] = (self.w_film_reg, self.decoder.harm_film.last_penalty)
        self._last_harm_terms = terms
        return logits, terms

    def forward(self, note_tokens: Dict[str, Tensor]):
        loss, acc = super().forward(note_tokens)
        for name, (w, val) in self._last_harm_terms.items():
            loss['loss_total'] = loss['loss_total'] + w * val
            loss[name] = val
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        cfg_weight: float = 1.0,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        pc_bias_chroma: Optional[Tensor] = None,
        pc_bias_weight: Optional[float] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
    ) -> Tuple[int, LayerIntermediates]:
        """Generate the next pitch with optional classifier-free guidance and an
        optional soft pitch-class logit bias.

        cfg_weight > 1 amplifies chord adherence via
        logits = logits_uncond + w * (logits_cond - logits_uncond)  — the knob
        that maps onto press depth / insistence in the reins metaphor.
        NOTE: CFG runs two decoder passes; use it with the KV cache disabled
        (cache=None) so the unconditional pass does not corrupt the cache.

        pc_bias_chroma [B,12] (or [12]) adds w_pc * chroma[pc(pitch)] to the
        logits. Like AE_style_move (and unlike AE_style_harm) the bias is NOT
        scaled by intensity: the chord model trains with intensity=1 everywhere,
        so intensity is the CFG / release gate, not a per-note bias scale.
        """
        b = self.quantizer.discrete_to_real(note_tokens['button'])
        if cache is not None:
            decoder_context = {'pitch': note_tokens['pitch'][:, -2:-1], 'button': b[:, -1:]}
            hsl = slice(-1, None)
        else:
            decoder_context = {'pitch': note_tokens['pitch'][:, :-1], 'button': b[:, 1:]}
            hsl = slice(1, None)

        harm = None
        if harm_fields is not None:
            harm = {k: harm_fields[k][:, hsl] for k in self.HARM_FIELDS if k in harm_fields}

        def run(h, c):
            logits, inter = self.decoder(
                decoder_context, style_context=style_context,
                style_context_mask=style_context_mask, harm_fields=h,
                return_intermediates=True, cache=c, seq_start_pos=None,
                film_gain=film_gain, film_debug=film_debug)
            return logits[:, -1], inter

        if harm is not None and cfg_weight != 1.0:
            logits_c, inter = run(harm, cache)
            h0 = dict(harm); h0['intensity'] = torch.zeros_like(harm['intensity'].float())
            logits_u, _ = run(h0, cache)
            logits = logits_u + cfg_weight * (logits_c - logits_u)
        else:
            logits, inter = run(harm, cache)

        # --- Optional soft pitch-class logit bias (Tonnetz-step layering) ---
        w_pc = self.pc_bias_weight if pc_bias_weight is None else pc_bias_weight
        if pc_bias_chroma is not None and w_pc != 0.0:
            chroma = pc_bias_chroma.float().to(logits.device)
            if chroma.dim() == 1:
                chroma = chroma.unsqueeze(0)                              # [1,12]
            pc_idx = torch.arange(logits.shape[-1], device=logits.device) % 12  # [V]
            logits = logits + w_pc * chroma[:, pc_idx]

        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item(), inter


class RomanConditioner(nn.Module):
    """Embed the per-note ROMAN-DERIVED harmony MOVEMENT class (+ NULL) + intensity
    into a single per-timestep conditioning vector consumed by HarmonyFiLM.

    The movement analogue of ChordsConditioner: instead of the channel-4 chroma +
    bass it encodes ONE discrete class in {STABLE, TENSION, RESOLVE, MODULATE,
    COLOR, NULL} (NUM_ROMAN_MOVEMENTS entries) reduced from the roman-numeral
    label per chord transition (see roman_movement.py and
    docs/roman_numeral/film_conditioning_architecture.md). NULL is the default
    "no constraint" state and the CFG unconditioned branch; intensity gates the
    FiLM strength (release / CFG)."""
    def __init__(self, d_cond: int, dim: int):
        super().__init__()
        self.move_emb = nn.Embedding(NUM_ROMAN_MOVEMENTS, d_cond)   # 5 movements + NULL
        self.scalar_proj = nn.Linear(1, d_cond)                    # intensity
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, d_cond))
        # Keep the FiLM projection input scale stable across movement states;
        # mirrors the LayerNorm in ChordsConditioner / MoveConditioner.
        self.norm = nn.LayerNorm(d_cond)

    def forward(self, h: Dict[str, Tensor]) -> Tensor:
        c = self.move_emb(h['roman_move'].long())
        c = c + self.scalar_proj(h['intensity'].float().unsqueeze(-1))
        return self.norm(self.out(c))


class Decoder_no_dtime_style_roman(Decoder_no_dtime_style):
    """Decoder_no_dtime_style + roman-movement AdaLN-Zero FiLM.

    Structurally identical to Decoder_no_dtime_style_chords (upper self-attn 'a'
    and feed-forward 'f' sub-layers are FiLM-modulated), but conditioned on the
    roman-derived 5-class harmony movement (+ NULL) via RomanConditioner instead
    of the channel-4 chroma + bass. Identity at init (zero-init FiLM) and at
    intensity=0, so it is resumable from AE_style_v2 and CFG/null-safe.
    """
    def __init__(self, *, harm_cond_dim: int = 256, harm_film_start_frac: float = 0.5,
                 harm_film_scale_limit: float = 1.0, harm_film_shift_limit: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        dim = self.emb_dim
        self.roman_conditioner = RomanConditioner(harm_cond_dim, dim)
        layer_types = self.attn_layers.layer_types
        num_blocks = sum(1 for t in layer_types if t == 'a')
        start_block = int(num_blocks * harm_film_start_frac)
        mod_inds: List[int] = []
        block_idx = -1
        for ind, t in enumerate(layer_types):
            if t == 'a':
                block_idx += 1
            if t in ('a', 'f') and block_idx >= start_block:
                mod_inds.append(ind)
        self.harm_film = HarmonyFiLM(harm_cond_dim, dim, mod_inds,
                                     scale_limit=harm_film_scale_limit,
                                     shift_limit=harm_film_shift_limit)

    def forward(
        self,
        past_tokens: Dict[str, Tensor],
        style_context: Optional[Tensor] = None,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        return_intermediates: bool = False,
        return_hidden: bool = False,
        mask: Optional[Tensor] = None,
        mems: Optional[List[Tensor]] = None,
        seq_start_pos: Optional[Tensor] = None,
        cache: Optional[LayerIntermediates] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
        **kwargs
    ):
        pitch = self.pitch_emb(past_tokens['pitch'])
        button = past_tokens['button'].float().unsqueeze(-1)
        x = self.input_proj(torch.cat([pitch, button], dim=-1))
        x = self.emb_dropout(x)

        film_table = None
        film_intensity = None
        if harm_fields is not None:
            c = self.roman_conditioner(harm_fields)                      # [B,T,d_cond]
            film_intensity = harm_fields['intensity'].float().unsqueeze(-1)  # [B,T,1]
            film_table = self.harm_film(c, film_intensity)               # {ind:(scale,shift)}
            if film_debug:
                print(f"[film] ||c||={c[:, -1].norm().item():.3f} "
                      f"roman_move_last={int(harm_fields['roman_move'][:, -1].max().item())} "
                      f"intensity_last={float(film_intensity[:, -1].mean().item()):.3f}")

        x, intermediates = self.attn_layers(
            x, context=style_context, context_mask=style_context_mask,
            mask=mask, mems=mems, cache=cache, return_hiddens=True,
            seq_start_pos=seq_start_pos,
            film_table=film_table, film_intensity=film_intensity,
            film_gain=film_gain, film_debug=film_debug, **kwargs
        )

        logits = self.to_logits(x)
        if return_hidden:
            return logits, x
        if return_intermediates:
            return logits, intermediates
        return logits


class AE_style_roman(AE_style):
    """AE_style + ROMAN-MOVEMENT conditioning (a variation of AE_style_chords).

    Conditions the decoder FiLM on the roman-derived 5-class harmony MOVEMENT
    (STABLE / TENSION / RESOLVE / MODULATE / COLOR) plus a NULL "no constraint"
    default, reduced deterministically from the roman-numeral labels per chord
    transition (roman_movement.py) and driven at inference by 5 user buttons
    (docs/roman_numeral/film_conditioning_architecture.md).

    Mirrors AE_style_chords exactly EXCEPT the conditioning signal: a discrete
    movement-class embedding (RomanConditioner) instead of the channel-4 chroma +
    bass. This minimal first cut keeps ONLY the movement-embedding FiLM +
    intensity dropout for CFG / release; the spec's aux heads (chroma / movement)
    and NULL-dominant span sampling are deliberate follow-ons. Zero-init FiLM =>
    identity at start, so it warm-starts from AE_style_v2; intensity=0 recovers
    the base model (the CFG unconditioned branch = NULL / released button).
    """
    HARM_FIELDS = ('roman_move', 'intensity')

    def __init__(self, encoder: nn.Module, decoder: nn.Module,
                 style_encoder: nn.Module, cfg: Optional[Dict[str, Any]] = None):
        super().__init__(encoder, decoder, style_encoder, cfg)
        c = self.cfg
        self.harmony_drop_prob = c.get('harmony_drop_prob', 0.3)
        self.w_film_reg = c.get('loss_film_reg', 0.0)
        self.pc_bias_weight = c.get('pc_bias_weight', 0.0)
        self._last_harm_terms: Dict[str, Tuple[float, Tensor]] = {}

    # ------------------------------------------------------------------ #
    def _slice_harm(self, note_tokens: Dict[str, Tensor], sl) -> Dict[str, Tensor]:
        return {k: note_tokens[k][:, sl] for k in self.HARM_FIELDS if k in note_tokens}

    def _augment_harm(self, harm: Dict[str, Tensor]) -> Dict[str, Tensor]:
        harm = dict(harm)
        if not harm or 'intensity' not in harm:
            return harm
        if self.training and self.harmony_drop_prob > 0:
            _ref: Tensor = harm['intensity']
            B: int = _ref.shape[0]
            keep = (torch.rand(B, 1, device=_ref.device) >= self.harmony_drop_prob).float()
            harm['intensity'] = harm['intensity'].float() * keep
        return harm

    # ------------------------------------------------------------------ #
    def _decode_with_conditioning(self, decoder_context, style_context,
                                  style_context_mask, note_tokens):
        """Roman-movement-conditioned decode: FiLM teacher-forced on the roman
        movement class. The only extra loss term is the optional FiLM penalty."""
        harm = self._augment_harm(self._slice_harm(note_tokens, slice(1, None)))
        logits = self.decoder(
            decoder_context, style_context=style_context,
            style_context_mask=style_context_mask, harm_fields=harm)

        terms: Dict[str, Tuple[float, Tensor]] = {}
        if self.w_film_reg > 0:
            terms['loss_film_reg'] = (self.w_film_reg, self.decoder.harm_film.last_penalty)
        self._last_harm_terms = terms
        return logits, terms

    def forward(self, note_tokens: Dict[str, Tensor]):
        loss, acc = super().forward(note_tokens)
        for name, (w, val) in self._last_harm_terms.items():
            loss['loss_total'] = loss['loss_total'] + w * val
            loss[name] = val
        return loss, acc

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def gen_pitch_token(
        self,
        note_tokens: Dict[str, Tensor],
        style_context: Tensor,
        style_context_mask: Optional[Tensor] = None,
        harm_fields: Optional[Dict[str, Tensor]] = None,
        cfg_weight: float = 1.0,
        temperature: float = 1.0,
        cache: Optional[LayerIntermediates] = None,
        pc_bias_chroma: Optional[Tensor] = None,
        pc_bias_weight: Optional[float] = None,
        film_gain: float = 1.0,
        film_debug: bool = False,
    ) -> Tuple[int, LayerIntermediates]:
        """Generate the next pitch with optional classifier-free guidance.

        The CFG unconditioned branch sets intensity=0 (FiLM identity => the base
        style model = the NULL / released-button marginal), so
        logits = logits_uncond + w * (logits_cond - logits_uncond), w>1 amplifies
        adherence to the requested harmony movement — the knob that maps onto
        press depth / insistence in the reins metaphor. Set
        harm_fields['roman_move'] = RMOVE_NULL for the released-button state.
        NOTE: CFG runs two decoder passes; use it with the KV cache disabled
        (cache=None) so the unconditional pass does not corrupt the cache.

        pc_bias_chroma [B,12] (or [12]) optionally adds w_pc * chroma[pc(pitch)]
        to the logits (soft pitch-class layering); off by default.
        """
        b = self.quantizer.discrete_to_real(note_tokens['button'])
        if cache is not None:
            decoder_context = {'pitch': note_tokens['pitch'][:, -2:-1], 'button': b[:, -1:]}
            hsl = slice(-1, None)
        else:
            decoder_context = {'pitch': note_tokens['pitch'][:, :-1], 'button': b[:, 1:]}
            hsl = slice(1, None)

        harm = None
        if harm_fields is not None:
            harm = {k: harm_fields[k][:, hsl] for k in self.HARM_FIELDS if k in harm_fields}

        def run(h, c):
            logits, inter = self.decoder(
                decoder_context, style_context=style_context,
                style_context_mask=style_context_mask, harm_fields=h,
                return_intermediates=True, cache=c, seq_start_pos=None,
                film_gain=film_gain, film_debug=film_debug)
            return logits[:, -1], inter

        if harm is not None and cfg_weight != 1.0:
            logits_c, inter = run(harm, cache)
            h0 = dict(harm); h0['intensity'] = torch.zeros_like(harm['intensity'].float())
            logits_u, _ = run(h0, cache)
            logits = logits_u + cfg_weight * (logits_c - logits_u)
        else:
            logits, inter = run(harm, cache)

        # --- Optional soft pitch-class logit bias (Tonnetz-step layering) ---
        w_pc = self.pc_bias_weight if pc_bias_weight is None else pc_bias_weight
        if pc_bias_chroma is not None and w_pc != 0.0:
            chroma = pc_bias_chroma.float().to(logits.device)
            if chroma.dim() == 1:
                chroma = chroma.unsqueeze(0)                              # [1,12]
            pc_idx = torch.arange(logits.shape[-1], device=logits.device) % 12  # [V]
            logits = logits + w_pc * chroma[:, pc_idx]

        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1)
        return next_token.item(), inter
