# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from types import SimpleNamespace

import pytest
import torch
from omegaconf import DictConfig

from nemo.collections.tts.data.text_to_speech_dataset_lhotse_align_aware import _timing_row, build_token_channel
from nemo.collections.tts.models.easy_magpietts_align_aware import EasyMagpieTTSAlignAwareModel, _pool_number_tokens

BOS, EOS, FILL, PAD = 900, 901, 21, 0


def _layout(duration, phrases, tokens):
    sups = [SimpleNamespace(speaker="agent", start=s, end=e, duration=e - s, text=t) for s, e, t in phrases]
    cut = SimpleNamespace(id="t", duration=duration, sampling_rate=16000, supervisions=sups)
    windows = []
    row = build_token_channel(
        cut, 0.08, {"agent"}, lambda sup, i: tokens[sup.text], BOS, EOS, FILL, PAD, sentence_text_fn=lambda s: s.text, windows=windows
    )
    return row, windows


@pytest.mark.unit
def test_timing_counts_down_inside_each_phrase_and_is_zero_in_silence():
    # frames of 0.08 s: phrase A = frames 2..6 (5 frames), silence 7..9, phrase B = frames 10..13 (4 frames)
    row, windows = _layout(1.12, [(0.16, 0.56, "A"), (0.8, 1.12, "B.")], {"A": [1, 2], "B.": [3]})
    timing = _timing_row(windows, len(row), 250).tolist()
    assert timing == [0, 0, 5, 4, 3, 2, 1, 0, 0, 0, 4, 3, 2, 1]


@pytest.mark.unit
def test_timing_starts_exactly_on_the_phrase_bos_frames():
    row, windows = _layout(1.12, [(0.16, 0.56, "A"), (0.8, 1.12, "B.")], {"A": [1, 2], "B.": [3]})
    timing = _timing_row(windows, len(row), 250)
    bos_frames = (row == BOS).nonzero().flatten().tolist()
    assert bos_frames == [first for first, _ in windows]
    assert all(int(timing[f]) == end - f for f, (_, end) in zip(bos_frames, windows))


@pytest.mark.unit
def test_timing_is_clipped_to_the_maximum():
    assert _timing_row([(0, 10)], 10, 4).tolist() == [4, 4, 4, 4, 4, 4, 4, 3, 2, 1]


@pytest.mark.unit
def test_number_pooling_depends_on_the_token_order():
    a, b = torch.randn(8), torch.randn(8)
    emb = torch.stack([torch.stack([a, b]), torch.stack([b, a])])  # "12" vs "21" style: same tokens, other order
    pooled = _pool_number_tokens(emb, torch.tensor([2, 2]))
    assert not torch.allclose(pooled[0], pooled[1])


@pytest.mark.unit
def test_number_pooling_ignores_padding_tokens():
    a, b = torch.randn(8), torch.randn(8)
    short = torch.stack([a, torch.full((8,), 99.0)]).unsqueeze(0)  # one real token + padding
    assert torch.allclose(_pool_number_tokens(short, torch.tensor([1]))[0], a)
    two = torch.stack([a, b]).unsqueeze(0)
    assert torch.allclose(_pool_number_tokens(two, torch.tensor([2]))[0], (a * 1 + b * 2) / 3)


@pytest.mark.unit
def test_timing_row_without_a_maximum_does_not_clip():
    assert _timing_row([(0, 1200)], 1200, None)[:2].tolist() == [1200, 1199]


class _FakeTokenizer:
    pad = 0

    pad = 0

    def encode(self, text, tokenizer_name):  # one token per character: "12" -> [1, 2]
        return [int(c) + 1 for c in text]


class _FakeModel:
    """Just what `_timing_text_embeddings` touches."""

    dtype = torch.float32

    def __init__(self):
        self.cfg = DictConfig({"embedding_dim": 8, "timing_tokenizer_name": "x"})
        self.tokenizer = _FakeTokenizer()
        self._timing_token_cache = {}
        self.table = torch.nn.Embedding(12, 8, padding_idx=0)

    def embed_text_tokens(self, token_ids, text_lens=None):
        return self.table(token_ids)


@pytest.mark.unit
def test_text_timing_embeds_any_number_zero_is_zero_and_order_matters():
    model = _FakeModel()
    ids = torch.tensor([[0, 12, 21, 12, 5000, 0]])
    out = EasyMagpieTTSAlignAwareModel._timing_text_embeddings(model, ids)
    assert out.shape == (1, 6, 8)
    assert torch.all(out[0, 0] == 0) and torch.all(out[0, 5] == 0)  # no phrase
    assert torch.allclose(out[0, 1], out[0, 3])  # the same number, the same vector
    assert not torch.allclose(out[0, 1], out[0, 2])  # "12" != "21"
    assert torch.any(out[0, 4] != 0)  # 5000: no maximum


@pytest.mark.unit
def test_text_timing_embedding_passes_gradients_to_the_text_embedding():
    model = _FakeModel()
    EasyMagpieTTSAlignAwareModel._timing_text_embeddings(model, torch.tensor([[3, 4]])).sum().backward()
    assert model.table.weight.grad is not None and model.table.weight.grad.abs().sum() > 0


class _DigitsModel(_FakeModel):
    """Just what `_timing_digit_embeddings` touches (3 slots, small MLP)."""

    def __init__(self):
        super().__init__()
        self.timing_digit_slots = 3
        self.timing_digit_mlp = torch.nn.Sequential(torch.nn.Linear(27, 8), torch.nn.GELU(), torch.nn.Linear(8, 8))


@pytest.mark.unit
def test_digits_timing_has_no_collisions_zero_is_zero_and_order_matters():
    model = _DigitsModel()
    numbers = list(range(1, 751))
    out = EasyMagpieTTSAlignAwareModel._timing_digit_embeddings(model, torch.tensor([numbers + [0]]))
    assert torch.all(out[0, -1] == 0)  # no phrase
    assert torch.unique(out[0, :-1].detach().round(decimals=5), dim=0).shape[0] == 750  # "1" / "11" / "111" and "112" / "221" all differ
    out2 = EasyMagpieTTSAlignAwareModel._timing_digit_embeddings(model, torch.tensor([[12, 21, 12]]))
    assert torch.allclose(out2[0, 0], out2[0, 2]) and not torch.allclose(out2[0, 0], out2[0, 1])


@pytest.mark.unit
def test_digits_timing_passes_gradients_to_text_embedding_and_mlp():
    model = _DigitsModel()
    EasyMagpieTTSAlignAwareModel._timing_digit_embeddings(model, torch.tensor([[3, 41]])).sum().backward()
    assert model.table.weight.grad.abs().sum() > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.timing_digit_mlp[0].parameters())
