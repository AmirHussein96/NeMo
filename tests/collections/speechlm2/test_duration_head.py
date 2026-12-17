# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""Optional phrase-duration head: labels from the dataset, alignment with the prompt prefix, and the loss."""
from types import MethodType, SimpleNamespace

import pytest
import torch
from lhotse import SupervisionSegment, compute_num_frames
from omegaconf import DictConfig

from nemo.collections.speechlm2.data.s2s_st_dataset_concat_v1_3 import (
    _duration_row,
    build_token_channel,
    collate_token_channel,
)
from nemo.collections.speechlm2.models.nemotron_voicetranslate_stt_model import (
    NemotronVoiceTranslateSTT as M,
    _pool_number_tokens,
)

FRAME = 0.08
PAD, END, BOS, EOS = 0, 2, 3, 4


class _FakeTokenizer:
    bos, eos, pad, unk_id = BOS, EOS, PAD, None

    def __init__(self):
        self.vocab = {"*": END}

    def text_to_ids(self, text):
        # words become one token each; digit strings become one token per digit (ids 100+digit)
        if text.isdigit():
            return [100 + int(c) for c in text]
        return [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in text.split()]


def _cut(sups, duration):
    segs = [
        SupervisionSegment(id=f"s{i}", recording_id="r", start=s, duration=e - s, text=t, speaker="agent")
        for i, (s, e, t) in enumerate(sups)
    ]
    return SimpleNamespace(id="c", duration=duration, sampling_rate=16000, supervisions=segs)


@pytest.mark.unit
def test_windows_match_bos_frames_and_phrase_length():
    windows = []
    toks = build_token_channel(
        _cut([(1.0, 2.0, "a b"), (3.0, 3.4, "c")], 5.0), _FakeTokenizer(), FRAME, {"agent"}, pad_id=PAD, windows=windows
    )
    bos_frames = (toks == BOS).nonzero().flatten().tolist()
    assert [w[0] for w in windows] == bos_frames
    f = lambda sec: compute_num_frames(sec, FRAME, 16000)
    assert windows == [(f(1.0), f(2.0)), (f(3.0), f(3.4))]


@pytest.mark.unit
def test_duration_row_has_phrase_length_only_on_bos_frame():
    row = _duration_row([(3, 10), (12, 14)], 20)
    assert row.tolist() == [0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 2] + [0] * 7


@pytest.mark.unit
def test_collate_returns_durations_aligned_with_tokens_and_default_is_unchanged():
    cuts = [_cut([(1.0, 2.0, "a b")], 3.0), _cut([(0.5, 1.0, "c")], 2.0)]
    tok = _FakeTokenizer()
    two = collate_token_channel(cuts, tok, FRAME, {"agent"})
    three = collate_token_channel(cuts, tok, FRAME, {"agent"}, return_durations=True)
    assert len(two) == 2 and len(three) == 3
    assert torch.equal(two[0], three[0])
    tokens, _, dur = three
    assert dur.shape == tokens.shape
    assert torch.equal(dur > 0, tokens == BOS)  # the label sits exactly on the BOS frames


def _stub(n_max=30, hidden=32):
    emb = torch.nn.Embedding(200, hidden)
    stub = SimpleNamespace(
        cfg=DictConfig({"duration_max_frames": n_max, "duration_head_detach": True}),
        tokenizer=_FakeTokenizer(),
        embed_tokens=emb,
        device=torch.device("cpu"),
        text_pad_id=PAD,
        text_bos_id=BOS,
        duration_proj=torch.nn.Linear(hidden, hidden),
        duration_class_mlp=torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden)
        ),
        _duration_token_cache={},
    )
    stub._duration_class_embeddings = MethodType(M._duration_class_embeddings, stub)
    return stub


@pytest.mark.unit
def test_align_duration_labels_shifts_by_prompt_length():
    stub = SimpleNamespace()
    batch = {
        "duration_labels": torch.tensor([[0, 5, 0, 0], [0, 0, 7, 0]]),
        "prompt_tokens": torch.zeros(2, 3, dtype=torch.long),
        "prompt_token_lens": torch.tensor([0, 2]),
    }
    target = torch.zeros(2, 6, dtype=torch.long)
    out = M._align_duration_labels(stub, batch, target)
    assert out.tolist() == [[0, 5, 0, 0, 0, 0], [0, 0, 0, 0, 7, 0]]


@pytest.mark.unit
def test_pooling_distinguishes_digit_order():
    emb = torch.randn(2, 2, 8)
    pooled = _pool_number_tokens(torch.stack([emb[0], emb[0].flip(0)]), torch.tensor([2, 2]))
    assert not torch.allclose(pooled[0], pooled[1])


@pytest.mark.unit
def test_duration_loss_only_at_bos_steps_and_learns():
    torch.manual_seed(0)
    stub = _stub()
    # one row of 6 steps; BOS predicted at steps 1 and 4 with lengths 7 and 12; step 2 has a stray label (ignored)
    labels = torch.tensor([[0, 7, 3, 0, 12, 0]])
    text_labels = torch.tensor([[PAD, BOS, 11, PAD, BOS, PAD]])
    inputs = {"duration_labels": labels, "text_labels": text_labels, "seq_mask": torch.ones(1, 6, 1, dtype=torch.bool)}
    hidden = torch.randn(1, 6, 32)
    loss, stats = M._duration_loss(stub, hidden, inputs)
    assert stats["duration_num_phrases"] == 2
    assert loss.item() > 0 and torch.isfinite(loss)
    assert loss.item() == pytest.approx(torch.log(torch.tensor(30.0)).item(), abs=1.5)  # near chance at init
    opt = torch.optim.Adam(
        list(stub.duration_proj.parameters()) + list(stub.duration_class_mlp.parameters()), lr=1e-2
    )
    for _ in range(300):
        opt.zero_grad()
        l, st = M._duration_loss(stub, hidden, inputs)
        l.backward()
        opt.step()
    assert st["duration_loss"] < 0.5 * loss.item()
    assert st["duration_mae_frames"] < 1.0


@pytest.mark.unit
def test_duration_loss_none_without_bos_and_respects_mask():
    stub = _stub()
    inputs = {
        "duration_labels": torch.tensor([[0, 5, 0]]),
        "text_labels": torch.tensor([[PAD, BOS, PAD]]),
        "seq_mask": torch.tensor([[[True], [False], [True]]]),
    }
    assert M._duration_loss(stub, torch.randn(1, 3, 32), inputs) == (None, None)


@pytest.mark.unit
def test_all_numbers_have_distinct_class_embeddings_with_one_token_per_digit():
    # The Nemotron tokenizer splits numbers into single digits; a weighted MEAN made 1 / 11 / 111, 2 / 22 / 222 ... identical.
    stub = _stub(n_max=750)
    table = stub._duration_class_embeddings()
    assert table.shape[0] == 750  # raw pooled embeddings, before the class MLP
    assert torch.unique(table.detach().round(decimals=5), dim=0).shape[0] == 750
