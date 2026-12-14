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
import math
from types import SimpleNamespace

import pytest
import torch

from nemo.collections.tts.models import easy_magpietts_align_aware as mod

PAD, BOS, EOS, STAR, TOK, V = 0, 1, 2, 21, 5, 30
# logits favour PAD, so PAD positions have a small cross-entropy (cp) and every other position a large one (co): PAD handling changes the loss
CP = -math.log(math.exp(5) / (math.exp(5) + V - 1))
CO = -math.log(1 / (math.exp(5) + V - 1))


def _loss(cfg, tgt, training=True):
    cls = [c for c in vars(mod).values() if isinstance(c, type) and hasattr(c, "_phoneme_weights")][0]
    s = SimpleNamespace(
        cfg=cfg,
        training=training,
        phoneme_stacking_factor=1,
        phoneme_vocab_size=V,
        phoneme_tokenizer=SimpleNamespace(pad=PAD),
        cross_entropy_loss=torch.nn.CrossEntropyLoss(reduction="none"),
    )
    s._phoneme_weights = lambda: cls._phoneme_weights(s)
    s._phoneme_pad_excluded = lambda: cls._phoneme_pad_excluded(s)
    logits = torch.zeros(1, len(tgt), V)
    logits[..., PAD] = 5.0
    loss, _ = cls.compute_phoneme_loss(s, logits, torch.tensor([[tgt]]), torch.tensor([len(tgt)]))
    return loss.item()


A = [PAD, PAD, BOS, TOK, STAR, STAR, EOS]  # 2 PAD, 5 others
B = [PAD, PAD, BOS, TOK, TOK, PAD, EOS]  # fill = PAD: 3 PAD, 4 others


@pytest.fixture(autouse=True)
def _no_breakpoint(monkeypatch):
    monkeypatch.setenv("PYTHONBREAKPOINT", "0")


@pytest.mark.unit
def test_default_is_plain_mean():
    assert _loss({}, A) == pytest.approx((2 * CP + 5 * CO) / 7, rel=1e-5)


@pytest.mark.unit
def test_legacy_fill_pad_weight_keeps_pad_in_denominator():
    # PAD and `*` weight 0: only BOS, TOK, EOS scored, over all 7 valid positions
    assert _loss({"phoneme_fill_pad_weight": 0.0}, A) == pytest.approx(3 * CO / 7, rel=1e-5)


@pytest.mark.unit
def test_pad_weight_zero_leaves_denominator_fill_still_scored():
    assert _loss({"phoneme_pad_weight": 0.0}, A) == pytest.approx(CO, rel=1e-5)  # 5 CO over 5


@pytest.mark.unit
def test_pad_and_fill_weights_are_separate():
    assert _loss({"phoneme_pad_weight": 0.0, "phoneme_fill_weight": 0.5}, A) == pytest.approx(4 * CO / 5, rel=1e-5)


@pytest.mark.unit
def test_fill_is_pad_weight_zero_matches_quan_mask():
    cfg = {"phoneme_fill_id": PAD, "phoneme_fill_pad_weight": 0.0}
    assert _loss(cfg, B) == pytest.approx(CO, rel=1e-5)  # 4 CO over 4


@pytest.mark.unit
def test_validation_excludes_pad_when_training_does():
    # val: no re-weighting, but PAD is out of numerator and denominator too
    assert _loss({"phoneme_pad_weight": 0.0}, A, training=False) == pytest.approx(CO, rel=1e-5)
    assert _loss({"phoneme_fill_id": PAD, "phoneme_fill_pad_weight": 0.0}, B, training=False) == pytest.approx(
        CO, rel=1e-5
    )
    # pad weight 0 with other weights: validation stays unweighted for tokens and `*`
    cfg = {"phoneme_pad_weight": 0.0, "phoneme_fill_weight": 0.5, "phoneme_token_weight": 2.0}
    assert _loss(cfg, A, training=False) == pytest.approx(CO, rel=1e-5)


@pytest.mark.unit
def test_validation_unchanged_without_pad_exclusion():
    # legacy weight 0 with a `*` fill: validation is the plain mean over all valid positions
    assert _loss({"phoneme_fill_pad_weight": 0.0}, A, training=False) == pytest.approx((2 * CP + 5 * CO) / 7, rel=1e-5)
