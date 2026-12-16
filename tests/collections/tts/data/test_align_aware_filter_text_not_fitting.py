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

from nemo.collections.tts.data.text_to_speech_dataset_lhotse_align_aware import build_token_channel

BOS, EOS, FILL, PAD = 900, 901, 21, 0


def _row(duration, phrases, tokens, drop):
    sups = [SimpleNamespace(speaker="agent", start=s, end=e, duration=e - s, text=t) for s, e, t in phrases]
    cut = SimpleNamespace(id="t", duration=duration, sampling_rate=16000, supervisions=sups)
    return build_token_channel(
        cut, 0.08, {"agent"}, lambda sup, i: tokens[sup.text], BOS, EOS, FILL, PAD, sentence_text_fn=lambda s: s.text, drop_if_not_fit=drop
    )


@pytest.mark.unit
def test_text_that_fits_is_kept_and_identical_with_or_without_the_flag():
    args = (1.6, [(0.4, 1.6, "A.")], {"A.": [1, 2, 3]})
    assert _row(*args, drop=True).tolist() == _row(*args, drop=False).tolist()


@pytest.mark.unit
def test_tokens_carried_to_the_next_phrase_drop_the_cut():
    args = (1.2, [(0.0, 0.4, "A"), (0.4, 1.2, "B.")], {"A": [1, 2, 3, 4, 5, 6, 7], "B.": [8, 9]})
    assert _row(*args, drop=False) is not None and _row(*args, drop=True) is None


@pytest.mark.unit
def test_tokens_dropped_after_the_last_phrase_drop_the_cut():
    args = (0.4, [(0.0, 0.4, "A.")], {"A.": list(range(1, 30))})
    assert _row(*args, drop=False) is not None and _row(*args, drop=True) is None


@pytest.mark.unit
def test_token_overwritten_by_the_final_eos_drops_the_cut():
    # 2 frames: BOS on frame 0, the only token on frame 1 = the last frame, where the EOS overwrites it
    args = (0.16, [(0.0, 0.16, "A.")], {"A.": [1]})
    assert _row(*args, drop=False) is not None and _row(*args, drop=True) is None


@pytest.mark.unit
def test_phrase_without_frames_but_with_tokens_drops_the_cut():
    # the second phrase starts and ends on the same frame as the first one ends: no frame for its BOS
    args = (0.8, [(0.0, 0.8, "A"), (0.8, 0.8, "B.")], {"A": [1], "B.": [2]})
    assert _row(*args, drop=True) is None


@pytest.mark.unit
def test_without_a_sentence_function_only_the_final_eos_remains():
    sups = [SimpleNamespace(speaker="agent", start=s, end=e, duration=e - s, text=x) for s, e, x in [(0.0, 0.8, "A."), (0.8, 1.6, "B.")]]
    cut = SimpleNamespace(id="t", duration=1.6, sampling_rate=16000, supervisions=sups)
    toks = {"A.": [1, 2], "B.": [3]}
    args = (cut, 0.08, {"agent"}, lambda sup, i: toks[sup.text], BOS, EOS, FILL, PAD)
    with_eos = build_token_channel(*args, sentence_text_fn=lambda sup: sup.text).tolist()
    without = build_token_channel(*args, sentence_text_fn=None).tolist()
    assert with_eos.count(EOS) == 2 and without.count(EOS) == 1 and without[-1] == EOS and without.count(BOS) == 2
