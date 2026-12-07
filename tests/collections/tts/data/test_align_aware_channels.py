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

from nemo.collections.tts.data.text_to_speech_dataset_lhotse_align_aware import _target_language, build_token_channel, clean_ipa, clean_text

BOS, EOS, FILL, PAD = 900, 901, 21, 0
FRAME = 0.08


def _sup(start, end, text):
    return SimpleNamespace(speaker="agent", start=start, end=end, duration=end - start, text=text)


def _row(duration, supervisions, tokens, stats=None):
    cut = SimpleNamespace(id="t", duration=duration, sampling_rate=16000, supervisions=supervisions)
    row = build_token_channel(
        cut,
        FRAME,
        {"agent"},
        lambda sup, i: [100 + t for t in tokens[sup.text]],
        BOS,
        EOS,
        FILL,
        PAD,
        sentence_text_fn=lambda sup: sup.text,
        stats=stats,
    )
    return row.tolist()


@pytest.mark.unit
def test_phrase_gets_bos_tokens_fill_and_final_eos():
    row = _row(1.6, [_sup(0.4, 1.6, "A.")], {"A.": [1, 2, 3]})
    assert row == [PAD] * 5 + [BOS, 101, 102, 103] + [FILL] * 10 + [EOS]


@pytest.mark.unit
def test_tokens_that_do_not_fit_are_carried_to_the_next_phrase():
    stats = {}
    row = _row(1.2, [_sup(0.0, 0.4, "A"), _sup(0.4, 1.2, "B.")], {"A": [1, 2, 3, 4, 5, 6, 7], "B.": [8, 9]}, stats)
    assert row == [BOS, 101, 102, 103, 104] + [BOS, 105, 106, 107, 108, 109] + [FILL] * 3 + [EOS]
    assert (stats["carried_phrases"], stats["carried_tokens"], stats.get("dropped_tokens", 0)) == (1, 3, 0)


@pytest.mark.unit
def test_eos_only_at_a_sentence_end_and_at_the_end_of_the_audio():
    row = _row(1.2, [_sup(0.0, 0.4, "A."), _sup(0.4, 1.2, "B")], {"A.": [1, 2], "B": [3]})
    assert row == [BOS, 101, 102, FILL, EOS] + [BOS, 103] + [FILL] * 7 + [EOS]
    row = _row(1.6, [_sup(0.0, 0.4, "A"), _sup(0.8, 1.6, "B.")], {"A": [1], "B.": [2]})
    assert row == [BOS, 101, FILL, FILL, FILL] + [PAD] * 5 + [BOS, 102] + [FILL] * 7 + [EOS]  # no EOS inside a sentence, silence = PAD


@pytest.mark.unit
def test_text_left_after_the_last_phrase_is_dropped_and_counted():
    stats = {}
    row = _row(0.4, [_sup(0.0, 0.4, "A.")], {"A.": [1, 2, 3, 4, 5, 6, 7]}, stats)
    assert row == [BOS, 101, 102, 103, EOS]
    assert stats["dropped_tokens"] == 3


@pytest.mark.unit
def test_clean_text_removes_every_special_token():
    assert clean_text("Als Kassenpatient muss man.<SPECIAL_21><SPECIAL_21><SPECIAL_20> ^ * <unk><pad>") == "Als Kassenpatient muss man."


@pytest.mark.unit
def test_clean_ipa_removes_layout_symbols_and_pad_runs():
    assert clean_ipa("ɛɾdˈʊldən3333") == "ɛɾdˈʊldən"
    assert clean_ipa("aˈoɾa333333333<pad><pad><pad>2estˈa<unk>") == "aˈoɾaestˈa"


@pytest.mark.unit
def test_target_language_priority():
    sup = SimpleNamespace(language="fr")
    assert _target_language(SimpleNamespace(custom={"lang_tgt": "de", "lang": "es"}), sup) == "de"  # lang_tgt first
    assert _target_language(SimpleNamespace(custom={"lang": "es"}), sup) == "es"
    assert _target_language(SimpleNamespace(custom={}), sup) == "fr"  # then the language of the supervision
    assert _target_language(SimpleNamespace(custom=None), SimpleNamespace(language=None)) is None  # no hidden default
    assert _target_language(SimpleNamespace(custom={"lang_tgt": None, "lang": ""}), None) is None
