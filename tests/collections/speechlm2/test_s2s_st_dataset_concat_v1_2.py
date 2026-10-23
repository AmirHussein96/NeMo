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
from types import SimpleNamespace

import pytest
from lhotse import SupervisionSegment, compute_num_frames

from nemo.collections.speechlm2.data.s2s_st_dataset_concat_v1_2 import build_token_channel

FRAME = 0.08
PAD, START, END, BOS, EOS = 0, 1, 2, 3, 4


class _FakeTokenizer:
    """One token per whitespace-separated word; ids start at 10. ``^`` and ``*`` are single tokens."""

    bos, eos, pad, unk_id = BOS, EOS, PAD, None

    def __init__(self):
        self.vocab = {"^": START, "*": END}

    def text_to_ids(self, text):
        return [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in text.split()]


def _cut(sups, duration):
    segs = [
        SupervisionSegment(id=f"s{i}", recording_id="r", start=s, duration=e - s, text=t, speaker="agent")
        for i, (s, e, t) in enumerate(sups)
    ]
    return SimpleNamespace(id="c", duration=duration, sampling_rate=16000, supervisions=segs)


def _build(sups, duration, stats=None):
    tok = _FakeTokenizer()
    out = build_token_channel(_cut(sups, duration), tok, FRAME, {"agent"}, pad_id=PAD, stats=stats)
    return out.tolist(), tok


def _frame(sec):
    return compute_num_frames(sec, FRAME, 16000)


def test_phrase_that_fits_keeps_standard_layout():
    # 1.0-2.0 s = frames 12..25; "hello world" fits.
    toks, tok = _build([(1.0, 2.0, "hello world")], 3.0)
    hello, world = tok.vocab["hello"], tok.vocab["world"]
    s = _frame(1.0)
    assert toks[s] == BOS and toks[s + 1] == START and toks[s + 2 : s + 4] == [hello, world]
    e = _frame(2.0)
    assert toks[e - 2] == END and toks[e - 1] == EOS
    assert toks.count(END) == 1


def test_short_phrase_carries_text_forward_without_moving_it_earlier():
    # "I" has 3 frames (BOS ^ I): it cannot also hold "*", so "^ I" is written without "*" and the chain closes after
    # "like coffee".
    toks, tok = _build([(1.0, 1.24, "I"), (2.0, 3.0, "like coffee")], 4.0)
    i_id, like, coffee = tok.vocab["I"], tok.vocab["like"], tok.vocab["coffee"]
    s1, s2, e2 = _frame(1.0), _frame(2.0), _frame(3.0)
    assert toks.index(START) == s1 + 1 and toks.count(START) == 1  # a single "^"
    assert toks.count(END) == 1 and toks.index(END) == e2 - 2  # a single "*" at the end of the second phrase
    assert toks.index(like) >= s2 and toks.index(coffee) >= s2  # never before its own audio
    assert toks[s1 + 2] == i_id  # "I" stays at its own audio
    assert toks.count(BOS) == 1


def test_only_start_marker_fits_and_all_text_is_carried():
    # One-frame middle supervision: only "^" fits; its text moves to the next supervision, which closes the chain.
    toks, tok = _build([(0.4, 1.0, "first"), (2.0, 2.08, "hi"), (3.0, 4.0, "there")], 5.0)
    hi, there = tok.vocab["hi"], tok.vocab["there"]
    s2, s3 = _frame(2.0), _frame(3.0)
    assert toks[s2] == START and toks[s2 + 1] == PAD
    assert toks.index(hi) >= s3 and toks.index(there) == toks.index(hi) + 1
    assert toks.count(END) == 2  # the first phrase closed normally, plus one "*" for the carried chain
    assert toks.count(START) == 2


def test_first_supervision_too_short_for_bos_and_start_defers_everything():
    toks, tok = _build([(1.0, 1.08, "hi"), (2.0, 3.0, "there")], 4.0)
    hi = tok.vocab["hi"]
    s2 = _frame(2.0)
    assert toks.count(BOS) == 1 and toks.index(BOS) == s2  # BOS and "^" are written by the next supervision
    assert toks[s2 + 1] == START and toks[s2 + 2] == hi
    assert toks.count(END) == 1


def test_carried_text_goes_before_next_phrases_own_text():
    toks, tok = _build([(1.0, 1.16, "a b c"), (2.0, 3.0, "d e")], 4.0)
    ids = [tok.vocab[w] for w in "abcde"]
    written = [t for t in toks if t in ids]
    assert written == ids  # order preserved, nothing lost
    assert toks.index(ids[3]) >= _frame(2.0)


def test_overflow_in_last_phrase_is_truncated_and_counted():
    stats = {}
    toks, _ = _build([(1.0, 1.4, "one two three four five six seven")], 2.0, stats=stats)
    assert toks.count(END) == 1 and toks.count(EOS) == 1
    assert stats["truncated"] == 1 and stats["dropped_tokens"] > 0


def test_carry_is_counted():
    stats = {}
    _build([(1.0, 1.16, "I"), (2.0, 3.0, "like coffee")], 4.0, stats=stats)
    assert stats["chains_with_carry"] == 1
    assert stats.get("dropped_tokens", 0) == 0


@pytest.mark.parametrize("sups", [[(1.0, 2.0, "x y"), (2.5, 3.5, "z")], [(0.5, 1.5, "a b c d")]])
def test_no_token_before_its_own_start_when_everything_fits(sups):
    toks, tok = _build(sups, 5.0)
    for start, _, text in sups:
        for w in text.split():
            assert toks.index(tok.vocab[w]) >= _frame(start)
