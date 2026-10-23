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

from nemo.collections.speechlm2.data.s2s_st_dataset_concat_v1_3 import build_token_channel

FRAME = 0.08
PAD, END, BOS, EOS = 0, 2, 3, 4


class _FakeTokenizer:
    """One token per whitespace-separated word; ids start at 10. ``*`` is a single token."""

    bos, eos, pad, unk_id = BOS, EOS, PAD, None

    def __init__(self):
        self.vocab = {"*": END}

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


def test_phrase_that_fits_is_bos_text_then_star_fill():
    # 1.0-2.0 s = frames 12..25; "hello world" fits with room to spare.
    toks, tok = _build([(1.0, 2.0, "hello world")], 3.0)
    s, e = _frame(1.0), _frame(2.0)
    assert toks[s : s + 3] == [BOS, tok.vocab["hello"], tok.vocab["world"]]
    assert toks[s + 3 : e - 1] == [END] * (e - 1 - s - 3)  # rest of the span is "*"
    assert toks[e - 1] == EOS and toks[e:] == [PAD] * (len(toks) - e)
    assert toks[:s] == [PAD] * s


def test_each_phrase_gets_its_own_bos_and_star_fill_stays_inside_its_span():
    toks, _ = _build([(1.0, 1.5, "a b"), (2.0, 3.0, "c")], 4.0)
    e1, s2 = _frame(1.5), _frame(2.0)
    assert toks.count(BOS) == 2 and toks[s2] == BOS
    assert all(t == PAD for t in toks[e1:s2])  # gaps between phrases stay PAD
    assert END in toks[:e1]


def test_one_frame_phrase_gets_only_bos_and_text_is_carried():
    toks, tok = _build([(1.0, 1.08, "I"), (2.0, 3.0, "like coffee")], 4.0)
    s1, s2 = _frame(1.0), _frame(2.0)
    i_id, like, coffee = tok.vocab["I"], tok.vocab["like"], tok.vocab["coffee"]
    assert toks[s1] == BOS and toks[s1 + 1] == PAD  # BOS only, no "*" since the text is still pending
    assert toks[s2 : s2 + 4] == [BOS, i_id, like, coffee]
    assert toks.count(BOS) == 2


def test_two_frame_phrase_holds_bos_and_one_token_rest_carried():
    toks, tok = _build([(1.0, 1.16, "a b c"), (2.0, 3.0, "d")], 4.0)
    ids = [tok.vocab[w] for w in "abcd"]
    s1, s2 = _frame(1.0), _frame(2.0)
    assert toks[s1 : s1 + 2] == [BOS, ids[0]]
    assert toks[s2 : s2 + 4] == [BOS, ids[1], ids[2], ids[3]]


def test_star_fill_starts_only_after_the_carried_text_ends():
    toks, tok = _build([(1.0, 1.08, "a"), (2.0, 3.0, "b")], 4.0)
    s2, e2 = _frame(2.0), _frame(3.0)
    assert toks[s2 : s2 + 3] == [BOS, tok.vocab["a"], tok.vocab["b"]]
    assert toks[s2 + 3 : e2 - 1] == [END] * (e2 - 1 - s2 - 3)
    assert END not in toks[: s2]


def test_text_is_never_written_before_its_own_phrase_start():
    toks, tok = _build([(1.0, 1.08, "a"), (1.5, 1.58, "b"), (3.0, 4.0, "c d")], 5.0)
    for start, word in ((1.0, "a"), (1.5, "b"), (3.0, "c")):
        assert toks.index(tok.vocab[word]) >= _frame(start)
    written = [t for t in toks if t in [tok.vocab[w] for w in "abcd"]]
    assert written == [tok.vocab[w] for w in "abcd"]


def test_overflow_in_last_phrase_is_truncated_and_counted():
    stats = {}
    toks, _ = _build([(1.0, 1.4, "one two three four five six seven")], 2.0, stats=stats)
    assert toks.count(EOS) == 1 and END not in toks
    assert stats["truncated"] == 1 and stats["dropped_tokens"] > 0


def test_carry_is_counted():
    stats = {}
    _build([(1.0, 1.08, "I"), (2.0, 3.0, "like coffee")], 4.0, stats=stats)
    assert stats["carried_phrases"] == 1 and stats["carried_tokens"] == 1
    assert stats.get("dropped_tokens", 0) == 0


@pytest.mark.parametrize("sups", [[(1.0, 2.0, "x y"), (2.5, 3.5, "z")], [(0.5, 1.5, "a b c d")]])
def test_when_everything_fits_nothing_is_carried(sups):
    stats = {}
    toks, tok = _build(sups, 5.0, stats=stats)
    assert stats.get("carried_tokens", 0) == 0 and stats.get("dropped_tokens", 0) == 0
    for start, _, text in sups:
        assert toks[_frame(start)] == BOS


def test_wait_label_is_exempt_from_loss_scale_only_when_requested():
    import torch

    from nemo.collections.speechlm2.models.nemotron_voicetranslate_stt_model import _scaled_label_mask

    labels = torch.tensor([[PAD, BOS, 10, END, END, EOS, PAD]])
    assert _scaled_label_mask(labels, PAD).tolist() == [[False, True, True, True, True, True, False]]
    assert _scaled_label_mask(labels, PAD, END).tolist() == [[False, True, True, False, False, True, False]]
