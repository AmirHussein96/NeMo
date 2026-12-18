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
"""`context_as_source`: a cut with context audio and a silent source is shifted (causal layout); every other cut stays exactly as it was."""
import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

from nemo.collections.tts.data.text_to_speech_dataset_lhotse_align_aware import (
    MagpieTTSLhotseAlignAwareDataset,
    _shifted_cut,
    build_token_channel,
)

SR_T, SR_S, FRAME = 22050, 16000, 0.08


def _wav(path, seconds, sr, value=None, seed=0):
    n = int(round(seconds * sr))
    audio = np.zeros(n, dtype=np.float32) if value == 0 else np.random.RandomState(seed).uniform(-0.5, 0.5, n).astype(np.float32)
    sf.write(str(path), audio, sr)
    return Recording.from_file(str(path))


def _cut(tmp_path, name, duration=4.0, context=7.9, silent_source=True, task="duplex", seed=0, extra=None):
    rec = _wav(tmp_path / f"{name}_src.wav", duration, SR_S, value=0 if silent_source else None, seed=seed + 1)
    custom = {"target_audio": _wav(tmp_path / f"{name}_tgt.wav", duration, SR_T, seed=seed + 2), "task": task}
    if context is not None:
        custom["context_audio"] = _wav(tmp_path / f"{name}_ctx.wav", context, SR_S, seed=seed + 3)
    custom.update(extra or {})
    sup = SupervisionSegment(id=f"{name}-s", recording_id=rec.id, start=0.0, duration=duration - 0.4, text="hi there", speaker="agent")
    cut = MonoCut(id=name, start=0.0, duration=duration, channel=0, recording=rec, supervisions=[sup], custom=custom)
    return cut


def _dataset(**kw):
    ds = object.__new__(MagpieTTSLhotseAlignAwareDataset)
    ds.sample_rate, ds.source_sample_rate, ds.volume_norm, ds.frame_length = SR_T, SR_S, True, FRAME
    ds.context_as_source, ds.context_shift_max_seconds, ds.context_source_start = True, 2.0, "first"
    for k, v in kw.items():
        setattr(ds, k, v)
    return ds


@pytest.mark.unit
def test_shift_is_min_of_context_and_max_on_the_frame_grid(tmp_path):
    ds = _dataset(load_cached_codes_if_available=False)
    assert ds._context_shift_seconds(_cut(tmp_path, "a", context=7.9)) == pytest.approx(2.0)
    assert ds._context_shift_seconds(_cut(tmp_path, "b", context=0.32)) == pytest.approx(0.32)
    assert ds._context_shift_seconds(_cut(tmp_path, "c", context=1.234)) == pytest.approx(1.20)  # 15 frames of 80 ms
    assert ds._context_shift_seconds(_cut(tmp_path, "d", context=0.05)) == 0.0  # shorter than one frame


@pytest.mark.unit
def test_cuts_that_do_not_qualify_are_not_shifted(tmp_path):
    ds = _dataset(load_cached_codes_if_available=True)
    assert ds._context_shift_seconds(_cut(tmp_path, "nocontext", context=None)) == 0.0  # the current aligned data
    assert ds._context_shift_seconds(_cut(tmp_path, "realuser", silent_source=False)) == 0.0  # real user audio
    codes = _cut(tmp_path, "codes", extra={"target_codes": object()})
    assert ds._context_shift_seconds(codes) == 0.0  # cached codes would be loaded unshifted
    ds.load_cached_codes_if_available = False  # the shifted target audio is used instead
    assert ds._context_shift_seconds(codes) == pytest.approx(2.0)


@pytest.mark.unit
def test_shifted_cut_moves_every_supervision_and_grows_the_duration(tmp_path):
    cut = _cut(tmp_path, "a")
    moved = _shifted_cut(cut, 2.0)
    assert moved.duration == pytest.approx(6.0) and moved.supervisions[0].start == pytest.approx(2.0)
    assert cut.duration == 4.0 and cut.supervisions[0].start == 0.0  # the original is untouched
    ids = lambda s, i: [5, 6]
    base = build_token_channel(cut, FRAME, {"agent"}, ids, 900, 901, 21, 0)
    after = build_token_channel(moved, FRAME, {"agent"}, ids, 900, 901, 21, 0)
    assert after.numel() == base.numel() + 25  # 2.0 s = 25 frames
    assert (base == 900).nonzero().item() == 0 and (after == 900).nonzero().item() == 25  # BOS 25 frames later, silence before
    assert after[25:].tolist() == base.tolist()  # the same layout, just later


@pytest.mark.unit
def test_audio_target_gets_silence_in_front_and_source_is_context_then_zeros(tmp_path):
    ds = _dataset()
    cut = _cut(tmp_path, "a", duration=4.0, context=7.9)
    plain = ds._collate_audio_channels(CutSet.from_cuts([cut]))
    shifted = ds._collate_audio_channels(CutSet.from_cuts([cut]), [2.0])
    t_plain, t_shift = plain["target_audio"][0], shifted["target_audio"][0]
    n_t, n_s = int(2.0 * SR_T), int(2.0 * SR_S)
    assert shifted["target_audio_lens"][0] == plain["target_audio_lens"][0] + n_t
    assert torch.all(t_shift[:n_t] == 0) and torch.equal(t_shift[n_t:], t_plain)  # silence, then the unchanged target
    src = shifted["source_audio"][0]
    assert shifted["source_audio_lens"][0] == plain["source_audio_lens"][0] + n_s
    assert src[:n_s].abs().max() > 0.5 and torch.all(src[n_s:] == 0)  # context first, zeros for the rest
    assert plain["source_audio"][0].abs().max() == 0  # the original source was silent


@pytest.mark.unit
def test_context_source_start_random_takes_a_piece_of_the_context(tmp_path):
    ds = _dataset(context_source_start="random")
    cut = _cut(tmp_path, "a", context=7.9)
    row = ds._context_source(cut, 2.0, 100)
    assert row.shape[0] == 100 + int(2.0 * SR_S) and np.abs(row[: int(2.0 * SR_S)]).max() > 0.5


@pytest.mark.unit
def test_unshifted_rows_in_a_mixed_batch_are_identical_to_the_flag_off_result(tmp_path):
    ds = _dataset()
    aligned = _cut(tmp_path, "aligned", context=None, silent_source=False, seed=10)  # like the current aligned data
    context = _cut(tmp_path, "ctx", context=7.9, seed=20)
    only_aligned = ds._collate_audio_channels(CutSet.from_cuts([aligned]))
    for shifts in (None, [0.0]):
        same = ds._collate_audio_channels(CutSet.from_cuts([aligned]), shifts)
        assert all(torch.equal(only_aligned[k], same[k]) for k in only_aligned)
    mixed = ds._collate_audio_channels(CutSet.from_cuts([aligned, context]), [0.0, 2.0])
    n = only_aligned["target_audio_lens"][0]
    assert torch.equal(mixed["target_audio"][0, :n], only_aligned["target_audio"][0, :n])
    assert mixed["source_audio_lens"][0] == only_aligned["source_audio_lens"][0]
    assert torch.equal(mixed["source_audio"][0, : mixed["source_audio_lens"][0]], only_aligned["source_audio"][0])
    assert mixed["target_audio_lens"][1] > mixed["target_audio_lens"][0]  # the context cut got longer by the shift


@pytest.mark.unit
def test_empty_user_channel_cuts_are_dropped_and_cuts_with_something_in_it_are_kept(tmp_path):
    ds = _dataset(load_cached_codes_if_available=False, _user_filter_counts=[0, 0, 0])
    aligned = _cut(tmp_path, "aligned", context=None, silent_source=False, seed=10)  # real user audio, no context: kept as is
    with_context = _cut(tmp_path, "ctx", context=7.9, seed=20)  # silent source + context: shifted, kept
    empty = _cut(tmp_path, "empty", context=None, silent_source=True, seed=30)  # nothing in the user channel: dropped
    tts_no_context = _cut(tmp_path, "tts", context=None, task="tts", seed=40)  # task tts, zero source, no context: dropped
    cuts = CutSet.from_cuts([aligned, with_context, empty, tts_no_context])
    shifts = [ds._context_shift_seconds(c) for c in cuts]
    assert shifts == [0.0, pytest.approx(2.0), 0.0, 0.0]
    assert ds._drop_empty_user_channel(cuts, shifts) == [0, 1]
    assert ds._user_filter_counts == [1, 4, 2]


@pytest.mark.unit
def test_a_batch_with_nothing_to_keep_is_kept_whole(tmp_path):
    ds = _dataset(load_cached_codes_if_available=False, _user_filter_counts=[0, 0, 0])
    cuts = CutSet.from_cuts([_cut(tmp_path, "e1", context=None, seed=1), _cut(tmp_path, "e2", context=None, seed=2)])
    assert ds._drop_empty_user_channel(cuts, [0.0, 0.0]) == [0, 1]
