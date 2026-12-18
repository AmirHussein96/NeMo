# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
import random
import re
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data
from lhotse import CutSet, Seconds, compute_num_frames
from lhotse.cut import Cut
from lhotse.dataset.collation import collate_audio, collate_matrices, collate_vectors
from lhotse.utils import fastcopy, ifnone
from omegaconf import DictConfig

from nemo.collections.common.tokenizers.text_to_speech.tts_tokenizers import IPABPETokenizer
from nemo.collections.speechlm2.parts.precision import fp32_precision
from nemo.collections.tts.data.text_to_speech_dataset_lhotse import setup_tokenizers
from nemo.collections.tts.parts.utils.tts_dataset_utils import (
    _sample_probability_range,
    beta_binomial_prior_distribution,
    has_phoneme_text_spans,
    normalize_volume,
    partially_phonemize_text,
    stack_tensors,
    tokenize_text_with_phoneme_spans,
)
from nemo.core.classes.common import safe_instantiate
from nemo.utils import logging


def check_speaker_format(item: str):
    pattern = r"\| Language:\w+ Dataset:[\w\d\W]+ Speaker:[\w\d\W]+ \|"
    return bool(re.match(pattern, item))


def _strip_timestamps(
    text: str, _TIMESTAMP_PATTERN=re.compile(r"<\|\d+\|>"), _SPACE_PATTERN=re.compile(r"\s+")
) -> str:
    if text is None:
        return ""
    text = _TIMESTAMP_PATTERN.sub("", text)
    return _SPACE_PATTERN.sub(" ", text).strip()


def _count_words_ignoring_punctuation(text: str, _PUNCTUATION_PATTERN=re.compile(r"[^\w\s]+")) -> int:
    text = _PUNCTUATION_PATTERN.sub("", _strip_timestamps(text))
    return len(text.split())


def _get_supervision_ipa_text(supervision) -> str:
    """Return IPA for a supervision, preferring top-level field over custom."""
    ipa_text = getattr(supervision, "ipa", None)
    if isinstance(ipa_text, str) and ipa_text.strip():
        return ipa_text

    custom = getattr(supervision, "custom", None)
    if isinstance(custom, dict):
        custom_ipa = custom.get("ipa")
        if isinstance(custom_ipa, str):
            return custom_ipa

    return ""


class MagpieTTSLhotseAlignAwareDataset(torch.utils.data.Dataset):
    """
    A PyTorch Dataset for loading and processing Text-to-Speech data for
    MagpieTTS models using Lhotse CutSets, specifically designed for datasets
    with text or audio context. But either context can be optional.

    This dataset expects Lhotse Cut objects where each cut represents a
    target utterance along with its preceding context. Context can be
    audio (preferred) or text. It handles loading either pre-computed audio
    codes or raw audio waveforms, applying volume normalization, and tokenizing
    text transcripts. Context audio/codes are sliced or repeated to fit within
    a specified duration range. Optionally, it loads 16kHz audio suitable for
    speaker verification models and calculates alignment priors.

    Tokenizers (for target text and optional context text) are initialized lazily
    within each dataloader worker process upon first access.

    Args:
        sample_rate (int): Target sample rate for loading audio. Audio will be
            resampled if necessary.
        volume_norm (bool): If True, applies peak volume normalization to audio
            waveforms. Defaults to True.
        codec_model_samples_per_frame (int): The total downsampling factor of the
            audio codec model used to generate codes. Used for padding audio
            and calculating number of codec frames.
        num_audio_codebooks (int): Number of codebooks used by the audio codec model.
            Needed for creating dummy context codes if necessary.
        prior_scaling_factor (Optional[float]): Scaling factor for the beta-binomial
            alignment prior calculation. If None, priors are not computed. Defaults to None.
        load_cached_codes_if_available (bool): If True, attempts to load pre-computed
            audio codes from custom fields in the Lhotse Cut (e.g., 'codes_21fpsCausalDecoder',
            'context_codes_21fpsCausalDecoder'). Falls back to loading audio if codes
            are not found. Defaults to True.
        dataset_type (str): Specifies the mode ('train' or 'test'), mainly affecting
            tokenizer settings like phoneme probability. Defaults to 'train'.
        load_16khz_audio (bool): If True, loads 16kHz audio suitable for speaker
            verification models. It prioritizes context audio ('context_audio' field)
            if available, otherwise uses the target audio ('target_audio' field).
            Defaults to True.
        pad_context_text_to_max_duration (bool): If True and `use_text_conditioning_tokenizer`
            is True, pads the tokenized context text to a length derived from
            `context_duration_max`. Defaults to False.
        context_duration_min (float): Minimum duration (in seconds) for the context
            audio/codes. Context shorter than this will be repeated. Defaults to 3.0.
        context_duration_max (float): Maximum duration (in seconds) for the context
            audio/codes. Context longer than this will be sliced randomly. Defaults to 10.0.
        use_text_conditioning_tokenizer (bool): If True, enables processing of context
            text using a separate tokenizer (currently T5Tokenizer). Expects context text
            in `cut.supervisions[0].custom['context_text']`. Defaults to False.
        tokenizer_config (Optional[DictConfig]): Configuration for the text tokenizers.
            Used for lazy initialization within workers. Must be provided if tokenizers
            are not set externally. Defaults to None.
        text_context_remapping: Dict defining mapping of multiple text contexts to a single text context.
        text_context_remapping_prob: Probability of remapping the original text context to a remapped text context.
        phoneme_turn_max_words_to_drop: Turns with this many words or fewer keep empty phoneme string.
        text_fill_id: Id of the fill (`*`, `<SPECIAL_21>`) written in the target TEXT channel on every frame of a phrase after its tokens (the duration cue).
        phoneme_fill_id: The same for the target PHONEME channel (piece id 21).
        build_timing: Default False. When True the batch carries `timing_ids` (B, T): per frame the remaining duration of its phrase in frames, counted down from the phrase length on the BOS frame to 1 on the last
            frame of the phrase, 0 on frames without a phrase (silence / before the first phrase). Clipped to `timing_max_frames` only when it is set (default None = no clipping; the model sets it for its `learned` table).
        text_internal_eos: Default True. False: no sentence-end EOS inside the target TEXT and PHONEME channels (BOS per phrase stays); only the final EOS on the last frame of the last phrase.
        filter_text_not_fitting: Default False. When True every cut whose target TEXT tokens do not fit into the frames of their own phrases (the phoneme channel is NOT checked) (some token is carried over to a later phrase or dropped after
            the last phrase, see build_token_channel) is removed from the batch (a batch where every cut is invalid is kept as is, with a warning). Counts are logged every 100 batches. Train data only (the model passes it for mode='train').
        build_source_text: When True the batch also carries the SOURCE (user) text channel (`source_tokens`, `source_token_lens`), built like the target text channel from the user supervisions. The TTS model
            does not use it, so it is off by default (saves tokenization and a batch key).
        (no option) A target supervision without an `ipa` field always gets its IPA generated on the fly from its own text, phrase by phrase, with espeak-ng
            (nemo.collections.tts.parts.utils.espeak_ipa). This needs phonemizer + espeakng-loader (see that module): the constructor checks them and raises if they are missing. The language is
            `lang_tgt` of the cut (else `lang`); languages in `ignore_phoneme_languages`, unsupported languages and texts espeak cannot phonemize keep an empty phoneme string.

    Channel layout (duplex-translation style, see build_token_channel): every target supervision (phrase) writes BOS on its first frame, then as many of its tokens as fit
    before the supervision ends; tokens that do not fit are carried over to the next phrase (which writes its own BOS first, then the carried tokens, then its own); the
    rest of the frames is filled with the fill id; PAD before the first phrase and in silences; EOS on the last frame of a phrase that completes a sentence (sentence-ending
    punctuation) and always on the last frame of the last target supervision. There are no phrase markers and no interruption marker: the data text is stripped of every special
    token first (clean_text / clean_ipa). The source (user) audio is NOT split into turns: `source_audio` is the whole recording of the cut.
    """

    def __init__(
        self,
        sample_rate: int,
        volume_norm: bool = True,
        codec_model_samples_per_frame: int = None,
        codec_model_input_sample_rate: int = None,
        frame_stacking_factor: int = None,
        num_audio_codebooks: int = None,
        prior_scaling_factor: float = None,
        load_cached_codes_if_available: bool = True,
        dataset_type: str = 'train',
        load_16khz_audio: bool = False,
        pad_context_text_to_max_duration: bool = False,
        context_duration_min: float = 3.0,
        context_duration_max: float = 10.0,
        use_text_conditioning_tokenizer: bool = False,
        text_conditioning_tokenizer_name: str = None,
        tokenizer_config: DictConfig = None,
        text_context_remapping: Dict[str, str] = None,
        text_context_remapping_prob: float = 0.0,
        phoneme_tokenizer_config: DictConfig = None,
        ignore_phoneme_languages: List[str] = None,
        enable_phoneme_text_input: bool = False,
        text_phoneme_token_offset: int = None,
        partial_phoneme_text_prob: float = 0.0,
        partial_phoneme_portion_min: float = 0.25,
        partial_phoneme_portion_max: float = 0.75,
        phoneme_text_bop_marker: str = "<bop>",
        phoneme_text_eop_marker: str = "<eop>",
        add_language_to_context_text: bool = False,
        source_sample_rate: int = 16000,
        input_roles: List[str] = ["user", "User"],
        output_roles: List[str] = ["assistant", "Assistant", "agent", "Agent"],
        add_text_bos: bool = False,
        phoneme_turn_dropout_batch_prob: float = 0.0,
        phoneme_turn_dropout_turn_prob: float = 0.0,
        phoneme_turn_max_words_to_drop: int = 0,
        text_fill_id: int = 21,
        phoneme_fill_id: int = 21,
        build_source_text: bool = False,
        filter_text_not_fitting: bool = False,
        text_internal_eos: bool = True,
        build_timing: bool = False,
        timing_max_frames: Optional[int] = None,
        context_as_source: bool = False,
        context_shift_max_seconds: float = 2.0,
        context_source_start: str = "first",
        filter_empty_user_channel: bool = True,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.volume_norm = volume_norm

        self.codec_model_samples_per_frame = codec_model_samples_per_frame
        self.num_audio_codebooks = num_audio_codebooks

        self.include_align_prior = prior_scaling_factor is not None
        self.prior_scaling_factor = prior_scaling_factor
        self.load_cached_codes_if_available = load_cached_codes_if_available
        self.dataset_type = dataset_type
        self.load_16khz_audio = load_16khz_audio
        self.use_text_conditioning_tokenizer = use_text_conditioning_tokenizer
        self.text_conditioning_tokenizer_name = text_conditioning_tokenizer_name
        self.pad_context_text_to_max_duration = pad_context_text_to_max_duration
        self.context_duration_min = context_duration_min
        self.context_duration_max = context_duration_max
        self.tokenizer_config = tokenizer_config
        self.text_tokenizer = None
        self.phoneme_tokenizer = None
        self.text_context_remapping = text_context_remapping
        self.text_context_remapping_prob = text_context_remapping_prob
        self.phoneme_tokenizer_config = phoneme_tokenizer_config
        self.ignore_phoneme_languages = ignore_phoneme_languages or []
        self.enable_phoneme_text_input = enable_phoneme_text_input
        self.text_phoneme_token_offset = text_phoneme_token_offset
        self.partial_phoneme_text_prob = partial_phoneme_text_prob
        self.partial_phoneme_portion_min = partial_phoneme_portion_min
        self.partial_phoneme_portion_max = partial_phoneme_portion_max
        self.phoneme_text_bop_marker = phoneme_text_bop_marker
        self.phoneme_text_eop_marker = phoneme_text_eop_marker
        self.add_language_to_context_text = add_language_to_context_text

        self.source_sample_rate = source_sample_rate
        self.input_roles = set(ifnone(input_roles, ["user"]))
        self.output_roles = set(ifnone(output_roles, ["agent"]))
        self.add_text_bos = add_text_bos
        self.phoneme_turn_dropout_batch_prob = phoneme_turn_dropout_batch_prob
        self.phoneme_turn_dropout_turn_prob = phoneme_turn_dropout_turn_prob
        self.phoneme_turn_max_words_to_drop = phoneme_turn_max_words_to_drop
        self.text_fill_id = text_fill_id
        self.phoneme_fill_id = phoneme_fill_id
        self.build_source_text = build_source_text
        self.filter_text_not_fitting = filter_text_not_fitting
        self.text_internal_eos = text_internal_eos
        self.build_timing = build_timing
        self.timing_max_frames = timing_max_frames
        # Context-as-source (default OFF): a cut that has `custom.context_audio` but a silent source gets a causal layout:
        # everything (text, phonemes, timing, masks, target audio) moves S seconds later, S = min(context duration, `context_shift_max_seconds`)
        # on the frame grid, and the source row is the first S seconds ("first") or a random S-second piece ("random") of the context audio, then zeros.
        # All other cuts are untouched. See `_context_shift_seconds`.
        assert context_source_start in ("first", "random"), context_source_start
        assert not (context_as_source and load_16khz_audio), "context_as_source does not support load_16khz_audio"
        self.context_as_source = context_as_source
        self.context_shift_max_seconds = context_shift_max_seconds
        self.context_source_start = context_source_start
        # Only while `context_as_source` is on: a cut whose user channel would stay empty (silent source and no usable context audio) is dropped. Cuts with real user audio are kept.
        self.filter_empty_user_channel = filter_empty_user_channel
        self._user_filter_counts = [0, 0, 0]  # batches, cuts seen, cuts dropped
        if context_as_source and load_cached_codes_if_available:
            logging.warning(
                "context_as_source=true with load_cached_codes_if_available=true: cuts that carry cached target_codes are not shifted (and, with filter_empty_user_channel, dropped if their source is silent). Set load_cached_codes_if_available=false to use the shifted target audio."
            )
        self._ipa_warned = set()
        from nemo.collections.tts.parts.utils import espeak_ipa

        espeak_ipa.generate_ipa("a", "en")  # fail early (missing phonemizer / espeak) in the main process, not later in a dataloader worker

        self.frame_length = (
            self.codec_model_samples_per_frame / codec_model_input_sample_rate
        ) * frame_stacking_factor

    def get_num_audio_samples_to_slice(self, duration, sample_rate):
        num_codec_frames = int(duration * sample_rate / self.codec_model_samples_per_frame)
        num_audio_samples = num_codec_frames * self.codec_model_samples_per_frame
        return num_audio_samples

    def _initialize_tokenizers(self):
        if self.text_tokenizer is None:
            worker_info = torch.utils.data.get_worker_info()
            worker_id = worker_info.id if worker_info is not None else 0
            logging.info(f"Worker {worker_id} initializing tokenizers...")
            self.text_tokenizer = setup_tokenizers(
                all_tokenizers_config=self.tokenizer_config,
                mode=self.dataset_type,
            )
            num_tokens = len(self.text_tokenizer.tokens)
            self.bos_id = num_tokens
            self.eos_id = num_tokens + 1
            self.cfg_unk_token_id = num_tokens + 2
            self.interruption_token_id = num_tokens + 3
            self.pad_id = self.text_tokenizer.pad

        if self.phoneme_tokenizer is None and self.phoneme_tokenizer_config is not None:
            self.phoneme_tokenizer = safe_instantiate(self.phoneme_tokenizer_config)

    def _prepare_cuts(self, cuts: CutSet) -> tuple[CutSet, list[str]]:
        cuts = cuts.transform_text(_strip_timestamps)
        for cut in cuts:
            if str(getattr(cut, "task", "tts")).lower() == "tts":
                for supervision in cut.supervisions:
                    supervision.speaker = "agent"

        batch_tokenizer_names = []
        for cut in cuts:
            if cut.has_custom("tokenizer_names"):
                batch_tokenizer_names.append(random.choice(cut.tokenizer_names))
            else:
                batch_tokenizer_names.append("english_phoneme")

        return cuts, batch_tokenizer_names

    def _align_codebooks(self, tensor: torch.Tensor) -> torch.Tensor:
        num_codebooks = tensor.shape[1]
        if num_codebooks < self.num_audio_codebooks:
            return F.pad(tensor, (0, self.num_audio_codebooks - num_codebooks))
        elif num_codebooks > self.num_audio_codebooks:
            return tensor[:, : self.num_audio_codebooks]
        return tensor

    def _collate_audio_channels(self, cuts: CutSet, shifts: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        """`shifts` (seconds per cut, None = no cut is shifted): for a shifted cut the target gets that much silence in front and the source row is
        the context audio (see `_context_source`), both on the original, unshifted cut."""
        with fp32_precision():
            target_audio, target_audio_lens = collate_audio(
                cuts.resample(self.sample_rate, recording_field="target_audio"), recording_field="target_audio"
            )
            target_audio_list = []
            source_audio_list = []
            # overall (whole-recording) volume normalization only; the source is not split into turns and there is no per-turn normalization

            for i, cut in enumerate(cuts):

                # Extract the raw, unpadded 1D numpy array for this specific cut
                t_audio = target_audio[i, : target_audio_lens[i]].numpy()
                # For tts/single-turn cuts, source audio should be zeros like target audio
                # For multi-turn cuts, keep loading source audio from the cut recording.
                if str(getattr(cut, "task", "tts")).lower() == "tts":
                    src_len = int(round(len(t_audio) / self.sample_rate * self.source_sample_rate))
                    s_audio = np.zeros(src_len, dtype=t_audio.dtype)
                else:
                    s_audio = cut.resample(self.source_sample_rate).load_audio().squeeze(0)

                # Apply volume norm locally (so we only normalize the stitched audio, saving math ops)
                if self.volume_norm:
                    t_audio = normalize_volume(t_audio)
                    s_audio = normalize_volume(s_audio)

                if shifts is not None and shifts[i] > 0:
                    t_audio = np.concatenate([np.zeros(int(round(shifts[i] * self.sample_rate)), dtype=t_audio.dtype), t_audio])
                    s_audio = self._context_source(cut, shifts[i], len(s_audio))

                target_audio_list.append(torch.from_numpy(t_audio))
                source_audio_list.append(torch.from_numpy(s_audio))

            # 3. Re-pad the newly stitched arrays to the batch's new maximum length
            target_audio = collate_vectors(target_audio_list, padding_value=0.0)
            target_audio_lens = torch.tensor([len(a) for a in target_audio_list], dtype=torch.long)

            source_audio = collate_vectors(source_audio_list, padding_value=0.0)
            source_audio_lens = torch.tensor([len(a) for a in source_audio_list], dtype=torch.long)

        return {
            "target_audio": target_audio,
            "target_audio_lens": target_audio_lens,
            "source_audio": source_audio,
            "source_audio_lens": source_audio_lens,
        }

    def _context_shift_seconds(self, cut: Cut) -> float:
        """Seconds this cut is shifted by `context_as_source`; 0.0 = the cut is left exactly as it is. A cut qualifies when it has `custom.context_audio`, is not
        going to use cached target codes (`target_codes` present and `load_cached_codes_if_available`: their silence prefix is not built) and has a silent source (task `tts`, or a source recording whose peak is below 1e-4).
        S = min(context duration, `context_shift_max_seconds`), rounded down to the frame grid."""
        if not cut.has_custom("context_audio"):
            return 0.0
        if cut.has_custom("target_codes") and self.load_cached_codes_if_available:
            return 0.0  # cached codes would be loaded unshifted; set load_cached_codes_if_available=false so the shifted target audio is used
        shift = min(float(cut.context_audio.duration), self.context_shift_max_seconds)
        shift = int(shift / self.frame_length + 1e-6) * self.frame_length
        if shift <= 0:
            return 0.0
        if self._source_has_audio(cut):
            return 0.0  # a real user turn: keep the cut as it is
        return float(shift)

    def _source_has_audio(self, cut: Cut) -> bool:
        """True when the cut's source recording carries sound (peak above 1e-4). `tts` cuts have no source (zeros) and are not loaded."""
        if str(getattr(cut, "task", "tts")).lower() == "tts":
            return False
        source = cut.resample(self.source_sample_rate).load_audio()
        return source.size > 0 and float(np.abs(source).max()) > 1e-4

    def _drop_empty_user_channel(self, cuts: CutSet, shifts: List[float]) -> List[int]:
        """Indices of the cuts to keep: shifted cuts (their user channel is the context audio) and cuts with real user audio. A batch where nothing would be kept is kept whole (with a warning)."""
        keep = [i for i, (cut, sh) in enumerate(zip(cuts, shifts)) if sh > 0 or self._source_has_audio(cut)]
        if not keep:
            logging.warning("filter_empty_user_channel: every cut of the batch has an empty user channel; keeping the batch unfiltered")
            keep = list(range(len(cuts)))
        counts = self._user_filter_counts
        counts[0] += 1
        counts[1] += len(cuts)
        counts[2] += len(cuts) - len(keep)
        if counts[0] % 100 == 0:
            logging.info(f"[filter_empty_user_channel] removed {counts[2]} of {counts[1]} cuts so far")
        return keep

    def _context_source(self, cut: Cut, shift: float, source_len: int) -> np.ndarray:
        """Source row of a shifted cut: `shift` seconds of the context audio (peak-normalized as the other audio), then zeros; `source_len` + shift samples long."""
        context = cut.context_audio.resample(self.source_sample_rate).load_audio().squeeze(0)
        if self.volume_norm:
            context = normalize_volume(context)
        shift_samples = int(round(shift * self.source_sample_rate))
        start = 0
        if self.context_source_start == "random" and len(context) > shift_samples:
            start = random.randint(0, len(context) - shift_samples)
        row = np.zeros(source_len + shift_samples, dtype=context.dtype)
        row[:shift_samples] = context[start : start + shift_samples]
        return row

    def _target_text_ids_fn(self, cut: Cut, tokenizer_name: str):
        """Token ids of one target supervision: special tokens stripped, optional partial phonemization, continuation space for every phrase after the first."""
        apply_partial = self.dataset_type == 'train'
        
        def ids_fn(supervision, index: int) -> list:
            text = clean_text(_supervision_text(supervision))
            language = _target_language(cut, supervision)
            if (
                apply_partial
                and self.enable_phoneme_text_input
                and self.partial_phoneme_text_prob > 0.0
                and language not in (self.ignore_phoneme_languages or [])
                and supervision.has_custom("ipa_alignment")
                and not has_phoneme_text_spans(text, bop_marker=self.phoneme_text_bop_marker, eop_marker=self.phoneme_text_eop_marker)
                and random.random() < self.partial_phoneme_text_prob
            ):
                portion = _sample_probability_range("partial_phoneme_portion", self.partial_phoneme_portion_min, self.partial_phoneme_portion_max)
                text = partially_phonemize_text(
                    text=text,
                    ipa_alignment=supervision.ipa_alignment,
                    partial_phoneme_portion=portion,
                    full_ipa_text=clean_ipa(_get_supervision_ipa_text(supervision)),
                    bop_marker=self.phoneme_text_bop_marker,
                    eop_marker=self.phoneme_text_eop_marker,
                )
            return tokenize_text_with_phoneme_spans(
                text_tokenizer=self.text_tokenizer,
                text_str=text if index == 0 else " " + text,
                tokenizer_name=tokenizer_name,
                enable_phoneme_text_input=self.enable_phoneme_text_input,
                phoneme_tokenizer=self.phoneme_tokenizer,
                text_phoneme_token_offset=self.text_phoneme_token_offset,
                bop_marker=self.phoneme_text_bop_marker,
                eop_marker=self.phoneme_text_eop_marker,
            )

        return ids_fn

    def _source_text_ids_fn(self, tokenizer_name: str):
        def ids_fn(supervision, index: int) -> list:
            text = clean_text(_supervision_text(supervision))
            return tokenize_text_with_phoneme_spans(
                text_tokenizer=self.text_tokenizer,
                text_str=text if index == 0 else " " + text,
                tokenizer_name=tokenizer_name,
                enable_phoneme_text_input=False,
                phoneme_tokenizer=None,
                text_phoneme_token_offset=None,
                bop_marker=self.phoneme_text_bop_marker,
                eop_marker=self.phoneme_text_eop_marker,
            )

        return ids_fn

    def _collate_text_channels(self, cuts: CutSet, batch_tokenizer_names: list[str], _filter: bool = None) -> Dict[str, torch.Tensor]:
        """Target (and optional source) text rows. With `filter_text_not_fitting` a cut whose text does not fit is left out; `kept_idx` lists the positions of the cuts that remain (a batch where
        every cut is invalid is rebuilt unfiltered, with a warning)."""
        drop = self.filter_text_not_fitting if _filter is None else _filter
        target_rows, source_rows, timing_rows, kept = [], [], [], []
        for i, cut in enumerate(cuts):
            name = batch_tokenizer_names[i]
            windows = [] if self.build_timing else None
            row = build_token_channel(
                cut, self.frame_length, self.output_roles, self._target_text_ids_fn(cut, name),
                bos_id=self.bos_id, eos_id=self.eos_id, fill_id=self.text_fill_id, pad_id=self.pad_id,
                sentence_text_fn=(lambda sup: clean_text(_supervision_text(sup))) if self.text_internal_eos else None, drop_if_not_fit=drop, windows=windows,
            )
            if row is None:
                continue
            kept.append(i)
            target_rows.append(row)
            if self.build_timing:
                timing_rows.append(_timing_row(windows, len(row), self.timing_max_frames))
            if self.build_source_text:
                source_rows.append(
                    build_token_channel(
                        cut, self.frame_length, self.input_roles, self._source_text_ids_fn(name),
                        bos_id=self.bos_id, eos_id=self.eos_id, fill_id=self.text_fill_id, pad_id=self.pad_id,
                        sentence_text_fn=lambda sup: clean_text(_supervision_text(sup)),
                    )
                )
        if drop:
            self._filter_seen = getattr(self, "_filter_seen", 0) + len(cuts)
            self._filter_removed = getattr(self, "_filter_removed", 0) + len(cuts) - len(kept)
            self._filter_batches = getattr(self, "_filter_batches", 0) + 1
            if self._filter_batches % 100 == 0:
                logging.info(f"[filter_text_not_fitting] removed {self._filter_removed} of {self._filter_seen} cuts so far ({100.0 * self._filter_removed / self._filter_seen:.2f}%)")
            if not kept:
                logging.warning("[filter_text_not_fitting] every cut of this batch is invalid: the batch is kept unfiltered")
                return self._collate_text_channels(cuts, batch_tokenizer_names, _filter=False)
        out = {
            "target_text_tokens": collate_vectors(target_rows, padding_value=self.pad_id),
            "target_token_lens": torch.tensor([len(t) for t in target_rows]),
            "kept_idx": kept,
        }
        if self.build_timing:
            out["timing_ids"] = collate_vectors(timing_rows, padding_value=0)
        if self.build_source_text:
            out["source_tokens"] = collate_vectors(source_rows, padding_value=self.pad_id)
            out["source_token_lens"] = torch.tensor([len(t) for t in source_rows])
        return out

    def _collate_phoneme_tokens(self, cuts: CutSet) -> Dict[str, Union[torch.Tensor, None]]:
        if self.phoneme_tokenizer is None:
            return {"target_phoneme_tokens": None, "target_phoneme_lens": None, "phoneme_turn_dropout": None}
        pt = self.phoneme_tokenizer
        apply_dropout_batch = (
            self.dataset_type == 'train'
            and self.phoneme_turn_dropout_batch_prob > 0.0
            and self.phoneme_turn_dropout_turn_prob > 0.0
        )
        rows, flags = [], []
        for cut in cuts:
            batch_dropout = apply_dropout_batch and random.random() < self.phoneme_turn_dropout_batch_prob
            dropped = [False]

            def skip_fn(supervision, batch_dropout=batch_dropout, dropped=dropped) -> bool:
                if batch_dropout and random.random() < self.phoneme_turn_dropout_turn_prob:
                    dropped[0] = True
                    return True
                return False

            def ids_fn(supervision, index: int, cut=cut) -> list:
                language = _target_language(cut, supervision)
                if isinstance(pt, IPABPETokenizer):
                    ipa_text = clean_ipa(_get_supervision_ipa_text(supervision))
                    if language in self.ignore_phoneme_languages:
                        ipa_text = ""
                    elif not ipa_text:
                        ipa_text = self._generate_ipa(cut, supervision)
                else:
                    ipa_text = clean_text(_supervision_text(supervision))
                if _count_words_ignoring_punctuation(supervision.text) <= self.phoneme_turn_max_words_to_drop:
                    ipa_text = ""
                return list(pt.encode(ipa_text))

            rows.append(
                build_token_channel(
                    cut, self.frame_length, self.output_roles, ids_fn,
                    bos_id=pt.bos_token_id, eos_id=pt.eos_token_id, fill_id=self.phoneme_fill_id, pad_id=pt.pad,
                    sentence_text_fn=(lambda sup: clean_text(_supervision_text(sup))) if self.text_internal_eos else None, skip_fn=skip_fn,
                )
            )
            flags.append(dropped[0])
        return {
            "target_phoneme_tokens": collate_vectors(rows, padding_value=pt.pad),
            "target_phoneme_lens": torch.tensor([len(t) for t in rows]),
            "phoneme_turn_dropout": torch.tensor(flags, dtype=torch.bool),
        }

    def _generate_ipa(self, cut: Cut, supervision) -> str:
        """IPA of one target phrase from its text with espeak ('' when the language is unknown / unsupported or espeak fails; a warning is logged once per reason)."""
        from nemo.collections.tts.parts.utils import espeak_ipa

        text = clean_text(_supervision_text(supervision))
        if not text:
            return ""
        language = _target_language(cut, supervision)  # never default to English: a wrong voice would silently produce wrong phonemes
        try:
            if not language:
                raise espeak_ipa.IPAError("the cut has neither `lang` nor `lang_tgt`")
            return clean_ipa(espeak_ipa.generate_ipa(text, language))
        except espeak_ipa.IPAError as e:
            reason = f"{language}: {str(e)[:80]}"
            if reason not in self._ipa_warned:
                self._ipa_warned.add(reason)
                logging.warning(f"on-the-fly IPA: none generated ({reason}); the phoneme string stays empty. First seen in cut {cut.id}.")
            return ""

    def _get_dataset_name(self, cut: Cut) -> str:
        speaker_found = False
        for sup in reversed(cut.supervisions):
            if check_speaker_format(sup.speaker):
                dataset_name = sup.speaker.strip().split()[2].split(":")[-1]
                speaker_found = True
                break

        if not speaker_found:
            dataset_name = "unknown"

        return dataset_name

    def _get_language(self, cut: Cut) -> str:
        # the language of the TARGET speech (context tag [XX], `languages`): lang_tgt, else lang (same lookup as the phoneme / IPA path), else the supervision language, else "en"
        return _target_language(cut) or next(
            (sup.language for sup in reversed(cut.supervisions) if sup.has_custom("language")), "en"
        )

    def _load_cached_codes(self, cut: Cut) -> tuple[Union[torch.Tensor, None], Union[torch.Tensor, None]]:
        target_codes = None
        source_codes = None

        if self.load_cached_codes_if_available:
            if cut.has_custom("target_codes"):
                codes_array = cut.target_codes.load().astype(np.int32)
                target_codes = torch.from_numpy(codes_array).T

            if cut.has_custom("source_codes"):
                source_codes = torch.from_numpy(cut.source_codes.load().astype(np.int32)).T

        return target_codes, source_codes

    def _sample_context_duration_with_available_limit(self, available_duration_sec: float) -> float:
        effective_duration_max = min(self.context_duration_max, available_duration_sec)
        effective_duration_max = max(self.context_duration_min, effective_duration_max)
        return random.uniform(self.context_duration_min, effective_duration_max)

    def _load_context_codes(self, cut: Cut) -> torch.Tensor:
        context_audio_codes_array = cut.context_codes.load().astype(np.int32)
        context_audio_codes = torch.from_numpy(context_audio_codes_array)
        _available_context_duration = (
            context_audio_codes.shape[1] * self.codec_model_samples_per_frame / self.sample_rate
        )
        _context_duration_to_slice = self._sample_context_duration_with_available_limit(_available_context_duration)
        _num_frames_to_slice = int(_context_duration_to_slice * self.sample_rate / self.codec_model_samples_per_frame)

        if _num_frames_to_slice < context_audio_codes.shape[1]:
            start_idx = random.randint(0, context_audio_codes.shape[1] - _num_frames_to_slice)
            context_audio_codes = context_audio_codes[:, start_idx : start_idx + _num_frames_to_slice]
        else:
            _num_repeats = int(np.ceil(_num_frames_to_slice / context_audio_codes.shape[1]))
            context_audio_codes = context_audio_codes.repeat(1, _num_repeats)[:, :_num_frames_to_slice]

        return self._align_codebooks(context_audio_codes.T)

    def _load_context_audio(self, cut: Cut) -> torch.Tensor:
        with fp32_precision():
            context_audio_array = cut.context_audio.resample(self.sample_rate).load_audio().squeeze(0)
        if self.volume_norm:
            context_audio_array = normalize_volume(context_audio_array)

        _available_context_duration = len(context_audio_array) / self.sample_rate
        _context_duration_to_slice = self._sample_context_duration_with_available_limit(_available_context_duration)
        _num_samples_to_slice = self.get_num_audio_samples_to_slice(_context_duration_to_slice, self.sample_rate)

        if _num_samples_to_slice < len(context_audio_array):
            start_idx = random.randint(0, len(context_audio_array) - _num_samples_to_slice)
            context_audio_array = context_audio_array[start_idx : start_idx + _num_samples_to_slice]
        else:
            _num_repeats = int(np.ceil(_num_samples_to_slice / len(context_audio_array)))
            context_audio_array = np.tile(context_audio_array, _num_repeats)[:_num_samples_to_slice]

        return torch.from_numpy(context_audio_array)

    def _load_fallback_context(
        self, cut: Cut, context_text: Union[str, None]
    ) -> tuple[Union[torch.Tensor, None], Union[torch.Tensor, None]]:
        matching_supervisions = [s for s in cut.supervisions if s.speaker in self.output_roles]

        if self.load_cached_codes_if_available:
            if context_text is None and len(matching_supervisions) > 0 and cut.has_custom("target_codes"):
                sup = random.choice(matching_supervisions)
                codes_array = cut.target_codes.load().astype(np.int32)
                start_frame = int(max(0, sup.start) * self.sample_rate / self.codec_model_samples_per_frame)
                num_frames = int(sup.duration * self.sample_rate / self.codec_model_samples_per_frame)
                context_audio_codes = torch.from_numpy(codes_array)[:, start_frame : start_frame + num_frames].T
                context_audio_codes = self._align_codebooks(context_audio_codes)
            else:
                context_audio_codes = torch.zeros([0, self.num_audio_codebooks], dtype=torch.int32)
            return None, context_audio_codes

        if context_text is None and len(matching_supervisions) > 0:
            sup = random.choice(matching_supervisions)
            with fp32_precision():
                turn_cut = cut.resample(self.sample_rate, recording_field="target_audio").truncate(
                    offset=max(0, sup.start), duration=sup.duration
                )
                context_audio_array = turn_cut.load_custom("target_audio").squeeze(0)
            if self.volume_norm:
                context_audio_array = normalize_volume(context_audio_array)
            context_audio = torch.from_numpy(context_audio_array)
        else:
            context_audio = torch.zeros(self.codec_model_samples_per_frame, dtype=torch.float32)

        return context_audio, None

    def _load_context_audio_or_codes(
        self, cut: Cut, context_text: Union[str, None]
    ) -> tuple[Union[torch.Tensor, None], Union[torch.Tensor, None]]:
        if self.load_cached_codes_if_available and cut.has_custom("context_codes"):
            return None, self._load_context_codes(cut)
        elif cut.has_custom("context_audio"):
            return self._load_context_audio(cut), None
        return self._load_fallback_context(cut, context_text)

    def _load_audio_16khz(self, cut: Cut) -> torch.Tensor:
        with fp32_precision():
            if cut.has_custom("context_audio"):
                audio_array_16khz = cut.context_audio.resample(16_000).load_audio().squeeze(0)
                if self.volume_norm:
                    audio_array_16khz = normalize_volume(audio_array_16khz)

                _available_context_duration = len(audio_array_16khz) / 16_000
                _context_duration_to_slice = self._sample_context_duration_with_available_limit(
                    _available_context_duration
                )
                _num_samples_to_slice = int(_context_duration_to_slice * 16_000)
                if _num_samples_to_slice < len(audio_array_16khz):
                    start_idx = random.randint(0, len(audio_array_16khz) - _num_samples_to_slice)
                    audio_array_16khz = audio_array_16khz[start_idx : start_idx + _num_samples_to_slice]
            else:
                matching_supervisions = [s for s in cut.supervisions if s.speaker in self.output_roles]
                if len(matching_supervisions) > 0:
                    sup = random.choice(matching_supervisions)
                    turn_cut = cut.resample(16_000, recording_field="target_audio").truncate(
                        offset=max(0, sup.start), duration=sup.duration
                    )
                    audio_array_16khz = turn_cut.load_custom("target_audio").squeeze(0)
                else:
                    audio_array_16khz = np.zeros(16000, dtype=np.float32)

                if self.volume_norm:
                    audio_array_16khz = normalize_volume(audio_array_16khz)

        return torch.from_numpy(audio_array_16khz)

    def _encode_context_text(self, context_text: Union[str, None], language: str) -> tuple[torch.Tensor, bool]:
        if context_text is not None:
            if self.text_context_remapping is not None and context_text in self.text_context_remapping:
                if self.dataset_type == 'train' and random.random() < self.text_context_remapping_prob:
                    context_text = self.text_context_remapping[context_text]
            context_text_tokens = self.text_tokenizer.encode(
                context_text, tokenizer_name=self.text_conditioning_tokenizer_name
            )
            has_text_context = True
        else:
            context_text = f"[{language.upper()}]" if self.add_language_to_context_text else "[NO TEXT CONTEXT]"
            context_text_tokens = self.text_tokenizer.encode(
                context_text, tokenizer_name=self.text_conditioning_tokenizer_name
            )
            has_text_context = False

        if self.pad_context_text_to_max_duration:
            _required_len = int(self.context_duration_max * self.sample_rate / self.codec_model_samples_per_frame) + 2
            if len(context_text_tokens) < _required_len:
                _pad_id = self.text_tokenizer.tokenizer_pad_ids[self.text_conditioning_tokenizer_name]
                context_text_tokens += [_pad_id] * (_required_len - len(context_text_tokens))
            else:
                context_text_tokens = context_text_tokens[:_required_len]

        return torch.tensor(context_text_tokens, dtype=torch.int32), has_text_context

    def _compute_align_prior(
        self,
        cut: Cut,
        cut_index: int,
        batch_tokenizer_names: list[str],
        target_audio_lens: torch.Tensor,
        target_codes_list: list[torch.Tensor],
    ) -> torch.Tensor:
        tok_name = batch_tokenizer_names[cut_index]
        full_text_len = sum(
            [
                len(self.text_tokenizer.encode(sup.text, tokenizer_name=tok_name))
                for sup in cut.supervisions
                if sup.speaker in self.output_roles
            ]
        )

        if self.add_text_bos:
            full_text_len += 2 * sum([1 for sup in cut.supervisions if sup.speaker in self.output_roles])
        else:
            # cont eos token
            full_text_len += sum([1 for sup in cut.supervisions if sup.speaker in self.output_roles])

        full_text_len = max(1, full_text_len)

        if self.load_cached_codes_if_available and cut.has_custom("target_codes"):
            spec_len = int(target_codes_list[-1].shape[0]) + 1
        else:
            spec_len = (
                int(target_audio_lens[cut_index] / self.codec_model_samples_per_frame) + 2
            )  # +1 extra in case it was truncated

        align_prior = beta_binomial_prior_distribution(
            phoneme_count=full_text_len, mel_count=spec_len, scaling_factor=self.prior_scaling_factor
        )
        return torch.tensor(align_prior, dtype=torch.float32)

    def _collect_cut_features(
        self, cuts: CutSet, batch_tokenizer_names: list[str], target_audio_lens: torch.Tensor
    ) -> Dict[str, List]:
        features = {
            "dataset_names": [],
            "audio_16khz": [],
            "audio_lens_16khz": [],
            "align_priors": [],
            "target_codes": [],
            "source_codes": [],
            "context_audio": [],
            "context_audio_lens": [],
            "context_audio_codes": [],
            "context_audio_codes_lens": [],
            "context_text_tokens": [],
            "context_text_tokens_lens": [],
            "has_text_context": [],
            "rewards": [],
            "languages": [],
        }

        for i, cut in enumerate(cuts):
            features["dataset_names"].append(self._get_dataset_name(cut))

            language = self._get_language(cut)
            features["languages"].append(language)
            context_text = next((sup.context_text for sup in cut.supervisions if sup.has_custom("context_text")), None)

            target_codes, source_codes = self._load_cached_codes(cut)
            if target_codes is not None:
                features["target_codes"].append(target_codes)
            if source_codes is not None:
                features["source_codes"].append(source_codes)

            context_audio, context_audio_codes = self._load_context_audio_or_codes(cut, context_text)
            if context_audio is not None:
                features["context_audio"].append(context_audio)
                features["context_audio_lens"].append(context_audio.shape[0])
            if context_audio_codes is not None:
                features["context_audio_codes"].append(context_audio_codes)
                features["context_audio_codes_lens"].append(context_audio_codes.shape[0])

            if self.load_16khz_audio:
                audio_16khz = self._load_audio_16khz(cut)
                features["audio_16khz"].append(audio_16khz)
                features["audio_lens_16khz"].append(audio_16khz.shape[0])

            if self.use_text_conditioning_tokenizer:
                context_text_tokens, has_text_context = self._encode_context_text(context_text, language)
                features["context_text_tokens"].append(context_text_tokens)
                features["context_text_tokens_lens"].append(context_text_tokens.shape[0])
                features["has_text_context"].append(has_text_context)

            if self.include_align_prior:
                features["align_priors"].append(
                    self._compute_align_prior(
                        cut,
                        i,
                        batch_tokenizer_names,
                        target_audio_lens,
                        features["target_codes"],
                    )
                )

            reward = next((sup.reward for sup in reversed(cut.supervisions) if sup.has_custom("reward")), None)
            if reward is not None:
                features["rewards"].append(reward)

        return features

    def _add_optional_batch_fields(
        self,
        batch_dict: Dict[str, Union[torch.Tensor, List]],
        phoneme_data: Dict[str, Union[torch.Tensor, None]],
        features: Dict[str, List],
    ):
        target_codes_list = features["target_codes"]
        if target_codes_list:
            batch_dict["audio_codes"] = collate_matrices(target_codes_list, padding_value=0).transpose(1, 2)
            batch_dict["audio_codes_lens"] = torch.IntTensor([c.shape[0] for c in target_codes_list])

        source_codes_list = features["source_codes"]
        if source_codes_list:
            batch_dict["source_codes"] = collate_matrices(source_codes_list, padding_value=0).transpose(1, 2)
            batch_dict["source_codes_lens"] = torch.IntTensor([c.shape[0] for c in source_codes_list])

        if self.phoneme_tokenizer is not None:
            batch_dict["phoneme_tokens"] = phoneme_data["target_phoneme_tokens"]
            batch_dict["phoneme_tokens_lens"] = phoneme_data["target_phoneme_lens"]
            batch_dict["phoneme_turn_dropout"] = phoneme_data["phoneme_turn_dropout"]

        audio_list_16khz = features["audio_16khz"]
        if len(audio_list_16khz) > 0:
            batch_dict["audio_16khz"] = collate_vectors(audio_list_16khz, padding_value=0.0)
            batch_dict["audio_lens_16khz"] = torch.IntTensor(features["audio_lens_16khz"])

        context_audio_list = features["context_audio"]
        if len(context_audio_list) > 0:
            batch_dict["context_audio"] = collate_vectors(context_audio_list, padding_value=0.0)
            batch_dict["context_audio_lens"] = torch.IntTensor(features["context_audio_lens"])

        context_audio_codes_list = features["context_audio_codes"]
        if len(context_audio_codes_list) > 0:
            batch_dict["context_audio_codes"] = collate_matrices(context_audio_codes_list, padding_value=0).transpose(
                1, 2
            )
            batch_dict["context_audio_codes_lens"] = torch.IntTensor(features["context_audio_codes_lens"])

        if self.use_text_conditioning_tokenizer:
            batch_dict['context_text_tokens'] = collate_vectors(
                tensors=features["context_text_tokens"],
                padding_value=self.text_tokenizer.tokenizer_pad_ids[self.text_conditioning_tokenizer_name],
            )
            batch_dict['context_text_tokens_lens'] = torch.IntTensor(features["context_text_tokens_lens"])
            batch_dict['has_text_context'] = torch.BoolTensor(features["has_text_context"])

        prior_list = features["align_priors"]
        if self.include_align_prior:
            spec_max_len = max([prior.shape[0] for prior in prior_list])
            text_max_len = max([prior.shape[1] for prior in prior_list])
            batch_dict["align_prior_matrix"] = stack_tensors(prior_list, max_lens=[text_max_len, spec_max_len])

        reward_list = features["rewards"]
        if len(reward_list) > 0:
            batch_dict['rewards'] = torch.FloatTensor(reward_list)

    def _build_batch_dict(
        self,
        cuts: CutSet,
        audio_data: Dict[str, torch.Tensor],
        text_data: Dict[str, torch.Tensor],
        phoneme_data: Dict[str, Union[torch.Tensor, None]],
        features: Dict[str, List],
    ) -> Dict[str, Union[torch.Tensor, List]]:
        batch_dict = {
            "sample_id": [str(cut.id) for cut in cuts],
            "dataset_names": features["dataset_names"],
            "languages": features["languages"],
            "source_audio": audio_data["source_audio"],
            "source_audio_lens": audio_data["source_audio_lens"],
            "audio": audio_data["target_audio"],
            "audio_lens": audio_data["target_audio_lens"],
            "text": text_data["target_text_tokens"],
            "text_lens": text_data["target_token_lens"],
            "raw_texts": [
                " ".join(s.text for s in cut.supervisions if s.speaker in self.output_roles) for cut in cuts
            ],
            "task": [getattr(cut, "task", "tts") for cut in cuts],
        }

        if "timing_ids" in text_data:
            batch_dict["timing_ids"] = text_data["timing_ids"]
        if "source_tokens" in text_data:
            batch_dict["source_tokens"] = text_data["source_tokens"]
            batch_dict["source_token_lens"] = text_data["source_token_lens"]
        self._add_optional_batch_fields(batch_dict, phoneme_data, features)

        agent_mask, agent_mask_lens = collate_speaker_mask_channel(
            cuts,
            self.frame_length,
            self.output_roles,
        )

        user_mask, user_mask_lens = collate_speaker_mask_channel(
            cuts,
            self.frame_length,
            self.input_roles,
        )

        batch_dict["agent_mask"] = agent_mask
        batch_dict["agent_mask_lens"] = agent_mask_lens
        batch_dict["user_mask"] = user_mask
        batch_dict["user_mask_lens"] = user_mask_lens
        return batch_dict

    def __getitem__(self, cuts: CutSet) -> Dict[str, Union[torch.Tensor, List]]:
        self._initialize_tokenizers()
        cuts, batch_tokenizer_names = self._prepare_cuts(cuts)

        # `audio_cuts` are the original cuts (audio is loaded from them); `cuts` are what every other channel is built from: the same cuts, except
        # that a cut shifted by `context_as_source` is replaced by a copy that is S seconds longer with all its supervisions S seconds later.
        audio_cuts, shifts = cuts, None
        if self.context_as_source:
            found = [self._context_shift_seconds(cut) for cut in cuts]
            if self.filter_empty_user_channel:
                keep = self._drop_empty_user_channel(cuts, found)
                if len(keep) < len(cuts):
                    cuts = CutSet.from_cuts([cuts[i] for i in keep])
                    audio_cuts = cuts
                    found = [found[i] for i in keep]
                    batch_tokenizer_names = [batch_tokenizer_names[i] for i in keep]
            if any(found):
                shifts = found
                cuts = CutSet.from_cuts([_shifted_cut(c, sh) if sh > 0 else c for c, sh in zip(cuts, shifts)])

        if self.filter_text_not_fitting:
            # text first: a cut whose text does not fit is removed from the batch before audio and phonemes are built
            text_data = self._collate_text_channels(cuts, batch_tokenizer_names)
            kept = text_data["kept_idx"]
            if len(kept) < len(cuts):
                cuts = CutSet.from_cuts([cuts[i] for i in kept])
                audio_cuts = CutSet.from_cuts([audio_cuts[i] for i in kept])
                if shifts is not None:
                    shifts = [shifts[i] for i in kept]
                batch_tokenizer_names = [batch_tokenizer_names[i] for i in kept]
            audio_data = self._collate_audio_channels(audio_cuts, shifts)
            phoneme_data = self._collate_phoneme_tokens(cuts)
        else:
            audio_data = self._collate_audio_channels(audio_cuts, shifts)
            text_data = self._collate_text_channels(cuts, batch_tokenizer_names)
            phoneme_data = self._collate_phoneme_tokens(cuts)
        features = self._collect_cut_features(cuts, batch_tokenizer_names, audio_data["target_audio_lens"])

        return self._build_batch_dict(cuts, audio_data, text_data, phoneme_data, features)


_SPECIAL_TOKEN_RE = re.compile(r"<SPECIAL_\d+>|<unk>|<pad>|</s>|<s>|<bos>|<eos>", re.IGNORECASE)
_ENDS_SENTENCE_RE = re.compile(r"[.!?…。！？]['\"”’»)\]]*\s*$")


def clean_text(text: str) -> str:
    """Remove every special token from supervision text: `<SPECIAL_n>` (fill `*` = 21, phrase BOS = 20), `<unk>`, `<pad>`, `<s>`, `</s>`, `<bos>`, `<eos>`, and the characters `*` and `^`."""
    if text is None:
        return ""
    text = _SPECIAL_TOKEN_RE.sub("", text).replace("*", "").replace("^", "")
    return re.sub(r"\s+", " ", text).strip()


_IPA_SPECIAL_RE = re.compile(r"<pad>|<unk>|<blank>|<s>|</s>|<bos>|<eos>", re.IGNORECASE)


def clean_ipa(ipa: str) -> str:
    """Remove the layout symbols of the IPA string: `3` (= `*` fill), `2` (= `^` phrase BOS) and the literal special-token strings (`<pad>` runs mark silence between phrases inside a sentence in the phrase
    data; `<unk>`, `<blank>`, ...). The data generator rejects IPA that contains the digits, so no real phoneme is lost."""
    if not ipa:
        return ""
    return _IPA_SPECIAL_RE.sub("", ipa).replace("2", "").replace("3", "")


def _target_language(cut, supervision=None):
    """Language of the target text: `lang_tgt` of the cut, else `lang`, else the `language` of the supervision, else None (the caller decides what a missing language means)."""
    custom = cut.custom or {}
    language = custom.get("lang_tgt") or custom.get("lang")
    if not language and supervision is not None:
        language = getattr(supervision, "language", None)
    return language or None


def _supervision_text(supervision) -> str:
    """The text the dataset tokenizes: `normalized_text` when the supervision has it (it carries the layout markers in the phrase data, removed by clean_text), else `text`."""
    if supervision.has_custom("normalized_text") and supervision.normalized_text:
        return supervision.normalized_text
    return supervision.text


def build_speaker_mask_channel(
    cut: Cut,
    frame_length: Seconds,
    output_roles: set[str],
) -> torch.Tensor:
    total = compute_num_frames(cut.duration, frame_length, cut.sampling_rate)
    mask = torch.zeros(total, dtype=torch.float32)

    for supervision in cut.supervisions:
        start = compute_num_frames(supervision.start, frame_length, cut.sampling_rate)
        end = compute_num_frames(supervision.end, frame_length, cut.sampling_rate)

        if supervision.speaker in output_roles:
            mask[start:end] = 1.0

    return mask


def collate_speaker_mask_channel(
    cuts: CutSet,
    frame_length: Seconds,
    output_roles: set[str],
):
    masks = [build_speaker_mask_channel(cut, frame_length, output_roles) for cut in cuts]
    mask_lens = torch.tensor([len(m) for m in masks])
    return collate_vectors(masks, padding_value=0.0), mask_lens


def build_token_channel(
    cut: Cut,
    frame_length: Seconds,
    roles: set[str],
    ids_fn,
    bos_id: int,
    eos_id: int,
    fill_id: int,
    pad_id: int,
    sentence_text_fn=None,
    skip_fn=None,
    stats: dict = None,
    drop_if_not_fit: bool = False,
    windows: list = None,
) -> Optional[torch.Tensor]:
    """
    One token row (one id per 80 ms frame) of the supervisions whose speaker is in `roles`. Same algorithm as `build_token_channel` of
    NeMo_S2S/.../s2s_st_dataset_concat_v1_3.py (duplex translation), generic over the id space so the text and the phoneme channels share it:

      * every phrase (supervision) starts with BOS on its own start frame (never earlier than the end of the previous phrase), followed by as many of its tokens as fit before the
        phrase ends (one frame is taken by BOS);
      * tokens that do not fit are carried over to the next phrase, which writes its own BOS first, then the carried tokens, then its own; text left after the last phrase is dropped;
      * once the pending tokens are exhausted the rest of the phrase is filled with `fill_id` (the duration cue);
      * PAD before the first phrase and wherever there is no phrase (silence);
      * EOS on the LAST frame of a phrase when the tokens written so far complete a supervision whose text ends with sentence punctuation (`sentence_text_fn(supervision)`),
        and always on the last frame of the last supervision.
    `ids_fn(supervision, index) -> list[int]` gives the tokens of one supervision, `skip_fn(supervision) -> bool` drops a whole supervision (turn dropout). `stats` (dict) is updated in place
    with phrases / carried_phrases / carried_tokens / dropped_tokens / sentence_eos.
    `windows` (list, optional): receives `(first frame, end frame)` of every phrase that got a BOS (the timing channel is built from them, so it matches the BOS frames exactly).
    `drop_if_not_fit` (default False): return None as soon as a token does not fit its own phrase (carried over, dropped after the last phrase, or overwritten by an EOS), so the caller can remove the whole cut.
    """
    total = compute_num_frames(cut.duration, frame_length, cut.sampling_rate)
    row = torch.full((total,), pad_id, dtype=torch.long)
    sups = sorted((s for s in cut.supervisions if s.speaker in roles), key=lambda s: s.start)
    queue: list = []  # (token id, index of the supervision that owns it)
    cursor = 0
    eospos = None
    for i, supervision in enumerate(sups):
        if skip_fn is not None and skip_fn(supervision):
            continue
        queue.extend((t, i) for t in ids_fn(supervision, i))
        _count(stats, phrases=1)
        start_pos = compute_num_frames(supervision.start, frame_length, cut.sampling_rate)
        if start_pos >= total:
            logging.warning(f"Ill-constructed example: supervision start frame {start_pos} >= {total} frames of the cut. cut id: {cut.id}")
            continue
        eospos = compute_num_frames(supervision.end, frame_length, cut.sampling_rate)
        pos = max(start_pos, cursor)
        end = min(eospos, total)
        if pos >= end:  # no frame for this phrase: its tokens move on to the next one
            if drop_if_not_fit and queue:
                return None
            if i < len(sups) - 1 and queue:
                _count(stats, carried_phrases=1)
            continue
        n = min(len(queue), end - pos - 1)  # one frame is taken by BOS
        row[pos] = bos_id
        if windows is not None:
            windows.append((pos, end))
        last_owner = i
        if n > 0:
            row[pos + 1 : pos + 1 + n] = torch.as_tensor([t for t, _ in queue[:n]], dtype=torch.long)
            _count(stats, carried_tokens=sum(owner != i for _, owner in queue[:n]))
            last_owner = queue[n - 1][1]
        del queue[:n]
        if drop_if_not_fit and queue:
            return None
        if not queue:
            row[pos + 1 + n : end] = fill_id
        elif i < len(sups) - 1:
            _count(stats, carried_phrases=1)
        cursor = end
        if n > 0 and end - 1 > pos and sentence_text_fn is not None:
            if (not queue or queue[0][1] != last_owner) and _ENDS_SENTENCE_RE.search(sentence_text_fn(sups[last_owner])):
                _count(stats, sentence_eos=1)
                if drop_if_not_fit and int(row[end - 1]) not in (bos_id, eos_id, fill_id, pad_id):
                    return None
                if stats is not None:
                    _count_eos_overwrite(stats, int(row[end - 1]), bos_id, eos_id, fill_id, pad_id)
                row[end - 1] = eos_id
    if queue:
        if drop_if_not_fit:
            return None
        _count(stats, dropped_tokens=len(queue))
    if eospos is not None:
        # eospos is the COUNT of complete frames up to the end of the last supervision, so its last valid frame index is eospos - 1
        last = min(max(eospos - 1, 0), total - 1)
        if drop_if_not_fit and int(row[last]) not in (bos_id, eos_id, fill_id, pad_id):
            return None
        if stats is not None:
            _count_eos_overwrite(stats, int(row[last]), bos_id, eos_id, fill_id, pad_id)
        row[last] = eos_id
    return row


def _count_eos_overwrite(stats: dict, previous: int, bos_id: int, eos_id: int, fill_id: int, pad_id: int) -> None:
    """Statistics only: what an EOS written on a frame replaced (a phrase BOS, a real token, or nothing but fill / PAD / another EOS)."""
    if previous == bos_id:
        _count(stats, eos_overwrote_bos=1)
    elif previous not in (eos_id, fill_id, pad_id):
        _count(stats, eos_overwrote_token=1)


def _count(stats: dict, **increments: int) -> None:
    if stats is not None:
        for key, value in increments.items():
            stats[key] = stats.get(key, 0) + int(value)


def _timing_row(windows: list, total: int, max_frames: Optional[int] = None) -> torch.Tensor:
    """Timing row (one int per frame): inside every phrase window `(first, end)` the remaining length counted down from the phrase length (on the BOS frame) to 1; 0 elsewhere. Clipped to `max_frames` when given."""
    row = torch.zeros(total, dtype=torch.long)
    for first, end in windows:
        n = end - first
        row[first:end] = n - torch.arange(n)
        if max_frames is not None:
            row[first:end] = row[first:end].clamp(max=max_frames)
    return row


def _shifted_cut(cut: Cut, shift: float) -> Cut:
    """Copy of `cut` that is `shift` seconds longer, every supervision `shift` seconds later (what text, phoneme, timing and mask channels are built from). The copy's recording is NOT shifted: load audio from the original cut."""
    return fastcopy(
        cut, duration=round(cut.duration + shift, 8), supervisions=[sup.with_offset(shift) for sup in cut.supervisions]
    )
