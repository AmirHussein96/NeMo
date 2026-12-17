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
import re

import torch
import torch.utils.data

from lhotse import CutSet, Seconds, compute_num_frames
from lhotse.cut import Cut
from lhotse.dataset.collation import collate_audio, collate_vectors
from lhotse.utils import ifnone

from nemo.collections.common.tokenizers import TokenizerSpec
from nemo.collections.speechlm2.data.utils import get_pad_id
from nemo.utils import logging

_DEFAULT_LANG_MAP = {
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
}


class DuplexS2SDatasetConcatV1_3(torch.utils.data.Dataset):
    """
    A dataset for duplex speech-to-speech models that handles bidirectional conversations.

    This dataset processes Lhotse CutSet objects containing recordings with supervision segments
    from different speakers (roles). It creates aligned representations of audio and text for
    both source (input) and target (output) channels, preserving temporal alignment between
    audio frames and text tokens.

    Args:
        tokenizer (TokenizerSpec):
            Tokenizer for converting text to token IDs and vice versa. Must support BOS and EOS tokens.
            It's expected to support PAD token as well, otherwise we will use 0 as the pad token
            and emit a warning.

        frame_length (Seconds):
            Duration of a single frame in seconds. Used to calculate frame positions for token alignment.

        source_sample_rate (int):
            Sample rate for source audio (e.g., 16000 Hz).

        target_sample_rate (int):
            Sample rate for target audio (e.g., 22050 Hz).

        input_roles (list[str], optional):
            List of speaker roles (cut.supervisions[:].speaker) to consider as inputs. Defaults to ["user"].

        output_roles (list[str], optional):
            List of speaker roles (cut.supervisions[:].speaker) to consider as outputs. Defaults to ["agent"].

        add_lang_prompt (bool, optional):
            If True, prepend a language-direction instruction token sequence before the
            audio stream for each sample. The prompt is built from ``cut.custom["lang_src"]``
            and ``cut.custom["lang_tgt"]`` (e.g. ``"de"`` and ``"es"``) and tokenized as:
            ``<bos> System\\nTranslate from {src} to {tgt}. <eos>``.
            Silence audio is inserted in both channels to keep frame alignment.
            Default: ``False``.

        lang_map (dict, optional):
            Mapping from 2-letter ISO code to full language name used when building the
            prompt text. Defaults to ``{"en": "English", "de": "German",
            "es": "Spanish", "fr": "French"}``.

    Returns:
        A dictionary with the following keys:
            - source_audio: Tensor of source waveform samples [B, T]
            - source_audio_lens: Tensor of source audio lengths [B]
            - target_audio: Tensor of target waveform samples [B, T]
            - target_audio_lens: Tensor of target audio lengths [B]
            - target_tokens: Tensor of target text tokens [B, T], with special tokens (BOS/EOS/PAD)
                at positions aligned with audio frames
            - target_token_lens: Tensor of target token sequence lengths [B]
            - source_tokens: Tensor of source text tokens [B, T], with special tokens (BOS/EOS/PAD)
                at positions aligned with audio frames
            - source_token_lens: Tensor of source token sequence lengths [B]
            - target_texts: List of full target texts joined from output_roles supervisions [B]
            - source_texts: List of full source (input) texts joined from input_roles supervisions [B]
            - lang_prompt: List of raw "{src}-{tgt}" lang_pair strings per sample [B] (alias of lang_pairs)
            - src_langs: List of source language codes per sample, from cut.custom["lang_src"] [B]
            - tgt_langs: List of target language codes per sample, from cut.custom["lang_tgt"] [B]
            - lang_pairs: List of "{src}-{tgt}" strings per sample [B]. Always populated from
                cut.custom, regardless of add_lang_prompt (empty string parts if metadata is missing).
            - prompt_lens: List of prompt lengths in tokens per sample (0 if disabled) [B]

    Notes:
        - The dataset ensures frame-level alignment between audio and text by inserting tokens at
          specific frame positions based on the timing of supervision segments.
        - PAD tokens (typically 0) are used to fill gaps where there's no text.
        - BOS tokens mark the beginning of each speech segment.
        - EOS tokens mark the end of each speech segment.
        - Text tokens from each speaker are placed at frame positions corresponding to their
          timestamp in the original recording, preserving the temporal relationship.
          This is a segment-level alignment only, not word-level alignment.
    """

    def __init__(
        self,
        tokenizer: TokenizerSpec,
        frame_length: Seconds,
        source_sample_rate: int,
        target_sample_rate: int,
        input_roles: list[str] = None,
        output_roles: list[str] = None,
        training_speaker_reference: str = None,
        training_speaker_duration: float = 3.0,
        add_lang_prompt: bool = False,
        lang_map: dict = None,
        lang_prompt_style: str = "long_chat_template",
        duration_labels: bool = False,
    ):
        self.duration_labels = duration_labels
        self.tokenizer = tokenizer
        self.frame_length = frame_length
        self.source_sample_rate = source_sample_rate
        self.target_sample_rate = target_sample_rate
        self.input_roles = set(ifnone(input_roles, ["user"]))
        self.output_roles = set(ifnone(output_roles, ["agent"]))
        self.training_speaker_duration = training_speaker_duration
        self.add_lang_prompt = add_lang_prompt
        assert lang_prompt_style in ("long_chat_template", "short_bos_targetlang_eos"), (
            f"Unknown lang_prompt_style={lang_prompt_style!r}; "
            "expected 'long_chat_template' or 'short_bos_targetlang_eos'"
        )
        self.lang_prompt_style = lang_prompt_style
        self.lang_map = lang_map if lang_map is not None else _DEFAULT_LANG_MAP
        self.source_samples_per_frame = int(source_sample_rate * frame_length)
        self.target_samples_per_frame = int(target_sample_rate * frame_length)
        assert tokenizer.bos is not None, "BOS support in the tokenizer is required for S2S models."
        assert tokenizer.eos is not None, "EOS support in the tokenizer is required for S2S models."

        if training_speaker_reference is not None:
            import torchaudio  # optional dependency, only needed for this feature

            audio, sr = torchaudio.load(training_speaker_reference)
            if audio.shape[0] > 1:
                audio = audio[0:1, :]
            if sr != target_sample_rate:
                audio = torchaudio.functional.resample(audio, sr, target_sample_rate)
            max_samples = int(self.training_speaker_duration * target_sample_rate)
            audio = audio[:, :max_samples]
            self._fixed_spk_audio = audio.squeeze(0)
            logging.info(
                "Fixed training speaker reference loaded: %s (%d samples @ %dHz)",
                training_speaker_reference, self._fixed_spk_audio.shape[0], target_sample_rate,
            )
        else:
            self._fixed_spk_audio = None

    def _build_lang_prompt_tokens(self, src_lang: str, tgt_lang: str, device: torch.device) -> torch.Tensor:
        """
        Build a token sequence for a language direction prompt.

        Looks up ``tgt_lang`` (e.g. ``"es"``) in ``self.lang_map`` and tokenizes
        a hand-written turn that mimics the underlying HF tokenizer's own chat
        template formatting (``<s>System\\n...</s>\\n<s>Assistant\\n``), so the
        prompt "looks like" what the pretrained LLM saw during its own
        instruction tuning, ending right where the assistant turn would start
        (i.e. right before the audio stream begins).

        NOTE: we deliberately do NOT call the tokenizer's ``apply_chat_template``
        here, for two reasons found while debugging a training crash:
          1) For some tokenizers (e.g. this Mistral-based one),
             ``apply_chat_template(..., tokenize=True)`` returns a
             ``BatchEncoding``/dict (with ``input_ids``/``attention_mask``
             keys) instead of a plain ``List[int]``. Passing that dict
             straight into ``torch.tensor(...)`` iterates over its string
             keys and crashes with
             ``TypeError: 'str' object cannot be interpreted as an integer``.
          2) Riva-Translate's chat template only recognizes a fixed table of
             English<->X language-pair codes (e.g. ``"de-en"``) as the system
             message content; any other content (including free text)
             silently falls back to the same generic
             "You are a translation expert." system message for every
             direction, defeating the purpose of language conditioning.
        Tokenizing our own text directly avoids both issues. The literal
        ``<s>``/``</s>`` substrings below are recognized by this tokenizer as
        the actual BOS/EOS special tokens (verified: they map to the same ids
        as ``tokenizer.bos``/``tokenizer.eos``, with no duplication), so we
        don't additionally prepend/append them.

        ``lang_prompt_style="short_bos_targetlang_eos"`` instead emits just
        ``<bos>{tgt_name}<eos>`` (3 tokens; language names are single tokens).

        Falls back to ``<eos>`` only when a code is unknown/missing.
        """
        try:
            tgt_name = self.lang_map.get(tgt_lang.lower())
            if tgt_name is None:
                raise ValueError(f"Unknown target language code: {tgt_lang!r}")
            if self.lang_prompt_style == "short_bos_targetlang_eos":
                # 3 tokens only: <bos> {TargetLanguageName} <eos>  (e.g. <s>German</s>)
                prompt_text = f"<s>{tgt_name}</s>"
            else:
                prompt_text = f"<s>System\nYou are an expert at translating to {tgt_name}.</s>\n<s>Assistant\n"
            ids = self.tokenizer.text_to_ids(prompt_text)
        except Exception as e:
            logging.warning(
                f"[DuplexS2SDatasetConcatV1_3] Could not build lang prompt for {src_lang!r}->{tgt_lang!r}: {e}. Using EOS only."
            )
            ids = [self.tokenizer.eos]
        return torch.tensor(ids, dtype=torch.long, device=device)

    def __getitem__(self, cuts: CutSet) -> dict:
        cuts = cuts.transform_text(_strip_timestamps)
        source_audio, source_audio_lens = collate_audio(cuts.resample(self.source_sample_rate))
        # vals = [float(c.custom['src_duration'])*self.source_sample_rate for c in cuts]
        # source_audio_lens = torch.tensor(vals, dtype=decode_source_audio_lens.dtype, device=decode_source_audio_lens.device)
        # `source_audio_lens` above is now always the FULL collated audio length (not the
        # "true"/cut.custom['src_duration']-based length the commented-out override used
        # to substitute in). `decode_source_audio_lens` -- only ever used downstream as the
        # `tokens_len` reported by offline_inference (nemotron_voicetranslate_stt_model.py /
        # duplex_s2s_speech_decoder_model2.py), never for masking/encoding here -- must stay
        # in sync with that choice, so alias it to the same full length instead of the now-
        # disabled "true" length.
        decode_source_audio_lens = source_audio_lens
        if cuts[0].custom.get('target_audio') is not None:
            target_audio, target_audio_lens = collate_audio(
                cuts.resample(self.target_sample_rate), recording_field="target_audio"
            )
            
        else:
            target_audio, target_audio_lens = None, None
            
        duration_labels = None
        if self.duration_labels:
            target_tokens, target_token_lens, duration_labels = collate_token_channel(
                cuts, self.tokenizer, self.frame_length, roles=self.output_roles, return_durations=True
            )
        else:
            target_tokens, target_token_lens = collate_token_channel(
                cuts, self.tokenizer, self.frame_length, roles=self.output_roles
            )
        source_tokens, source_token_lens = collate_token_channel(
            cuts, self.tokenizer, self.frame_length, roles=self.input_roles
        )
        # extract speaker first turn audio for speaker conditioning
        if self._fixed_spk_audio is not None:
            batch_size = len(cuts)
            fixed_len = self._fixed_spk_audio.shape[0]
            first_turn_audio = (
                self._fixed_spk_audio.unsqueeze(0).expand(batch_size, -1).clone()
                .to(dtype=source_audio.dtype, device=source_audio.device)
            )
            first_turn_audio_lens = torch.full((batch_size,), fixed_len, dtype=torch.long, device=source_audio.device)
        else:
            first_turn_audio, first_turn_audio_lens = collate_first_turn_audio_source(
                cuts.resample(self.target_sample_rate), roles=self.input_roles, duration=self.training_speaker_duration
            )

        # --- per-sample language metadata (always available, regardless of add_lang_prompt) ---
        # Pulled straight from cut.custom, same fields used to build the prompt below.
        # Exposed on the batch so downstream code (e.g. ResultsLogger) can log which
        # language pair each prediction belongs to, without needing add_lang_prompt=True.
        src_langs, tgt_langs, lang_pairs = [], [], []
        for cut in cuts:
            custom = cut.custom or {}
            src_lang = custom.get("lang_src", "") or ""
            tgt_lang = custom.get("lang_tgt", "") or ""
            src_langs.append(src_lang)
            tgt_langs.append(tgt_lang)
            lang_pairs.append(f"{src_lang}-{tgt_lang}")

        # --- optional language-direction prompt ---
        # Prompt tokens are returned as a SEPARATE field (DuplexSTT-style).
        # The model's prepare_inputs inserts them into source_encoded at the feature level,
        # so target_tokens/audio are NOT modified here — no loss masking needed.
        prompt_token_lens_list = []
        prompt_ids_list = []
        if self.add_lang_prompt:
            pad_id = get_pad_id(self.tokenizer)
            for src_lang, tgt_lang in zip(src_langs, tgt_langs):
                prompt_ids = self._build_lang_prompt_tokens(src_lang, tgt_lang, device=target_tokens.device)
                prompt_ids_list.append(prompt_ids)
                prompt_token_lens_list.append(len(prompt_ids))
            prompt_tokens = collate_vectors(prompt_ids_list, padding_value=pad_id)
            prompt_token_lens = torch.tensor(prompt_token_lens_list, dtype=torch.long)
        else:
            prompt_tokens = None
            prompt_token_lens = torch.zeros(len(cuts), dtype=torch.long)

        return {
            "sample_id": [str(cut.id) for cut in cuts],
            "source_audio": source_audio,
            "source_audio_lens": source_audio_lens,
            "target_audio": target_audio,
            "target_audio_lens": target_audio_lens,
            "target_tokens": target_tokens,
            "decode_source_audio_lens": decode_source_audio_lens,
            "target_token_lens": target_token_lens,
            "source_tokens": source_tokens,
            "source_token_lens": source_token_lens,
            "target_texts": [
                " ".join(s.text for s in cut.supervisions if s.speaker in self.output_roles) for cut in cuts
            ],
            # Source-language transcript per cut; used as the RNNT loss target for the
            # auxiliary ASR objective (model.use_rnnt_loss=true).
            "source_texts": [
                " ".join(s.text for s in cut.supervisions if s.speaker in self.input_roles) for cut in cuts
            ],
            "first_turn_audio": first_turn_audio,
            "first_turn_audio_lens": first_turn_audio_lens,
            "formatter": [getattr(cut, "formatter", "s2s_duplex") for cut in cuts],
            "lang_prompt": lang_pairs,
            "src_langs": src_langs,
            "tgt_langs": tgt_langs,
            "lang_pairs": lang_pairs,
            "prompt_token_lens": prompt_token_lens,
            **( {"prompt_tokens": prompt_tokens} if prompt_tokens is not None else {} ),
            **( {"duration_labels": duration_labels} if duration_labels is not None else {} ),
        }


def collate_first_turn_audio(
    cuts: CutSet,
    roles: set[str],
    recording_field: str = "target_audio",
) -> tuple[torch.Tensor, torch.Tensor]:
    first_turn_audios = []
    first_turn_audios_lens = []
    for cut in cuts:
        first_supervision = [s for s in cut.supervisions if s.speaker in roles][0]
        truncated_audio = cut.truncate(offset=max(0, first_supervision.start), duration=first_supervision.duration).load_custom(recording_field)
        first_turn_audios.append(truncated_audio.squeeze(0))
        first_turn_audios_lens.append(truncated_audio.shape[-1])

    return collate_vectors(first_turn_audios, padding_value=0), torch.tensor(first_turn_audios_lens)


def collate_first_turn_audio_source(
    cuts: CutSet,
    roles: set[str],
    duration: float = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    first_turn_audios = []
    first_turn_audios_lens = []
    for cut in cuts:
        first_supervision = [s for s in cut.supervisions if s.speaker in roles][0]
        # truncated_audio = cut.truncate(offset=max(0, first_supervision.start), duration=first_supervision.duration).load_audio()
        truncated_audio = cut.truncate(offset=max(0, first_supervision.start), duration=duration).load_audio()
        first_turn_audios.append(truncated_audio.squeeze(0))
        first_turn_audios_lens.append(truncated_audio.shape[-1])

    return collate_vectors(first_turn_audios, padding_value=0), torch.tensor(first_turn_audios_lens)


def collate_token_channel(
    cuts: CutSet,
    tokenizer: TokenizerSpec,
    frame_length: Seconds,
    roles: set[str],
    stats: dict = None,
    return_durations: bool = False,
):
    """Returns ``(tokens, token_lens)``; with ``return_durations=True`` also ``duration_labels`` (B, T): the phrase
    length in frames (``end - pos``) on each phrase's BOS frame, 0 elsewhere (see ``_duration_row``)."""
    pad_id = get_pad_id(tokenizer)
    wait_id = _single_token_id(tokenizer, "*")
    all_windows = [[] for _ in cuts]
    tokens = [
        build_token_channel(
            c,
            tokenizer=tokenizer,
            frame_length=frame_length,
            roles=roles,
            pad_id=pad_id,
            wait_id=wait_id,
            stats=stats,
            windows=w if return_durations else None,
        )
        for c, w in zip(cuts, all_windows)
    ]
    token_lens = torch.tensor([len(tt) for tt in tokens])
    padded = collate_vectors(tokens, padding_value=pad_id)
    if not return_durations:
        return padded, token_lens
    durations = collate_vectors([_duration_row(w, len(tt)) for w, tt in zip(all_windows, tokens)], padding_value=0)
    return padded, token_lens, durations


def build_token_channel(
    cut: Cut,
    tokenizer: TokenizerSpec,
    frame_length: Seconds,
    roles: set[str],
    pad_id: int = -1,
    wait_id: int = None,
    stats: dict = None,
    windows: list = None,
) -> torch.Tensor:
    """
    Builds the text-token row of one channel: every phrase starts with BOS at its own start frame, followed by as many
    of its text tokens as fit before the phrase ends. Text that does not fit is carried over to the next phrase, which
    writes its own BOS first and then the carried tokens before its own text. Once the pending text is exhausted, the
    rest of that phrase's frames are filled with the "wait" token ``*`` (instead of PAD; the model must not scale its loss). There is no ``^`` marker. Text is never
    written before its own phrase starts; only the last phrase can still lose text (counted in ``stats``).

    ``windows``, if a list, receives one ``(pos, end)`` frame window per phrase that got a BOS (``pos`` = BOS frame,
    ``end`` = one past the phrase's last frame); ``end - pos`` is the phrase duration in frames.

    ``stats``, if given, is updated in place with ``phrases``, ``carried_phrases`` (phrases that overflowed into the
    next one), ``carried_tokens`` (tokens written in a later phrase than their own), ``truncated`` and
    ``dropped_tokens`` (text lost for good), ``no_wait_frame`` (phrases whose text ended exactly at the phrase end, so
    they get no wait token) and ``eos_hits_text`` (of those, the last phrase, whose final text token EOS overwrites).

    Whenever the text written up to a phrase's end completes a phrase that ends with sentence-ending punctuation
    (``.``, ``!``, ``?``, ...), EOS is also written on the last frame of that phrase's duration (``sentence_eos`` in
    ``stats``; ``eos_hits_text`` also counts the cases where it overwrites a text token). The next phrase starts again
    with BOS + text. The final EOS of the last phrase is still always written.
    """
    if wait_id is None:
        wait_id = _single_token_id(tokenizer, "*")
    diagnostic = f"Extra info: {cut.id=}"
    if getattr(cut, "shard_origin", None) is not None:
        diagnostic = f"{diagnostic} {cut.shard_origin=}"
    total = compute_num_frames(cut.duration, frame_length, cut.sampling_rate)
    tokens = torch.ones(total, dtype=torch.long) * pad_id
    sups = [s for s in cut.supervisions if s.speaker in roles]
    queue: list[tuple[int, int]] = []  # (token id, index of the phrase that owns it)
    cursor = 0
    eospos = None
    for i, supervision in enumerate(sups):
        text_ids = tokenizer.text_to_ids(supervision.text if i == 0 else " " + supervision.text)
        queue.extend((t, i) for t in text_ids)
        _count(stats, phrases=1)
        start_pos = compute_num_frames(supervision.start, frame_length, cut.sampling_rate)
        if start_pos >= len(tokens):
            logging.warning(
                f"Ill-constructed example: the beginning offset of a supervision {start_pos} is larger than or equal to the example's length {len(tokens)}. {diagnostic}"
            )
            continue
        eospos = compute_num_frames(supervision.end, frame_length, cut.sampling_rate)
        pos = max(start_pos, cursor)  # never earlier than the phrase's own start
        end = min(eospos, len(tokens))
        if pos >= end:  # no frame at all for this phrase: its text moves on to the next one
            if i < len(sups) - 1 and queue:
                _count(stats, carried_phrases=1)
            continue
        n = min(len(queue), end - pos - 1)  # one frame is taken by BOS
        tokens[pos] = tokenizer.bos
        if windows is not None:
            windows.append((pos, end))
        if n > 0:
            tokens[pos + 1 : pos + 1 + n] = torch.as_tensor([t for t, _ in queue[:n]], dtype=torch.long)
            _count(stats, carried_tokens=sum(owner != i for _, owner in queue[:n]))
            last_owner = queue[n - 1][1]
        del queue[:n]
        if not queue:
            tokens[pos + 1 + n : end] = wait_id
            if pos + 1 + n >= end:  # the text ended exactly at the phrase end: no frame is left for the wait token
                _count(stats, no_wait_frame=1, eos_hits_text=int(i == len(sups) - 1))
        elif i < len(sups) - 1:
            _count(stats, carried_phrases=1)
        cursor = end
        if n > 0 and end - 1 > pos:
            # EOS closes a sentence: when the last token written so far completes a phrase whose text ends with
            # sentence-ending punctuation, EOS goes on the last frame of this phrase's duration (not right after the
            # punctuation). The next phrase then starts over with its own BOS + text.
            if (not queue or queue[0][1] != last_owner) and _ENDS_SENTENCE_RE.search(sups[last_owner].text):
                _count(stats, sentence_eos=1, eos_hits_text=int(pos + 1 + n >= end))
                tokens[end - 1] = tokenizer.eos
    if queue:  # whatever is left after the last phrase cannot be placed anywhere
        _count(stats, truncated=1, dropped_tokens=len(queue))
    if eospos is not None:
        # eospos = compute_num_frames(supervision.end, ...) gives the *count* of complete frames
        # up to the end of the last agent supervision, so valid frame indices are 0..eospos-1.
        # Placing EOS at eospos (one-past-end) would put it exactly at the truncation boundary
        # in the training step (target_tokens is cut to target_codes.shape[1] == eospos frames),
        # so it would never appear in training labels.  Use eospos-1 (the last valid frame).
        eos_frame = min(max(eospos - 1, 0), len(tokens) - 1)
        tokens[eos_frame] = tokenizer.eos
    return tokens


_ENDS_SENTENCE_RE = re.compile(r"[.!?…。！？]['\"”’»)\]]*\s*$")


def _strip_timestamps(
    text: str, _TIMESTAMP_PATTERN=re.compile(r"<\|\d+\|>"), _SPACE_PATTERN=re.compile(r"\s+")
) -> str:
    """
    Strips timestamp tokens from text, e.g. turns:
      '<|0|> Hey <|3|> <|3|> how <|5|> <|7|> are <|8|> <|8|> <|10|> you? <|12|>'
      into:
      'Hey how are you?'
    """
    # Regexp pattern args are cached compiled patterns (micro-optimization).
    text = _TIMESTAMP_PATTERN.sub("", text)  # strip timestamp tokens if present
    return _SPACE_PATTERN.sub(" ", text).strip()  # strip multi-whitespaces


def _single_token_id(tokenizer: TokenizerSpec, text: str) -> int:
    ids = tokenizer.text_to_ids(text)
    if len(ids) != 1:
        raise ValueError(f"Tokenizer must encode {text!r} as exactly one token, got {ids}.")
    return ids[0]


def _count(stats: dict | None, **increments: int) -> None:
    if stats is not None:
        for name, value in increments.items():
            stats[name] = stats.get(name, 0) + value


def _duration_row(windows: list, total: int) -> torch.Tensor:
    """One int per frame: on each phrase's BOS frame the phrase length ``end - pos`` in frames (the number the TTS timing
    channel counts down from, see ``_timing_row`` in the TTS dataset); 0 on every other frame."""
    row = torch.zeros(total, dtype=torch.long)
    for pos, end in windows:
        row[pos] = end - pos
    return row
