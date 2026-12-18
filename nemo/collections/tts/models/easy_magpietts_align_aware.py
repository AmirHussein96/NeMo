# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
# Alignment-aware fine-tuning variant. Copied from the TTS team's easy_magpietts.py (the version the RC recipe was trained with); only the class name and the
# dataset class (text_to_speech_dataset_lhotse_align_aware.py) differ. Alignment-aware changes (duplex-translation style channels: BOS per phrase, EOS from the target text, whole-recording
# source on the text clock, no turn splitting, no interruption marker) live in this file and that dataset file, not in the originals.
import json
import os
import random
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import wandb
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from omegaconf import DictConfig
from torch import nn
from torch.utils.data.distributed import DistributedSampler

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.metrics.wer import word_error_rate
from nemo.collections.asr.parts.mixins.transcription import TranscribeConfig
from nemo.collections.common.data.fallback import FallbackDataset
from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config
from nemo.collections.tts.data.text_to_speech_dataset_lhotse import MagpieTTSLhotseDataset, setup_tokenizers
from nemo.collections.tts.data.text_to_speech_dataset_lhotse_align_aware import MagpieTTSLhotseAlignAwareDataset
from nemo.collections.tts.models.easy_magpietts_inference import EasyMagpieTTSInferenceModel, TrainingMode
from nemo.collections.tts.modules import magpietts_modules as _mm
from nemo.collections.tts.modules.magpietts_modules import (
    LocalTransformerType,
    SpecialAudioToken,
    add_special_tokens,
    remove_eos_token,
    remove_special_tokens,
    worker_init_fn,
)
from nemo.collections.tts.parts.utils.helpers import (
    get_mask_from_lengths,
    get_speaker_embeddings_from_filepaths,
    process_text_for_cer,
    transcribe_with_whisper,
    transcribe_with_whisper_from_filepaths,
)
from nemo.core.classes.common import safe_instantiate
from nemo.utils import logging

try:
    from nemo.collections.tts.modules.utmosv2 import UTMOSv2Calculator

    HAVE_UTMOSV2 = True
except (ImportError, ModuleNotFoundError):
    HAVE_UTMOSV2 = False

from typing import List

from transformers import WhisperForConditionalGeneration, WhisperProcessor


def _global_language_means(values_by_lang, device):
    """Mean of the per-sample values of every language over all ranks, identical keys (sorted) on every rank.

    ``values_by_lang`` maps a language to the list of this rank's values (it may lack languages the other ranks have).
    Languages are gathered over the ranks, and the sum and the count of each are all-reduced, so every rank returns the
    same dict and issues the same collectives. Without ``torch.distributed`` it is the plain local mean.
    """
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    langs = set(values_by_lang)
    if distributed:
        gathered = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, sorted(langs))
        langs = {lang for rank_langs in gathered for lang in rank_langs}
    langs = sorted(langs)
    stats = torch.zeros(len(langs), 2, dtype=torch.float64, device=device)
    for i, lang in enumerate(langs):
        vals = values_by_lang.get(lang, [])
        stats[i, 0] = float(sum(vals))
        stats[i, 1] = float(len(vals))
    if distributed:
        torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
    return {lang: (stats[i, 0] / stats[i, 1].clamp(min=1)).float() for i, lang in enumerate(langs)}


@dataclass
class ProcessBatchOutput:
    """
    Output dataclass from process_batch containing loss values and model predictions.

    Attributes:
        loss: Total combined loss (codebook_loss + phoneme_loss + local_transformer_loss)
        codebook_loss: Cross-entropy loss for parallel audio codebook prediction
        phoneme_loss: Cross-entropy loss for phoneme prediction (None if no phoneme tokenizer)
        local_transformer_loss: Loss from local transformer (None if not used)
        local_transformer_logits: Logits from local transformer (None if not used)
        logits: Predicted logits for audio codes (B, T', num_codebooks * num_tokens_per_codebook)
        phoneme_logits: Predicted logits for phoneme tokens (None if no phoneme tokenizer)
        phoneme_tokens_target: Target phoneme tokens for loss computation
        phoneme_tokens_lens_target: Lengths of target phoneme tokens
        audio_codes_target: Target audio codes for loss computation (B, C, T'-1)
        audio_codes_lens_target: Lengths of target audio codes (B,)
        context_audio_codes: Processed context audio codes (B, C, T')
        context_audio_codes_lens: Length of processed context audio codes (B,)
        selected_training_mode: Name of the training mode used for this batch (e.g., "streaming_4_8")
    """

    loss: torch.Tensor
    codebook_loss: torch.Tensor
    phoneme_loss: Optional[torch.Tensor]
    local_transformer_loss: Optional[torch.Tensor]
    local_transformer_logits: Optional[torch.Tensor]
    logits: torch.Tensor
    phoneme_logits: Optional[torch.Tensor]
    phoneme_tokens_target: Optional[torch.Tensor]
    phoneme_tokens_lens_target: Optional[torch.Tensor]
    audio_codes_target: torch.Tensor
    audio_codes_lens_target: torch.Tensor
    context_audio_codes: torch.Tensor
    context_audio_codes_lens: torch.Tensor
    selected_training_mode: Optional[str]


class EasyMagpieTTSAlignAwareModel(EasyMagpieTTSInferenceModel):
    """
    Magpie-TTS Model Decoder Only Model with training support.

    Subclasses EasyMagpieTTSInferenceModel to add training_step, validation_step,
    process_batch, data loading, and training-specific configuration (loss weights,
    phoneme corruption, eval models for validation metrics).
    """

    def __init__(self, cfg: DictConfig, trainer: 'Trainer' = None):
        super().__init__(cfg=cfg, trainer=trainer)

        # Training-specific configuration
        self.dropout_text_input_prob = cfg.get('dropout_text_input_prob', 0.0)
        self.phoneme_corruption_batch_prob = cfg.get('phoneme_corruption_batch_prob', 0.0)
        self.phoneme_corruption_timestep_ratio = cfg.get('phoneme_corruption_timestep_ratio', 0.0)
        self.phoneme_corruption_unk_mode_prob = cfg.get('phoneme_corruption_unk_mode_prob', 0.5)
        self.phoneme_corruption_type = cfg.get('phoneme_corruption_type', 'repeat_skip_unk')
        self.phoneme_loss_weight = cfg.get('phoneme_loss_weight', 1.0)
        self.parallel_codebook_loss_scale = cfg.get('parallel_codebook_loss_scale', 1.0)
        self.local_transformer_loss_scale = cfg.get('local_transformer_loss_scale', 1.0)

        self.cross_entropy_loss = nn.CrossEntropyLoss(reduction='none')

        # Timing channel (default OFF, `use_timing_channel`): per text frame the remaining length of its phrase in frames (see the dataset's `build_timing`), embedded and added on the text clock like
        # the source channel. `timing_embedding`: "text" (default; the number as a string through the TTS text embedding, no new parameters) | "learned" (a small trainable table, row 0 = zeros).
        self.timing_max_frames = int(cfg.get('timing_max_frames', 750))
        self._timing_token_cache = {}  # number -> token ids (`text` mode: any number, no maximum)
        self.timing_digit_slots = int(cfg.get('timing_digit_slots', 3))
        if cfg.get('use_timing_channel', False) and cfg.get('timing_embedding', 'text') == 'digits':
            # `digits`: per-slot embeddings of the number's digit tokens (right-aligned, so units are always the last slot) + a mask, concatenated and mapped to the input width by a small trainable MLP.
            width = self.timing_digit_slots * cfg.embedding_dim + self.timing_digit_slots
            self.timing_digit_mlp = nn.Sequential(
                nn.Linear(width, cfg.embedding_dim), nn.GELU(), nn.Linear(cfg.embedding_dim, cfg.embedding_dim)
            )
            nn.init.normal_(self.timing_digit_mlp[2].weight, std=0.02)  # start as a small perturbation of the input, like `learned`
            nn.init.zeros_(self.timing_digit_mlp[2].bias)
        if cfg.get('use_timing_channel', False) and cfg.get('timing_embedding', 'text') == 'learned':
            self.timing_embedding_table = nn.Embedding(self.timing_max_frames + 1, cfg.embedding_dim, padding_idx=0)
            nn.init.normal_(self.timing_embedding_table.weight, std=0.02)
            with torch.no_grad():
                self.timing_embedding_table.weight[0].zero_()

        # Validation inference with metrics (optional)
        self.run_val_inference = cfg.get('run_val_inference', False)
        self.use_multilingual_asr = cfg.get('use_multilingual_asr', False)
        if self.run_val_inference:
            logging.info("Loading eval models for validation inference (ASR and speaker verification)...")
            if self.use_multilingual_asr:
                self.whisper_processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
                self.whisper_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3")
                self.whisper_model.eval()
                for param in self.whisper_model.parameters():
                    param.requires_grad = False
                self._eval_asr_model = None
            else:
                self._eval_asr_model = nemo_asr.models.EncDecRNNTBPEModel.from_pretrained(
                    model_name="nvidia/parakeet-ctc-0.6b"
                )
                self._eval_asr_model.freeze()
                self.whisper_processor = None
                self.whisper_model = None
            speaker_eval_path = self.cfg.get("eval_speaker_model_path", None)
            if speaker_eval_path:  # local .nemo (offline nodes)
                self._eval_speaker_verification_model = nemo_asr.models.EncDecSpeakerLabelModel.restore_from(
                    speaker_eval_path
                )
            else:
                self._eval_speaker_verification_model = nemo_asr.models.EncDecSpeakerLabelModel.from_pretrained(
                    model_name='titanet_large'
                )
            self._eval_speaker_verification_model.freeze()
            logging.info("Eval models loaded successfully.")

        # UTMOSv2 naturalness scoring for validation (optional)
        self.use_utmos = cfg.get('use_utmos', False)
        if self.use_utmos:
            assert HAVE_UTMOSV2, (
                "UTMOSv2 is required for UTMOS scoring but is not installed. "
                "Install it with: pip install git+https://github.com/sarulab-speech/UTMOSv2.git@v1.2.1"
            )
            self._utmos_calculator = UTMOSv2Calculator(device='cpu')
            logging.info("UTMOSv2 calculator initialized for validation naturalness scoring")

    def _get_state_dict_keys_to_exclude(self):
        return super()._get_state_dict_keys_to_exclude() + [
            '_speaker_verification_model',
            '_eval_asr_model',
            '_eval_speaker_verification_model',
            'whisper_model',
            'whisper_processor',
            '_utmos_calculator',
        ]

    def compute_loss(
        self,
        logits,
        audio_codes,
        audio_codes_lens,
        agent_mask_target=None,
    ):
        """Compute the average cross-entropy loss across audio codebooks.

        This loss is used by both the main Magpie-TTS prediction head and the
        optional local transformer prediction head.

        Args:
            logits: Predicted audio-token logits with shape
                ``(B, T, num_codebooks * num_tokens_per_codebook)``.
            audio_codes: Target audio codes with shape ``(B, C, T)``.
            audio_codes_lens: Valid target lengths with shape ``(B,)``.
            agent_mask_target: Optional frame-level mask with shape ``(B, T)``.
                When provided, loss is computed only at positions where the mask
                is nonzero.

        Returns:
            A tuple containing:

            - The scalar codebook loss averaged over all codebooks.
            - The length-based loss mask with shape ``(B, C, T)``.
        """
        loss_mask = get_mask_from_lengths(audio_codes_lens, x=audio_codes[:, 0])  # width = tensor width (a padded final-EOS column may be unused by every row)
        loss_mask = loss_mask.unsqueeze(1).repeat(1, audio_codes.size(1), 1)

        if agent_mask_target is not None:
            agent_mask_target = agent_mask_target.to(device=audio_codes.device, dtype=loss_mask.dtype)

        total_codebook_loss = None
        for codebook in range(audio_codes.size(1)):
            si = codebook * self.num_all_tokens_per_codebook
            ei = si + self.num_all_tokens_per_codebook
            codebook_logits = logits[:, :, si:ei]
            codebook_targets = audio_codes[:, codebook]
            raw_loss = self.cross_entropy_loss(
                codebook_logits.permute(0, 2, 1),
                codebook_targets.long(),
            )  # (B, T')
            effective_mask = loss_mask[:, codebook, :]
            if agent_mask_target is not None:
                effective_mask = effective_mask * agent_mask_target
            codebook_loss = raw_loss * effective_mask
            codebook_loss = codebook_loss.sum() / effective_mask.sum().clamp_min(1.0)
            total_codebook_loss = codebook_loss if total_codebook_loss is None else total_codebook_loss + codebook_loss

        total_codebook_loss = total_codebook_loss / audio_codes.size(1)
        return total_codebook_loss, loss_mask

    def _phoneme_weights(self):
        """(token_weight, pad_weight, fill_weight) of the training-only phoneme loss weighting; (1, 1, 1) in eval mode.

        `phoneme_pad_weight` / `phoneme_fill_weight` (PAD and `*` fill separately) default to None = both use the legacy `phoneme_fill_pad_weight`.
        """
        if not self.training:
            return 1.0, 1.0, 1.0
        legacy = float(self.cfg.get("phoneme_fill_pad_weight", 1.0))
        pad_w = self.cfg.get("phoneme_pad_weight", None)
        fill_w = self.cfg.get("phoneme_fill_weight", None)
        return (
            float(self.cfg.get("phoneme_token_weight", 1.0)),
            legacy if pad_w is None else float(pad_w),
            legacy if fill_w is None else float(fill_w),
        )

    def _phoneme_pad_excluded(self):
        """True when PAD positions are left out of the phoneme loss completely (numerator AND denominator), in training AND validation: a true mean over the scored positions, like Quan's `phoneme_loss_mask_padding`.

        Config only. On when the PAD weight is 0 and it was set via the new `phoneme_pad_weight`, or the fill IS PAD (`phoneme_fill_id` == pad id). The legacy `phoneme_fill_pad_weight: 0` with a `*` fill keeps the old behavior (PAD counted in the denominator).
        """
        if self.phoneme_tokenizer is None:
            return False
        explicit = self.cfg.get("phoneme_pad_weight", None)
        pad_w = float(self.cfg.get("phoneme_fill_pad_weight", 1.0)) if explicit is None else float(explicit)
        star_id = int(self.cfg.get("phoneme_fill_id", 21))
        return pad_w == 0.0 and (explicit is not None or star_id == self.phoneme_tokenizer.pad)

    def _phoneme_weighting_on(self):
        """True when the weighting is configured (config only, identical on every rank), also on dropout steps that compute no phoneme loss."""
        return self.phoneme_tokenizer is not None and self.training and any(w != 1.0 for w in self._phoneme_weights())

    def compute_phoneme_loss(
        self,
        logits,
        phoneme_tokens,
        phoneme_tokens_lens,
        custom_mask=None,
    ):
        """Compute the average cross-entropy loss across stacked phoneme streams.

        Args:
            logits: Predicted phoneme logits with shape
                ``(B, T, phoneme_stacking_factor * phoneme_vocab_size)``.
            phoneme_tokens: Target stacked phoneme tokens with shape ``(B, S, T)``.
            phoneme_tokens_lens: Valid target lengths with shape ``(B,)``.
            custom_mask: Optional frame-level mask with shape ``(B, T)``. When
                provided, loss is computed only at positions where the mask is
                nonzero.

        Returns:
            A tuple containing:

            - The scalar phoneme loss averaged over stacked phoneme streams.
            - The length-based loss mask with shape ``(B, S, T)``.
        """
        loss_mask = get_mask_from_lengths(phoneme_tokens_lens)
        loss_mask = loss_mask.unsqueeze(1).repeat(1, phoneme_tokens.size(1), 1)

        if custom_mask is not None:
            custom_mask = custom_mask.bool()
            target_T = phoneme_tokens.size(2)

            if custom_mask.size(1) < target_T:
                pad = torch.zeros(
                    custom_mask.size(0),
                    target_T - custom_mask.size(1),
                    device=custom_mask.device,
                    dtype=custom_mask.dtype,
                )
                custom_mask = torch.cat([custom_mask, pad], dim=1)
            else:
                custom_mask = custom_mask[:, :target_T]

            custom_mask = custom_mask.to(
                device=phoneme_tokens.device,
                dtype=loss_mask.dtype,
            )

        total_phoneme_loss = None
        total_unweighted = None
        # Optional TRAINING-only weighting, ignored in eval mode (so val_loss is not re-weighted; only the PAD exclusion below, a mask, also applies in eval), both default 1.0 = disabled = the plain mean cross-entropy: `phoneme_token_weight` multiplies real phoneme tokens + BOS + EOS, `phoneme_fill_pad_weight` multiplies PAD and the `*` fill (e.g. 0.2 = 1/5) (like
        # `scale_loss_by=non_sil_t` + `scale_loss_exempt_wait` of the S2S model). The weighted sum is divided by the number of valid positions, as in the plain loss, so the loss scale grows with the weight.
        token_w, pad_w, fill_w = self._phoneme_weights()  # training only: validation (and val_loss) stay unweighted
        weighted = (token_w != 1.0) or (pad_w != 1.0) or (fill_w != 1.0)
        star_id = int(self.cfg.get("phoneme_fill_id", 21))
        pad_excluded = self._phoneme_pad_excluded()  # PAD out of numerator and denominator, also in validation (see _phoneme_pad_excluded)

        for codebook in range(self.phoneme_stacking_factor):
            si = codebook * self.phoneme_vocab_size
            ei = si + self.phoneme_vocab_size

            phoneme_logits = logits[:, :, si:ei]
            phoneme_targets = phoneme_tokens[:, codebook]

            raw_loss = self.cross_entropy_loss(
                phoneme_logits.permute(0, 2, 1),
                phoneme_targets.long(),
            )  # (B, T')

            effective_mask = loss_mask[:, codebook, :]

            if custom_mask is not None:
                effective_mask = effective_mask * custom_mask

            is_pad = phoneme_targets == self.phoneme_tokenizer.pad
            if pad_excluded:
                effective_mask = effective_mask * (~is_pad).to(effective_mask.dtype)
            denom = effective_mask.sum().clamp_min(1.0)
            unweighted = (raw_loss * effective_mask).sum() / denom
            if weighted:
                is_fill = (phoneme_targets == star_id) & ~is_pad  # if the fill id equals the PAD id the position is PAD
                weights = torch.full_like(raw_loss, token_w)  # real tokens + BOS + EOS
                weights = torch.where(is_fill, torch.full_like(raw_loss, fill_w), weights)
                weights = torch.where(is_pad, torch.full_like(raw_loss, pad_w), weights)
                phoneme_loss = (raw_loss * effective_mask * weights).sum() / denom
            else:
                phoneme_loss = unweighted

            total_phoneme_loss = phoneme_loss if total_phoneme_loss is None else total_phoneme_loss + phoneme_loss
            total_unweighted = unweighted if total_unweighted is None else total_unweighted + unweighted

        total_phoneme_loss = total_phoneme_loss / self.phoneme_stacking_factor
        self._phoneme_loss_unweighted = (total_unweighted / self.phoneme_stacking_factor).detach() if weighted else None  # logged next to the weighted loss for comparison across runs
        return total_phoneme_loss, loss_mask

    def log_val_audio_example(
        self,
        logits,
        target_audio_codes,
        audio_codes_lens_target,
        context_audio_codes=None,
        context_audio_codes_lens=None,
    ):
        wandb_audio_log = {}

        pred_audio_codes = self.logits_to_audio_codes(logits, audio_codes_lens_target)
        pred_audio_codes, _ = remove_eos_token(
            codes=pred_audio_codes,
            codes_len=audio_codes_lens_target,
        )
        pred_audio_codes, pred_audio_codes_lens = self._prepare_codes_for_decode(
            pred_audio_codes, audio_codes_lens_target - 1
        )
        pred_audio, pred_audio_lens, _ = self._codec_helper.codes_to_audio(
            pred_audio_codes,
            pred_audio_codes_lens,
        )
        target_audio_codes, _ = remove_eos_token(
            codes=target_audio_codes,
            codes_len=audio_codes_lens_target,
        )
        target_audio_codes, target_audio_codes_lens = self._prepare_codes_for_decode(
            target_audio_codes, audio_codes_lens_target - 1
        )
        target_audio, target_audio_lens, _ = self._codec_helper.codes_to_audio(
            target_audio_codes,
            target_audio_codes_lens,
        )

        context_audio, context_audio_lens = None, None
        if context_audio_codes is not None and context_audio_codes.shape[2] > 3:
            # > 3 ensures, it is a valid context audio tensor (and not dummy tensor used in text context)
            context_audio_codes, context_audio_codes_lens = remove_special_tokens(
                codes=context_audio_codes,
                codes_len=context_audio_codes_lens,
            )
            context_audio_codes, context_audio_codes_lens = self._prepare_codes_for_decode(
                context_audio_codes, context_audio_codes_lens
            )
            context_audio, context_audio_lens, _ = self._codec_helper.codes_to_audio(
                context_audio_codes,
                context_audio_codes_lens,
            )

        for logger in self.loggers:
            is_wandb = isinstance(logger, WandbLogger)
            is_tb = isinstance(logger, TensorBoardLogger)
            if not is_wandb and not is_tb:
                raise ValueError(
                    f"Invalid logger type for audio logging: {type(logger)}. Only `WandbLogger` and `TensorBoardLogger` are supported."
                )

            for idx in range(min(3, pred_audio.size(0))):
                pred_audio_np = pred_audio[idx].float().detach().cpu().numpy()
                target_audio_np = target_audio[idx].float().detach().cpu().numpy()
                pred_audio_np = pred_audio_np[: pred_audio_lens[idx]]
                target_audio_np = target_audio_np[: target_audio_lens[idx]]
                context_audio_np = None
                if context_audio is not None:
                    context_audio_np = context_audio[idx].float().detach().cpu().numpy()
                    context_audio_np = context_audio_np[: context_audio_lens[idx]]

                if is_wandb:
                    wandb_audio_log[f"Audio/Example_{idx}"] = list()
                    if context_audio_np is not None:
                        wandb_audio_log[f"Audio/Example_{idx}"].append(
                            wandb.Audio(context_audio_np, sample_rate=self.output_sample_rate, caption="context")
                        )
                    wandb_audio_log[f"Audio/Example_{idx}"].append(
                        wandb.Audio(pred_audio_np, sample_rate=self.output_sample_rate, caption="prediction")
                    )
                    wandb_audio_log[f"Audio/Example_{idx}"].append(
                        wandb.Audio(target_audio_np, sample_rate=self.output_sample_rate, caption="target")
                    )

                if is_tb:
                    if context_audio_np is not None:
                        logger.experiment.add_audio(
                            f'Example_{idx}/context',
                            context_audio_np,
                            global_step=self.global_step,
                            sample_rate=self.output_sample_rate,
                        )
                    logger.experiment.add_audio(
                        f'Example_{idx}/prediction',
                        pred_audio_np,
                        global_step=self.global_step,
                        sample_rate=self.output_sample_rate,
                    )
                    logger.experiment.add_audio(
                        f'Example_{idx}/target',
                        target_audio_np,
                        global_step=self.global_step,
                        sample_rate=self.output_sample_rate,
                    )

        return wandb_audio_log

    def prepare_text_channel_embeddings(
        self,
        text: torch.Tensor,
        text_lens: torch.Tensor,
        delay: torch.Tensor,
        dropout_text_input: bool = False,
        is_multiturn: bool = False,
        text_pad_id: int = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare text embeddings as a channel input with delay handling.

        This function embeds text tokens and prepends zero-padding based on the delay
        parameter. The delay represents the number of zero positions to prepend before
        the text embeddings, aligning the text channel with other channels.

        Args:
            text: Input text token IDs (B, L)
            text_lens: Length of text for each batch item (B,)
            delay: Number of zero positions to prepend for each batch item (B,).
                   For text channel, this is typically just context_lens.
            dropout_text_input: If True, zero out all text embeddings for text
                dropout regularization.
            is_multiturn: Whether the input comes from the multi-turn dataset and
                therefore may contain timeline-aligned text padding tokens.
            text_pad_id: Token ID used for timeline padding in multi-turn text.
                Required when ``is_multiturn`` is True.

        Returns:
            Tuple of:
                - text_channel_embedding: Text embeddings with zero-padded delay (B, T_delay + T_text, E)
                - text_channel_lens: Total length of text channel for each batch item (B,)
        """
        batch_size = text.size(0)
        device = text.device

        # Embed text tokens (CAS-only when disable_subword_embedding=True).
        text_embedded = self.embed_text_tokens(text, text_lens=text_lens, is_multiturn=is_multiturn)  # (B, L, E)

        # Handle text dropout - zero out the embeddings
        if dropout_text_input:
            text_embedded = text_embedded * 0.0

        # multiturn dataset returns a special pad text tokens until it matches the audio len, to keep compatible with regular dataset zero-out those values
        if is_multiturn:
            text_embedded[text == text_pad_id] = 0.0

        # Create zero tensor for delay padding
        max_delay = delay.max().item()
        zero_delay_tensor = torch.zeros(batch_size, max_delay, self.cfg.embedding_dim, device=device)

        # Join delay zeros with text embeddings
        text_channel_embedding, text_channel_lens = self.join_embeddings_temporally(
            embeddings=[zero_delay_tensor, text_embedded],
            lengths=[delay, text_lens],
        )

        return text_channel_embedding, text_channel_lens

    def prepare_phoneme_channel_embeddings(
        self,
        phoneme_tokens: torch.Tensor,
        phoneme_tokens_lens: torch.Tensor,
        delay: torch.Tensor,
        apply_corruption: bool = False,
        dropout_complete_phoneme_channel: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[str]]:
        """
        Prepare phoneme embeddings as a channel input with delay handling.

        This function stacks phoneme tokens (if configured), embeds them, and prepends
        zero-padding based on the delay parameter. The delay represents the number of
        zero positions to prepend before the phoneme embeddings.

        Args:
            phoneme_tokens: Phoneme token IDs (B, L)
            phoneme_tokens_lens: Length of phoneme tokens for each batch item (B,)
            delay: Number of zero positions to prepend for each batch item (B,).
                   This is typically context_lens + phoneme_delay.
            apply_corruption: If True, apply phoneme-token corruption before embedding.
            dropout_complete_phoneme_channel: If True, zero-out the whole phoneme channel embedding.

        Returns:
            Tuple of:
                - phoneme_channel_embedding: Phoneme embeddings with zero-padded delay (B, T_delay + T_phoneme, E)
                - phoneme_channel_lens: Total length of phoneme channel for each batch item (B,)
                - phoneme_tokens_stacked: Stacked phoneme tokens (B, S, T')
                - phoneme_tokens_lens_stacked: Length of stacked phoneme tokens (B,)
                - phoneme_tokens_stacked_clean: Clean stacked phoneme tokens before corruption (B, S, T')
                - corruption_mode: None, "unk", or "repeat_skip"
        """
        batch_size = phoneme_tokens.size(0)
        device = phoneme_tokens.device

        # Stack phoneme tokens
        phoneme_tokens_expanded = phoneme_tokens.unsqueeze(1)  # (B, 1, L)
        phoneme_tokens_stacked, phoneme_tokens_lens_stacked = self.stack_codes(
            phoneme_tokens_expanded,
            phoneme_tokens_lens,
            self.phoneme_tokenizer.bos_token_id,
            self.phoneme_tokenizer.eos_token_id,
            self.phoneme_stacking_factor,
            1,
        )
        phoneme_tokens_stacked_clean = phoneme_tokens_stacked.clone()

        phoneme_corruption_mode = None
        if apply_corruption:
            phoneme_tokens_stacked, phoneme_corruption_mode = self.corrupt_stacked_phoneme_tokens(
                phoneme_tokens_stacked=phoneme_tokens_stacked,
                phoneme_tokens_lens_stacked=phoneme_tokens_lens_stacked,
            )

        # Embed phoneme tokens
        phoneme_embedded = self.embed_phoneme_tokens(phoneme_tokens_stacked)  # (B, T', E)

        # Apply mask to zero out padding
        if self.cfg.get("use_multiturn_dataset", False):
            phoneme_pad_id = getattr(self.phoneme_tokenizer, "pad", -1)
            phoneme_mask = phoneme_tokens_stacked[:, 0, :] != phoneme_pad_id  # Check the first layer of the stack
            # Apply mask to zero out padding
            phoneme_embedded = phoneme_embedded * phoneme_mask.unsqueeze(2)  # (B, T', E)
        else:
            phoneme_mask = get_mask_from_lengths(phoneme_tokens_lens_stacked)
            phoneme_embedded = phoneme_embedded * phoneme_mask.unsqueeze(2)  # (B, T', E)

        # Handle phoneme dropout - zero out the embeddings
        if dropout_complete_phoneme_channel:
            phoneme_embedded = phoneme_embedded * 0.0

        # Create zero tensor for delay padding
        max_delay = delay.max().item()
        zero_delay_tensor = torch.zeros(batch_size, max_delay, self.cfg.embedding_dim, device=device)

        # Join delay zeros with phoneme embeddings
        phoneme_channel_embedding, phoneme_channel_lens = self.join_embeddings_temporally(
            embeddings=[zero_delay_tensor, phoneme_embedded],
            lengths=[delay, phoneme_tokens_lens_stacked],
        )

        return (
            phoneme_channel_embedding,
            phoneme_channel_lens,
            phoneme_tokens_stacked,
            phoneme_tokens_lens_stacked,
            phoneme_tokens_stacked_clean,
            phoneme_corruption_mode,
        )

    def corrupt_stacked_phoneme_tokens(
        self,
        phoneme_tokens_stacked: torch.Tensor,
        phoneme_tokens_lens_stacked: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[str]]:
        """
        Corrupt stacked phoneme tokens for robustness to phoneme prediction errors.

        Two corruption modes are supported:
        1. UNK replacement at selected timesteps (all stacked channels replaced).
        2. Repeat/skip corruption via a shared index remapping over the valid prefix.
        """
        if self.phoneme_tokenizer is None:
            return phoneme_tokens_stacked, None
        if self.phoneme_corruption_batch_prob <= 0.0:
            return phoneme_tokens_stacked, None
        if self.phoneme_corruption_timestep_ratio <= 0.0:
            return phoneme_tokens_stacked, None
        if torch.rand(1).item() >= self.phoneme_corruption_batch_prob:
            return phoneme_tokens_stacked, None

        min_len = int(phoneme_tokens_lens_stacked.min().item())
        # Need room for BOS and EOS plus at least one interior timestep.
        if min_len <= 2:
            return phoneme_tokens_stacked, None

        # Corrupt only interior steps, keeping BOS/EOS untouched.
        valid_start = 1
        valid_end = min_len - 1  # exclusive
        num_valid_steps = max(0, valid_end - valid_start)
        if num_valid_steps == 0:
            return phoneme_tokens_stacked, None

        num_corrupt_steps = int(round(num_valid_steps * self.phoneme_corruption_timestep_ratio))
        num_corrupt_steps = max(1, min(num_valid_steps, num_corrupt_steps))

        corrupted = phoneme_tokens_stacked.clone()
        mode = 'unk' if torch.rand(1).item() < self.phoneme_corruption_unk_mode_prob else 'repeat_skip'

        candidate_steps = torch.arange(valid_start, valid_end, device=phoneme_tokens_stacked.device)
        corrupt_steps = candidate_steps[torch.randperm(num_valid_steps, device=phoneme_tokens_stacked.device)][
            :num_corrupt_steps
        ]

        if mode == 'unk':
            if not hasattr(self.phoneme_tokenizer, 'unk_token_id'):
                raise ValueError("Phoneme tokenizer is missing `unk_token_id` required for UNK corruption.")
            corrupted[:, :, corrupt_steps] = self.phoneme_tokenizer.unk_token_id
            return corrupted, mode

        # Repeat/skip corruption with a shared remap over [0, min_len).
        # This keeps batched execution efficient and applies the same corrupted timeline across the batch.
        step_delta = torch.ones(min_len, device=phoneme_tokens_stacked.device, dtype=torch.long)
        op_is_repeat = torch.rand(corrupt_steps.numel(), device=phoneme_tokens_stacked.device) < 0.5
        step_delta[corrupt_steps] = torch.where(
            op_is_repeat, torch.zeros_like(corrupt_steps), torch.full_like(corrupt_steps, 2)
        )
        source_index = torch.cumsum(step_delta, dim=0) - step_delta[0]
        source_index = torch.clamp(source_index, min=0, max=min_len - 1)
        source_index[0] = 0
        source_index[-1] = min_len - 1

        corrupted_prefix = phoneme_tokens_stacked[:, :, :min_len].index_select(dim=2, index=source_index)
        corrupted[:, :, :min_len] = corrupted_prefix
        return corrupted, mode

    def prepare_audio_channel_embeddings(
        self,
        audio_codes: torch.Tensor,
        audio_codes_lens: torch.Tensor,
        delay: torch.Tensor,
        speech_eos_mask: Optional[torch.Tensor] = None,
        agent_mask: Optional[torch.Tensor] = None,
        speech_bos_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Prepare the delayed autoregressive audio channel and its targets.

        The method optionally converts codec tokens, adds special tokens, stacks
        frames, injects speech-EOS markers, creates shifted input/target sequences,
        applies user/agent masking, embeds the input sequence, and prepends the
        requested per-sample delay.

        Args:
            audio_codes: Raw audio codes without special tokens, with shape
                ``(B, C, T)``.
            audio_codes_lens: Valid audio-code lengths with shape ``(B,)``.
            delay: Number of zero embedding positions to prepend per sample, with
                shape ``(B,)``. In full-text mode this is typically
                ``context_lens + text_lens + speech_delay``; in streaming mode it
                is typically ``context_lens + speech_delay``.
            speech_eos_mask: Optional frame-level mask indicating positions after
                which an audio EOS token should be injected.
            agent_mask: Optional frame-level mask identifying agent speech. It is
                aligned to the autoregressive target timeline and may be used both
                for loss masking and for replacing user regions with dedicated
                user-speech tokens.

        Returns:
            A tuple containing:

            - Delayed audio-channel embeddings with shape ``(B, T_channel, E)``.
            - Per-sample audio-channel lengths with shape ``(B,)``.
            - Shifted target audio codes with shape ``(B, C, T_target)``.
            - Per-sample target lengths with shape ``(B,)``.
            - An optional aligned agent-loss mask with shape ``(B, T_target)``.
        """
        batch_size = audio_codes.size(0)
        device = audio_codes.device

        # Apply codec conversion if configured
        if self._codec_converter is not None:
            audio_codes = self._codec_converter.convert_original_to_new(
                audio_tokens=audio_codes, audio_lens=audio_codes_lens
            ).long()

        # Add BOS and EOS tokens
        if speech_eos_mask is None:
            audio_codes, audio_codes_lens = add_special_tokens(
                codes=audio_codes,
                codes_len=audio_codes_lens,
                bos_id=self.audio_bos_id,
                eos_id=self.audio_eos_id,
                num_eos_tokens=1,
            )
        else:
            # Alignment-aware layout: only the leading BOS here (the first input of the shifted sequence). `add_special_tokens(num_eos_tokens=0)` would still overwrite the last real
            # frame of every row with EOS (add_eos_token writes at codes_len - 1); the EOS columns are written below from the target text EOS instead.
            audio_codes = torch.nn.functional.pad(audio_codes, (1, 0), value=self.audio_bos_id)
            audio_codes_lens = audio_codes_lens + 1

        # Stack audio codes across codebooks
        audio_codes, audio_codes_lens = self.stack_codes(
            audio_codes,
            audio_codes_lens,
            self.audio_bos_id,
            self.audio_eos_id,
            self.frame_stacking_factor,
            self.num_audio_codebooks,
        )

        if speech_eos_mask is not None:
            audio_codes_before_speech_eos = audio_codes.clone()
            # text frame q <-> stacked audio step q <-> column q + 1 (column 0 is the BOS). `audio_eos_frame_offset` = 0: the EOS column sits on the SAME frame as the text EOS
            # (the audio step of that frame is replaced); 1 = the frame after it. A frame past the end of the audio is clamped to the last valid column so the final EOS is never lost.
            eos_offset = int(self.cfg.get("audio_eos_frame_offset", 0))
            for b in range(batch_size):
                frames = speech_eos_mask[b].nonzero(as_tuple=True)[0]
                if frames.numel() == 0:
                    continue
                columns = (frames + 1 + eos_offset).clamp(min=1, max=int(audio_codes_lens[b].item()) - 1)
                audio_codes[b, :, columns] = self.audio_eos_id
            if speech_bos_mask is not None:
                # Phrase onset: the audio BOS is a TARGET too (the model predicts it, like the EOS). It sits on the frame of the text BOS (`audio_bos_frame_offset` = 0; the audio step of that
                # frame is replaced), written after the EOS so that an EOS always wins a collision.
                bos_offset = int(self.cfg.get("audio_bos_frame_offset", 0))
                for b in range(batch_size):
                    frames = speech_bos_mask[b].nonzero(as_tuple=True)[0]
                    if frames.numel() == 0:
                        continue
                    columns = (frames + 1 + bos_offset).clamp(min=1, max=int(audio_codes_lens[b].item()) - 1)
                    columns = columns[audio_codes[b, 0, columns] != self.audio_eos_id]
                    audio_codes[b, :, columns] = self.audio_bos_id
            # The sequence always ENDS with an EOS. Audio may continue after an internal EOS (sentence boundary; inference does not stop there), and the audio can run past the last text EOS
            # (tail of the cut, stacking tail), so when the last valid column is not already an EOS one more column is appended after it and counted in the valid length. Row-wise, so rows that
            # already end with an EOS keep their length.
            width_before_eos = audio_codes.size(2)
            audio_codes = torch.nn.functional.pad(audio_codes, (0, 1), value=0)
            audio_codes_before_speech_eos = torch.nn.functional.pad(audio_codes_before_speech_eos, (0, 1), value=0)
            audio_codes_lens = audio_codes_lens.clone()
            for b in range(batch_size):
                n = int(audio_codes_lens[b].item())
                if not bool((audio_codes[b, :, n - 1] == self.audio_eos_id).all()):
                    audio_codes[b, :, n] = self.audio_eos_id
                    audio_codes_lens[b] = n + 1
            if int(audio_codes_lens.max().item()) <= width_before_eos:  # no row needed the extra column: keep the original width (every channel must keep the same width)
                audio_codes = audio_codes[:, :, :width_before_eos]
                audio_codes_before_speech_eos = audio_codes_before_speech_eos[:, :, :width_before_eos]

        # Prepare input and target for autoregressive training
        # Input: all tokens except the last (teacher forcing)
        # Target: all tokens except the first (shifted by one)
        audio_codes_lens_target = audio_codes_lens - 1
        audio_codes_target = audio_codes[:, :, 1:]  # (B, C, T'-1)
        audio_codes_input = audio_codes[:, :, :-1]  # (B, C, T'-1)

        # Drop some EOS frames from audio input so the model learns recovery when inference misses EOS.
        # sample_prob keeps some samples untouched, so the model still learns the normal EOS-input behavior.
        if speech_eos_mask is not None and self.training:
            drop_eos_sample_prob = float(self.cfg.get("drop_eos_from_audio_input_sample_prob", 0.0))
            drop_eos_frame_prob = float(self.cfg.get("drop_eos_from_audio_input_frame_prob", 0.5))

            if drop_eos_sample_prob > 0.0 and drop_eos_frame_prob > 0.0:
                eos_frame_mask = (audio_codes_input == self.audio_eos_id).any(dim=1)  # [B, T]

                sample_drop_mask = torch.rand(batch_size, device=device) < drop_eos_sample_prob  # [B]

                frame_drop_mask = (
                    eos_frame_mask
                    & sample_drop_mask.unsqueeze(1)
                    & (torch.rand_like(eos_frame_mask.float()) < drop_eos_frame_prob)
                )  # [B, T]

                audio_codes_input_backup = audio_codes_before_speech_eos[:, :, :-1]

                audio_codes_input = torch.where(
                    frame_drop_mask.unsqueeze(1),
                    audio_codes_input_backup,
                    audio_codes_input,
                )

        # deal with agent mask
        loss_agent_mask = None
        if agent_mask is not None:
            target_T = audio_codes_target.size(2)

            # Align dataloader agent_mask to audio_codes_target time.
            if agent_mask.size(1) < target_T:
                pad = torch.zeros(
                    agent_mask.size(0),
                    target_T - agent_mask.size(1),
                    device=agent_mask.device,
                    dtype=torch.bool,
                )
                agent_mask = torch.cat([agent_mask.bool(), pad], dim=1)
            else:
                agent_mask = agent_mask[:, :target_T].bool()

            agent_mask = agent_mask.to(audio_codes_target.device)

            valid = get_mask_from_lengths(audio_codes_lens_target, x=audio_codes_target[:, 0]).bool().to(audio_codes_target.device)
            agent_mask = agent_mask & valid

            # Keep EOS and the frame before EOS supervised.
            eos_any = (audio_codes_target == self.audio_eos_id).any(dim=1) & valid

            eos_prev1 = torch.zeros_like(eos_any)
            eos_prev1[:, :-1] = eos_any[:, 1:]

            # The phrase-onset BOS is a target as well: always supervised.
            bos_any = (audio_codes_target == self.audio_bos_id).any(dim=1) & valid
            agent_mask = agent_mask | eos_prev1 | eos_any | bos_any
            target_agent_mask = agent_mask & valid
            loss_agent_mask = target_agent_mask

            # Replace user/non-agent regions with a learned token.
            # Important: audio_codes_input predicts audio_codes_target, so input mask must be shifted.
            # TODO: check if this is correct the user should not stop speaking.
            if self.cfg.get("use_user_speaking_token", False):
                target_non_agent = (~target_agent_mask) & valid

                # audio_codes_input[:, :, t] is the previous token used to predict target t.
                input_agent_mask = torch.zeros_like(target_agent_mask)
                input_agent_mask[:, 1:] = target_agent_mask[:, :-1]
                input_agent_mask[:, 0] = True  # Keep first/BOS input untouched.

                input_valid = torch.zeros_like(valid)
                input_valid[:, 1:] = valid[:, :-1]
                input_valid[:, 0] = valid[:, 0]

                input_non_agent = (~input_agent_mask) & input_valid

                user_tok_input = torch.full_like(audio_codes_input, self.audio_user_speaking_id)
                audio_codes_input = torch.where(
                    input_non_agent.unsqueeze(1),
                    user_tok_input,
                    audio_codes_input,
                )

                user_tok_target = torch.full_like(audio_codes_target, self.audio_user_speaking_id)
                audio_codes_target = torch.where(
                    target_non_agent.unsqueeze(1),
                    user_tok_target,
                    audio_codes_target,
                )

            # Put audio_user_speaking_end_id in the input slot that predicts the first agent frame
            # after a non-agent region.
            if self.cfg.get("use_user_speaking_end_token", False):
                user_to_agent = torch.zeros_like(target_agent_mask)

                user_to_agent[:, 1:] = (
                    target_agent_mask[:, 1:] & (~target_agent_mask[:, :-1]) & valid[:, 1:] & valid[:, :-1]
                )

                end_tok_input = torch.full_like(audio_codes_input, self.audio_user_speaking_end_id)

                audio_codes_input = torch.where(
                    user_to_agent.unsqueeze(1),
                    end_tok_input,
                    audio_codes_input,
                )

        # Embed audio tokens
        audio_embedded = self.embed_audio_tokens(audio_codes_input)  # (B, T'-1, E)

        # Create zero tensor for delay padding
        max_delay = delay.max().item()
        zero_delay_tensor = torch.zeros(batch_size, max_delay, self.cfg.embedding_dim, device=device)

        # Join delay zeros with audio embeddings
        audio_channel_embedding, audio_channel_lens = self.join_embeddings_temporally(
            embeddings=[zero_delay_tensor, audio_embedded],
            lengths=[delay, audio_codes_lens_target],
        )

        return (
            audio_channel_embedding,
            audio_channel_lens,
            audio_codes_target,
            audio_codes_lens_target,
            loss_agent_mask,
        )

    def slice_sequence_embeddings(self, sequence_embeddings, context_lens, target_lens):
        """
        Slices sequence embeddings to get the predicted embeddings for the target sequence.
        Args:
            sequence_embeddings: (B, T, E)
            context_lens: (B,) - start index of target per batch
            target_lens: (B,) - length of target per batch

        Returns: (B, T_max, E) tensor where T_max = max(target_lens)
        """
        B, T, E = sequence_embeddings.shape
        device = sequence_embeddings.device

        # Compute max target length in batch for padding
        max_len = target_lens.max().item()

        # Build index tensor for each batch element
        # Shape: (B, max_len)
        range_indices = torch.arange(max_len, device=device).unsqueeze(0).expand(B, -1)
        gather_indices = context_lens.unsqueeze(1) + range_indices  # (B, max_len)
        gather_indices = torch.clamp(gather_indices, max=sequence_embeddings.size(1) - 1)

        # Expand to shape (B, max_len, E) for gather
        gather_indices_exp = gather_indices.unsqueeze(2).expand(-1, -1, E)
        sliced = torch.gather(sequence_embeddings, dim=1, index=gather_indices_exp)
        return sliced

    def process_batch(
        self,
        text: torch.Tensor,
        text_lens: torch.Tensor,
        context_text_tokens: torch.Tensor,
        context_text_tokens_lens: torch.Tensor,
        audio_codes: torch.Tensor,
        audio_codes_lens: torch.Tensor,
        context_audio_codes: torch.Tensor,
        context_audio_codes_lens: torch.Tensor,
        phoneme_tokens: Optional[torch.Tensor] = None,
        phoneme_tokens_lens: Optional[torch.Tensor] = None,
        phoneme_turn_dropout: Optional[torch.Tensor] = None,
        mode: str = "train",
        training_mode: Optional[TrainingMode] = None,
        task: Optional[List[str]] = None,
        agent_mask: Optional[torch.Tensor] = None,
        user_audio_embedded: Optional[torch.Tensor] = None,
        user_audio_embedded_lens: Optional[torch.Tensor] = None,
    ) -> ProcessBatchOutput:
        """
        Simplified batch processing using channel-based embedding architecture.

        This function provides a cleaner implementation of process_batch where:
        1. Context is prepared separately from the current target text
        2. Text, phoneme, and audio are each treated as channels with delay-based alignment
        3. Channels are summed element-wise and joined temporally with context

        The delay handling ensures proper temporal alignment:
        - Text channel delay: context_lens (no additional delay)
        - Phoneme channel delay: context_lens + phoneme_delay
        - Audio channel delay: context_lens + text_lens + speech_delay (full mode)
                              or context_lens + speech_delay (streaming mode)

        Args:
            text: Input text token IDs (B, L)
            text_lens: Length of text for each batch item (B,)
            context_text_tokens: Context text token IDs for conditioning (B, L_ctx)
            context_text_tokens_lens: Length of context text (B,)
            audio_codes: Audio codes (B, C, T) - raw codes without special tokens
            audio_codes_lens: Length of audio codes (B,)
            context_audio_codes: Pre-computed context audio codes (B, C, T')
            context_audio_codes_lens: Length of context audio codes (B,)
            phoneme_tokens: Optional phoneme token IDs with shape
                ``(B, L_phoneme)``.
            phoneme_tokens_lens: Optional phoneme-token lengths with shape ``(B,)``.
            phoneme_turn_dropout: Optional per-turn indicator used to suppress the
                phoneme loss when phoneme conditioning was dropped by the dataset.
            mode: Execution mode, either ``"train"`` or ``"val"``.
            training_mode: Optional explicit :class:`TrainingMode`. When omitted,
                one of the configured modes is selected automatically.
            task: Optional task names (unused here: there is no interruption marker in the alignment-aware layout).
            agent_mask: Optional frame-level mask identifying agent speech.
            user_audio_embedded: Optional user-audio (source) conditioning embeddings ``(B, T, E)``: the WHOLE recording encoded once, one vector per 80 ms step, on the
                same grid and clock as the target text channel (step t = text frame t).
            user_audio_embedded_lens: Valid steps per row ``(B,)`` (default: all ``T``).

        Returns:
            ProcessBatchOutput: Contains loss values and model predictions
        """
        # Select training mode
        selected_training_mode = training_mode
        if selected_training_mode is None:
            if mode == 'train':
                selected_training_mode = random.choice(self.training_modes)
            else:
                selected_training_mode = self.training_modes[0]

        current_text_input_mode = selected_training_mode.text_input_mode
        current_streaming_speech_delay = selected_training_mode.streaming_speech_delay
        current_streaming_phonemes_delay = selected_training_mode.streaming_phonemes_delay

        # Determine dropout flags
        dropout_text_input = (random.random() < self.dropout_text_input_prob) if mode == 'train' else False

        # Determine CFG unconditional dropout
        dropout_conditional_input = False
        if mode == 'train' and self.cfg_unconditional_prob > 0.0:
            if torch.rand(1).item() < self.cfg_unconditional_prob:
                dropout_conditional_input = True

        # 1. Prepare context tensors (without text)
        context_embedding, context_lens, context_audio_codes_processed, context_audio_codes_lens_processed = (
            self.prepare_context_tensors(
                context_text_tokens=context_text_tokens,
                context_text_tokens_lens=context_text_tokens_lens,
                context_audio_codes=context_audio_codes,
                context_audio_codes_lens=context_audio_codes_lens,
                training_mode=selected_training_mode,
                dropout_conditional_input=dropout_conditional_input,
            )
        )

        # 2. Compute delays for each channel based on mode
        # Text channel delay: always context_lens
        text_delay = context_lens.clone()

        # Phoneme channel delay: context_lens + phoneme_delay (both modes)
        phoneme_delay = context_lens + current_streaming_phonemes_delay

        # Audio channel delay depends on mode
        if current_text_input_mode == 'full':
            # Full mode: context_lens + text_lens + speech_delay
            audio_delay = context_lens + text_lens + current_streaming_speech_delay
        else:
            # Streaming mode: context_lens + speech_delay
            audio_delay = context_lens + current_streaming_speech_delay

        speech_eos_mask = None
        speech_bos_mask = None
        if self.cfg.get("use_multiturn_dataset", False):
            # `audio_phrase_markers` (default true = as before): the audio BOS / EOS TARGETS at phrase onsets / sentence ends. False: no audio BOS target and no internal audio EOS target (the speech step on those
            # frames stays real speech); only the final EOS (the last text EOS) remains. The text / phoneme channels keep their BOS / EOS either way (see also `text_internal_eos`).
            markers = bool(self.cfg.get("audio_phrase_markers", True)) and not self.cfg.get("final_markers_only", False)
            speech_bos_mask = (text == self.bos_id) if markers else None  # (B, T) phrase onsets: predicted as audio BOS targets
            # Alignment-aware layout: the audio EOS follows the EOS of the target TEXT channel (no interruption marker). The text keeps its EOS: the model sees it as a cue.
            speech_eos_mask = (text == self.eos_id) if markers else _keep_last_true(text == self.eos_id)  # (B, T)

        # 3. Prepare text channel embeddings
        text_channel_embedding, text_channel_lens = self.prepare_text_channel_embeddings(
            text=text,
            text_lens=text_lens,
            delay=text_delay,
            dropout_text_input=dropout_text_input or dropout_conditional_input,
            is_multiturn=self.cfg.get("use_multiturn_dataset", False),
            text_pad_id=self.pad_id,
        )

        # 4. Prepare phoneme channel embeddings (if phoneme tokenizer is configured)
        phoneme_channel_embedding = None
        phoneme_tokens_stacked = None
        phoneme_tokens_lens_stacked = None
        phoneme_tokens_stacked_clean = None
        phoneme_corruption_mode = None
        dropout_complete_phoneme_channel = False
        if self.phoneme_tokenizer is not None and phoneme_tokens is not None:
            # Corrupt phonemes only when text input is not dropped.
            apply_phoneme_corruption = (
                mode == 'train'
                and (not dropout_text_input)
                and (not dropout_conditional_input)
                and self.phoneme_corruption_type == 'repeat_skip_unk'
            )
            dropout_complete_phoneme_channel = mode == 'train' and (
                dropout_conditional_input
                or (
                    self.phoneme_corruption_type == 'complete_channel'
                    and torch.rand(1).item() < self.phoneme_corruption_batch_prob
                )
            )
            (
                phoneme_channel_embedding,
                phoneme_channel_lens,
                phoneme_tokens_stacked,
                phoneme_tokens_lens_stacked,
                phoneme_tokens_stacked_clean,
                phoneme_corruption_mode,
            ) = self.prepare_phoneme_channel_embeddings(
                phoneme_tokens=phoneme_tokens,
                phoneme_tokens_lens=phoneme_tokens_lens,
                delay=phoneme_delay,
                apply_corruption=apply_phoneme_corruption,
                dropout_complete_phoneme_channel=dropout_complete_phoneme_channel,
            )

        # 5. Prepare audio channel embeddings
        (
            audio_channel_embedding,
            audio_channel_lens,
            audio_codes_target,
            audio_codes_lens_target,
            agent_mask,
        ) = self.prepare_audio_channel_embeddings(
            audio_codes=audio_codes,
            audio_codes_lens=audio_codes_lens,
            delay=audio_delay,
            speech_eos_mask=speech_eos_mask,
            agent_mask=agent_mask,
            speech_bos_mask=speech_bos_mask,
        )

        # 6. Sum the channel embeddings element-wise
        # First, align all channels to the same length (max of all channel lengths)
        max_channel_len = max(
            text_channel_embedding.size(1),
            audio_channel_embedding.size(1),
            phoneme_channel_embedding.size(1) if phoneme_channel_embedding is not None else 0,
        )

        # Pad text channel if needed
        if text_channel_embedding.size(1) < max_channel_len:
            padding = torch.zeros(
                text_channel_embedding.size(0),
                max_channel_len - text_channel_embedding.size(1),
                text_channel_embedding.size(2),
                device=text_channel_embedding.device,
            )
            text_channel_embedding = torch.cat([text_channel_embedding, padding], dim=1)

        # Pad audio channel if needed
        if audio_channel_embedding.size(1) < max_channel_len:
            padding = torch.zeros(
                audio_channel_embedding.size(0),
                max_channel_len - audio_channel_embedding.size(1),
                audio_channel_embedding.size(2),
                device=audio_channel_embedding.device,
            )
            audio_channel_embedding = torch.cat([audio_channel_embedding, padding], dim=1)

        # Sum channels
        combined_channel_embedding = text_channel_embedding + audio_channel_embedding

        # Add phoneme channel if available
        if phoneme_channel_embedding is not None:
            if phoneme_channel_embedding.size(1) < max_channel_len:
                padding = torch.zeros(
                    phoneme_channel_embedding.size(0),
                    max_channel_len - phoneme_channel_embedding.size(1),
                    phoneme_channel_embedding.size(2),
                    device=phoneme_channel_embedding.device,
                )
                phoneme_channel_embedding = torch.cat([phoneme_channel_embedding, padding], dim=1)
            combined_channel_embedding = combined_channel_embedding + phoneme_channel_embedding

        if user_audio_embedded is not None and not dropout_conditional_input:
            # The source (user) steps share the grid AND the clock of the target text channel: same delay (context_lens), no BOS slot, no extra shift. Both are inputs that arrive in real
            # time; only the audio (and, 3 steps earlier, the phonemes) is delayed relative to them.
            batch_size = user_audio_embedded.size(0)
            device = user_audio_embedded.device
            if user_audio_embedded_lens is None:
                user_audio_embedded_lens = torch.full((batch_size,), user_audio_embedded.size(1), dtype=torch.long, device=device)
            user_lens = torch.minimum(user_audio_embedded_lens.to(device), text_lens.to(device))  # never longer than the text timeline
            user_audio_embedded = user_audio_embedded[:, : int(user_lens.max().item())]

            zero_delay_tensor = torch.zeros(
                batch_size,
                int(text_delay.max().item()),
                self.cfg.embedding_dim,
                device=device,
                dtype=user_audio_embedded.dtype,
            )
            user_audio_channel_embedding, _ = self.join_embeddings_temporally(
                embeddings=[zero_delay_tensor, user_audio_embedded],
                lengths=[text_delay.to(device), user_lens],
            )

            if user_audio_channel_embedding.size(1) < max_channel_len:
                pad_len = max_channel_len - user_audio_channel_embedding.size(1)
                user_audio_channel_embedding = torch.cat(
                    [
                        user_audio_channel_embedding,
                        torch.zeros(
                            batch_size,
                            pad_len,
                            user_audio_channel_embedding.size(2),
                            device=user_audio_channel_embedding.device,
                            dtype=user_audio_channel_embedding.dtype,
                        ),
                    ],
                    dim=1,
                )
            else:
                user_audio_channel_embedding = user_audio_channel_embedding[:, :max_channel_len]

            combined_channel_embedding = combined_channel_embedding + user_audio_channel_embedding

        # 7. Join context with combined channel embeddings
        # The combined_channel_lens is the max of all channel lens for each batch item
        combined_channel_lens = (
            torch.stack(
                [
                    text_channel_lens,
                    audio_channel_lens,
                    phoneme_channel_lens if phoneme_channel_embedding is not None else audio_channel_lens,
                ],
                dim=0,
            )
            .max(dim=0)
            .values
        )

        # Right pad context embedding
        context_padding = torch.zeros(
            context_embedding.size(0),
            combined_channel_embedding.size(1) - context_embedding.size(1),
            context_embedding.size(2),
            device=context_embedding.device,
        )
        context_embedding_padded = torch.cat([context_embedding, context_padding], dim=1)

        full_embedding = context_embedding_padded + combined_channel_embedding

        # 8. Forward pass through transformer
        transformer_out = self.forward(
            inputs_embeds=full_embedding,
            attention_mask=get_mask_from_lengths(combined_channel_lens),
        )
        transformer_hidden_states = transformer_out.last_hidden_state  # (B, T_total, E)

        # 9. Extract prediction embeddings and compute losses
        # Audio predictions start at audio_delay
        pred_embeddings = self.slice_sequence_embeddings(
            transformer_hidden_states,
            context_lens=audio_delay,
            target_lens=audio_codes_lens_target,
        )

        # Project to audio logits
        pred_embeddings_audio = self.audio_out_projection(pred_embeddings)
        logits = self.final_proj(pred_embeddings_audio)

        # Compute codebook loss
        codebook_loss, _ = self.compute_loss(
            logits,
            audio_codes_target,
            audio_codes_lens_target,
            agent_mask_target=agent_mask if self.cfg.get("mask_user_on_loss", False) else None,
        )
        loss = self.parallel_codebook_loss_scale * codebook_loss

        # Compute local transformer loss if applicable
        local_transformer_loss = None
        local_transformer_logits = None
        if self.local_transformer_type != LocalTransformerType.NO_LT:
            assert self.local_transformer_type == LocalTransformerType.AR, "Unexpected local transformer type"
            local_transformer_logits = self._lt_helper.compute_logits(
                pred_embeddings, audio_codes_target, targets_offset_by_one=False
            )
            local_transformer_loss, _ = self.compute_loss(
                local_transformer_logits,
                audio_codes_target,
                audio_codes_lens_target,
                agent_mask_target=agent_mask if self.cfg.get("mask_user_on_loss", False) else None,
            )

            loss = loss + self.local_transformer_loss_scale * local_transformer_loss

        # Compute phoneme loss if applicable
        phoneme_loss = None
        pb_phoneme_logits = None
        pb_phoneme_tokens_target = None
        pb_phoneme_tokens_lens_target = None
        if self.phoneme_tokenizer is not None and phoneme_tokens_stacked is not None:
            # Phoneme predictions start at phoneme_delay
            pred_embeddings_phoneme = self.slice_sequence_embeddings(
                transformer_hidden_states,
                context_lens=phoneme_delay,
                target_lens=phoneme_tokens_lens_stacked - 1,
            )
            pb_phoneme_logits = self.phoneme_final_proj(pred_embeddings_phoneme)
            pb_phoneme_tokens_target = phoneme_tokens_stacked_clean[:, :, 1:].long()
            pb_phoneme_tokens_lens_target = phoneme_tokens_lens_stacked - 1

            if (phoneme_corruption_mode != 'repeat_skip') and not (
                dropout_complete_phoneme_channel
                or (phoneme_turn_dropout is not None and phoneme_turn_dropout.any())
                or dropout_conditional_input
                or dropout_text_input
            ):
                # Alignment-aware layout: EVERY valid position of the phoneme row is a target (PAD before the first phrase and in the gaps, BOS, phonemes, fill, EOS), so the model also learns
                # when NOT to speak. Only the batch padding beyond the valid length is excluded (by the length mask). The input embeddings of PAD stay zeroed.
                phoneme_loss, _ = self.compute_phoneme_loss(
                    pb_phoneme_logits, pb_phoneme_tokens_target, pb_phoneme_tokens_lens_target, custom_mask=None
                )
            else:
                phoneme_loss = torch.tensor(0.0, device=logits.device)

            loss = loss + self.phoneme_loss_weight * phoneme_loss

        return ProcessBatchOutput(
            loss=loss,
            codebook_loss=codebook_loss,
            phoneme_loss=phoneme_loss,
            local_transformer_loss=local_transformer_loss,
            local_transformer_logits=local_transformer_logits,
            logits=logits,
            phoneme_logits=pb_phoneme_logits,
            phoneme_tokens_target=pb_phoneme_tokens_target,
            phoneme_tokens_lens_target=pb_phoneme_tokens_lens_target,
            audio_codes_target=audio_codes_target,
            audio_codes_lens_target=audio_codes_lens_target,
            context_audio_codes=context_audio_codes_processed,
            context_audio_codes_lens=context_audio_codes_lens_processed,
            selected_training_mode=selected_training_mode.name if selected_training_mode is not None else None,
        )

    def _timing_text_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """(B, T) ints (any size, no maximum) -> (B, T, E). Every distinct number of the batch is written as a string, tokenized with the text tokenizer (cached) and embedded with the TTS text
        embedding (CAS / subword, as the text channel). Several tokens are pooled with position weights 1, 2, 3 ... (normalized), so "12" and "21" differ. 0 (no phrase) is the zero vector.
        Gradients reach the text embedding."""
        values, inverse = torch.unique(ids, return_inverse=True)  # (U,), ids.shape
        emb_dim = self.cfg.embedding_dim
        nonzero = (values > 0).nonzero().flatten()
        table = torch.zeros(values.numel(), emb_dim, device=ids.device, dtype=self.dtype)
        if nonzero.numel() > 0:
            name = self.cfg.get("timing_tokenizer_name", "nemotron_nano_30b")
            toks = []
            for n in values[nonzero].tolist():
                if n not in self._timing_token_cache:
                    self._timing_token_cache[n] = self.tokenizer.encode(text=str(n), tokenizer_name=name)
                toks.append(self._timing_token_cache[n])
            lens = torch.tensor([len(t) for t in toks], device=ids.device)
            token_ids = torch.full((len(toks), int(lens.max())), self.tokenizer.pad, dtype=torch.long, device=ids.device)
            for i, t in enumerate(toks):
                token_ids[i, : len(t)] = torch.tensor(t, device=ids.device)
            pooled = _pool_number_tokens(self.embed_text_tokens(token_ids, text_lens=lens), lens)  # (U', E)
            table = table.to(pooled.dtype).index_copy(0, nonzero, pooled)
        return table[inverse]

    def _timing_digit_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """(B, T) ints -> (B, T, E). Each distinct number is tokenized (cached; the Nemotron tokenizer gives one token per digit), the last `timing_digit_slots` tokens are
        right-aligned into slots (hundreds, tens, units ...), embedded with the TTS text embedding, empty slots zeroed, and `[slot embeddings; slot mask]` goes through a small MLP.
        Different numbers always give different MLP inputs ("1", "11", "111" no longer collide). 0 (no phrase) is the zero vector."""
        values, inverse = torch.unique(ids, return_inverse=True)
        slots, emb_dim = self.timing_digit_slots, self.cfg.embedding_dim
        nonzero = (values > 0).nonzero().flatten()
        table = torch.zeros(values.numel(), emb_dim, device=ids.device, dtype=self.dtype)
        if nonzero.numel() > 0:
            name = self.cfg.get("timing_tokenizer_name", "nemotron_nano_30b")
            token_ids = torch.full((nonzero.numel(), slots), self.tokenizer.pad, dtype=torch.long, device=ids.device)
            mask = torch.zeros(nonzero.numel(), slots, device=ids.device)
            for i, n in enumerate(values[nonzero].tolist()):
                if n not in self._timing_token_cache:
                    self._timing_token_cache[n] = self.tokenizer.encode(text=str(n), tokenizer_name=name)
                toks = self._timing_token_cache[n][-slots:]
                token_ids[i, slots - len(toks) :] = torch.tensor(toks, device=ids.device)
                mask[i, slots - len(toks) :] = 1.0
            lens = torch.full((nonzero.numel(),), slots, device=ids.device)
            slot_emb = self.embed_text_tokens(token_ids, text_lens=lens) * mask.unsqueeze(-1).to(self.dtype)  # (U', slots, E)
            features = torch.cat([slot_emb.flatten(1), mask.to(slot_emb.dtype)], dim=-1)
            out = self.timing_digit_mlp(features.to(self.timing_digit_mlp[0].weight.dtype))
            table = table.to(out.dtype).index_copy(0, nonzero, out)
        return table[inverse]

    def _timing_embeddings(self, timing_ids: torch.Tensor) -> torch.Tensor:
        """(B, T) ints -> (B, T, E). 0 = no phrase = zero vector. `learned`: clipped to `timing_max_frames` (fixed table); `text` / `digits`: no limit."""
        if self.cfg.get("timing_embedding", "text") == "learned":
            return self.timing_embedding_table(timing_ids.clamp(0, self.timing_max_frames))
        if self.cfg.get("timing_embedding", "text") == "digits":
            return self._timing_digit_embeddings(timing_ids)
        return self._timing_text_embeddings(timing_ids)

    def _embed_conditioning(self, batch):
        """Source-audio embedding (+ timing embedding when `use_timing_channel`): `(emb (B, T, E), lens)` or `(None, None)`. Both share the text clock, so they simply add."""
        emb, lens = self._embed_source_audio(batch)
        if not self.cfg.get("use_timing_channel", False) or batch.get("timing_ids") is None:
            return emb, lens
        timing = self._timing_embeddings(batch["timing_ids"].to(self.device)).to(self.dtype if emb is None else emb.dtype)
        t_lens = batch["text_lens"].to(timing.device)
        if emb is None:
            return timing, t_lens
        width = max(emb.size(1), timing.size(1))
        emb = torch.nn.functional.pad(emb, (0, 0, 0, width - emb.size(1)))
        timing = torch.nn.functional.pad(timing, (0, 0, 0, width - timing.size(1)))
        return emb + timing, torch.maximum(lens.to(t_lens.device), t_lens)

    def _embed_source_audio(self, batch):
        """Embed the WHOLE source (user) recording of each cut as one sequence: codec -> index converter -> stack (2 codec frames per step) -> audio embedding.

        Returns (embedded ``(B, T_src, E)``, lens ``(B,)``) with one vector per 80 ms step starting at the cut start (step t = text frame t), or (None, None) when the user conditioning is off.
        No BOS / EOS and no padding step is added, nothing is split, shifted or augmented here. Padding steps and the rows of `tts` cuts (their source is silence by construction) are zero.
        """
        if not (self.cfg.get("use_multiturn_dataset", False) and self.cfg.get("condition_on_user_speech", False)):
            return None, None
        source_audio = batch.get("source_audio")
        if source_audio is None:
            return None, None
        codes, lens = self._codec_helper.audio_to_codes(source_audio, batch["source_audio_lens"])
        if self._codec_converter is not None:
            codes = self._codec_converter.convert_original_to_new(audio_tokens=codes, audio_lens=lens).long()
        codes, lens = self.stack_codes(
            codes, lens, self.audio_bos_id, self.audio_eos_id, self.frame_stacking_factor, self.num_audio_codebooks
        )
        embedded = self.embed_audio_tokens(codes)
        embedded = embedded * get_mask_from_lengths(lens).unsqueeze(-1).to(embedded.dtype)
        tasks = batch.get("task")
        if tasks is not None:
            silent = torch.tensor([str(t).lower() == "tts" for t in tasks], device=embedded.device)
            embedded = embedded.masked_fill(silent.view(-1, 1, 1), 0.0)
        return embedded, lens

    def training_step(self, batch, batch_idx):
        if 'context_audio_codes' in batch:
            context_audio_codes = batch['context_audio_codes']
            context_audio_codes_lens = batch['context_audio_codes_lens']
        else:
            context_audio = batch['context_audio']
            context_audio_lens = batch['context_audio_lens']
            context_audio_codes, context_audio_codes_lens = self._codec_helper.audio_to_codes(
                context_audio, context_audio_lens
            )

        if 'audio_codes' in batch:
            audio_codes = batch['audio_codes']
            audio_codes_lens = batch['audio_codes_lens']
        else:
            audio = batch['audio']
            audio_lens = batch['audio_lens']
            audio_codes, audio_codes_lens = self._codec_helper.audio_to_codes(audio, audio_lens)

        user_audio_embedded, user_audio_embedded_lens = self._embed_conditioning(batch)

        batch_output = self.process_batch(
            text=batch['text'],
            text_lens=batch['text_lens'],
            context_text_tokens=batch['context_text_tokens'],
            context_text_tokens_lens=batch['context_text_tokens_lens'],
            audio_codes=audio_codes,
            audio_codes_lens=audio_codes_lens,
            context_audio_codes=context_audio_codes,
            context_audio_codes_lens=context_audio_codes_lens,
            phoneme_tokens=batch.get('phoneme_tokens'),
            phoneme_tokens_lens=batch.get('phoneme_tokens_lens'),
            phoneme_turn_dropout=batch.get('phoneme_turn_dropout'),
            mode="train",
            task=batch["task"] if self.cfg.get("use_multiturn_dataset", False) else None,
            agent_mask=batch["agent_mask"] if self.cfg.get("use_multiturn_dataset", False) else None,
            user_audio_embedded=user_audio_embedded,
            user_audio_embedded_lens=user_audio_embedded_lens,
        )
        loss = batch_output.loss
        codebook_loss = batch_output.codebook_loss
        self.log('train/codebook_loss', codebook_loss, prog_bar=True, sync_dist=True)
        self.log('train/loss', loss, prog_bar=True, sync_dist=True)

        if self.phoneme_tokenizer is not None:
            phoneme_loss = batch_output.phoneme_loss
            self.log('train/phoneme_loss', phoneme_loss, prog_bar=True, sync_dist=True)
            if self._phoneme_weighting_on():
                # EVERY rank logs this key on EVERY step (decided by the config only). Text / CFG dropout steps compute no phoneme loss on some ranks, and a sync_dist log that only some ranks call is a collective
                # mismatch (NCCL all-reduce timeout). A dropout step logs 0, like train/phoneme_loss.
                unweighted = getattr(self, '_phoneme_loss_unweighted', None)
                if unweighted is None:
                    unweighted = torch.zeros((), device=phoneme_loss.device)
                self.log('train/phoneme_loss_unweighted', unweighted, sync_dist=True)
            self._phoneme_loss_unweighted = None  # never log a stale value

        local_transformer_loss = batch_output.local_transformer_loss
        if local_transformer_loss is not None:
            self.log('train/local_transformer_loss', local_transformer_loss, prog_bar=True, sync_dist=True)

        # Log training mode info for multi-mode training
        if batch_output.selected_training_mode is not None:
            # Log which mode was selected for this batch
            # Convert mode name to an index for logging
            mode_idx = self.mode_name_to_mode[batch_output.selected_training_mode].mode_idx
            self.log('train/training_mode_idx', float(mode_idx), on_step=True)

        # Log batch info
        batch_size, text_token_max_len = batch["text"].shape
        text_token_total_num = batch["text_lens"].sum()
        batch_info_dict = {
            "train/batch_size": batch_size,
            "train/text_token_max_len": text_token_max_len,
            "train/text_token_total_num_in_batch": text_token_total_num,
            "train/text_token_pad_ratio_percent_in_batch": 100
            * (1 - text_token_total_num / (batch_size * text_token_max_len)),
        }

        if torch.cuda.is_available():  # peak allocated memory so far (monotone): to size the batch against the GPU
            peak_gb = torch.cuda.max_memory_allocated() / 2**30
            batch_info_dict["train/gpu_max_mem_alloc_gb"] = peak_gb
            if self.global_rank == 0 and self.global_step % 10 == 0:
                total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
                logging.info(f"[mem] step {self.global_step}: peak allocated {peak_gb:.1f} GB of {total_gb:.1f} GB | batch {batch_size} x text {text_token_max_len}")

        if "audio_codes" in batch:
            audio_codes_max_len = batch["audio_codes"].shape[-1]
            audio_codes_total_num = batch["audio_codes_lens"].sum()
            batch_info_dict.update(
                {
                    "train/audio_codes_max_len": audio_codes_max_len,
                    "train/audio_codes_total_num_in_batch": audio_codes_total_num,
                    "train/audio_codes_pad_ratio_percent_in_batch": 100
                    * (1 - audio_codes_total_num / (batch_size * audio_codes_max_len)),
                }
            )
        else:
            audio_samples_max_len = batch["audio"].shape[-1]
            audio_samples_total_num = batch["audio_lens"].sum()
            batch_info_dict.update(
                {
                    "train/audio_samples_max_len": audio_samples_max_len,
                    "train/audio_samples_total_num_in_batch": audio_samples_total_num,
                    "train/audio_samples_pad_ratio_percent_in_batch": 100
                    * (1 - audio_samples_total_num / (batch_size * audio_samples_max_len)),
                }
            )

        self.log_dict(batch_info_dict, on_step=True)

        return loss

    def _layout_dump(self, batch, infer_output, idx):
        """Token layouts as symbol strings (one symbol per 80 ms step; `.` PAD, `<` BOS, `>` EOS, `*` fill, `x` token) of what the generation was FED (text channel), the ground-truth phoneme channel and the PREDICTED phoneme channel."""
        try:
            def sym(tokens, pad, bos, eos, fill=21):
                return "".join("." if t == pad else "<" if t == bos else ">" if t == eos else "*" if t == fill else "x" for t in tokens.tolist())

            out = {"text_layout_fed": sym(batch["text"][idx, : int(batch["text_lens"][idx])], self.tokenizer.pad, self.bos_id, self.eos_id)}
            pt = self.phoneme_tokenizer
            if batch.get("phoneme_tokens") is not None:
                gt = batch["phoneme_tokens"][idx]
                gt = gt[0] if gt.dim() == 2 else gt
                out["phoneme_layout_gt"] = sym(gt[: int(batch["phoneme_tokens_lens"][idx])], pt.pad, pt.bos_token_id, pt.eos_token_id)
            if infer_output.predicted_phoneme_tokens is not None:
                pred = infer_output.predicted_phoneme_tokens[idx, 0, : int(infer_output.predicted_phoneme_tokens_lens[idx])]
                out["phoneme_layout_pred"] = sym(pred, pt.pad, pt.bos_token_id, pt.eos_token_id)
            return out
        except Exception as e:  # diagnostics must never break validation
            return {"layout_dump_error": repr(e)[:200]}

    def infer_batch(self, batch, *args, **kwargs):
        """Parent streaming generation + the SOURCE channel: training adds the source embedding of text frame t to the input of step t (`condition_on_user_speech`), the parent's `infer_batch` never feeds it.
        The embedding is computed once per batch, `streaming_step` below injects row `text_tokens_seen` at every step after the context phase."""
        self._infer_source = None
        has_source = self.cfg.get("condition_on_user_speech", False) and batch.get("source_audio") is not None
        has_timing = self.cfg.get("use_timing_channel", False) and batch.get("timing_ids") is not None
        if self.cfg.get("use_multiturn_dataset", False) and (has_source or has_timing):
            with torch.no_grad():
                emb, lens = self._embed_conditioning(batch)
            if emb is not None:
                self._infer_source = (emb, lens)
        self._early_eos_count = 0
        # `val_decode_length`: eos (default, stop at the first audio EOS) | target | source. In target / source mode every audio EOS is ignored and an item stops after a fixed number of AUDIO steps
        # (audio_steps counts from the first audio step, i.e. after the +5 shift): target = the target audio length without its EOS column, source = the source embedding length - 1 (= text timeline); `val_decode_len_offset` adds frames.
        self._infer_horizon = None
        mode = getattr(self, "_decode_mode", "eos")  # set by validation_step (cfg val_decode_length, default target); direct infer_batch calls (eval scripts) keep the EOS stop
        off = int(self.cfg.get("val_decode_len_offset", 0))
        if mode == "target" and getattr(self, "_target_lens_for_infer", None) is not None:
            self._infer_horizon = (self._target_lens_for_infer.long() - 1 + off).clamp(min=1)
        elif mode == "source" and self._infer_source is not None:
            self._infer_horizon = (self._infer_source[1].long() - 1 + off).clamp(min=1)
        elif mode != "eos":
            raise RuntimeError(f"val_decode_length={mode!r} needs " + ("target lengths (validation_step)" if mode == "target" else "the source channel (condition_on_user_speech + source_audio)"))
        if self._infer_horizon is not None and "max_decoder_steps" in kwargs:
            kwargs["max_decoder_steps"] = max(int(kwargs["max_decoder_steps"]), int(self._infer_horizon.max()) + 40)  # the horizon counts audio steps; the +5 shift and the context come on top
        try:
            return super().infer_batch(batch, *args, **kwargs)
        finally:
            self._infer_source = None
            if self._infer_horizon is not None:
                logging.info(f"[Val] fixed-length decode ({mode}, offset {off}): audio EOS ignored {self._early_eos_count} item-steps; horizon mean {float(self._infer_horizon.float().mean()):.1f} max {int(self._infer_horizon.max())} audio steps")
            elif self.cfg.get("val_suppress_early_eos", True):
                logging.info(f"[Val] early audio EOS ignored (text not finished): {self._early_eos_count} item-steps")
            self._infer_horizon = None

    def streaming_step(self, state, text_tokens=None, force_dropout_text=False, user_audio_channel_embedding=None, **kwargs):
        src = getattr(self, "_infer_source", None)
        if user_audio_channel_embedding is None and src is not None:
            emb, lens = src
            batch_size = emb.size(0)
            seen = state.text_tokens_seen
            in_context = state.context_position < state.full_context_lens
            valid = (~in_context) & (seen < lens.to(seen.device))
            rows = emb[torch.arange(batch_size, device=emb.device), seen.clamp(max=emb.size(1) - 1).to(emb.device)]
            user_audio_channel_embedding = rows * valid.to(emb.device).view(-1, 1).to(rows.dtype)
        was_finished = state.finished.clone()
        if self.cfg.get("allow_audio_bos_at_decode", True) and self.cfg.get("audio_phrase_markers", True) and not self.cfg.get("final_markers_only", False):
            # DEFAULT ON (2026-12-16). Train/decode match at phrase onsets: training predicts the audio BOS on the frame of every phrase-onset text BOS (and feeds it back), but the stock sampler
            # forbids it, so decode had to sample speech there and fed it back where training had a BOS. Measured (fill/pad 0.1, step 10000, 884 dev clips): CER 0.0815 -> 0.0671, WER 0.1208 -> 0.1027.
            # Set `++model.allow_audio_bos_at_decode=false` to reproduce numbers decoded before this fix.
            # Allow it for this step only (module-level filter swapped and restored; shared code untouched).
            orig_filter = _mm.clear_forbidden_logits
            _mm.clear_forbidden_logits = _clear_forbidden_logits_keep_bos
            try:
                out = super().streaming_step(
                    state, text_tokens, force_dropout_text, user_audio_channel_embedding=user_audio_channel_embedding, **kwargs
                )
            finally:
                _mm.clear_forbidden_logits = orig_filter
            self._silence_audio_bos_frames(state)
        else:
            out = super().streaming_step(
                state, text_tokens, force_dropout_text, user_audio_channel_embedding=user_audio_channel_embedding, **kwargs
            )
        horizon = getattr(self, "_infer_horizon", None)
        if horizon is not None:
            # fixed-length decode: an audio EOS never ends an item (its frame becomes silence); an item ends when it has produced `horizon` audio steps
            eos_hit = state.finished & ~was_finished
            if eos_hit.any():
                self._early_eos_count = getattr(self, "_early_eos_count", 0) + int(eos_hit.sum())
                self._revert_audio_eos(state, eos_hit)
            state.finished = state.finished & was_finished  # = was_finished: reverted EOS hits
            reached = (~state.finished) & (state.audio_steps >= horizon.to(state.audio_steps.device))
            if reached.any():
                state.finished = state.finished | reached
                total_frames = len(state.all_predictions) * self.frame_stacking_factor
                state.audio_prediction_end_idx = torch.where(
                    reached, torch.full_like(state.audio_prediction_end_idx, total_frames), state.audio_prediction_end_idx
                )
            return out
        # Diagnostic (`val_suppress_early_eos`): the parent stops an item at its first audio EOS, but in this layout the model may emit an EOS while the text stream is still being fed (e.g. during
        # the leading silence). Such an EOS is ignored: the item keeps generating, the frame becomes silence (also as the next input) and the event is counted. On by default.
        if self.cfg.get("val_suppress_early_eos", True):
            premature = state.finished & ~state.text_finished
            if premature.any():
                self._early_eos_count = getattr(self, "_early_eos_count", 0) + int(premature.sum())
                state.finished = state.finished & ~premature
                self._revert_audio_eos(state, premature)
        return out

    def _silence_audio_bos_frames(self, state):
        """A sampled audio BOS marks a phrase onset (as in training). The frame is not speech: its OUTPUT becomes codec silence, while `state.last_audio_codes` keeps the BOS so the next input equals the training input."""
        if not state.all_predictions:
            return
        last = state.all_predictions[-1]  # (B, C, S)
        bos = SpecialAudioToken.get_index(SpecialAudioToken.AUDIO_BOS, self.codebook_size)
        hit = (last == bos).any(dim=1, keepdim=True)  # (B, 1, S): a whole stacked frame is replaced
        if not hit.any():
            return
        if not hasattr(self, "_codec_sil_codes_buffer"):
            self._generate_codec_silence_buffer()
        sil = self.codec_sil_codes.to(device=last.device, dtype=last.dtype).view(1, -1, 1).expand_as(last)
        state.all_predictions[-1] = torch.where(hit, sil, last)
        self._bos_onsets_seen = getattr(self, "_bos_onsets_seen", 0) + int(hit.sum())

    def _revert_audio_eos(self, state, mask):
        """Undo an ignored audio EOS for the items in `mask`: they are not ended, and the frame just predicted becomes codec silence (also as the next input)."""
        state.audio_prediction_end_idx = torch.where(
            mask, torch.full_like(state.audio_prediction_end_idx, -1), state.audio_prediction_end_idx
        )
        if state.all_predictions:
            if not hasattr(self, "_codec_sil_codes_buffer"):
                self._generate_codec_silence_buffer()
            last = state.all_predictions[-1]  # (B, C, S)
            sil = self.codec_sil_codes.to(device=last.device, dtype=last.dtype).view(1, -1, 1).expand_as(last)
            state.all_predictions[-1] = torch.where(mask.view(-1, 1, 1).to(last.device), sil, last)
            if state.last_audio_codes is not None:
                state.last_audio_codes = torch.where(
                    mask.view(-1, 1).to(last.device), state.all_predictions[-1].reshape(last.size(0), -1), state.last_audio_codes
                )

    def validation_step(self, batch, batch_idx):
        # Extract inputs from batch and pass explicitly to process_batch
        print(
            f"[Validation] global_rank: {self.global_rank}, "
            f"local_rank: {self.local_rank}, "
            f"world_size: {self.trainer.world_size}, "
            f"batch_idx: {batch_idx}"
        )
        if 'context_audio_codes' in batch:
            context_audio_codes = batch['context_audio_codes']
            context_audio_codes_lens = batch['context_audio_codes_lens']
        else:
            context_audio = batch['context_audio']
            context_audio_lens = batch['context_audio_lens']
            context_audio_codes, context_audio_codes_lens = self._codec_helper.audio_to_codes(
                context_audio, context_audio_lens
            )

        if 'audio_codes' in batch:
            audio_codes = batch['audio_codes']
            audio_codes_lens = batch['audio_codes_lens']
        else:
            audio = batch['audio']
            audio_lens = batch['audio_lens']
            audio_codes, audio_codes_lens = self._codec_helper.audio_to_codes(audio, audio_lens)

        user_audio_embedded, user_audio_embedded_lens = self._embed_conditioning(batch)
        batch_output = self.process_batch(
            text=batch['text'],
            text_lens=batch['text_lens'],
            context_text_tokens=batch['context_text_tokens'],
            context_text_tokens_lens=batch['context_text_tokens_lens'],
            audio_codes=audio_codes,
            audio_codes_lens=audio_codes_lens,
            context_audio_codes=context_audio_codes,
            context_audio_codes_lens=context_audio_codes_lens,
            phoneme_tokens=batch.get('phoneme_tokens'),
            phoneme_tokens_lens=batch.get('phoneme_tokens_lens'),
            mode="val",
            task=batch["task"] if "task" in batch else None,
            agent_mask=batch["agent_mask"] if "agent_mask" in batch else None,
            user_audio_embedded=user_audio_embedded,
            user_audio_embedded_lens=user_audio_embedded_lens,
        )
        # Access ProcessBatchOutput dataclass attributes
        # logits come from the parallel prediction head
        # If using local_transformer, local_transformer_logits are also available
        loss = batch_output.loss
        codebook_loss = batch_output.codebook_loss
        logits = batch_output.logits
        audio_codes_target = batch_output.audio_codes_target
        audio_codes_lens_target = batch_output.audio_codes_lens_target
        context_audio_codes = batch_output.context_audio_codes
        context_audio_codes_lens = batch_output.context_audio_codes_lens

        if batch_idx == 0 and self.global_rank == 0:
            # Prepare dictionary for aggregated wandb logging
            wandb_log_dict = {}

            # Get audio data for logging
            wandb_log_dict.update(
                self.log_val_audio_example(
                    logits, audio_codes_target, audio_codes_lens_target, context_audio_codes, context_audio_codes_lens
                )
            )

            # Perform single wandb log call if wandb is active and there is data
            for logger in self.loggers:
                if isinstance(logger, WandbLogger) and wandb_log_dict:
                    logger.experiment.log(wandb_log_dict)

        local_transformer_loss = batch_output.local_transformer_loss
        val_output = {
            'val_loss': loss,
            'val_codebook_loss': codebook_loss,
            'val_local_transformer_loss': local_transformer_loss,
        }

        if self.phoneme_tokenizer is not None:
            phoneme_loss = batch_output.phoneme_loss
            val_output['val_phoneme_loss'] = phoneme_loss

        # Run inference and compute metrics if enabled
        if self.run_val_inference:
            self._target_lens_for_infer = audio_codes_lens_target
            self._decode_mode = self.cfg.get("val_decode_length", "target")  # eos | target | source
            infer_output = self.infer_batch(
                batch,
                max_decoder_steps=330,
                temperature=0.7,
                topk=80,
                use_local_transformer_for_inference=self.local_transformer_type == LocalTransformerType.AR,
                use_cfg=self.cfg.get('inference_use_cfg_in_val', True),
                cfg_scale=2.5,
            )
            self._decode_mode = "eos"

            # Get audio output directory
            audio_dir = self.trainer.log_dir
            audio_dir = os.path.join(audio_dir, 'val_audios', f'step_{self.global_step}')  # one folder per validation: nothing is overwritten
            os.makedirs(audio_dir, exist_ok=True)

            # Save predicted and context audio, collect paths for metrics
            predicted_audio_paths = []
            context_audio_paths = []

            context_audio_codes_cleaned, context_audio_codes_lens_cleaned = remove_special_tokens(
                codes=context_audio_codes,
                codes_len=context_audio_codes_lens,
            )
            # Real context audio only: with no audio prompt the context is just the BOS / EOS special tokens (nothing is left after removing them), and there is nothing to decode or write.
            has_context_audio = bool((context_audio_codes_lens_cleaned > 0).any())
            context_audio_cleaned = context_audio_lens_cleaned = None
            if has_context_audio:
                context_audio_codes_cleaned, context_audio_codes_lens_cleaned = self._prepare_codes_for_decode(
                    context_audio_codes_cleaned,
                    context_audio_codes_lens_cleaned,
                )
                context_audio_cleaned, context_audio_lens_cleaned, _ = self._codec_helper.codes_to_audio(
                    context_audio_codes_cleaned,
                    context_audio_codes_lens_cleaned,
                )

            for idx in range(infer_output.predicted_audio.size(0)):
                audio_np = infer_output.predicted_audio[idx].float().detach().cpu().numpy()
                audio_np = audio_np[: infer_output.predicted_audio_lens[idx]]

                # Log first batch on first device to wandb/tensorboard (first 3 samples)
                if batch_idx == 0 and self.global_rank == 0 and idx < 3:
                    for logger in self.loggers:
                        if isinstance(logger, WandbLogger):
                            logger.experiment.log(
                                {
                                    f"Audio_Generated/Example_{idx}": wandb.Audio(
                                        audio_np, sample_rate=self.output_sample_rate, caption="generated"
                                    )
                                }
                            )
                        elif isinstance(logger, TensorBoardLogger):
                            logger.experiment.add_audio(
                                f'Example_{idx}/generated',
                                audio_np,
                                global_step=self.global_step,
                                sample_rate=self.output_sample_rate,
                            )

                # Save predicted audio to disk
                if audio_dir:
                    audio_path = os.path.join(audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}.wav')
                    sf.write(audio_path, audio_np, self.output_sample_rate)
                    predicted_audio_paths.append(audio_path)

                    # Speaker-similarity reference (`val_ssim_reference`: source (default) | target | context): the source recording of the cut, the target audio, or a real context prompt
                    ref_path = None
                    ref_mode = self.cfg.get("val_ssim_reference", "source")
                    ref_key = {"source": "source_audio", "target": "audio"}.get(ref_mode)
                    if ref_key is not None and ref_key in batch:
                        ref_np = batch[ref_key][idx].float().detach().cpu().numpy()[: int(batch[f"{ref_key}_lens"][idx])]
                        ref_path = os.path.join(audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}_ref.wav')
                        sf.write(ref_path, ref_np, self.sample_rate)
                    elif ref_mode == "context" and has_context_audio:
                        ctx_audio_np = context_audio_cleaned[idx].float().detach().cpu().numpy()[: context_audio_lens_cleaned[idx]]
                        ref_path = os.path.join(audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}_context.wav')
                        sf.write(ref_path, ctx_audio_np, self.output_sample_rate)
                    context_audio_paths.append(ref_path)
                    if 'audio' in batch:  # ground-truth target audio, to listen to next to the generated one
                        tgt_np = batch['audio'][idx].float().detach().cpu().numpy()[: int(batch['audio_lens'][idx])]
                        sf.write(os.path.join(audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}_target.wav'), tgt_np, self.sample_rate)

            # Compute metrics if we have audio paths
            if predicted_audio_paths:
                with torch.no_grad():
                    # ASR transcription for CER/WER
                    if self.use_multilingual_asr:
                        self.whisper_model.to(self.device)
                        languages = batch.get('languages', None)
                        if languages is None:
                            languages = ['en'] * len(predicted_audio_paths)
                        try:
                            transcripts = transcribe_with_whisper_from_filepaths(
                                audio_filepaths=predicted_audio_paths,
                                language=languages,
                                whisper_processor=self.whisper_processor,
                                whisper_model=self.whisper_model,
                                device=self.device,
                                normalizer=None,
                            )
                            pred_transcripts = [process_text_for_cer(transcript) for transcript in transcripts]
                        except Exception as e:
                            logging.warning(
                                f"Val batched ASR transcription failed, falling back to per-file mode: {e}"
                            )
                            pred_transcripts = []
                            for item_idx, audio_path in enumerate(predicted_audio_paths):
                                lang = languages[item_idx] if item_idx < len(languages) else 'en'
                                try:
                                    transcript = transcribe_with_whisper(
                                        audio_path,
                                        lang,
                                        self.whisper_processor,
                                        self.whisper_model,
                                        self.device,
                                        normalizer=None,
                                    )
                                    pred_transcripts.append(process_text_for_cer(transcript))
                                except Exception as inner_e:
                                    logging.warning(f"Val ASR transcription failed for {audio_path}: {inner_e}")
                                    pred_transcripts.append(None)
                    else:
                        pred_transcripts = self._eval_asr_model.transcribe(
                            predicted_audio_paths,
                            batch_size=len(predicted_audio_paths),
                            override_config=TranscribeConfig(
                                use_lhotse=False, batch_size=len(predicted_audio_paths), num_workers=0
                            ),
                        )
                        pred_transcripts = [process_text_for_cer(t.text) for t in pred_transcripts]

                    # Speaker embeddings for SSIM
                    try:
                        pred_embeddings = get_speaker_embeddings_from_filepaths(
                            predicted_audio_paths, self._eval_speaker_verification_model, self.device
                        )
                        # no reference voice (no source / target audio in the batch and no real context): no speaker similarity
                        if any(path is None for path in context_audio_paths):
                            raise ValueError("no speaker-similarity reference audio")
                        ctx_embeddings = get_speaker_embeddings_from_filepaths(
                            context_audio_paths, self._eval_speaker_verification_model, self.device
                        )
                    except Exception as e:
                        logging.warning(f"Val speaker embeddings failed: {e}")
                        pred_embeddings = ctx_embeddings = None

                    utmos_scores = None
                    if getattr(self, 'use_utmos', False) and hasattr(self, '_utmos_calculator'):
                        utmos_batch_size = max(int(self.cfg.get('utmos_batch_size', len(predicted_audio_paths))), 1)
                        utmos_num_workers = max(int(self.cfg.get('utmos_num_workers', 0)), 0)
                        try:
                            val_list = [os.path.basename(p) for p in predicted_audio_paths]
                            batch_results = self._utmos_calculator.process_directory(
                                audio_dir,
                                batch_size=utmos_batch_size,
                                num_workers=utmos_num_workers,
                                val_list=val_list,
                            )
                            utmos_scores = [float(item['predicted_mos']) for item in batch_results]
                        except Exception as e:
                            raise RuntimeError(f"Val UTMOSv2 batched scoring failed: {e}") from e

                    # Compute per-sample metrics for successful cases only
                    batch_cer, batch_wer, batch_ssim, batch_utmos = [], [], [], []
                    for idx in range(len(predicted_audio_paths)):
                        if pred_transcripts[idx] is None:
                            continue
                        gt_transcript = process_text_for_cer(batch['raw_texts'][idx])
                        cer = min(word_error_rate([pred_transcripts[idx]], [gt_transcript], use_cer=True), 1.0)
                        wer = min(word_error_rate([pred_transcripts[idx]], [gt_transcript], use_cer=False), 1.0)
                        batch_cer.append(cer)
                        batch_wer.append(wer)
                        ssim = None
                        if pred_embeddings is not None and ctx_embeddings is not None:
                            pred_emb = pred_embeddings[idx].cpu().float().numpy()
                            ctx_emb = ctx_embeddings[idx].cpu().float().numpy()
                            ssim = float(
                                np.dot(pred_emb, ctx_emb) / (np.linalg.norm(pred_emb) * np.linalg.norm(ctx_emb))
                            )
                            batch_ssim.append(ssim)

                        # UTMOSv2 naturalness score (MOS on 1-5 scale)
                        utmos_score = None if utmos_scores is None else float(utmos_scores[idx])
                        if utmos_score is not None:
                            batch_utmos.append(utmos_score)

                        utmos_str = f", UTMOS={utmos_score:.4f}" if utmos_score is not None else ""
                        logging.info(
                            f"[Val] rank{self.global_rank}_batch{batch_idx}_idx{idx}: "
                            f"CER={cer:.4f}, WER={wer:.4f}{utmos_str} | GT: '{gt_transcript[:50]}...' | Pred: '{pred_transcripts[idx][:50]}...'"
                        )

                        # Save per-audio metrics JSON file alongside the audio file
                        if audio_dir:
                            metrics_dict = {
                                'cer': float(cer),
                                'wer': float(wer),
                                'ssim': ssim,
                                'utmos': utmos_score,
                                'gt_transcript': gt_transcript,
                                'pred_transcript': pred_transcripts[idx],
                                'audio_path': predicted_audio_paths[idx],
                                **self._layout_dump(batch, infer_output, idx),
                                'epoch': self.trainer.current_epoch,
                                'global_step': self.global_step,
                            }
                            metrics_path = os.path.join(
                                audio_dir, f'rank{self.global_rank}_batch{batch_idx}_idx{idx}_metrics.json'
                            )
                            with open(metrics_path, 'w') as f:
                                json.dump(metrics_dict, f, indent=2)

                    if batch_cer:
                        val_output['val_cer'] = torch.tensor(np.mean(batch_cer), device=self.device)
                        val_output['val_wer'] = torch.tensor(np.mean(batch_wer), device=self.device)
                        if self.use_multilingual_asr:
                            langs = batch.get('languages', ['en'] * len(predicted_audio_paths))
                            val_output['val_languages'] = [
                                langs[i] for i in range(len(pred_transcripts)) if pred_transcripts[i] is not None
                            ]
                            val_output['val_cer_list'] = batch_cer
                            val_output['val_wer_list'] = batch_wer
                    if batch_ssim:
                        val_output['val_ssim'] = torch.tensor(np.mean(batch_ssim), device=self.device)
                    if batch_utmos:
                        val_output['val_utmos'] = torch.tensor(np.mean(batch_utmos), device=self.device)

        if self.cfg.get("report_special_tokens", True):
            val_output["special"] = self._special_token_counts(batch_output)
        self.validation_step_outputs.append(val_output)

        return val_output

    _SPECIAL_NAMES = ("ph_bos", "ph_eos", "ph_star", "ph_real")  # ph_real = all other valid positions (real phonemes only), logged as val/phoneme_acc

    def _special_token_counts(self, out):
        """Per-batch counts (correct, total) of the special tokens of the PHONEME channel, teacher-forced, at the REFERENCE positions: for every valid step where the reference phoneme target holds the token
        (BOS / EOS / `*` fill), the argmax of the model's prediction at the same step must be that token. Returns {name: (correct, total)} of int64 scalars; the keys are always the same (ranks must agree)."""
        zero = lambda: torch.zeros((), dtype=torch.long, device=self.device)
        counts = {n: (zero(), zero()) for n in self._SPECIAL_NAMES}
        if self.phoneme_tokenizer is None or out.phoneme_logits is None:
            return counts
        with torch.no_grad():
            pt = self.phoneme_tokenizer
            tgt = out.phoneme_tokens_target[:, 0]  # (B, T), first stacked phoneme channel
            valid = get_mask_from_lengths(out.phoneme_tokens_lens_target, x=tgt).bool().to(tgt.device)
            pred = out.phoneme_logits[:, :, : self.phoneme_vocab_size].argmax(dim=-1)  # (B, T)
            for name, tok in (("ph_bos", pt.bos_token_id), ("ph_eos", pt.eos_token_id), ("ph_star", int(self.cfg.get("phoneme_fill_id", 21)))):
                ref = (tgt == tok) & valid
                counts[name] = ((pred == tok)[ref].sum().long(), ref.sum().long())
            # real phonemes: valid positions whose reference is none of BOS / EOS / `*` fill / PAD
            special_ids = [pt.bos_token_id, pt.eos_token_id, int(self.cfg.get("phoneme_fill_id", 21)), getattr(pt, "pad", -1)]
            real = valid.clone()
            for sid in special_ids:
                real &= tgt != sid
            counts["ph_real"] = ((pred == tgt)[real].sum().long(), real.sum().long())
        return counts

    def on_fit_start(self):
        super().on_fit_start()
        if not hasattr(self, "_codec_sil_codes_buffer"):
            self._generate_codec_silence_buffer()

    def on_validation_epoch_start(self) -> None:
        if torch.distributed.is_initialized():
            self.trainer.strategy.model.require_backward_grad_sync = False

    def on_validation_epoch_end(self):
        collect = lambda key: torch.stack([x[key] for x in self.validation_step_outputs]).mean()
        val_loss = collect("val_loss")
        val_codebook_loss = collect("val_codebook_loss")

        self.log("val_loss", val_loss, prog_bar=True, sync_dist=True)
        self.log("val/codebook_loss", val_codebook_loss, prog_bar=True, sync_dist=True)

        if self.local_transformer_type != LocalTransformerType.NO_LT:
            val_local_transformer_loss = collect("val_local_transformer_loss")
            self.log("val/local_transformer_loss", val_local_transformer_loss, prog_bar=True, sync_dist=True)

        if self.phoneme_tokenizer is not None:
            val_phoneme_loss = collect("val_phoneme_loss")
            self.log("val/phoneme_loss", val_phoneme_loss, prog_bar=True, sync_dist=True)

        if self.run_val_inference:
            # Collect metrics only from outputs that have them
            def collect_if_exists(key):
                values = [x[key] for x in self.validation_step_outputs if key in x]
                if values:
                    return torch.stack(values).mean()
                return None

            val_metrics = ["val_cer", "val_wer", "val_ssim", "val_utmos"]
            for val_metric in val_metrics:
                metric_value = collect_if_exists(val_metric)
                if metric_value is not None:
                    self.log(val_metric.replace("val_", "val/", 1), metric_value, prog_bar=True, sync_dist=True)
                    if val_metric == "val_cer":
                        # Alias without '/': a checkpoint callback that monitors it can put it in the filename, and
                        # NeMoModelCheckpoint can re-read the score from the filename when a run resumes.
                        self.log("val_cer", metric_value, sync_dist=True)

            if self.use_multilingual_asr:
                lang_cer = {}
                lang_wer = {}
                for x in self.validation_step_outputs:
                    if 'val_languages' not in x or 'val_cer_list' not in x or 'val_wer_list' not in x:
                        continue
                    for lang, cer, wer in zip(x['val_languages'], x['val_cer_list'], x['val_wer_list']):
                        lang_cer.setdefault(lang, []).append(cer)
                        lang_wer.setdefault(lang, []).append(wer)
                # Every rank must log the same keys in the same order: Lightning issues one collective per logged key at the
                # epoch end, so a rank that saw a language the others did not (or the reverse) deadlocks the job.
                for name, per_lang in (("cer", lang_cer), ("wer", lang_wer)):
                    for lang, mean in _global_language_means(per_lang, device=self.device).items():
                        self.log(f"val/{name}_lang_{lang}", mean, prog_bar=True)

        if self.cfg.get("report_special_tokens", True):
            # sum the counts over the batches and over the ranks (every rank issues the same collective), then log accuracy = correct / total reference occurrences
            totals = torch.zeros(len(self._SPECIAL_NAMES), 2, dtype=torch.long, device=self.device)
            for x in self.validation_step_outputs:
                for i, n in enumerate(self._SPECIAL_NAMES):
                    if "special" in x:
                        totals[i, 0] += x["special"][n][0]
                        totals[i, 1] += x["special"][n][1]
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
            for i, n in enumerate(self._SPECIAL_NAMES):
                correct, total = int(totals[i, 0]), int(totals[i, 1])
                if total > 0:
                    key = "val/phoneme_acc" if n == "ph_real" else f"val/special/{n}_acc"
                    self.log(key, torch.tensor(correct / total, device=self.device), rank_zero_only=True)
                    self.log(f"val/special/{n}_n", torch.tensor(float(total), device=self.device), rank_zero_only=True)

        self.validation_step_outputs.clear()  # free memory

        if torch.distributed.is_initialized():
            self.trainer.strategy.model.require_backward_grad_sync = True

    def get_dataset(self, dataset_cfg, dataset_type):
        dataset = safe_instantiate(
            dataset_cfg.dataset,
            sample_rate=self.sample_rate,
            bos_id=None,
            eos_id=self.eos_id,
            num_audio_codebooks=self.data_num_audio_codebooks,
            codec_model_samples_per_frame=self.codec_model_samples_per_frame,
            prior_scaling_factor=None,
            load_cached_codes_if_available=self.cfg.load_cached_codes_if_available,
            dataset_type=dataset_type,  # train or test used for setting phone prob to 1.0 in test dataset (worker_init_fn)
            use_text_conditioning_tokenizer=True,
            text_conditioning_tokenizer_name=self.text_conditioning_tokenizer_name,
            pad_context_text_to_max_duration=self.pad_context_text_to_max_duration,
            add_language_to_context_text=self.add_language_to_context_text,
            context_duration_min=self.cfg.context_duration_min,
            context_duration_max=self.cfg.context_duration_max,
            ignore_phoneme_languages=self.cfg.get("ignore_phoneme_languages", []),
            enable_phoneme_text_input=self.enable_phoneme_text_input,
            text_phoneme_token_offset=self.text_phoneme_token_offset,
            phoneme_text_bop_marker=self.phoneme_text_bop_marker,
            phoneme_text_eop_marker=self.phoneme_text_eop_marker,
        )
        dataset.load_16khz_audio = False
        dataset.tokenizer_config = (
            self.cfg.text_tokenizers
        )  # This will be used in worker_init_fn for instantiating tokenizer
        if self.phoneme_tokenizer is not None:
            dataset.phoneme_tokenizer_config = self.cfg.phoneme_tokenizer

        return dataset

    def get_lhotse_dataloader(self, dataset_cfg, mode='train') -> torch.utils.data.DataLoader:
        # TODO @xueyang: better to distinguish cfg. self.cfg is the model cfg, while cfg here is train_ds cfg. Also
        #   cfg is a classifier-free guidance.
        if self.cfg.get("use_multiturn_dataset", False):
            dataset = MagpieTTSLhotseAlignAwareDataset(
                sample_rate=self.sample_rate,
                volume_norm=dataset_cfg.volume_norm,
                codec_model_samples_per_frame=self.codec_model_samples_per_frame,
                codec_model_input_sample_rate=self.codec_model_input_sample_rate,
                frame_stacking_factor=self.frame_stacking_factor,
                num_audio_codebooks=self.data_num_audio_codebooks,
                prior_scaling_factor=None,
                load_cached_codes_if_available=self.cfg.load_cached_codes_if_available,
                dataset_type=mode,  # train or test used for setting phone prob to 1.0 in test dataset (worker_init_fn)
                load_16khz_audio=False,
                pad_context_text_to_max_duration=self.pad_context_text_to_max_duration,
                context_duration_min=self.cfg.context_duration_min,
                context_duration_max=self.cfg.context_duration_max,
                use_text_conditioning_tokenizer=True,
                text_conditioning_tokenizer_name=self.text_conditioning_tokenizer_name,
                tokenizer_config=self.cfg.text_tokenizers,
                phoneme_tokenizer_config=self.cfg.get("phoneme_tokenizer", None),
                ignore_phoneme_languages=self.cfg.get("ignore_phoneme_languages", []),
                enable_phoneme_text_input=self.enable_phoneme_text_input,
                text_phoneme_token_offset=self.text_phoneme_token_offset,
                partial_phoneme_text_prob=self.partial_phoneme_text_prob if mode == 'train' else 0.0,
                partial_phoneme_portion_min=self.partial_phoneme_portion_min,
                partial_phoneme_portion_max=self.partial_phoneme_portion_max,
                phoneme_text_bop_marker=self.phoneme_text_bop_marker,
                phoneme_text_eop_marker=self.phoneme_text_eop_marker,
                add_language_to_context_text=self.add_language_to_context_text,
                source_sample_rate=self.sample_rate,
                input_roles=["user", "User"],
                output_roles=["assistant", "Assistant", "agent", "Agent"],
                add_text_bos=self.cfg.get("add_text_bos", False),
                phoneme_turn_dropout_batch_prob=self.cfg.get("phoneme_turn_dropout_batch_prob", 0.0),
                phoneme_turn_dropout_turn_prob=self.cfg.get("phoneme_turn_dropout_turn_prob", 0.0),
                phoneme_turn_max_words_to_drop=self.cfg.get("phoneme_turn_max_words_to_drop", 0),
                build_source_text=self.cfg.get("build_source_text", False),  # the source text channel is not used by the TTS: off by default
                text_fill_id=self.cfg.get("text_fill_id", 21),  # 21 = `*` fill (default, as before); 0 = PAD (no fill) in the text channel
                phoneme_fill_id=self.cfg.get("phoneme_fill_id", 21),  # same for the phoneme channel (also read by the phoneme loss / metrics)
                build_timing=bool(self.cfg.get("use_timing_channel", False)),  # opt-in timing channel (see __init__)
                timing_max_frames=int(self.cfg.get("timing_max_frames", 750)) if self.cfg.get("timing_embedding", "text") == "learned" else None,  # `text` mode: no limit
                context_as_source=bool(self.cfg.get("context_as_source", False)),  # opt-in: context audio as the source row + causal shift (see the dataset)
                context_shift_max_seconds=float(self.cfg.get("context_shift_max_seconds", 2.0)),
                context_source_start=str(self.cfg.get("context_source_start", "first")),
                filter_empty_user_channel=bool(self.cfg.get("filter_empty_user_channel", True)),  # only active with context_as_source
                text_internal_eos=bool(self.cfg.get("text_internal_eos", True)) and not self.cfg.get("final_markers_only", False),  # False: no sentence-end EOS inside the text / phoneme channels (only the final EOS); also for validation data
                filter_text_not_fitting=bool(self.cfg.get("filter_text_not_fitting", False)) and mode == "train",  # opt-in: drop cuts whose text / phonemes do not fit their phrase frames
            )
            dataset = FallbackDataset(dataset)
        else:
            dataset = MagpieTTSLhotseDataset(
                sample_rate=self.sample_rate,
                volume_norm=dataset_cfg.volume_norm,
                codec_model_samples_per_frame=self.codec_model_samples_per_frame,
                num_audio_codebooks=self.data_num_audio_codebooks,
                prior_scaling_factor=None,
                load_cached_codes_if_available=self.cfg.load_cached_codes_if_available,
                dataset_type=mode,  # train or test used for setting phone prob to 1.0 in test dataset (worker_init_fn)
                load_16khz_audio=False,
                pad_context_text_to_max_duration=self.pad_context_text_to_max_duration,
                context_duration_min=self.cfg.context_duration_min,
                context_duration_max=self.cfg.context_duration_max,
                use_text_conditioning_tokenizer=True,
                text_conditioning_tokenizer_name=self.text_conditioning_tokenizer_name,
                tokenizer_config=self.cfg.text_tokenizers,
                phoneme_tokenizer_config=self.cfg.get("phoneme_tokenizer", None),
                ignore_phoneme_languages=self.cfg.get("ignore_phoneme_languages", []),
                enable_phoneme_text_input=self.enable_phoneme_text_input,
                text_phoneme_token_offset=self.text_phoneme_token_offset,
                partial_phoneme_text_prob=self.partial_phoneme_text_prob if mode == 'train' else 0.0,
                partial_phoneme_portion_min=self.partial_phoneme_portion_min,
                partial_phoneme_portion_max=self.partial_phoneme_portion_max,
                phoneme_text_bop_marker=self.phoneme_text_bop_marker,
                phoneme_text_eop_marker=self.phoneme_text_eop_marker,
                add_language_to_context_text=self.add_language_to_context_text,
            )

        data_loader = get_lhotse_dataloader_from_config(
            config=dataset_cfg.dataset,
            global_rank=self.global_rank,
            world_size=self.world_size,
            dataset=dataset,
        )

        return data_loader

    def setup_training_data(self, dataset_cfg):
        if dataset_cfg.get("use_lhotse", False):
            # TODO @xueyang: better to distinguish cfg. self.cfg is the model cfg, while cfg here is train_ds cfg. Also
            #   cfg is a classifier-free guidance.
            self._train_dl = self.get_lhotse_dataloader(dataset_cfg, mode='train')
        else:
            dataset = self.get_dataset(dataset_cfg, dataset_type='train')
            sampler = dataset.get_sampler(dataset_cfg.dataloader_params.batch_size, world_size=self.trainer.world_size)
            persistent_workers = True
            if dataset_cfg.dataloader_params.num_workers == 0:
                persistent_workers = False
                # For num workers > 0 tokenizer will be assigned in worker_init_fn (since it is not picklable)
                dataset.text_tokenizer = setup_tokenizers(
                    all_tokenizers_config=self.cfg.text_tokenizers,
                    mode='train',
                )
                if self.cfg.get("phoneme_tokenizer", None) is not None:
                    dataset.phoneme_tokenizer = safe_instantiate(self.cfg.phoneme_tokenizer)

            self._train_dl = torch.utils.data.DataLoader(
                dataset,
                collate_fn=dataset.collate_fn,
                sampler=sampler,
                **dataset_cfg.dataloader_params,
                worker_init_fn=worker_init_fn,
                persistent_workers=persistent_workers,
            )

    def _setup_test_dataloader(self, dataset_cfg) -> torch.utils.data.DataLoader:
        if dataset_cfg.get("use_lhotse", False):
            data_loader = self.get_lhotse_dataloader(dataset_cfg, mode='test')
        else:
            dataset = self.get_dataset(dataset_cfg, dataset_type='test')
            persistent_workers = True
            if dataset_cfg.dataloader_params.num_workers == 0:
                persistent_workers = False
                # For num workers > 0 tokenizer will be assigned in worker_init_fn (since it is not picklable)
                dataset.text_tokenizer = setup_tokenizers(all_tokenizers_config=self.cfg.text_tokenizers, mode='test')
                if self.cfg.get("phoneme_tokenizer", None) is not None:
                    dataset.phoneme_tokenizer = safe_instantiate(self.cfg.phoneme_tokenizer)

            data_loader = torch.utils.data.DataLoader(
                dataset,
                collate_fn=dataset.collate_fn,
                **dataset_cfg.dataloader_params,
                worker_init_fn=worker_init_fn,
                persistent_workers=persistent_workers,
            )
        return data_loader

    def setup_validation_data(self, cfg):
        self._validation_uses_lhotse = cfg.get("use_lhotse", False)
        self._validation_dl = self._setup_test_dataloader(cfg)

    def setup_test_data(self, cfg):
        self._test_dl = self._setup_test_dataloader(cfg)

    def val_dataloader(self):
        """
        Override val_dataloader to lazily wrap with DistributedSampler for non-lhotse
        validation. This is needed because use_distributed_sampler=False is set for lhotse
        training, which also prevents Lightning from auto-wrapping the non-lhotse validation
        dataloader. We do this lazily (here instead of in setup_validation_data) because
        distributed is not yet initialized when setup_validation_data is called during __init__.
        """
        if self._validation_dl is None:
            self._validation_dl = []

        if getattr(self, '_validation_uses_lhotse', False):
            print(f"[val_dataloader] rank={self.global_rank}: Using lhotse, skipping DistributedSampler wrap")
            return self._validation_dl

        if not torch.distributed.is_initialized():
            print(
                f"[val_dataloader] rank={self.global_rank}: Distributed not initialized, skipping DistributedSampler wrap"
            )
            return self._validation_dl

        if getattr(self, '_val_dl_wrapped_with_dist_sampler', False):
            return self._validation_dl

        # Wrap the validation dataloader(s) with DistributedSampler
        dataloaders = self._validation_dl if isinstance(self._validation_dl, list) else [self._validation_dl]
        wrapped = []
        for i, dl in enumerate(dataloaders):
            if dl is not None and not isinstance(dl.sampler, DistributedSampler):
                print(
                    f"[val_dataloader] rank={self.global_rank}: Wrapping val dataloader {i} with DistributedSampler "
                    f"(dataset_len={len(dl.dataset)}, world_size={torch.distributed.get_world_size()}, "
                    f"batch_size={dl.batch_size}, num_workers={dl.num_workers})"
                )
                sampler = DistributedSampler(dl.dataset, shuffle=False)
                new_dl = torch.utils.data.DataLoader(
                    dl.dataset,
                    sampler=sampler,
                    batch_size=dl.batch_size,
                    num_workers=dl.num_workers,
                    collate_fn=dl.collate_fn,
                    pin_memory=dl.pin_memory,
                    drop_last=dl.drop_last,
                    worker_init_fn=dl.worker_init_fn,
                    persistent_workers=dl.persistent_workers,
                )
                wrapped.append(new_dl)
            else:
                sampler_type = type(dl.sampler).__name__ if dl is not None else "N/A"
                print(
                    f"[val_dataloader] rank={self.global_rank}: Val dataloader {i} already has "
                    f"sampler={sampler_type}, skipping wrap"
                )
                wrapped.append(dl)

        if isinstance(self._validation_dl, list):
            self._validation_dl = wrapped
        else:
            self._validation_dl = wrapped[0]

        self._val_dl_wrapped_with_dist_sampler = True
        return self._validation_dl


def _clear_forbidden_logits_keep_bos(logits, codebook_size, forbid_audio_eos=False):
    """Like `clear_forbidden_logits` but AUDIO_BOS stays samplable (phrase onsets)."""
    bos = SpecialAudioToken.get_index(SpecialAudioToken.AUDIO_BOS, codebook_size)
    ids = [i for i in SpecialAudioToken.get_forbidden_tokens(codebook_size, forbid_audio_eos=forbid_audio_eos) if i != bos]
    logits[:, :, ids] = float('-inf')
    return logits


def _keep_last_true(mask: torch.Tensor) -> torch.Tensor:
    """(B, T) bool: only the LAST True of every row stays True (rows without a True stay all False)."""
    positions = torch.arange(mask.size(1), device=mask.device).unsqueeze(0).expand_as(mask)
    last = torch.where(mask, positions, torch.full_like(positions, -1)).max(dim=1).values
    return mask & (positions == last.unsqueeze(1))


def _pool_number_tokens(emb: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """(N, L, E) token embeddings of N numbers, (N,) valid lengths -> (N, E): position-weighted mean (weights 1, 2, 3 ...), so token order matters."""
    positions = torch.arange(emb.size(1), device=emb.device).unsqueeze(0)
    weights = (positions + 1).to(emb.dtype) * (positions < lens.unsqueeze(1)).to(emb.dtype)  # (N, L)
    return (emb * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True)
