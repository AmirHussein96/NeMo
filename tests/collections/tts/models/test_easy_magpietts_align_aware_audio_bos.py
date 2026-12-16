import pytest
import torch

from nemo.collections.tts.models.easy_magpietts_align_aware import _clear_forbidden_logits_keep_bos, _keep_last_true
from nemo.collections.tts.modules.magpietts_modules import SpecialAudioToken, clear_forbidden_logits


@pytest.mark.unit
def test_keep_bos_only_difference():
    cb = 100
    a = clear_forbidden_logits(torch.zeros(2, 3, cb + 8), cb)
    b = _clear_forbidden_logits_keep_bos(torch.zeros(2, 3, cb + 8), cb)
    bos = SpecialAudioToken.get_index(SpecialAudioToken.AUDIO_BOS, cb)
    assert torch.isinf(a[:, :, bos]).all() and torch.isfinite(b[:, :, bos]).all()
    mask = torch.ones(cb + 8, dtype=torch.bool)
    mask[bos] = False
    assert torch.equal(a[:, :, mask], b[:, :, mask])


@pytest.mark.unit
def test_keep_last_true_keeps_only_the_final_marker_per_row():
    mask = torch.tensor([[0, 1, 0, 1, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    assert _keep_last_true(mask).int().tolist() == [[0, 0, 0, 1, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
