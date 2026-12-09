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
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo.collections.tts.models.easy_magpietts_align_aware import _global_language_means


@pytest.mark.unit
def test_local_mean_without_distributed():
    out = _global_language_means({"de": [1.0, 3.0], "en": [2.0]}, "cpu")
    assert list(out) == ["de", "en"]
    assert out["de"].item() == pytest.approx(2.0)
    assert out["en"].item() == pytest.approx(2.0)


def _worker(rank, world, port, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    # rank 0 saw only de, rank 1 only fr: before the fix the ranks logged different keys and deadlocked
    local = {"de": [1.0, 2.0]} if rank == 0 else {"fr": [4.0]}
    out = _global_language_means(local, "cpu")
    q.put((rank, {k: v.item() for k, v in out.items()}))
    dist.destroy_process_group()


@pytest.mark.unit
def test_ranks_with_different_languages_get_identical_keys():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    res = dict(q.get(timeout=120) for _ in range(2))
    for p in procs:
        p.join(timeout=60)
    assert list(res[0]) == list(res[1]) == ["de", "fr"]
    assert res[0] == res[1]
    assert res[0]["de"] == pytest.approx(1.5)
    assert res[0]["fr"] == pytest.approx(4.0)


@pytest.mark.unit
def test_validation_epoch_end_uses_the_synchronised_language_means():
    import inspect

    from nemo.collections.tts.models import easy_magpietts_align_aware as mod

    source = inspect.getsource(mod.EasyMagpieTTSAlignAwareModel)
    # a single hook (a second definition would silently override it) that logs the language metrics through the helper
    assert source.count("def on_validation_epoch_end") == 1
    assert "_global_language_means(" in source
    assert 'f"val/cer_lang_{lang}"' not in source
