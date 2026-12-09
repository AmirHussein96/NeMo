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
import os
import re
import shutil

import pytest

from nemo.collections.tts.parts.utils import espeak_ipa
from nemo.collections.tts.parts.utils.espeak_ipa import IPAError, generate_ipa, generate_ipa_batch, supported_languages, voice_for

TEXTS = {
    "de": "Das ist ein kurzer Test, nicht wahr?",
    "en": "This is a short test, isn't it?",
    "fr": "Ceci est un court test, n'est-ce pas ?",
    "es": "Esto es una prueba corta, ¿verdad?",
}


@pytest.fixture(scope="module")
def espeak():
    try:
        generate_ipa("a", "en")
    except IPAError as e:
        pytest.skip(f"espeak / phonemizer not available: {e}")


@pytest.mark.unit
def test_voices_are_the_ones_of_the_data_pipeline():
    assert {lang: voice_for(lang) for lang in supported_languages()} == {"de": "de", "en": "en-us", "es": "es", "fr": "fr-fr"}


@pytest.mark.unit
def test_unsupported_language_raises():
    with pytest.raises(IPAError, match="unsupported language"):
        generate_ipa("hello", "xx")


@pytest.mark.unit
@pytest.mark.usefixtures("espeak")
@pytest.mark.parametrize("language", sorted(TEXTS))
def test_ipa_is_nonempty_without_punctuation_or_digits(language):
    ipa = generate_ipa(TEXTS[language], language)
    assert ipa
    assert not re.search(r"[,.;:?!¿¡\"«»]", ipa)  # punctuation is replaced by spaces
    assert "  " not in ipa and ipa == ipa.strip()
    assert not re.search(r"[0-9]", ipa)  # digits are layout symbols (2 = phrase start, 3 = fill) of the phoneme channel


@pytest.mark.unit
@pytest.mark.usefixtures("espeak")
def test_empty_texts_give_empty_ipa_and_keep_their_position():
    assert generate_ipa("", "de") == ""
    assert generate_ipa("   ", "de") == ""
    out = generate_ipa_batch(["Guten Tag.", "", "Danke."], "de")
    assert out[0] and out[1] == "" and out[2]


@pytest.mark.unit
@pytest.mark.usefixtures("espeak")
def test_every_phrase_is_phonemized_on_its_own():
    phrases = ["Guten Morgen.", "Wie geht es dir?"]
    assert generate_ipa_batch(phrases, "de") == [generate_ipa(p, "de") for p in phrases]


@pytest.mark.unit
@pytest.mark.usefixtures("espeak")
def test_espeak_data_link_created_by_another_rank_is_tolerated(monkeypatch):
    """All ranks of a node build the espeak backend at the same time: the one that loses the race finds the link of the
    espeak data already there (os.symlink raises FileExistsError), which must not crash the rank."""
    import espeakng_loader

    user = f"espeak_race_test_{os.getpid()}"
    home = f"/tmp/{user}_espeak_home"
    link = os.path.join(home, "espeak-ng-data")
    monkeypatch.setenv("USER", user)
    monkeypatch.setattr(espeak_ipa, "_backends", {})
    os.makedirs(home, exist_ok=True)
    try:
        os.symlink(espeakng_loader.get_data_path(), link)  # "the other rank" already created it
        real_exists = os.path.exists
        # this rank checked just before the other one created the link: the existence check says it is not there yet
        monkeypatch.setattr(os.path, "exists", lambda path: False if path == link else real_exists(path))
        assert espeak_ipa._get_backend("de") is not None
    finally:
        shutil.rmtree(home, ignore_errors=True)

