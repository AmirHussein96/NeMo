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
"""IPA generation for one text phrase with espeak-ng (through ``phonemizer``), for supervisions that carry no ``ipa`` field.

The convention is the one of the data pipeline that produced the ``ipa`` supervision field: espeak-ng 1.52, stress marks kept, punctuation preserved while phonemizing (clause boundaries) and then
replaced by spaces, language-switch flags such as ``(en)`` kept. Call it PER PHRASE: the data pipeline phonemizes every chunk separately and joins the chunk IPAs without a space, and a whole-sentence
call gives slightly different stress and word junctions.

    from nemo.collections.tts.parts.utils.espeak_ipa import generate_ipa
    generate_ipa("Ahora estamos aquí.", "es")

Voices: ``de`` -> de, ``en`` -> en-us, ``fr`` -> fr-fr, ``es`` -> es (override with the environment variable ``ML_<LANG>_VOICE``). The plain ``en`` and ``fr`` voices do not exist: espeak returns an
EMPTY string without an error, so an empty result for a text that contains letters raises ``IPAError``.

Optional dependencies (nothing is imported when this module is imported): ``phonemizer==3.3.0`` and ``espeakng-loader==0.2.4``. If they are not installed in the active environment, point the environment
variable ``ESPEAK_ENV_DIR`` to a folder that contains them (``pip install --target <dir> phonemizer==3.3.0 espeakng-loader==0.2.4``); it is appended to ``sys.path`` so that already installed packages keep
priority. ``ESPEAK_LIB`` selects the espeak library: ``wheel`` (espeak-ng 1.52 of espeakng-loader, the version the data was built with; the default when espeakng-loader is importable), ``system``
(libespeak-ng of the machine; other espeak versions give measurably different IPA) or ``auto`` (wheel if available, else system).
"""
import os
import re
import sys
from typing import List

__all__ = ["IPAError", "generate_ipa", "generate_ipa_batch", "supported_languages", "voice_for"]

_VOICES = {"de": "de", "en": "en-us", "fr": "fr-fr", "es": "es"}
_PUNCT_RE = re.compile(r"[“”„‟\"'‘’‚«»()\[\],.:;?!¿¡\-–—…/]")
_LANG_FLAG_RE = re.compile(r"\([a-z]{2,3}(?:-[a-z0-9]+)?\)")
_SYSTEM_LIBS = ("/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1", "/usr/lib/libespeak-ng.so.1")
_backends = {}


class IPAError(RuntimeError):
    """espeak is not usable, the language is not supported, or a text with letters came back without IPA."""


def supported_languages() -> List[str]:
    return sorted(_VOICES)


def voice_for(language: str) -> str:
    code = (language or "").lower()[:2]
    if code not in _VOICES:
        raise IPAError(f"unsupported language {language!r}; supported: {supported_languages()}")
    return os.environ.get(f"ML_{code.upper()}_VOICE") or _VOICES[code]


def generate_ipa_batch(texts: List[str], language: str) -> List[str]:
    """IPA of every text, each one phonemized as its own phrase. An empty text gives ''; a text with letters that comes back empty raises IPAError."""
    voice = voice_for(language)
    backend = _get_backend(voice)
    from phonemizer.separator import Separator

    todo = [i for i, text in enumerate(texts) if text and text.strip()]  # phonemizer drops empty texts from its output
    raws = backend.phonemize([texts[i] for i in todo], separator=Separator(phone="", word=" "), strip=True, njobs=1) if todo else []
    out = [""] * len(texts)
    for i, raw in zip(todo, raws):
        ipa = _postprocess(raw) if raw is not None else ""
        if not ipa and any(ch.isalpha() for ch in texts[i]):
            raise IPAError(f"empty IPA for {texts[i]!r} with espeak voice {voice!r}")
        out[i] = ipa
    return out


def generate_ipa(text: str, language: str) -> str:
    return generate_ipa_batch([text], language)[0]


def _postprocess(raw: str) -> str:
    parts = re.split(r"(" + _LANG_FLAG_RE.pattern + r")", raw)
    out = "".join(p if _LANG_FLAG_RE.fullmatch(p) else _PUNCT_RE.sub(" ", p) for p in parts)
    return " ".join(out.split())


def _get_backend(voice: str):
    if voice in _backends:
        return _backends[voice]
    env_dir = os.environ.get("ESPEAK_ENV_DIR")
    if env_dir and env_dir not in sys.path:
        sys.path.append(env_dir)  # appended: packages already installed keep priority
    try:
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
    except ImportError as e:
        raise IPAError(
            f"phonemizer is not importable ({e}). Install `phonemizer==3.3.0 espeakng-loader==0.2.4` or set ESPEAK_ENV_DIR to a folder that contains them "
            "(pip install --target <dir> phonemizer==3.3.0 espeakng-loader==0.2.4)."
        ) from e

    mode = os.environ.get("ESPEAK_LIB", "auto")
    loader = None
    if mode in ("auto", "wheel"):
        try:
            import espeakng_loader as loader
        except ImportError:
            if mode == "wheel":
                raise IPAError("ESPEAK_LIB=wheel but espeakng-loader is not importable")
    if loader is None:  # the espeak library of the machine
        lib = next((p for p in _SYSTEM_LIBS if os.path.exists(p)), None)
        if lib is None:
            raise IPAError("no espeak library: install espeakng-loader or libespeak-ng")
        EspeakWrapper.set_library(lib)
        _backends[voice] = EspeakBackend(voice, with_stress=True, preserve_punctuation=True)
        _report_backend(voice, mode, lib, _backends[voice])
        return _backends[voice]

    # espeak looks for its data in $HOME/espeak-ng-data at initialisation and its path buffer is short: give it a short HOME with a link to the data of the wheel, only while it initialises
    home = f"/tmp/{os.environ.get('USER', 'user')}_espeak_home"
    os.makedirs(home, exist_ok=True)
    link = os.path.join(home, "espeak-ng-data")
    if not os.path.exists(link):
        try:
            os.symlink(loader.get_data_path(), link)
        except FileExistsError:  # several ranks of one node create the link at the same time
            pass
    EspeakWrapper.set_library(loader.get_library_path())
    old_home = os.environ.get("HOME")
    os.environ["HOME"] = home
    try:
        _backends[voice] = EspeakBackend(voice, with_stress=True, preserve_punctuation=True)
        _report_backend(voice, mode, loader.get_library_path(), _backends[voice])  # inside: querying the version initialises espeak again, which needs the short HOME
    finally:
        if old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = old_home
    return _backends[voice]


def _report_backend(voice: str, mode: str, lib: str, backend) -> None:
    """One line per voice and process: which espeak library and version generate the IPA (greppable: `[espeak_ipa]`)."""
    try:
        version = backend.version()
    except Exception:  # the version is only informative
        version = "unknown"
    print(f"[espeak_ipa] voice={voice} ESPEAK_LIB={mode} lib={lib} version={version}", file=sys.stderr, flush=True)
