"""Original stand-in for the pinned stock runtime used by offline tests."""

from hashlib import sha256
from unittest import mock

from engine_adapters import sugarcube_l10n

ENGLISH_TABLE = '{textSave:"Save"}'
_RUNTIME_HEAD = "var sentinel=1,l10nStrings="
_RUNTIME_TAIL = ',Config=(true),_name=generateName("{{STORY_NAME}}"),_id=function(name){};'
PUBLISHED_RUNTIME = _RUNTIME_HEAD + ENGLISH_TABLE + _RUNTIME_TAIL.replace("{{STORY_NAME}}", "Lantern Workshop")
RUNTIME_TAG = f'<script type="text/javascript" id="script-sugarcube">{PUBLISHED_RUNTIME}</script>'


def fixture_runtime_digests():
    """Substitute just the two vendor digests, exercising real parsing and rendering."""
    return mock.patch.multiple(
        sugarcube_l10n,
        _RUNTIME_SHA256=sha256((_RUNTIME_HEAD + _RUNTIME_TAIL).encode()).hexdigest(),
        _ENGLISH_TABLE_SHA256=sha256(ENGLISH_TABLE.encode()).hexdigest(),
    )
