# ruff: noqa: RUF001
"""Tests for the texts a Denon or Marantz (HEOS) renderer is handed."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from music_assistant.providers.dlna.helpers import heos_safe_text
from music_assistant.providers.dlna.player import DLNAPlayer
from tests.providers.dlna.test_stopped_renderer_start import _media, _player


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mia & Sebastian’s Theme", "Mia & Sebastian's Theme"),
        ("Herman’s Habit", "Herman's Habit"),
        ("“Quoted” – Live…", '"Quoted" - Live...'),
        ("Café Bébé", "Café Bébé"),
        ("東京 Tokyo", " Tokyo"),
        (None, None),
    ],
)
def test_a_heos_renderer_gets_no_character_it_would_mangle(
    text: str | None, expected: str | None
) -> None:
    """No character above U+00FF reaches the renderer, which keeps only its low byte."""
    assert heos_safe_text(text) == expected


async def test_a_heos_renderer_is_handed_the_safe_title() -> None:
    """The metadata a Marantz is handed holds the ASCII apostrophe."""
    player, device = _player("Marantz")
    media = _media()
    media.title = "Herman’s Habit"

    with patch.object(DLNAPlayer, "update_state"):
        await player.play_media(media)

    metadata = device.async_set_transport_uri.call_args.args[2]
    assert "Herman's Habit" in metadata
    assert "&#8217;" not in metadata


async def test_another_renderer_keeps_the_typographic_title() -> None:
    """A renderer that reports its metadata back faithfully keeps the title as it is."""
    player, device = _player("Linkplay Technology Inc.")
    media = _media()
    media.title = "Herman’s Habit"

    with patch.object(DLNAPlayer, "update_state"):
        await player.play_media(media)

    assert "&#8217;" in device.async_set_transport_uri.call_args.args[2]
