"""Tests for what a DLNA player tells about the streams it fetches."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from music_assistant.constants import PlaybackQuality
from music_assistant.providers.dlna.player import DLNAPlayer


def test_a_renderer_fetches_files() -> None:
    """A renderer is built around files, so it gets a track as a file where that is possible."""
    player = DLNAPlayer.__new__(DLNAPlayer)

    assert player.fetches_files is True


def test_a_renderer_needs_no_content_length() -> None:
    """A stream that is not a file reaches a renderer without a made-up length."""
    player = DLNAPlayer.__new__(DLNAPlayer)

    assert player.requires_content_length is False


def test_a_renderer_defaults_to_lossless_uncompressed() -> None:
    """A renderer the user picked no playback quality for is streamed lossless, uncompressed."""
    player = DLNAPlayer.__new__(DLNAPlayer)
    player.device = MagicMock(manufacturer="Linkplay Technology Inc.")

    assert player.default_playback_quality is PlaybackQuality.LOSSLESS_UNCOMPRESSED


@pytest.mark.parametrize(
    ("manufacturer", "expected"),
    [("Marantz", True), ("Denon", True), ("Linkplay Technology Inc.", False), (None, False)],
)
def test_a_heos_renderer_gets_flac_as_a_file(manufacturer: str | None, expected: bool) -> None:
    """A Denon or Marantz renderer shows the length of a track only for a FLAC file."""
    player = DLNAPlayer.__new__(DLNAPlayer)
    player.device = MagicMock(manufacturer=manufacturer)

    assert player.fetches_flac_files is expected


def test_a_heos_renderer_defaults_to_flac() -> None:
    """A renderer that gets FLAC as a file is streamed in it unless the user picked otherwise."""
    player = DLNAPlayer.__new__(DLNAPlayer)
    player.device = MagicMock(manufacturer="Marantz")

    assert player.default_playback_quality is PlaybackQuality.LOSSLESS_COMPRESSED


@pytest.mark.parametrize(
    ("manufacturer", "expected"),
    [("Marantz", True), ("Denon", True), ("Linkplay Technology Inc.", False), (None, False)],
)
def test_a_heos_renderer_needs_complete_files(manufacturer: str | None, expected: bool) -> None:
    """A Denon or Marantz renderer stops with an error on a file that ends early."""
    player = DLNAPlayer.__new__(DLNAPlayer)
    player.device = MagicMock(manufacturer=manufacturer)

    assert player.requires_complete_files is expected


def test_a_renderer_without_a_device_needs_no_complete_files() -> None:
    """A renderer that is not connected is asked for nothing special."""
    player = DLNAPlayer.__new__(DLNAPlayer)
    player.device = None

    assert player.requires_complete_files is False


@pytest.mark.parametrize(
    ("manufacturer", "expected"),
    [("Marantz", True), ("Denon", True), ("Linkplay Technology Inc.", False), (None, False)],
)
def test_a_heos_renderer_needs_a_ready_next_file(manufacturer: str | None, expected: bool) -> None:
    """A Denon or Marantz renderer gives up on a next track that stays without audio."""
    player = DLNAPlayer.__new__(DLNAPlayer)
    player.device = MagicMock(manufacturer=manufacturer)

    assert player.requires_ready_next_file is expected
