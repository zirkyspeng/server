"""Tests for the position a Denon or Marantz renderer reports right after it stopped."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from async_upnp_client.exceptions import UpnpCommunicationError
from music_assistant_models.enums import PlaybackState

from music_assistant.models.player import PlayerMedia
from music_assistant.providers.dlna.player import DLNAPlayer
from tests.providers.dlna.test_stopped_renderer_start import STREAM_URL, _media, _player


def _position_info(rel_time: str, duration: str, uri: str = STREAM_URL) -> MagicMock:
    """Return a GetPositionInfo action that answers with the given position."""
    action = MagicMock()
    action.async_call = AsyncMock(
        return_value={"RelTime": rel_time, "TrackDuration": duration, "TrackURI": uri}
    )
    return action


async def test_a_renderer_that_stopped_reports_where_it_stood() -> None:
    """The position and the length the renderer reports after its stop are kept."""
    player, device = _player()
    device._action = MagicMock(return_value=_position_info("00:01:51", "00:01:51"))

    await player._read_stopped_position(STREAM_URL)

    assert player.stopped_position == (111.0, 111.0)


async def test_a_position_of_another_track_is_not_kept() -> None:
    """A renderer that reports another track says nothing of the one it stopped on."""
    player, device = _player()
    device._action = MagicMock(
        return_value=_position_info("00:01:51", "00:01:51", uri="http://elsewhere/x.flac")
    )

    await player._read_stopped_position(STREAM_URL)

    assert player.stopped_position is None


async def test_a_renderer_that_does_not_answer_reports_no_position() -> None:
    """An error leaves the position unknown."""
    player, device = _player()
    action = MagicMock()
    action.async_call = AsyncMock(side_effect=UpnpCommunicationError("gone"))
    device._action = MagicMock(return_value=action)

    await player._read_stopped_position(STREAM_URL)

    assert player.stopped_position is None


async def test_the_stop_reads_the_position_before_it_is_reported() -> None:
    """Going idle from playing reads the position; playing again forgets it."""
    player, device = _player()
    device._action = MagicMock(return_value=_position_info("00:01:37", "00:01:38"))
    player._attr_playback_state = PlaybackState.PLAYING
    player._attr_current_media = PlayerMedia(uri=STREAM_URL)
    seen: list[Any] = []

    async def _goes_idle() -> None:
        player._attr_playback_state = PlaybackState.IDLE

    with (
        patch.object(DLNAPlayer, "set_dynamic_attributes", side_effect=_goes_idle),
        patch.object(
            DLNAPlayer, "update_state", side_effect=lambda: seen.append(player.stopped_position)
        ),
    ):
        await player._update_player()

    assert seen == [(97.0, 98.0)]

    async def _plays() -> None:
        player._attr_playback_state = PlaybackState.PLAYING

    with (
        patch.object(DLNAPlayer, "set_dynamic_attributes", side_effect=_plays),
        patch.object(DLNAPlayer, "update_state"),
    ):
        await player._update_player()

    assert player.stopped_position is None


async def test_a_new_start_forgets_the_position_of_the_last_stop() -> None:
    """The position of the last stop belongs to the track before."""
    player, _device = _player()
    player._attr_stopped_position = (111.0, 111.0)

    with patch.object(DLNAPlayer, "update_state"):
        await player.play_media(_media())

    assert player.stopped_position is None
