"""Tests for how a Denon or Marantz renderer that plays track by track gets its next track soon."""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from async_upnp_client.profiles.dlna import TransportState
from music_assistant_models.enums import PlaybackState

from music_assistant.constants import PlaybackMethod
from music_assistant.models.player import PlayerMedia
from music_assistant.providers.dlna.constants import (
    TRACK_END_READ_INTERVAL,
    TRACK_END_READ_LEAD,
)
from music_assistant.providers.dlna.player import DLNAPlayer
from tests.common import MockProvider

STREAM_URL = "http://192.168.1.2:8097/single/session1/queue1/q2/renderer.flac"
DURATION = 200
WATCH = "dlna_track_end_renderer"
SLEEP = "music_assistant.providers.dlna.player.asyncio.sleep"


def _player(manufacturer: str = "Marantz") -> tuple[Any, MagicMock]:
    """
    Return a renderer and its mocked device.

    :param manufacturer: The manufacturer the device reports.
    """
    provider = MockProvider("dlna", instance_id="dlna_test")
    provider.mass.streams.resolve_stream_url = AsyncMock(return_value=STREAM_URL)
    provider.mass.streams.stream_url_serves_as_file = MagicMock(return_value=True)
    device = MagicMock()
    device.manufacturer = manufacturer
    device.profile_device.available = True
    device.has_play_media = True
    device.has_next_transport_uri = True
    device.can_stop = True
    device.transport_state = TransportState.STOPPED
    for command in (
        "async_set_transport_uri",
        "async_set_next_transport_uri",
        "async_wait_for_can_play",
        "async_play",
        "async_stop",
        "_async_poll_state_variables",
    ):
        setattr(device, command, AsyncMock())
    player: Any = DLNAPlayer(
        provider,  # type: ignore[arg-type]
        "renderer",
        "http://192.168.1.50:8080/description.xml",
        device,
    )
    player._attr_available = True
    player.set_static_attributes()
    return player, device


def _media() -> PlayerMedia:
    """Return a track of a queue."""
    return PlayerMedia(
        uri="library://track/1", title="Buena", duration=DURATION, queue_item_id="q2"
    )


def _watches(player: Any) -> list[Any]:
    """Return the watches of the end of a track that were started, closing their coroutines."""
    started = [
        started
        for started in player.mass.create_task.call_args_list
        if started.kwargs.get("task_id") == WATCH
    ]
    for watch in started:
        watch.args[0].close()
    return started


def _playing(player: Any, position: float) -> None:
    """Let the renderer play its track at a position."""
    player.set_current_media(uri=STREAM_URL, clear_all=True)
    player._attr_playback_state = PlaybackState.PLAYING
    player._attr_elapsed_time = position
    player._attr_elapsed_time_last_updated = time.time()
    player.update_state = MagicMock()
    player._update_player = AsyncMock()


async def test_a_heos_renderer_is_watched_at_the_end_of_a_track_it_plays_track_by_track() -> None:
    """Its next track is started by the queue, which its late event of the stop holds up."""
    player, _device = _player()
    assert player.playback_method is PlaybackMethod.TRACK_BY_TRACK

    with patch.object(DLNAPlayer, "update_state"):
        await player.play_media(_media())

    assert len(_watches(player)) == 1


@pytest.mark.parametrize(
    ("manufacturer", "picked"),
    [("Linkplay Technology Inc.", None), ("Marantz", PlaybackMethod.PLAYER_QUEUE)],
    ids=["other renderer", "player queue"],
)
async def test_a_renderer_that_moves_on_by_itself_is_not_watched(
    manufacturer: str, picked: PlaybackMethod | None
) -> None:
    """Only a renderer that waits for the queue at the end of its track is read more often."""
    player, _device = _player(manufacturer)
    method = picked or player.playback_method
    assert method is PlaybackMethod.PLAYER_QUEUE

    with (
        patch.object(DLNAPlayer, "playback_method", method),
        patch.object(DLNAPlayer, "update_state"),
    ):
        await player.play_media(_media())

    assert _watches(player) == []


async def test_the_stop_at_the_end_of_a_track_is_reported_as_soon_as_it_is_read() -> None:
    """Close to the end of the track the state is read in a quick succession."""
    player, device = _player()
    _playing(player, DURATION - 1)
    states = iter([TransportState.PLAYING, TransportState.PLAYING, TransportState.STOPPED])

    async def _read(*_args: Any, **_kwargs: Any) -> None:
        device.transport_state = next(states)

    device._async_poll_state_variables.side_effect = _read

    with patch(SLEEP, AsyncMock()) as sleep:
        await player._watch_track_end(STREAM_URL, DURATION)

    assert device._async_poll_state_variables.await_count == 3
    assert [waited.args[0] for waited in sleep.await_args_list] == [TRACK_END_READ_INTERVAL] * 2
    player._update_player.assert_awaited_once_with()


async def test_the_state_is_not_read_while_the_end_of_the_track_is_far() -> None:
    """Until shortly before the end the renderer is left alone."""
    player, device = _player()
    _playing(player, 10)

    async def _another_track(_seconds: float) -> None:
        player.set_current_media(uri="http://192.168.1.2:8097/other.flac", clear_all=True)

    with patch(SLEEP, AsyncMock(side_effect=_another_track)) as sleep:
        await player._watch_track_end(STREAM_URL, DURATION)

    sleep.assert_awaited_once_with(2)
    assert TRACK_END_READ_LEAD < DURATION - 10
    device._async_poll_state_variables.assert_not_awaited()
    player._update_player.assert_not_awaited()


@pytest.mark.parametrize("state", [PlaybackState.IDLE, PlaybackState.PAUSED])
async def test_a_renderer_that_does_not_play_is_not_read(state: PlaybackState) -> None:
    """A stop ends the watch, a pause holds it."""
    player, device = _player()
    _playing(player, DURATION - 1)
    player._attr_playback_state = state

    async def _stopped(_seconds: float) -> None:
        player._attr_playback_state = PlaybackState.IDLE

    with patch(SLEEP, AsyncMock(side_effect=_stopped)) as sleep:
        await player._watch_track_end(STREAM_URL, DURATION)

    assert sleep.await_count == (1 if state == PlaybackState.PAUSED else 0)
    device._async_poll_state_variables.assert_not_awaited()


@pytest.mark.parametrize(
    ("manufacturer", "transport_state", "stops"),
    [
        ("Marantz", TransportState.STOPPED, False),
        ("Marantz", TransportState.NO_MEDIA_PRESENT, False),
        ("Marantz", TransportState.PLAYING, True),
        ("Linkplay Technology Inc.", TransportState.STOPPED, True),
    ],
)
async def test_a_stopped_heos_renderer_gets_its_track_without_a_stop_first(
    manufacturer: str, transport_state: TransportState, stops: bool
) -> None:
    """A renderer that stopped at the end of its track has nothing to clear."""
    player, device = _player(manufacturer)
    device.transport_state = transport_state

    with patch.object(DLNAPlayer, "update_state"):
        await player.play_media(_media())
    _watches(player)

    assert device.async_stop.await_count == (1 if stops else 0)
    device.async_play.assert_awaited_once()


async def test_a_next_track_is_only_taken_back_from_a_renderer_that_may_hold_one() -> None:
    """A renderer that was handed no next track since the last one was taken back holds none."""
    player, device = _player()

    with patch.object(DLNAPlayer, "update_state"):
        await player.play_media(_media())
        await player.play_media(_media())
        assert device.async_set_next_transport_uri.await_count == 1
        await player.enqueue_next_media(_media())
        await player.play_media(_media())
    _watches(player)

    # taken back at the first play, handed over, and taken back again
    assert [sent.args[0] for sent in device.async_set_next_transport_uri.await_args_list] == [
        "",
        STREAM_URL,
        "",
    ]
