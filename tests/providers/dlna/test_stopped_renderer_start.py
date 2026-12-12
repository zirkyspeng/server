"""Tests for how a Denon or Marantz renderer that has stopped is handed its next track."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from async_upnp_client.profiles.dlna import TransportState

from music_assistant.models.player import PlayerMedia
from music_assistant.providers.dlna.constants import STOP_ANSWER_HOLDS_SECONDS
from music_assistant.providers.dlna.player import DLNAPlayer
from tests.common import MockProvider

STREAM_URL = "http://192.168.1.2:8097/single/session1/queue1/q2/renderer.flac"
DURATION = 200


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

    assert device.async_stop.await_count == (1 if stops else 0)
    device.async_play.assert_awaited_once()


@pytest.mark.parametrize(
    ("manufacturer", "seconds_since_stop", "stops_again"),
    [
        ("Marantz", 0.1, False),
        ("Marantz", STOP_ANSWER_HOLDS_SECONDS + 1, True),
        ("Linkplay Technology Inc.", 0.1, True),
    ],
)
async def test_a_heos_renderer_that_just_answered_a_stop_gets_its_track_without_another(
    manufacturer: str, seconds_since_stop: float, stops_again: bool
) -> None:
    """The event with the new state of a renderer that was just stopped can still be on its way."""
    player, device = _player(manufacturer)
    device.transport_state = TransportState.PLAYING
    clock = 1000.0

    with (
        patch.object(DLNAPlayer, "update_state"),
        patch("music_assistant.providers.dlna.player.time.time", lambda: clock),
    ):
        await player.stop()
        clock += seconds_since_stop
        await player.play_media(_media())

    assert device.async_stop.await_count == (2 if stops_again else 1)
    device.async_play.assert_awaited_once()


async def test_a_stop_before_a_play_says_nothing_about_a_renderer_that_plays_again() -> None:
    """A renderer that was told to play after its stop is cleared again before its next track."""
    player, device = _player()
    device.transport_state = TransportState.PLAYING

    with patch.object(DLNAPlayer, "update_state"):
        await player.stop()
        await player.play()
        await player.play_media(_media())

    assert device.async_stop.await_count == 2


@pytest.mark.parametrize(
    ("manufacturer", "asks_for_a_stop"),
    [("Marantz", True), ("Denon", True), ("Linkplay Technology Inc.", False)],
)
def test_only_a_heos_renderer_is_stopped_before_a_new_start(
    manufacturer: str, asks_for_a_stop: bool
) -> None:
    """A Denon or Marantz renderer reports the cut of the file it still fetches as an error."""
    player, _ = _player(manufacturer)

    assert player.stops_before_new_start is asks_for_a_stop


async def test_a_next_track_is_only_taken_back_from_a_renderer_that_may_hold_one() -> None:
    """A renderer that was handed no next track since the last one was taken back holds none."""
    player, device = _player()

    with patch.object(DLNAPlayer, "update_state"):
        await player.play_media(_media())
        await player.play_media(_media())
        assert device.async_set_next_transport_uri.await_count == 1
        await player.enqueue_next_media(_media())
        await player.play_media(_media())

    # taken back at the first play, handed over, and taken back again
    assert [sent.args[0] for sent in device.async_set_next_transport_uri.await_args_list] == [
        "",
        STREAM_URL,
        "",
    ]
