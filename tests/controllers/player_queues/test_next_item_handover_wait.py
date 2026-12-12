"""Tests for holding the next track back from a player that does not wait for its audio."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, Mock

from music_assistant_models.enums import MediaType
from music_assistant_models.media_items import ItemMapping, ProviderMapping, Track
from music_assistant_models.player_queue import PlayerQueue
from music_assistant_models.queue_item import QueueItem
from music_assistant_models.unique_list import UniqueList

from music_assistant.controllers.player_queues import PlayerQueuesController
from music_assistant.controllers.player_queues.state import PlayerQueueData


def _track(item_id: str) -> Track:
    """Build a playable Track on the 'test' provider."""
    return Track(
        item_id=item_id,
        provider="test",
        name=f"Track {item_id}",
        duration=60,
        artists=UniqueList(
            [ItemMapping(item_id="a", provider="test", name="A", media_type=MediaType.ARTIST)]
        ),
        provider_mappings={
            ProviderMapping(item_id=item_id, provider_domain="test", provider_instance="test")
        },
    )


def _controller(*, requires_ready_next_file: bool, holder: object | None) -> Any:
    """
    Build a controller that plays the first of two tracks.

    :param requires_ready_next_file: Whether the player gives up on a next file without audio.
    :param holder: The provider whose only stream slot the playing track holds, if any.
    """
    ctrl = PlayerQueuesController.__new__(PlayerQueuesController)
    ctrl.logger = Mock()
    ctrl.mass = MagicMock()
    ctrl.get_playback_protocol = Mock(  # type: ignore[method-assign]
        return_value=Mock(requires_ready_next_file=requires_ready_next_file)
    )
    ctrl._single_source_slot_holder = Mock(return_value=holder)  # type: ignore[method-assign]
    ctrl.update_next_item_on_player = Mock()  # type: ignore[method-assign]
    ctrl.prepare_next_audio_buffer = Mock()  # type: ignore[method-assign]
    queue = PlayerQueue(queue_id="q1", active=True, display_name="Q1", available=True, items=2)
    queue_data = PlayerQueueData(queue=queue)
    queue_data.items = [QueueItem.from_media_item("q1", _track(item_id)) for item_id in ("a", "b")]
    ctrl._queue_data = {"q1": queue_data}
    return ctrl


def _items(ctrl: Any) -> tuple[QueueItem, QueueItem]:
    """Return the playing item and the one that follows it."""
    current, upcoming = ctrl._queue_data["q1"].items
    return current, upcoming


def test_the_next_track_is_held_back_while_the_playing_one_holds_the_only_slot() -> None:
    """A player that does not wait for audio is not handed a track whose source cannot start."""
    provider = Mock()
    ctrl = _controller(requires_ready_next_file=True, holder=provider)

    assert ctrl._next_item_source_holder("q1", *_items(ctrl)) is provider


def test_a_player_that_waits_is_handed_its_next_track_right_away() -> None:
    """A player that waits for the audio of its next track gets that track as before."""
    ctrl = _controller(requires_ready_next_file=False, holder=Mock())

    assert ctrl._next_item_source_holder("q1", *_items(ctrl)) is None
    ctrl._single_source_slot_holder.assert_not_called()


def test_a_next_track_with_a_free_source_is_not_held_back() -> None:
    """A next track whose source can start is handed over right away."""
    ctrl = _controller(requires_ready_next_file=True, holder=None)

    assert ctrl._next_item_source_holder("q1", *_items(ctrl)) is None


def test_a_next_track_whose_audio_is_there_is_not_held_back() -> None:
    """A next track that needs no new source is handed over right away."""
    ctrl = _controller(requires_ready_next_file=True, holder=Mock())
    current, upcoming = _items(ctrl)
    upcoming.streamdetails = Mock(buffer=Mock(is_valid=Mock(return_value=True)))

    assert ctrl._next_item_source_holder("q1", current, upcoming) is None


def test_a_repeat_of_the_playing_track_is_not_held_back() -> None:
    """A track that follows itself plays from the source it already has."""
    ctrl = _controller(requires_ready_next_file=True, holder=Mock())
    current, _ = _items(ctrl)

    assert ctrl._next_item_source_holder("q1", current, current) is None


def test_the_next_track_is_handed_over_once_the_playing_one_is_fully_buffered() -> None:
    """The end of a realtime source hands the player the track that was held back."""
    ctrl = _controller(requires_ready_next_file=True, holder=None)
    current, _ = _items(ctrl)
    current.streamdetails = Mock(is_realtime=True, media_type=MediaType.TRACK)
    ctrl._queue_data["q1"].last_served_item_id = current.queue_item_id

    ctrl.track_fully_buffered("q1", current.queue_item_id)

    ctrl.prepare_next_audio_buffer.assert_called_once_with("q1", current.queue_item_id)
    ctrl.update_next_item_on_player.assert_called_once_with("q1")
