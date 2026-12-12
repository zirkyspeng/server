"""Tests for the stop a player gets before a new start of its queue ends the stream it plays."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from music_assistant_models.enums import PlaybackState
from music_assistant_models.errors import PlayerCommandFailed
from music_assistant_models.player_queue import PlayerQueue

from music_assistant.controllers.player_queues import PlayerQueuesController
from music_assistant.controllers.player_queues.state import PlayerQueueData

QUEUE_ID = "q1"


def _controller(
    asks_for_a_stop: bool = True,
    session_id: str | None = "s1",
    playback_state: PlaybackState = PlaybackState.PLAYING,
) -> tuple[Any, PlayerQueueData, MagicMock]:
    """
    Return a queue controller with one queue, the record of that queue and its player's protocol.

    :param asks_for_a_stop: Whether the protocol asks for a stop before a new start.
    :param session_id: The playback session the queue is in, None without one.
    :param playback_state: What the player does.
    """
    queue = PlayerQueue(
        queue_id=QUEUE_ID, active=True, display_name="Queue", available=True, items=5
    )
    queue_data = PlayerQueueData(queue=queue)
    queue_data.session_id = session_id
    protocol = MagicMock()
    protocol.stops_before_new_start = asks_for_a_stop
    protocol.playback_state = playback_state
    protocol.stop = AsyncMock()
    ctrl: Any = PlayerQueuesController.__new__(PlayerQueuesController)
    ctrl.mass = MagicMock()
    ctrl.logger = MagicMock()
    ctrl._queue_data = {QUEUE_ID: queue_data}
    ctrl.get_playback_protocol = Mock(return_value=protocol)
    return ctrl, queue_data, protocol


@pytest.mark.parametrize(
    ("asks_for_a_stop", "session_id", "playback_state", "stopped"),
    [
        (True, "s1", PlaybackState.PLAYING, True),
        (True, "s1", PlaybackState.PAUSED, True),
        (False, "s1", PlaybackState.PLAYING, False),
        (True, None, PlaybackState.PLAYING, False),
        (True, "s1", PlaybackState.IDLE, False),
    ],
    ids=["playing", "paused", "another player", "plays no queue", "stopped already"],
)
async def test_only_a_player_that_asks_for_it_and_plays_its_queue_is_stopped(
    asks_for_a_stop: bool, session_id: str | None, playback_state: PlaybackState, stopped: bool
) -> None:
    """A new start stops the player that would report the cut of what it fetches as an error."""
    ctrl, queue_data, protocol = _controller(asks_for_a_stop, session_id, playback_state)

    await ctrl._stop_before_new_start(QUEUE_ID, queue_data)

    assert protocol.stop.await_count == (1 if stopped else 0)


async def test_a_queue_without_a_known_player_starts_without_a_stop() -> None:
    """A queue whose playing protocol is unknown has nothing to stop first."""
    ctrl, queue_data, _protocol = _controller()
    ctrl.get_playback_protocol = Mock(return_value=None)

    await ctrl._stop_before_new_start(QUEUE_ID, queue_data)


async def test_a_stop_that_fails_does_not_end_the_new_start() -> None:
    """The start goes on when its player refused the stop before it."""
    ctrl, queue_data, protocol = _controller()
    protocol.stop.side_effect = PlayerCommandFailed("no answer")

    await ctrl._stop_before_new_start(QUEUE_ID, queue_data)

    protocol.stop.assert_awaited_once()


async def test_a_new_start_stops_its_player_before_it_ends_the_session_that_plays() -> None:
    """The stream a player still fetches is cut by the new session, so the stop comes first."""
    ctrl, _queue_data, _protocol = _controller()
    order: list[str] = []
    ctrl._drop_pending_step = Mock()
    ctrl._set_transitioning = Mock()
    ctrl._own_play_action = MagicMock()
    ctrl._reset_load_state = Mock()
    ctrl._step_waits = Mock(return_value=False)

    def _open_session(*_args: Any) -> str:
        """Note that the session before this one ends here."""
        order.append("session")
        return "s2"

    ctrl._stop_before_new_start = AsyncMock(side_effect=lambda *_args: order.append("stop"))
    ctrl._open_session = _open_session
    ctrl._get_resume_position = AsyncMock(side_effect=RuntimeError("far enough"))
    ctrl.get_item = Mock(return_value=Mock(queue_item_id="item1"))

    with pytest.raises(RuntimeError, match="far enough"):
        await ctrl._play_index(QUEUE_ID, 1, None, fade_in=False)

    assert order == ["stop", "session"]
