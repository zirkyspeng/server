"""Tests for when a step within a queue (next, previous) moves the queue to its item."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import pytest
from music_assistant_models.player_queue import PlayerQueue

from music_assistant.controllers.player_queues import PlayerQueuesController
from music_assistant.controllers.player_queues.constants import STEP_DEBOUNCE_SECONDS
from music_assistant.controllers.player_queues.state import PlayerQueueData

QUEUE_ID = "q1"
CLOCK = "music_assistant.controllers.player_queues.controller.time.monotonic"


def _controller() -> tuple[Any, PlayerQueue]:
    """Return a queue controller with one queue, and that queue."""
    queue = PlayerQueue(
        queue_id=QUEUE_ID, active=True, display_name="Queue", available=True, items=5
    )
    ctrl: Any = PlayerQueuesController.__new__(PlayerQueuesController)
    ctrl.mass = MagicMock()
    ctrl._queue_data = {QUEUE_ID: PlayerQueueData(queue=queue)}
    ctrl.get_item = Mock(side_effect=lambda _queue_id, index: Mock(queue_item_id=f"item{index}"))
    ctrl.signal_update = Mock()
    return ctrl, queue


def _delays(ctrl: Any) -> list[float]:
    """Return how long each step waits before it moves the queue."""
    return [call.args[0] for call in ctrl.mass.call_later.call_args_list]


def test_a_single_step_moves_the_queue_at_once() -> None:
    """A next or a previous that follows no other step is not held back."""
    ctrl, queue = _controller()

    with patch(CLOCK, return_value=1000.0):
        ctrl._step_to_index(QUEUE_ID, queue, 2, False)

    assert _delays(ctrl) == [0]
    move = ctrl.mass.call_later.call_args
    assert move.args[1:] == (ctrl._move_to_index, QUEUE_ID, 2, False)
    assert move.kwargs == {"task_id": f"queue_play_index_{QUEUE_ID}"}
    # the item shows as current before it plays
    assert queue.current_index == 2
    assert queue.elapsed_time == 0


def test_steps_in_a_row_move_the_queue_once_they_have_ended() -> None:
    """A step that follows another one within the debounce time waits for a further one."""
    ctrl, queue = _controller()

    for index, at in ((1, 1000.0), (2, 1000.4), (3, 1001.2)):
        with patch(CLOCK, return_value=at):
            ctrl._step_to_index(QUEUE_ID, queue, index, False)

    assert _delays(ctrl) == [0, STEP_DEBOUNCE_SECONDS, STEP_DEBOUNCE_SECONDS]
    assert ctrl.mass.call_later.call_args.args[1:] == (ctrl._move_to_index, QUEUE_ID, 3, False)


def test_a_step_after_a_pause_moves_the_queue_at_once_again() -> None:
    """A step that comes later than the debounce time after the one before is a single step."""
    ctrl, queue = _controller()

    for index, at in ((1, 1000.0), (2, 1000.0 + STEP_DEBOUNCE_SECONDS)):
        with patch(CLOCK, return_value=at):
            ctrl._step_to_index(QUEUE_ID, queue, index, False)

    assert _delays(ctrl) == [0, 0]


def test_a_step_in_a_row_stops_the_move_of_the_step_before() -> None:
    """The item of a step that another one follows does not go on to play."""
    ctrl, queue = _controller()

    with patch(CLOCK, return_value=1000.0):
        ctrl._step_to_index(QUEUE_ID, queue, 1, False)
    ctrl.mass.cancel_task.assert_not_called()
    with patch(CLOCK, return_value=1000.5):
        ctrl._step_to_index(QUEUE_ID, queue, 2, False)

    ctrl.mass.cancel_task.assert_called_once_with(f"queue_play_index_{QUEUE_ID}")
    assert ctrl._queue_data[QUEUE_ID].step_timer is ctrl.mass.call_later.return_value


@pytest.mark.parametrize(
    ("cancelled", "due_in", "waits"),
    [(False, 0.5, True), (False, 0.0, False), (True, 0.5, False)],
    ids=["held back", "due", "dropped"],
)
def test_a_step_waits_until_its_debounce_ends_or_is_dropped(
    cancelled: bool, due_in: float, waits: bool
) -> None:
    """A step holds its move back for as long as its debounce runs."""
    ctrl, _queue = _controller()
    assert ctrl._step_waits(QUEUE_ID) is False
    ctrl.mass.loop.time.return_value = 50.0
    timer = Mock()
    timer.cancelled.return_value = cancelled
    timer.when.return_value = 50.0 + due_in
    ctrl._queue_data[QUEUE_ID].step_timer = timer

    assert ctrl._step_waits(QUEUE_ID) is waits


@pytest.mark.parametrize("step_waits", [True, False])
async def test_a_start_that_a_step_replaced_leaves_the_queue_to_that_step(
    step_waits: bool,
) -> None:
    """The queue goes on ignoring its player when a start ends while a step still waits."""
    ctrl, _queue = _controller()
    ctrl._drop_pending_step = Mock()
    ctrl._set_transitioning = Mock()
    ctrl._own_play_action = Mock(side_effect=asyncio.CancelledError)
    ctrl._step_waits = Mock(return_value=step_waits)

    with pytest.raises(asyncio.CancelledError):
        await ctrl._play_index(QUEUE_ID, 1, None, fade_in=False)

    cleared = call(QUEUE_ID, False) in ctrl._set_transitioning.call_args_list
    assert cleared is not step_waits


@pytest.mark.parametrize(
    ("moved_at", "played_at", "plays"),
    [
        (1000.1, 1000.5, True),
        (-1.0, 1000.5, False),
        (1000.1, 1000.0 + STEP_DEBOUNCE_SECONDS, False),
    ],
    ids=["item started", "move replaced", "step long ago"],
)
async def test_a_play_right_after_a_step_that_started_its_item_starts_nothing_more(
    moved_at: float, played_at: float, plays: bool
) -> None:
    """The step has started the item the play asks for: a second start would play it over."""
    ctrl, _queue = _controller()
    ctrl._queue_data[QUEUE_ID].last_step_at = 1000.0
    ctrl._queue_data[QUEUE_ID].step_moved_at = moved_at
    ctrl.resume = AsyncMock()

    with patch(CLOCK, return_value=played_at):
        assert ctrl._step_plays(QUEUE_ID) is plays
        await inspect.unwrap(PlayerQueuesController._handle_play)(ctrl, QUEUE_ID)

    assert ctrl.resume.await_count == (0 if plays else 1)


async def test_the_move_of_a_step_notes_when_it_started_its_item() -> None:
    """A move that is replaced before it started its item notes nothing."""
    ctrl, _queue = _controller()
    ctrl.mass.players.get_player = Mock(return_value=None)
    ctrl.play_index = AsyncMock()

    with patch(CLOCK, return_value=1000.2):
        await ctrl._move_to_index(QUEUE_ID, 2, False)
    assert ctrl._queue_data[QUEUE_ID].step_moved_at == 1000.2

    ctrl.play_index = AsyncMock(side_effect=asyncio.CancelledError)
    with patch(CLOCK, return_value=1005.0), pytest.raises(asyncio.CancelledError):
        await ctrl._move_to_index(QUEUE_ID, 3, False)
    assert ctrl._queue_data[QUEUE_ID].step_moved_at == 1000.2
