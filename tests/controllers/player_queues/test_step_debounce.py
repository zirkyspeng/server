"""Tests for when a step within a queue (next, previous) moves the queue to its item."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock, Mock, call, patch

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
