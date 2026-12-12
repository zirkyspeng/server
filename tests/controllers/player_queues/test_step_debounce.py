"""Tests for when a step within a queue (next, previous) moves the queue to its item."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, Mock, patch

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
