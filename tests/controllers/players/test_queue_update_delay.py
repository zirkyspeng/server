"""Tests for how soon the queue of a player follows a change of the state of that player."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from music_assistant_models.enums import PlaybackState

from music_assistant.controllers.players.state_updates import (
    QUEUE_UPDATE_DEBOUNCE,
    StateUpdatesMixin,
)

PLAYER_ID = "player1"


@pytest.mark.parametrize(
    ("state", "starts_next_item_at_once", "delay"),
    [
        (PlaybackState.IDLE, True, 0),
        (PlaybackState.IDLE, False, QUEUE_UPDATE_DEBOUNCE),
        (PlaybackState.PLAYING, True, QUEUE_UPDATE_DEBOUNCE),
    ],
    ids=["stopped at the end of an item", "stopped", "plays"],
)
def test_the_queue_follows_a_player_that_waits_for_its_next_item_at_once(
    state: PlaybackState, starts_next_item_at_once: bool, delay: float
) -> None:
    """Every other update of a player reaches its queue after the wait for a burst of them."""
    player = MagicMock(player_id=PLAYER_ID, playback_state=state)
    ctrl = MagicMock()
    ctrl.mass.closing = False
    ctrl._players = {PLAYER_ID: player}
    ctrl.mass.player_queues.starts_next_item_at_once.return_value = starts_next_item_at_once
    changed_values = {"playback_state": (PlaybackState.PLAYING, state)}

    StateUpdatesMixin.signal_player_state_update(ctrl, player, changed_values)

    queue_update = ctrl.mass.call_later.call_args_list[0]
    assert queue_update.args == (
        delay,
        ctrl.mass.player_queues.on_player_update,
        player,
        changed_values,
    )
    assert queue_update.kwargs == {"task_id": f"queue_on_player_update_{PLAYER_ID}"}
