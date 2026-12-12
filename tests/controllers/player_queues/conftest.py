"""Fixtures for the tests of the queue controller."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from music_assistant.controllers.player_queues import PlayerQueuesController

if TYPE_CHECKING:
    from collections.abc import Iterator

# the tests of the stop itself
STOP_BEFORE_NEW_START_TESTS = "test_stop_before_new_start"


@pytest.fixture(autouse=True)
def _no_stop_before_new_start(request: pytest.FixtureRequest) -> Iterator[None]:
    """
    Start every queue without the stop a player can ask for before it.

    The queue controllers of these tests have a mocked server, whose player is a mock that
    would ask for that stop and has none to await.
    """
    if request.module.__name__.endswith(STOP_BEFORE_NEW_START_TESTS):
        yield
        return
    with patch.object(PlayerQueuesController, "_stop_before_new_start", AsyncMock()):
        yield
