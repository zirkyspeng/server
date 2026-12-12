"""Various helpers and utils for the DLNA Player Provider."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

from aiohttp.web import Request, Response
from async_upnp_client.const import HttpRequest
from async_upnp_client.event_handler import UpnpEventHandler, UpnpNotifyServer

if TYPE_CHECKING:
    from async_upnp_client.client import UpnpRequester

    from music_assistant import MusicAssistant


class DLNANotifyServer(UpnpNotifyServer):  # type: ignore[misc,unused-ignore]
    """Notify server for async_upnp_client which uses the MA webserver."""

    def __init__(
        self,
        requester: UpnpRequester,
        mass: MusicAssistant,
    ) -> None:
        """Initialize."""
        self.mass = mass
        self.event_handler = UpnpEventHandler(self, requester)
        self.mass.streams.register_dynamic_route("/notify", self._handle_request, method="NOTIFY")

    @property
    def callback_url(self) -> str:
        """Return callback URL on which we are callable."""
        return f"{self.mass.streams.base_url}/notify"

    async def _handle_request(self, request: Request) -> Response:
        """Handle incoming requests."""
        if request.method != "NOTIFY":
            return Response(status=405)

        # Some DLNA devices (e.g. Denon HEOS) send NOTIFY bodies that are not
        # valid UTF-8 when track metadata contains non-ASCII characters in the
        # device's native encoding. Decode leniently so we don't drop the event.
        body_bytes = await request.read()
        body = body_bytes.decode("utf-8", errors="replace")

        # transform aiohttp request to async_upnp_client request
        http_request = HttpRequest(
            method=request.method,
            url=str(request.url),
            headers=request.headers,
            body=body,
        )

        try:
            status = await self.event_handler.handle_notify(http_request)
        except ET.ParseError as err:
            self.mass.logger.debug(
                "Ignoring malformed XML in DLNA notify from %s: %s",
                request.remote,
                err,
            )
            return Response(status=400)

        return Response(status=status)


# typographic characters a Denon or Marantz (HEOS) renderer would mangle, with their ASCII form
_HEOS_TEXT_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
    }
)


def heos_safe_text(text: str | None) -> str | None:
    """
    Return text that a Denon or Marantz (HEOS) renderer reports back as it was handed over.

    Such a renderer keeps only the low byte of a character above U+00FF in the metadata it
    reports: a typographic apostrophe (U+2019) comes back as the control character 0x19,
    which makes every event and answer that holds the metadata invalid XML. Typographic
    punctuation gets its ASCII form, any other character above U+00FF is left out.

    :param text: The text to hand over.
    """
    if text is None:
        return None
    text = text.translate(_HEOS_TEXT_REPLACEMENTS)
    return "".join(char for char in text if ord(char) <= 0xFF)
