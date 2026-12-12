"""Tests for a track that a player fetches as a FLAC file."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from aiohttp import web
from music_assistant_models.enums import ContentType
from music_assistant_models.media_items import AudioFormat

from music_assistant.constants import DLNA_CONTENT_FEATURES_FILE
from music_assistant.controllers.streams.file_stream import FileStream
from music_assistant.helpers import flac_verbatim
from music_assistant.helpers.ffmpeg import check_ffmpeg_version
from music_assistant.helpers.flac_verbatim import BLOCK_SIZE, VerbatimPacker
from tests.controllers.streams.route_rig import (
    BYTES_PER_SECOND,
    ITEM_ID,
    PCM_16,
    QUEUE_ID,
    RATE,
    SingleItemRig,
    make_tone,
    passthrough_encoding,
)
from tests.helpers.test_flac_verbatim import decode_verbatim_flac

if TYPE_CHECKING:
    from collections.abc import Iterator

FLAC_16 = AudioFormat(content_type=ContentType.FLAC, sample_rate=44100, bit_depth=16)
FLAC_32 = AudioFormat(content_type=ContentType.FLAC, sample_rate=44100, bit_depth=32)


def _flac(pcm: bytes, samples: int) -> bytes:
    """Return the FLAC file of an amount of audio: the given audio, then silence."""
    packer = VerbatimPacker(FLAC_16, samples, 0)
    silence = bytes(max(samples * 4 - len(pcm), 0))
    return flac_verbatim.create_header(FLAC_16, samples) + packer.pack(pcm + silence)


def _burst(pacing: list[str]) -> float:
    """Return the seconds of audio an encode hands over at once when it starts."""
    assert pacing[2] == "-readrate_initial_burst"
    return float(pacing[3])


@pytest.fixture
def rig() -> SingleItemRig:
    """Return a rig with a track of twelve seconds for a player that gets FLAC as a file."""
    rig = SingleItemRig(make_tone(12), duration=12, output_format=FLAC_16)
    rig.player.fetches_flac_files = True
    return rig


@pytest.fixture
def passthrough_encoder(rig: SingleItemRig) -> Iterator[list[list[str]]]:
    """Hand the audio to the player as it comes, and return the pacing of every encode."""
    with passthrough_encoding(rig.pacing) as pacing:
        yield pacing


@pytest.mark.usefixtures("passthrough_encoder")
async def test_a_plain_request_gets_the_whole_file(rig: SingleItemRig) -> None:
    """A request without a range gets a FLAC file that declares and holds the whole track."""
    await rig.decode()

    resp, body = await rig.fetch()

    assert resp.status == 200
    assert resp.content_length == len(body)
    assert resp.headers["Accept-Ranges"] == "bytes"
    assert resp.headers["contentFeatures.dlna.org"] == DLNA_CONTENT_FEATURES_FILE
    assert resp.headers["Content-Type"].startswith("audio/flac")
    assert body == _flac(rig.pcm, 12 * RATE)
    rig.ctrl.mass.player_queues.track_loaded_in_buffer.assert_called_once_with(QUEUE_ID, ITEM_ID)


@pytest.mark.usefixtures("passthrough_encoder")
async def test_a_player_that_gets_flac_as_a_stream_keeps_its_stream(rig: SingleItemRig) -> None:
    """Only a player that fetches FLAC as a file gets one: any other gets a stream."""
    rig.player.fetches_flac_files = False
    rig.player.requires_content_length = False
    await rig.decode()

    resp, _body = await rig.fetch("bytes=100000-", method="HEAD")

    assert resp.status == 200
    assert resp.content_length is None
    assert resp.headers["Accept-Ranges"] == "none"
    assert "Content-Range" not in resp.headers


@pytest.mark.usefixtures("passthrough_encoder")
@pytest.mark.parametrize("seconds", [0.5, 3.0, 7.77, 11.99])
async def test_a_range_request_gets_that_part_of_the_file(
    rig: SingleItemRig, passthrough_encoder: list[list[str]], seconds: float
) -> None:
    """A part that starts anywhere, also within a frame, is cut from the same file."""
    await rig.decode()
    whole = _flac(rig.pcm, 12 * RATE)
    start = round(seconds * BYTES_PER_SECOND) + 1

    resp, body = await rig.fetch(f"bytes={start}-")

    assert resp.status == 206
    assert resp.headers["Content-Range"] == f"bytes {start}-{len(whole) - 1}/{len(whole)}"
    assert body == whole[start:]
    # the audio the encode reads ahead of the part comes on top of what it sends at once
    frame = flac_verbatim.frame_at(start, FLAC_16)
    read_from = max(frame * BLOCK_SIZE // RATE - 1, 0)
    assert _burst(passthrough_encoder[-1]) >= frame * BLOCK_SIZE / RATE - read_from


@pytest.mark.usefixtures("passthrough_encoder")
async def test_a_part_with_an_end_stops_there(rig: SingleItemRig) -> None:
    """A part that names its last byte ends on it."""
    await rig.decode()
    whole = _flac(rig.pcm, 12 * RATE)

    _resp, body = await rig.fetch("bytes=200000-299999")

    assert body == whole[200000:300000]


async def _short_track(rig: SingleItemRig) -> tuple[bytes, int]:
    """
    Let a player ask for a track that ends before its declared length.

    :param rig: The rig.
    :return: The file as it is when it is filled up, and the offset where its audio ends.
    """
    rig.pcm = rig.pcm[: round(11.6 * RATE) * 4]
    # not decoded to its end yet, so the file declares the duration plus a second
    await rig.decode(finished=False)
    await rig.fetch(method="HEAD")
    await rig.buffer._set_eof()
    filled = _flac(rig.pcm, 13 * RATE)
    audio_end = flac_verbatim.frame_offset(flac_verbatim.frame_count(round(11.6 * RATE)), FLAC_16)
    return filled, audio_end


@pytest.mark.usefixtures("passthrough_encoder")
async def test_a_file_that_must_be_complete_is_filled_up_with_silence(rig: SingleItemRig) -> None:
    """For a player that needs complete files, frames of silence follow audio that ends early."""
    rig.player.requires_complete_files = True
    filled, audio_end = await _short_track(rig)

    resp, body = await rig.fetch()

    assert resp.content_length == len(body) == len(filled)
    assert body == filled
    assert resp.keep_alive
    assert rig.file.audio_end == audio_end


@pytest.mark.usefixtures("passthrough_encoder")
async def test_a_part_past_the_audio_of_a_file_that_must_be_complete_is_silence(
    rig: SingleItemRig,
) -> None:
    """A part that starts past the audio, also within a frame, is the silence the file has there."""
    rig.player.requires_complete_files = True
    filled, audio_end = await _short_track(rig)
    await rig.fetch()
    encodes = rig.encodes

    _resp, body = await rig.fetch(f"bytes={audio_end + 1000}-")

    assert body == filled[audio_end + 1000 :]
    assert rig.encodes == encodes


@pytest.mark.usefixtures("passthrough_encoder")
async def test_a_track_that_ends_short_ends_its_file_on_a_whole_frame(rig: SingleItemRig) -> None:
    """For any other player the file ends with the frame its audio ends in."""
    filled, audio_end = await _short_track(rig)

    resp, body = await rig.fetch()

    assert body == filled[:audio_end]
    assert not resp.keep_alive
    with pytest.raises(web.HTTPRequestRangeNotSatisfiable) as refusal:
        await rig.fetch(f"bytes={audio_end}-")
    assert refusal.value.headers["Content-Range"] == f"bytes */{audio_end}"


@pytest.mark.usefixtures("passthrough_encoder")
async def test_the_start_of_a_file_is_answered_from_memory(rig: SingleItemRig) -> None:
    """A player that asks for the start again and hangs up starts no encode."""
    await rig.decode()
    whole = _flac(rig.pcm, 12 * RATE)
    await rig.fetch()
    encodes = rig.encodes

    _resp, body = await rig.fetch(wanted=5000)

    assert body == whole[:5000]
    assert rig.encodes == encodes


def test_a_file_of_more_than_24_bits_is_brought_down_to_24() -> None:
    """A FLAC file has samples of at most 24 bits."""
    file = FileStream(PCM_16, FLAC_32, 10 * RATE, 0)

    assert file.output_format.bit_depth == 24
    assert file.encode_format.content_type == ContentType.PCM_S24LE
    assert file.size == flac_verbatim.file_size(file.output_format, 10 * RATE)
    # the format the file was asked in is left as it was
    assert FLAC_32.bit_depth == 32


def test_the_frames_of_a_part_start_on_a_whole_second_of_audio() -> None:
    """An encode starts on a whole second, and its audio up to the first frame is dropped."""
    file = FileStream(PCM_16, FLAC_16, 60 * RATE, 0)
    frame = 200
    offset = flac_verbatim.frame_offset(frame, FLAC_16) + 77

    start_ms, run_in = file.encode_start(offset)
    cut = file.frame_cut(offset)

    assert run_in == 77
    assert cut is not None
    # frame 200 starts 18.57 seconds into the file, and the encode a second before that
    assert start_ms == 17000
    assert cut.lead_in == (frame * BLOCK_SIZE - 17 * RATE) * 4


def test_a_wav_file_has_no_frames_to_pack() -> None:
    """The encode of a WAV file delivers the bytes of the file itself."""
    wav = AudioFormat(content_type=ContentType.WAV, sample_rate=44100, bit_depth=16)

    assert FileStream(PCM_16, wav, 10 * RATE, 0).frame_cut(5000) is None


async def test_parts_of_a_real_encode_join_into_the_file_of_one_download() -> None:
    """The same offset gives the same bytes from every request, and the file decodes to the track."""
    await check_ffmpeg_version()
    pcm = make_tone(20)
    kept, ahead = 300_000, 2_000_000

    async def _rig() -> SingleItemRig:
        rig = SingleItemRig(pcm, duration=20, output_format=FLAC_16)
        rig.player.fetches_flac_files = True
        await rig.decode()
        return rig

    # the pace is not what this is about, and would make the test last as long as the track
    with patch(
        "music_assistant.controllers.streams.controller.output_pacing_args", return_value=[]
    ):
        resp, download = await (await _rig()).fetch()
        seeking = await _rig()
        _, start = await seeking.fetch(wanted=kept)
        _, seek_ahead = await seeking.fetch(f"bytes={ahead}-")
        _, between = await seeking.fetch(f"bytes={kept}-", wanted=ahead - kept)

    assert resp.content_length == len(download)
    assert start + between + seek_ahead == download
    assert decode_verbatim_flac(download, FLAC_16) == (20 * RATE, pcm)
