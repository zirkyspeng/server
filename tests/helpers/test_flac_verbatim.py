"""Tests for FLAC files made of verbatim frames."""

from __future__ import annotations

import os

import pytest
from music_assistant_models.enums import ContentType
from music_assistant_models.media_items import AudioFormat

from music_assistant.helpers import flac_verbatim
from music_assistant.helpers.flac_verbatim import BLOCK_SIZE, HEADER_SIZE, VerbatimPacker

CD = AudioFormat(content_type=ContentType.FLAC, sample_rate=44100, bit_depth=16)
HI_RES = AudioFormat(content_type=ContentType.FLAC, sample_rate=96000, bit_depth=24)
MONO = AudioFormat(content_type=ContentType.FLAC, sample_rate=48000, bit_depth=24, channels=1)


def _bitwise_crc(data: bytes, bits: int, polynomial: int) -> int:
    """Return a checksum as the FLAC format defines it, worked out bit by bit."""
    top, mask = 1 << (bits - 1), (1 << bits) - 1
    crc = 0
    for byte in data:
        crc ^= byte << (bits - 8)
        for _ in range(8):
            crc = ((crc << 1) ^ polynomial) & mask if crc & top else (crc << 1) & mask
    return crc


def _block_align(audio_format: AudioFormat) -> int:
    return audio_format.channels * (audio_format.bit_depth // 8)


def _pack(audio_format: AudioFormat, pcm: bytes, samples: int, chunk_size: int = 10007) -> bytes:
    """Return PCM as a whole file, handed to the packer in chunks that split its samples."""
    packer = VerbatimPacker(audio_format, samples, 0)
    body = b"".join(
        packer.pack(pcm[start : start + chunk_size]) for start in range(0, len(pcm), chunk_size)
    )
    return flac_verbatim.create_header(audio_format, samples) + body + packer.finish()


def decode_verbatim_flac(data: bytes, audio_format: AudioFormat) -> tuple[int, bytes]:
    """
    Read a file of verbatim frames back.

    :return: The length its header declares in samples, and the PCM of its frames.
    """
    assert data[:4] == b"fLaC"
    assert data[4] == 0x80
    assert int.from_bytes(data[5:8], "big") == 34
    info = int.from_bytes(data[18:26], "big")
    assert info >> 44 == audio_format.sample_rate
    assert (info >> 41 & 0x7) + 1 == audio_format.channels
    assert (info >> 36 & 0x1F) + 1 == audio_format.bit_depth
    declared = info & ((1 << 36) - 1)
    sample_bytes = audio_format.bit_depth // 8
    pcm = bytearray()
    offset, number = HEADER_SIZE, 0
    while offset < len(data):
        assert offset == flac_verbatim.frame_offset(number, audio_format)
        assert data[offset : offset + 2] == b"\xff\xf8"
        size_code = data[offset + 2] >> 4
        coded_number = flac_verbatim._encode_frame_number(number)
        position = offset + 4
        assert data[position : position + len(coded_number)] == coded_number
        position += len(coded_number)
        block_size = BLOCK_SIZE
        if size_code == 6:
            block_size = data[position] + 1
            position += 1
        elif size_code == 7:
            block_size = int.from_bytes(data[position : position + 2], "big") + 1
            position += 2
        else:
            assert size_code == 12
        assert data[position] == _bitwise_crc(data[offset:position], 8, 0x07)
        position += 1
        channels = []
        for _ in range(audio_format.channels):
            assert data[position] == 0x02
            position += 1
            channels.append(data[position : position + block_size * sample_bytes])
            position += block_size * sample_bytes
        assert int.from_bytes(data[position : position + 2], "big") == _bitwise_crc(
            data[offset:position], 16, 0x8005
        )
        position += 2
        for sample in range(block_size):
            for channel in channels:
                big_endian = channel[sample * sample_bytes : (sample + 1) * sample_bytes]
                pcm += big_endian[::-1]
        offset, number = position, number + 1
    return declared, bytes(pcm)


@pytest.mark.parametrize("length", [0, 1, 5, 1023, 1024, 1025, 5000])
def test_the_checksum_of_a_frame_is_the_one_of_the_format(length: int) -> None:
    """The checksum that is read from tables is the one the format defines."""
    data = os.urandom(length)

    assert flac_verbatim.crc16(data) == _bitwise_crc(data, 16, 0x8005)


@pytest.mark.parametrize("audio_format", [CD, HI_RES, MONO], ids=["cd", "hi-res", "mono"])
@pytest.mark.parametrize("samples", [1, BLOCK_SIZE, BLOCK_SIZE + 200, 3 * BLOCK_SIZE + 4000])
def test_a_file_holds_its_audio_as_it_is(audio_format: AudioFormat, samples: int) -> None:
    """A file declares the length of its audio, has the size worked out for it and decodes to it."""
    pcm = os.urandom(samples * _block_align(audio_format))

    data = _pack(audio_format, pcm, samples)

    assert len(data) == flac_verbatim.file_size(audio_format, samples)
    assert decode_verbatim_flac(data, audio_format) == (samples, pcm)


def test_a_file_without_audio_is_its_header() -> None:
    """A file that declares no audio has no frames."""
    assert flac_verbatim.file_size(CD, 0) == HEADER_SIZE
    assert len(flac_verbatim.create_header(CD, 0)) == HEADER_SIZE


def test_frames_keep_their_place_when_their_number_takes_more_bytes() -> None:
    """The number of a frame is coded in more bytes from frame 128 on, which moves all after it."""
    samples = 131 * BLOCK_SIZE
    data = _pack(CD, bytes(samples * _block_align(CD)), samples, chunk_size=1 << 20)

    for frame in (0, 1, 127, 128, 129, 130):
        offset = flac_verbatim.frame_offset(frame, CD)
        assert data[offset : offset + 2] == b"\xff\xf8"
        assert flac_verbatim.frame_at(offset, CD) == frame
        assert flac_verbatim.frame_at(offset + 9, CD) == frame
        if frame:
            assert flac_verbatim.frame_at(offset - 1, CD) == frame - 1
    assert flac_verbatim.frame_at(0, CD) == 0
    assert flac_verbatim.frame_at(HEADER_SIZE - 1, CD) == 0


def test_a_part_is_made_of_the_same_bytes_as_the_whole_file() -> None:
    """Frames packed from a frame in the middle are the bytes the whole file has there."""
    samples = 5 * BLOCK_SIZE + 123
    pcm = os.urandom(samples * _block_align(HI_RES))
    data = _pack(HI_RES, pcm, samples)

    packer = VerbatimPacker(HI_RES, samples, 3)
    part = packer.pack(pcm[3 * BLOCK_SIZE * _block_align(HI_RES) :]) + packer.finish()

    assert part == data[flac_verbatim.frame_offset(3, HI_RES) :]


def test_audio_past_the_declared_length_is_dropped() -> None:
    """A file never holds more audio than it declares."""
    samples = BLOCK_SIZE + 10
    pcm = os.urandom((samples + 5000) * _block_align(CD))

    data = _pack(CD, pcm, samples)

    assert len(data) == flac_verbatim.file_size(CD, samples)
    assert decode_verbatim_flac(data, CD) == (samples, pcm[: samples * _block_align(CD)])


def test_audio_that_ends_within_a_frame_is_filled_up_to_the_end_of_that_frame() -> None:
    """A frame is as large as its place in the file makes it, also when its audio ends in it."""
    samples = 4 * BLOCK_SIZE
    pcm = os.urandom((BLOCK_SIZE + 10) * _block_align(CD))

    packer = VerbatimPacker(CD, samples, 0)
    frames = packer.pack(pcm) + packer.finish()

    assert len(frames) == flac_verbatim.frame_offset(2, CD) - HEADER_SIZE
    _, decoded = decode_verbatim_flac(flac_verbatim.create_header(CD, samples) + frames, CD)
    assert decoded == pcm + bytes((BLOCK_SIZE - 10) * _block_align(CD))
    assert packer.finish() == b""


def test_audio_that_ends_within_the_last_frame_is_filled_up_to_the_declared_length() -> None:
    """The last frame of a file is cut to what the file declares, also when it is filled up."""
    samples = BLOCK_SIZE + 500
    pcm = os.urandom((BLOCK_SIZE + 10) * _block_align(CD))

    data = _pack(CD, pcm, samples)

    assert len(data) == flac_verbatim.file_size(CD, samples)
    assert decode_verbatim_flac(data, CD) == (samples, pcm + bytes(490 * _block_align(CD)))


def test_a_frame_of_silence_is_the_frame_of_silent_audio() -> None:
    """A frame of silence is what the packer makes of silent audio at that place."""
    samples = 3 * BLOCK_SIZE
    data = _pack(CD, bytes(samples * _block_align(CD)), samples)

    start, end = flac_verbatim.frame_offset(1, CD), flac_verbatim.frame_offset(2, CD)
    assert flac_verbatim.silent_frame(1, BLOCK_SIZE, CD) == data[start:end]
