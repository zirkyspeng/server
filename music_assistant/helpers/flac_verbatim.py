"""
FLAC made of verbatim (uncompressed) frames.

A FLAC that is encoded on the fly has no size that is known up front and no byte offset
that maps onto a position in its audio. Verbatim frames carry the samples as they are, so
every frame has a size known before its audio is: the whole file has an exact size and
every byte offset maps onto one sample, like a WAV file, while a player still gets a FLAC
file, with the length of its audio in its header.
"""

from __future__ import annotations

import asyncio
import struct
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from music_assistant_models.media_items import AudioFormat

# Samples per channel in every frame but the last one.
BLOCK_SIZE: Final[int] = 4096
# "fLaC" marker plus one metadata block header and the 34 byte STREAMINFO body
HEADER_SIZE: Final[int] = 4 + 4 + 34

_SAMPLE_RATE_CODES: Final[dict[int, int]] = {
    88200: 1,
    176400: 2,
    192000: 3,
    8000: 4,
    16000: 5,
    22050: 6,
    24000: 7,
    32000: 8,
    44100: 9,
    48000: 10,
    96000: 11,
}
_BIT_DEPTH_CODES: Final[dict[int, int]] = {16: 4, 24: 6}
# frame numbers are coded like UTF-8: the upper bound (exclusive) of each coded length
_FRAME_NUMBER_LENGTHS: Final[tuple[tuple[int, int], ...]] = (
    (0x80, 1),
    (0x800, 2),
    (0x10000, 3),
    (0x200000, 4),
    (0x4000000, 5),
    (0x80000000, 6),
)
# the checksum of a frame is worked out over stretches of this many bytes at once
_CRC16_STRETCH: Final[int] = 1024


def _crc8_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
        table.append(crc)
    return tuple(table)


class _Crc16Tables:
    """
    The tables the checksum of a frame is read from.

    The checksum is linear: that of a message is the XOR of what each of its bytes adds at
    the place it has. `by_place` holds that for every byte at every place of a stretch,
    `after_stretch` what a checksum becomes once a whole stretch follows it.
    """

    def __init__(self) -> None:
        """Work the tables out."""
        # numpy is imported here to keep it off the server startup path
        import numpy as np  # noqa: PLC0415

        byte_table = np.zeros(256, dtype=np.uint16)
        for byte in range(256):
            crc = byte << 8
            for _ in range(8):
                crc = ((crc << 1) ^ 0x8005) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
            byte_table[byte] = crc
        by_place = np.empty((_CRC16_STRETCH, 256), dtype=np.uint16)
        row = byte_table.copy()
        for place in range(_CRC16_STRETCH - 1, -1, -1):
            by_place[place] = row
            row = (row << 8) ^ byte_table[row >> 8]
        after_stretch = np.arange(65536, dtype=np.uint16)
        for _ in range(_CRC16_STRETCH):
            after_stretch = (after_stretch << 8) ^ byte_table[after_stretch >> 8]
        self.np: Any = np
        self.places = np.arange(_CRC16_STRETCH)
        self.by_place = by_place
        self.after_stretch = after_stretch


_CRC8: Final[tuple[int, ...]] = _crc8_table()
_crc16: _Crc16Tables | None = None


async def load() -> None:
    """Load what packing frames needs, off the event loop; await it before the first frame."""
    if _crc16 is None:
        await asyncio.to_thread(_loaded)


def _loaded() -> _Crc16Tables:
    """Return the tables of the frame checksum, which are worked out when first asked for."""
    global _crc16  # noqa: PLW0603
    if _crc16 is None:
        _crc16 = _Crc16Tables()
    return _crc16


def crc8(data: bytes) -> int:
    """
    Return the checksum of a frame header.

    :param data: The header, without its checksum.
    """
    crc = 0
    for byte in data:
        crc = _CRC8[crc ^ byte]
    return crc


def crc16(data: bytes) -> int:
    """
    Return the checksum of a frame.

    :param data: The frame, without its checksum.
    """
    # zeros in front of a message leave its checksum as it is
    tables = _loaded()
    np = tables.np
    padding = -len(data) % _CRC16_STRETCH
    stretches = np.frombuffer(bytes(padding) + data, dtype=np.uint8).reshape(-1, _CRC16_STRETCH)
    checksums = np.bitwise_xor.reduce(tables.by_place[tables.places, stretches], axis=1)
    crc = 0
    for checksum in checksums.tolist():
        crc = int(tables.after_stretch[crc]) ^ checksum
    return crc


def frame_count(samples: int) -> int:
    """
    Return the number of frames a file has for an amount of audio.

    :param samples: Length of the audio in samples per channel.
    """
    return -(-samples // BLOCK_SIZE)


def frame_offset(frame: int, audio_format: AudioFormat) -> int:
    """
    Return the offset in a file at which one of its frames starts.

    :param frame: Number of the frame, 0 for the first. Every frame before it holds a
        whole block.
    :param audio_format: The PCM format packed into the frames.
    """
    offset = HEADER_SIZE
    start = 0
    for limit, _length in _FRAME_NUMBER_LENGTHS:
        if frame <= start:
            break
        end = min(frame, limit)
        # the numbers of these frames are coded in as many bytes, so they are one size
        offset += (end - start) * _frame_size(start, BLOCK_SIZE, audio_format)
        start = end
    return offset


def frame_at(offset: int, audio_format: AudioFormat) -> int:
    """
    Return the number of the frame that holds a byte of a file of whole blocks.

    A byte of the header counts to the first frame.

    :param offset: Offset of the byte in the file.
    :param audio_format: The PCM format packed into the frames.
    """
    frame = 0
    start = HEADER_SIZE
    for limit, _length in _FRAME_NUMBER_LENGTHS:
        size = _frame_size(frame, BLOCK_SIZE, audio_format)
        frames = limit - frame
        if offset < start + frames * size:
            return frame + max(offset - start, 0) // size
        start += frames * size
        frame = limit
    raise ValueError(f"Offset {offset} is out of range for a FLAC file")


def file_size(audio_format: AudioFormat, samples: int) -> int:
    """
    Return the size of a file that holds an amount of audio.

    :param audio_format: The PCM format packed into the frames.
    :param samples: Length of the audio in samples per channel.
    """
    if samples <= 0:
        return HEADER_SIZE
    last = frame_count(samples) - 1
    last_block = samples - last * BLOCK_SIZE
    return frame_offset(last, audio_format) + _frame_size(last, last_block, audio_format)


def create_header(audio_format: AudioFormat, samples: int) -> bytes:
    """
    Return the FLAC marker and STREAMINFO block of a file.

    :param audio_format: The PCM format packed into the frames.
    :param samples: Length of the audio in samples per channel.
    """
    last_frame = max(frame_count(samples) - 1, 0)
    max_frame_size = _frame_size(last_frame, BLOCK_SIZE, audio_format)
    info = (
        struct.pack(">HH", BLOCK_SIZE, BLOCK_SIZE)
        + (0).to_bytes(3, "big")  # minimum frame size: not known
        + max_frame_size.to_bytes(3, "big")
        + (
            (audio_format.sample_rate << 44)
            | ((audio_format.channels - 1) << 41)
            | ((audio_format.bit_depth - 1) << 36)
            | samples
        ).to_bytes(8, "big")
        + bytes(16)  # MD5 of the audio: not known up front
    )
    # STREAMINFO (type 0) is the last metadata block
    return b"fLaC" + bytes([0x80]) + len(info).to_bytes(3, "big") + info


def encode_frame(frame: int, pcm: bytes, audio_format: AudioFormat) -> bytes:
    """
    Return one block of little-endian interleaved PCM as a verbatim frame.

    :param frame: Number of the frame in its file.
    :param pcm: The PCM of the block, at most `BLOCK_SIZE` samples per channel.
    :param audio_format: The format of the PCM.
    """
    sample_bytes = audio_format.bit_depth // 8
    channels = audio_format.channels
    block_size = len(pcm) // (sample_bytes * channels)
    np = _loaded().np
    samples = np.frombuffer(pcm, dtype=np.uint8).reshape(block_size, channels, sample_bytes)
    # a subframe holds the samples of one channel, most significant byte first
    big_endian = samples[:, :, ::-1]
    parts = [_frame_header(frame, block_size, audio_format)]
    for channel in range(channels):
        # subframe header: verbatim, no wasted bits
        parts.append(b"\x02")
        parts.append(big_endian[:, channel, :].tobytes())
    data = b"".join(parts)
    return data + struct.pack(">H", crc16(data))


def silent_frame(frame: int, block_size: int, audio_format: AudioFormat) -> bytes:
    """
    Return a verbatim frame that holds silence.

    :param frame: Number of the frame in its file.
    :param block_size: Samples per channel in the frame.
    :param audio_format: The PCM format packed into the frames.
    """
    block_align = audio_format.channels * (audio_format.bit_depth // 8)
    return encode_frame(frame, bytes(block_size * block_align), audio_format)


class VerbatimPacker:
    """
    Packs PCM into the frames of a file, from one of its frames on.

    The file holds a set amount of audio: PCM past it is dropped, and the last frame is cut
    to what is left of it.
    """

    def __init__(self, audio_format: AudioFormat, samples: int, first_frame: int) -> None:
        """
        Initialize the packer.

        :param audio_format: The format of the PCM.
        :param samples: Length of the audio the file holds, in samples per channel.
        :param first_frame: Number of the frame the PCM starts at.
        """
        self.audio_format = audio_format
        self._block_align = audio_format.channels * (audio_format.bit_depth // 8)
        self._frame = first_frame
        # the PCM the file still takes, in bytes
        self._remaining = max(samples - first_frame * BLOCK_SIZE, 0) * self._block_align
        self._pending = bytearray()

    def pack(self, pcm: bytes) -> bytes:
        """
        Take PCM in and return the frames that are complete with it.

        :param pcm: Little-endian interleaved PCM that follows what was packed before.
        """
        pcm = pcm[: self._remaining]
        self._remaining -= len(pcm)
        self._pending += pcm
        block_bytes = BLOCK_SIZE * self._block_align
        whole = len(self._pending) // block_bytes * block_bytes
        if self._remaining == 0:
            # what is left is the last frame of the file
            whole = len(self._pending)
        if not whole:
            return b""
        frames = self._frames(bytes(self._pending[:whole]))
        del self._pending[:whole]
        return frames

    def finish(self) -> bytes:
        """
        Return the frame of the PCM that is left, filled up with silence to its size.

        A frame is as large as its place in the file makes it, also when its audio ends
        within it.
        """
        if not self._pending:
            return b""
        block_bytes = min(BLOCK_SIZE * self._block_align, len(self._pending) + self._remaining)
        self._remaining -= block_bytes - len(self._pending)
        pcm = bytes(self._pending) + bytes(block_bytes - len(self._pending))
        self._pending.clear()
        return self._frames(pcm)

    def _frames(self, pcm: bytes) -> bytes:
        """
        Return PCM as frames, each of a whole block but the last.

        :param pcm: The PCM, of whole samples.
        """
        block_bytes = BLOCK_SIZE * self._block_align
        frames = []
        for start in range(0, len(pcm), block_bytes):
            frames.append(
                encode_frame(self._frame, pcm[start : start + block_bytes], self.audio_format)
            )
            self._frame += 1
        return b"".join(frames)


def _frame_number_length(frame: int) -> int:
    for limit, length in _FRAME_NUMBER_LENGTHS:
        if frame < limit:
            return length
    raise ValueError(f"FLAC frame number {frame} is out of range")


def _encode_frame_number(frame: int) -> bytes:
    length = _frame_number_length(frame)
    if length == 1:
        return bytes([frame])
    tail: list[int] = []
    for _ in range(length - 1):
        tail.insert(0, 0x80 | (frame & 0x3F))
        frame >>= 6
    lead = ((0xFF << (8 - length)) & 0xFF) | frame
    return bytes([lead, *tail])


def _block_size_code(block_size: int) -> tuple[int, bytes]:
    if block_size == BLOCK_SIZE:
        return 12, b""
    if block_size <= 256:
        return 6, bytes([block_size - 1])
    return 7, struct.pack(">H", block_size - 1)


def _frame_header(frame: int, block_size: int, audio_format: AudioFormat) -> bytes:
    size_code, size_extra = _block_size_code(block_size)
    # a sample rate without a code of its own is read from STREAMINFO
    rate_code = _SAMPLE_RATE_CODES.get(audio_format.sample_rate, 0)
    header = (
        bytes(
            [
                # sync code of a file whose frames are one size
                0xFF,
                0xF8,
                (size_code << 4) | rate_code,
                ((audio_format.channels - 1) << 4)
                | (_BIT_DEPTH_CODES[audio_format.bit_depth] << 1),
            ]
        )
        + _encode_frame_number(frame)
        + size_extra
    )
    return header + bytes([crc8(header)])


def _frame_size(frame: int, block_size: int, audio_format: AudioFormat) -> int:
    """Return the size in bytes of one verbatim frame."""
    size_extra = len(_block_size_code(block_size)[1])
    header = 4 + _frame_number_length(frame) + size_extra + 1
    sample_bytes = audio_format.bit_depth // 8
    return header + audio_format.channels * (1 + block_size * sample_bytes) + 2
