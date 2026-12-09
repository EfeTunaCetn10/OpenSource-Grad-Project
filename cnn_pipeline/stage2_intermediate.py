"""Independent CHW golden to physical activation-word verification fixture."""

import json
from pathlib import Path


SHAPES = ((16, 24, 24), (24, 12, 12), (32, 12, 12),
          (32, 6, 6), (32, 3, 3), (64, 1, 1))
NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1")
VALID_COUNTS = tuple(c * h * w for c, h, w in SHAPES)
WORD_COUNTS = tuple(((c + 7) // 8) * h * w for c, h, w in SHAPES)


def golden_words(sample: dict) -> list[int]:
    """Map canonical logical CHW coordinates to independently indexed RTL words."""
    outputs = sample["outputs_chw_int8"]
    if set(outputs) != set(NAMES) | {"fc2"}:
        raise ValueError("canonical intermediate layer set mismatch")
    words = []
    for name, (channels, height, width) in zip(NAMES, SHAPES, strict=True):
        values = outputs[name]
        plane = height * width
        if len(values) != channels * plane or any(
                type(value) is not int or not -128 <= value <= 127 for value in values):
            raise ValueError(f"{name}: invalid canonical CHW tensor")
        for tile in range((channels + 7) // 8):
            for row in range(height):
                for col in range(width):
                    pixel = row * width + col
                    word = 0
                    for lane in range(8):
                        channel = 8 * tile + lane
                        byte = values[channel * plane + pixel] if channel < channels else 0
                        word |= (byte & 255) << (8 * lane)
                    words.append(word)
    if len(words) != sum(WORD_COUNTS):
        raise ValueError("intermediate word coverage mismatch")
    return words


def fixture_bytes(sample_path: Path) -> bytes:
    sample = json.loads(Path(sample_path).read_text())
    return ("\n".join(f"{word:016X}" for word in golden_words(sample)) + "\n").encode()
