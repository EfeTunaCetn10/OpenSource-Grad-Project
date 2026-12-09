"""Logical CHW oracle layout must differ visibly from wrong physical order."""

import pytest

from stage2_intermediate import NAMES, SHAPES, VALID_COUNTS, WORD_COUNTS, golden_words


def sample():
    outputs = {}
    for name, (channels, height, width) in zip(NAMES, SHAPES, strict=True):
        outputs[name] = [((channel * 17 + pixel * 3) % 255) - 127
                         for channel in range(channels)
                         for pixel in range(height * width)]
    outputs["fc2"] = list(range(10))
    return {"outputs_chw_int8": outputs}


def test_intermediate_logical_coordinates_and_complete_coverage():
    source = sample()
    words = golden_words(source)
    assert len(words) == sum(WORD_COUNTS) == 2348
    assert sum(VALID_COUNTS) == 18784
    # Conv1, tile 0, pixel (row=1, col=2), lane 3 = logical CHW [3,1,2].
    pixel = 1 * 24 + 2
    assert (words[pixel] >> 24) & 255 == source["outputs_chw_int8"]["conv1"][3 * 576 + pixel] & 255
    # Tile 1 occupies the next plane; a simple HWC flatten would put it elsewhere.
    assert (words[576 + pixel] & 255) == source["outputs_chw_int8"]["conv1"][8 * 576 + pixel] & 255
    assert words[pixel] != words[576 + pixel]


def test_intermediate_rejects_missing_and_malformed_canonical_values():
    source = sample()
    source["outputs_chw_int8"]["conv2"].pop()
    with pytest.raises(ValueError, match="conv2"):
        golden_words(source)
    source = sample()
    source["outputs_chw_int8"]["fc1"][0] = 128
    with pytest.raises(ValueError, match="fc1"):
        golden_words(source)
