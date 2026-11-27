
import math
from PIL import Image


def read_codebook(path):

    with open(path, "rb") as f:
        data = f.read()

    pos = 0

    # Check file signature
    magic = data[pos:pos + 4]
    pos += 4

    if magic != b"VQCB":
        raise ValueError("Invalid codebook file")

    # Read metadata
    channels = data[pos]
    pos += 1

    bh = data[pos]
    pos += 1

    bw = data[pos]
    pos += 1

    k = int.from_bytes(data[pos:pos + 4], "big")
    pos += 4

    # Validate metadata
    if channels not in (1, 3):
        raise ValueError("Invalid number of channels")

    if bh == 0 or bw == 0 or k == 0:
        raise ValueError("Invalid codebook metadata")

    # Number of values in each vector
    dim = bh * bw * channels

    expected_size = pos + k * dim

    if len(data) != expected_size:
        raise ValueError("Invalid or incomplete codebook data")

    # Read codebook vectors
    codebook = []

    for i in range(k):

        vector = list(data[pos:pos + dim])

        pos += dim

        codebook.append(vector)

    return codebook, bh, bw, channels


def read_compressed_data(path):

    with open(path, "rb") as f:
        data = f.read()

    pos = 0

    # Check file signature
    magic = data[pos:pos + 4]
    pos += 4

    if magic != b"VQIX":
        raise ValueError("Invalid compressed image file")

    # Read original image dimensions
    w = int.from_bytes(data[pos:pos + 4], "big")
    pos += 4

    h = int.from_bytes(data[pos:pos + 4], "big")
    pos += 4

    # Read metadata
    channels = data[pos]
    pos += 1

    bh = data[pos]
    pos += 1

    bw = data[pos]
    pos += 1

    k = int.from_bytes(data[pos:pos + 4], "big")
    pos += 4

    num_labels = int.from_bytes(data[pos:pos + 4], "big")
    pos += 4

    if w == 0 or h == 0 or bh == 0 or bw == 0 or k == 0:
        raise ValueError("Invalid compressed image metadata")

    # Extract packed indices
    compressed_bytes = data[pos:]

    bits_per_index = max(1, math.ceil(math.log2(k)))

    expected_bytes = (num_labels * bits_per_index + 7) // 8

    if len(compressed_bytes) != expected_bytes:
        raise ValueError("Invalid or incomplete compressed data")

    labels = []

    bit_pos = 0

    for i in range(num_labels):

        idx = 0

        for j in range(bits_per_index):

            byte_pos = bit_pos // 8

            bit_offset = 7 - (bit_pos % 8)

            bit = (compressed_bytes[byte_pos] >> bit_offset) & 1

            idx = (idx << 1) | bit

            bit_pos += 1

        if idx >= k:
            raise ValueError("Invalid codebook index")

        labels.append(idx)

    return labels, w, h, channels, bh, bw, k


def decompress(
    codebook_path,
    compressed_path,
    output_path="decompressed.png"
):

    # Step 1: Read codebook
    codebook, cb_bh, cb_bw, cb_channels = read_codebook(
        codebook_path
    )

    # Step 2: Read compressed image data
    labels, w, h, channels, bh, bw, k = read_compressed_data(
        compressed_path
    )

    # Step 3: Validate that both files belong together
    if (
        channels != cb_channels
        or bh != cb_bh
        or bw != cb_bw
        or k != len(codebook)
    ):
        raise ValueError("Codebook and compressed data do not match")

    # Step 4: Calculate padded dimensions
    padded_w = w + (-w) % bw
    padded_h = h + (-h) % bh

    # Step 5: Calculate expected number of blocks
    blocks_per_row = padded_w // bw
    blocks_per_col = padded_h // bh

    expected_blocks = blocks_per_row * blocks_per_col

    if len(labels) != expected_blocks:
        raise ValueError("Incorrect number of image blocks")

    # Step 6: Create empty padded image
    reconstructed = bytearray(
        padded_w * padded_h * channels
    )

    # Step 7: Replace every index with its codebook vector
    for block_index, codebook_index in enumerate(labels):

        vector = codebook[codebook_index]

        # Find block position
        block_y = block_index // blocks_per_row
        block_x = block_index % blocks_per_row

        # Starting pixel position
        start_y = block_y * bh
        start_x = block_x * bw

        # Reconstruct the block
        for y in range(bh):

            for x in range(bw):

                for c in range(channels):

                    vector_index = (
                        (y * bw + x) * channels + c
                    )

                    pixel_value = vector[vector_index]

                    image_index = (
                        ((start_y + y) * padded_w
                         + (start_x + x)) * channels + c
                    )

                    reconstructed[image_index] = pixel_value

    # Step 8: Convert reconstructed bytes into an image
    mode = "L" if channels == 1 else "RGB"

    img = Image.frombytes(
        mode,
        (padded_w, padded_h),
        bytes(reconstructed)
    )

    # Step 9: Remove padding
    img = img.crop((0, 0, w, h))

    # Step 10: Save the decompressed image
    img.save(output_path)

    print("-" * 50)
    print("Decompression completed successfully!")
    print(f"Original dimensions : {w} x {h}")
    print(f"Block size          : {bh} x {bw}")
    print(f"Codebook vectors    : {k}")
    print(f"Number of blocks    : {len(labels)}")
    print(f"Output image        : {output_path}")
    print("-" * 50)

    return img


if __name__ == "__main__":

    print("VECTOR QUANTIZATION - DECOMPRESSION")

    codebook_path = input("Codebook file path: ").strip().strip('"')

    compressed_path = input("Compressed data file path: ").strip().strip('"')

    output_path = input(
        "Output image path (default: decompressed.png): "
    ).strip().strip('"')

    if not output_path:
        output_path = "decompressed.png"

    decompress(
        codebook_path,
        compressed_path,
        output_path
    )
