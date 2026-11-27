
import math
import random
from PIL import Image


# ==================== COMPRESSION ====================

def read_image(path):
    img = Image.open(path)
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")

    w, h = img.size
    channels = 1 if img.mode == "L" else 3
    px = img.load()

    pixels = []

    for y in range(h):
        row = []
        for x in range(w):
            p = px[x, y]
            row.append([p] if channels == 1 else list(p))
        pixels.append(row)

    return pixels, w, h, channels


def pad_image(pixels, w, h, bh, bw):
    new_w = w + (-w) % bw
    new_h = h + (-h) % bh

    padded = []

    for y in range(new_h):
        src_row = pixels[min(y, h - 1)]
        row = [src_row[min(x, w - 1)] for x in range(new_w)]
        padded.append(row)

    return padded, new_w, new_h


def image_to_blocks(pixels, w, h, bh, bw):
    blocks = []

    for by in range(0, h, bh):
        for bx in range(0, w, bw):
            vec = []

            for y in range(by, by + bh):
                for x in range(bx, bx + bw):
                    vec.extend(pixels[y][x])

            blocks.append(vec)

    return blocks


def distance(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def nearest(vec, codebook):
    best, best_d = 0, float("inf")

    for i, c in enumerate(codebook):
        d = distance(vec, c)

        if d < best_d:
            best, best_d = i, d

    return best


def train_codebook(vectors, k, iterations=10):
    k = min(k, len(vectors))
    dim = len(vectors[0])

    codebook = [list(map(float, v)) for v in random.sample(vectors, k)]

    labels = [0] * len(vectors)

    for _ in range(iterations):
        new_labels = [nearest(v, codebook) for v in vectors]

        if new_labels == labels:
            break

        labels = new_labels

        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k

        for v, l in zip(vectors, labels):
            counts[l] += 1
            s = sums[l]

            for j in range(dim):
                s[j] += v[j]

        for i in range(k):
            if counts[i] > 0:
                codebook[i] = [x / counts[i] for x in sums[i]]
            else:
                codebook[i] = list(map(float, random.choice(vectors)))

    codebook = [[min(255, max(0, round(x))) for x in c] for c in codebook]

    labels = [nearest(v, codebook) for v in vectors]

    return codebook, labels


def save_codebook(path, codebook, bh, bw, channels):
    data = bytearray()

    data += b"VQCB"
    data += channels.to_bytes(1, "big")
    data += bh.to_bytes(1, "big")
    data += bw.to_bytes(1, "big")
    data += len(codebook).to_bytes(4, "big")

    for c in codebook:
        data += bytes(c)

    with open(path, "wb") as f:
        f.write(data)

    return len(data)


def save_compressed_data(path, labels, w, h, channels, bh, bw, k):
    bits_per_index = max(1, math.ceil(math.log2(k)))

    data = bytearray()

    data += b"VQIX"
    data += w.to_bytes(4, "big")
    data += h.to_bytes(4, "big")
    data += channels.to_bytes(1, "big")
    data += bh.to_bytes(1, "big")
    data += bw.to_bytes(1, "big")
    data += k.to_bytes(4, "big")
    data += len(labels).to_bytes(4, "big")

    buffer, nbits = 0, 0

    for idx in labels:
        buffer = (buffer << bits_per_index) | idx
        nbits += bits_per_index

        while nbits >= 8:
            nbits -= 8
            data.append((buffer >> nbits) & 0xFF)

        buffer &= (1 << nbits) - 1

    if nbits > 0:
        data.append((buffer << (8 - nbits)) & 0xFF)

    with open(path, "wb") as f:
        f.write(data)

    return len(data)


def compress(image_path, block_h, block_w, codebook_size,
             codebook_path="codebook.bin", data_path="compressed.bin"):

    pixels, w, h, channels = read_image(image_path)

    padded, pw, ph = pad_image(pixels, w, h, block_h, block_w)

    vectors = image_to_blocks(padded, pw, ph, block_h, block_w)

    codebook, labels = train_codebook(vectors, codebook_size)

    k = len(codebook)

    cb_size = save_codebook(codebook_path, codebook, block_h, block_w, channels)

    data_size = save_compressed_data(
        data_path, labels, w, h, channels, block_h, block_w, k
    )

    original_size = w * h * channels

    ratio = (cb_size + data_size) / original_size

    print("-" * 50)
    print(f"Image size            : {w} x {h} ({channels} channel(s))")
    print(f"Padded size           : {pw} x {ph}")
    print(f"Block size            : {block_h} x {block_w}")
    print(f"Number of blocks      : {len(vectors)}")
    print(f"Codebook vectors      : {k}")
    print(f"Original size         : {original_size} bytes")
    print(f"Codebook file         : {cb_size} bytes")
    print(f"Compressed data file  : {data_size} bytes")
    print(f"Compression Ratio     : {ratio:.2f}")
    print("-" * 50)

    return ratio


# ==================== DECOMPRESSION ====================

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


# ==================== MAIN MENU ====================

if __name__ == "__main__":

    while True:

        print("\n" + "=" * 50)
        print("       VECTOR QUANTIZATION")
        print("=" * 50)

        print("1. Compress")
        print("2. Decompress")
        print("0. Exit")

        print("=" * 50)

        choice = input("Enter your choice: ")

        if choice == "1":

            print("\n--- COMPRESSION ---")

            path = input("Image path: ").strip().strip('"')

            bh = int(input("Block height: "))

            bw = int(input("Block width : "))

            k = int(input("Number of codebook vectors: "))

            compress(path, bh, bw, k)

        elif choice == "2":

            print("\n--- DECOMPRESSION ---")

            codebook_path = input(
                "Codebook file path: "
            ).strip().strip('"')

            compressed_path = input(
                "Compressed data file path: "
            ).strip().strip('"')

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

        elif choice == "0":

            print("\nExiting program...")
            break

        else:

            print("\nInvalid choice! Please try again.")
