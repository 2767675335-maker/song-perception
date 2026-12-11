"""Read a few front-camera JPEG messages directly from an indexed ROS 2 MCAP."""
import argparse
from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from evaluate_lane_holdout import ROOT, SIZE, dump


MAGIC = b'\x89MCAP0\r\n'
TOPIC = '/front_120/image_processed'


def record(source):
    opcode, length = struct.unpack('<BQ', source.read(9))
    return opcode, length


def string(buffer, offset):
    size, = struct.unpack_from('<I', buffer, offset)
    end = offset + 4 + size
    return buffer[offset+4:end].decode('utf-8'), end


def chunk_index(source, target):
    source.seek(0)
    if source.read(len(MAGIC)) != MAGIC:
        raise ValueError('Missing MCAP header')
    source.seek(-37, 2)
    end = source.tell()
    if record(source) != (2, 20):
        raise ValueError('Missing MCAP footer')
    start, _, _ = struct.unpack('<QQI', source.read(20))
    if not 8 < start < end:
        raise ValueError('Missing MCAP summary')
    source.seek(start)
    channels, candidates = set(), []
    while source.tell() < end:
        opcode, length = record(source)
        position = source.tell()
        if opcode == 4:
            body = source.read(length)
            topic, _ = string(body, 4)
            if topic == TOPIC:
                channels.add(struct.unpack_from('<H', body)[0])
        elif opcode == 8:
            body = source.read(length)
            first, last, chunk_at, _ = struct.unpack_from('<QQQQ', body)
            if first-160_000_000 <= target <= last+160_000_000:
                index_bytes, = struct.unpack_from('<I', body, 32)
                indices = list(struct.iter_unpack('<HQ', body[36:36+index_bytes]))
                candidates.append((chunk_at, indices))
        source.seek(position+length)
    if not channels or not candidates:
        raise ValueError('Camera topic or requested timestamp is missing from indexed MCAP')
    return [(chunk_at, message_at, channel) for chunk_at, entries in candidates
            for channel, message_at in entries if channel in channels]


def crop_at(source, timestamp):
    choices = []
    for chunk_at, index_at, channel in chunk_index(source, timestamp):
        source.seek(index_at)
        opcode, length = record(source)
        body = source.read(length)
        indexed_channel, index_bytes = struct.unpack_from('<HI', body)
        if opcode != 7 or indexed_channel != channel or index_bytes != length-6:
            raise ValueError('Invalid camera message index')
        choices.extend((abs(time-timestamp), time, chunk_at, offset, channel)
                       for time, offset in struct.iter_unpack('<QQ', body[6:]))
    delta, expected, chunk_at, offset, channel = min(choices)
    if delta > 160_000_000:
        raise ValueError('No near camera frame')
    source.seek(chunk_at)
    opcode, _ = record(source)
    _, _, _, _, compression_size = struct.unpack('<QQQII', source.read(32))
    if opcode != 6 or compression_size:
        raise ValueError('The selected message needs an uncompressed MCAP chunk')
    source.seek(8+offset, 1)
    opcode, length = record(source)
    camera_channel, _, time, _ = struct.unpack('<HIQQ', source.read(22))
    if opcode != 5 or camera_channel != channel or time != expected:
        raise ValueError('Camera message does not match index')
    message = source.read(length-22)
    if message[:2] != b'\x00\x01':
        raise ValueError('Expected little-endian CDR')
    _, position = string(message, 12)  # CDR header and sensor timestamp precede frame_id.
    pixel_format, position = string(message, (position+3)&~3)
    position = (position+3)&~3
    size, = struct.unpack_from('<I', message, position)
    compressed = message[position+4:position+4+size]
    if len(compressed) != size or not pixel_format.rstrip('\x00') or not compressed.startswith(b'\xff\xd8'):
        raise ValueError('Expected an intact compressed JPEG message')
    return time, compressed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--files', nargs='+', required=True, type=int)
    parser.add_argument('--fractions', nargs='+', required=True, type=float)
    args = parser.parse_args()
    bag, output = args.bag.resolve(), args.output.resolve()
    if output.parent != ROOT/'data/processed' or output.exists():
        parser.error('Use a new directory under Song/data/processed')
    if any(not 0 < fraction < 1 for fraction in args.fractions) or min(args.files) < 0:
        parser.error('Use positive fractions below one and nonnegative file indices')
    metadata = (bag/'metadata.yaml').read_bytes()
    files = yaml.safe_load(metadata)['rosbag2_bagfile_information']['files']
    frames, seen = [], set()
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)/output.name
        (staging/'images').mkdir(parents=True)
        for index in args.files:
            info = files[index]
            path = (bag/info['path']).resolve()
            if path.parent != bag:
                raise ValueError('MCAP file escaped its source directory')
            with path.open('rb') as stream:
                for fraction in args.fractions:
                    requested = (info['starting_time']['nanoseconds_since_epoch']
                                 + round(info['duration']['nanoseconds'] * fraction))
                    time, raw = crop_at(stream, requested)
                    source_hash = sha256(raw).hexdigest()
                    if source_hash in seen:
                        continue
                    seen.add(source_hash)
                    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError('Cannot decode camera message')
                    frame = f'M{len(frames)+1:02d}'
                    relative = f'images/{frame}.png'
                    resized = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
                    if not cv2.imwrite(str(staging/relative), resized):
                        raise OSError(relative)
                    frames.append({'frame': frame, 'clip': files[0]['path'].removesuffix('_0.mcap'),
                                   'source_file': path.name, 'timestamp_ns': time, 'topic': TOPIC,
                                   'source_sha256': source_hash, 'image': relative,
                                   'image_sha256': sha256((staging/relative).read_bytes()).hexdigest(),
                                   'source_dimensions': list(image.shape[1::-1])})
        manifest = {'image_size': SIZE, 'metadata_sha256': sha256(metadata).hexdigest(),
                    'selection': 'Fixed positions within files. No predictions used for sampling.', 'frames': frames}
        (staging/'manifest.json').write_text(dump(manifest))
        staging.rename(output)
    print(f'Extracted {len(frames)} unique camera messages without copying point clouds')


if __name__ == '__main__':
    main()
