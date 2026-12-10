
DEFAULT_SYNC_INDEX = 0


def is_world_cams_packet(packet):
    return hasattr(packet, 'timestamps')


def get_sync_timestamp(packet, index=DEFAULT_SYNC_INDEX):
    if (packet is None):
        return None

    if (hasattr(packet, 'timestamps')):
        return int(packet.timestamps[index])

    return getattr(packet, 'timestamp', None)


def get_sync_pose(packet, index=DEFAULT_SYNC_INDEX):
    if (packet is None):
        return None

    if (hasattr(packet, 'poses')):
        return packet.poses[index]

    return getattr(packet, 'pose', None)


def attach_sync_fields(packet, index=DEFAULT_SYNC_INDEX):
    if (packet is None):
        return None

    if (hasattr(packet, 'timestamps')):
        packet.timestamp = get_sync_timestamp(packet, index)

    if (hasattr(packet, 'poses')):
        packet.pose = get_sync_pose(packet, index)

    return packet

