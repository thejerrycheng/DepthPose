
import multiprocessing as mp

import franka_env.spacemouse.ml2ss.ml2ss_mp as ml2ss_mp
import franka_env.spacemouse.ml2ss.ml2ss_mx as ml2ss_mx
import franka_env.spacemouse.ml2ss.ml2ss_world_cams as ml2ss_world_cams


#------------------------------------------------------------------------------
# Interconnect
#------------------------------------------------------------------------------

class _interconnect(ml2ss_mp._interconnect):
    def __init__(self, receiver, buffer_size, event_stop, source_kind, interconnect_wires, sink_wires, timestamp_index=ml2ss_world_cams.DEFAULT_SYNC_INDEX):
        super().__init__(receiver, buffer_size, event_stop, source_kind, interconnect_wires, sink_wires)
        self._timestamp_index = timestamp_index

    def _process_source(self):
        try:
            data = self._source_wires.dout.get_nowait()
        except:
            return

        data = ml2ss_world_cams.attach_sync_fields(data, self._timestamp_index)
        timestamp = None if (data is None) else getattr(data, 'timestamp', None)

        if (timestamp is None):
            self._source_status = False
            self._source_string = None if (data is None) else getattr(data, 'payload', None)
            for sink_wires in self._sink.values():
                sink_wires.event.set()
        else:
            self._frame_stamp += 1
            self._buffer.append(data)

        for sink_wires in self._sink.values():
            if (sink_wires.semaphore is not None):
                sink_wires.semaphore.release()

        self._interconnect_wires.semaphore.acquire()


def _create_interconnect(receiver, buffer_size, source_kind, interconnect_wires, sink_wires, timestamp_index=ml2ss_world_cams.DEFAULT_SYNC_INDEX):
    return _interconnect(receiver, buffer_size, mp.Event(), source_kind, interconnect_wires, sink_wires, timestamp_index)


#------------------------------------------------------------------------------
# Module
#------------------------------------------------------------------------------

class _module:
    def __init__(self, receiver, buffer_size, source_kind, default_sink_semaphore, timestamp_index=ml2ss_world_cams.DEFAULT_SYNC_INDEX):
        self._interconnect_wires = ml2ss_mp._create_interface_interconnect()
        self._default_sink_wires = ml2ss_mp._create_interface_sink_default(default_sink_semaphore)
        self._interconnect = _create_interconnect(receiver, buffer_size, source_kind, self._interconnect_wires, self._default_sink_wires, timestamp_index)
        self._default_sink = ml2ss_mp._create_sink(self._default_sink_wires, self._interconnect_wires)

    def start(self):
        self._interconnect.start()

    def stop(self):
        self._interconnect.stop()
        self._interconnect.join()

    def attach_sink(self, sink_din, sink_dout, sink_semaphore, sink_event):
        sink_wires = ml2ss_mp._create_interface_sink(sink_din, sink_dout, sink_semaphore, sink_event)
        sink = ml2ss_mp._create_sink(sink_wires, self._interconnect_wires)
        self._interconnect.attach_sink(sink_wires)
        return sink

    def get_default_sink(self):
        return self._default_sink


#------------------------------------------------------------------------------
# Producer
#------------------------------------------------------------------------------

class producer(ml2ss_mp.producer):
    def initialize(self, port, buffer_size=512, source_kind=ml2ss_mx.SourceKind.MP, default_sink_semaphore=None, timestamp_index=ml2ss_world_cams.DEFAULT_SYNC_INDEX):
        self._producer[port] = _module(self._rx[port], buffer_size, source_kind, default_sink_semaphore, timestamp_index)


#------------------------------------------------------------------------------
# Stream
#------------------------------------------------------------------------------

class stream(ml2ss_mp.stream):
    def __init__(self, rx, buffer_size=512, source_kind=ml2ss_mx.SourceKind.MP, semaphore=None, timestamp_index=ml2ss_world_cams.DEFAULT_SYNC_INDEX):
        super().__init__(rx, buffer_size, source_kind, semaphore)
        self.timestamp_index = timestamp_index

    def open(self):
        self._tag = self.rx.port

        self._producer = producer()
        self._producer.configure(self._tag, self.rx)
        self._producer.initialize(self._tag, self.buffer_size, self.source_kind, self.semaphore, self.timestamp_index)
        self._producer.start(self._tag)

        self._consumer = ml2ss_mp.consumer()
        self._sink = self._consumer.get_default_sink(self._producer, self._tag)
        self._safs = self._sink.get_attach_response()
