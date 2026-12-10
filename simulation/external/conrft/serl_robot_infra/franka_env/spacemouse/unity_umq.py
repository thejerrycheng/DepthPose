import threading

import franka_env.spacemouse.ml2ss.ml2ss as ml2ss
import franka_env.spacemouse.ml2ss.ml2ss_lnm as ml2ss_lnm


class SharedUnityUMQ:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.client = None
        self.lock = threading.Lock()

    def open(self):
        with self.lock:
            if self.client is None:
                self.client = ml2ss_lnm.ipc_umq(self.host, self.port)
                self.client.open()
        return self

    def send(self, command_id, data, wait_for_response=True):
        with self.lock:
            if self.client is None:
                self.client = ml2ss_lnm.ipc_umq(self.host, self.port)
                self.client.open()

            buffer = ml2ss.umq_command_buffer()
            buffer.add(command_id, data)
            try:
                self.client.push(buffer)
                if wait_for_response:
                    return self.client.pull(buffer)
                return None
            except Exception:
                self._close_unlocked()
                raise

    def close(self):
        with self.lock:
            self._close_unlocked()

    def _close_unlocked(self):
        if self.client is not None:
            self.client.close()
            self.client = None


_shared_umq_by_endpoint = {}
_shared_umq_lock = threading.Lock()


def get_shared_unity_umq(host, port):
    key = (host, int(port))
    with _shared_umq_lock:
        if key not in _shared_umq_by_endpoint:
            _shared_umq_by_endpoint[key] = SharedUnityUMQ(host, int(port))
        return _shared_umq_by_endpoint[key]
