import sys
import threading

import pytest

from mozi import rt_threads

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="kernel thread names are Linux-only")


def _comm(native_id):
    with open(f"/proc/self/task/{native_id}/comm") as handle:
        return handle.read().strip()


def test_name_threads_writes_kernel_names_of_control_threads_only():
    release = threading.Event()
    threads = [threading.Thread(target=release.wait, name=name, daemon=True)
               for name in ("Bridge.read_loop", "mozi-sender", "unrelated-worker")]
    for thread in threads:
        thread.start()
    try:
        result = rt_threads.name_threads()
        assert _comm(threads[0].native_id) == "mozi-bridge-rx"
        assert _comm(threads[1].native_id) == "mozi-sender"
        assert _comm(threads[2].native_id) not in rt_threads.RT_THREAD_NAMES.values()
        assert result["mozi-bridge-rx"]["tid"] == threads[0].native_id
        assert result["mozi-sender"]["policy"] in ("other", "fifo", "rr", "batch", "idle")
        assert "unrelated-worker" not in result
        assert rt_threads.name_threads().keys() == result.keys()  # idempotent
    finally:
        release.set()
        for thread in threads:
            thread.join()


def test_kernel_names_fit_comm_limit():
    assert all(len(comm) <= 15 for comm in rt_threads.RT_THREAD_NAMES.values())
