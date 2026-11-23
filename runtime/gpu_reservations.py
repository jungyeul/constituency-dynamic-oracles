"""Shared scheduling lock and memory accounting for cooperating GPU queues."""
import fcntl
from pathlib import Path


class SchedulingLock:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open('a')
        self.held = False

    def acquire(self):
        if self.held:
            raise RuntimeError('Scheduling lock is already held')
        fcntl.flock(self.stream, fcntl.LOCK_EX)
        self.held = True

    def release(self):
        if self.held:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.held = False


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def account_external_reservations(devices, usage, record, is_alive=alive):
    """Physical free memory already excludes usage; deduct only reserved growth."""
    growth = {device['uuid']: 0 for device in devices.values()}
    for entry in record['jobs'].values():
        uuid = entry.get('gpu_uuid')
        pid = entry.get('pid', -1)
        if entry['status'] != 'running' or uuid not in growth or not is_alive(pid):
            continue
        actual_uuid, actual = usage.get(pid, ('', 0))
        growth[uuid] += max(0, entry.get('reservation_mib', 0) - (actual if actual_uuid == uuid else 0))
    for device in devices.values():
        device['physical_free_mib'] = device['free_mib']
        device['external_reserved_growth_mib'] = growth[device['uuid']]
        device['free_mib'] = max(0, device['free_mib'] - growth[device['uuid']])


def reference_job(job):
    if 'reference_job' in job:
        return job['reference_job']
    # Compatibility with manifests created before per-language imports were enabled.
    size = '5k' if 'runs-5k' in Path(job['reference_run']).parts else 'full'
    return f'{size}.{job["language"]}'
