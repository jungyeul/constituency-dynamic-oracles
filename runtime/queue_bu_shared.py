"""Resume the unchanged reference BU supervisor with shared GPU reservations."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.gpu_reservations import SchedulingLock, account_external_reservations, alive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--td-status', type=Path, required=True)
    parser.add_argument('--scheduling-lock', type=Path, required=True)
    parser.add_argument('--attach', action='store_true', help='Replace only the supervisor, adopting its live workers')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    status_file = Path(manifest['output']) / 'status.json'
    if args.attach:
        state = json.loads(status_file.read_text())
        if state['status'] in ('complete', 'finished_with_failures'):
            return
        pid = state['supervisor_pid']
        if alive(pid):
            command = Path(f'/proc/{pid}/cmdline').read_bytes()
            if str(args.manifest).encode() not in command or b'queue_b' not in command:
                raise ValueError('Cannot identify the BU supervisor; no process was stopped')
            if b'queue_bu_shared.py' in command and str(args.td_status).encode() in command:
                print(json.dumps(dict(supervisor_pid=pid, already_coordinated=True)))
                return
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 15
            while alive(pid):
                if time.monotonic() > deadline:
                    raise RuntimeError('BU supervisor has not stopped; its workers were left running')
                time.sleep(0.1)
        log_file = Path(manifest['output']) / 'shared-supervisor.log'
        with log_file.open('a') as log:
            process = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                '--manifest', str(args.manifest), '--td-status', str(args.td_status),
                '--scheduling-lock', str(args.scheduling_lock)], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (Path(manifest['output']) / 'supervisor.pid').write_text(str(process.pid) + '\n')
        print(json.dumps(dict(supervisor_pid=process.pid, previous_supervisor_pid=pid,
                              log=str(log_file), workers_preserved=True)))
        return
    source = Path(manifest['source']) / 'runtime/queue_bare_word.py'
    spec = importlib.util.spec_from_file_location('reference_bu_queue', source)
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    lock = SchedulingLock(args.scheduling_lock)
    original_query, original_save = queue.query_gpus, queue.save

    def query(selected):
        lock.acquire()
        try:
            devices, usage = original_query(selected)
            account_external_reservations(devices, usage, json.loads(args.td_status.read_text()))
            return devices, usage
        except BaseException:
            lock.release()
            raise

    def save(path, data):
        if Path(path) == status_file:
            data['reservation_peer'] = str(args.td_status)
            data['scheduling_lock'] = str(args.scheduling_lock)
        original_save(path, data)
        if Path(path) == status_file:
            lock.release()

    queue.query_gpus, queue.save = query, save
    sys.argv = [str(source), '--manifest', str(args.manifest), '--resume']
    try:
        queue.main()
    finally:
        lock.release()


if __name__ == '__main__':
    main()
