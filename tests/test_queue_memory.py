"""Checks for concurrency between the reference BU queue and the TD queue."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.gpu_reservations import account_external_reservations, reference_job, SchedulingLock
from runtime.import_bu import available_splits


class QueueMemoryTests(unittest.TestCase):
    def test_bu_test_exports_do_not_require_optional_dev_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                available_splits(root)
            (root / 'test.reference.mrg').write_text('(TOP (NN word))\n')
            self.assertEqual(available_splits(root), ('test',))
            (root / 'dev.reference.mrg').write_text('(TOP (NN word))\n')
            self.assertEqual(available_splits(root), ('dev', 'test'))

    def test_external_growth_is_deducted_once(self):
        devices = {0: dict(uuid='gpu0', free_mib=20000)}
        record = {'jobs': {'bu': dict(status='running', pid=17, gpu_uuid='gpu0', reservation_mib=7500)}}
        account_external_reservations(devices, {17: ('gpu0', 2000)}, record, is_alive=lambda pid: True)
        self.assertEqual(devices[0]['free_mib'], 14500)
        self.assertEqual(devices[0]['physical_free_mib'], 20000)
        self.assertEqual(devices[0]['external_reserved_growth_mib'], 5500)

    def test_completed_cpu_and_dead_workers_do_not_reserve(self):
        devices = {0: dict(uuid='gpu0', free_mib=20000)}
        record = {'jobs': {
            'complete': dict(status='complete', pid=1, gpu_uuid='gpu0', reservation_mib=7500),
            'cpu': dict(status='running', pid=2, gpu_uuid=None, reservation_mib=7500),
            'dead': dict(status='running', pid=3, gpu_uuid='gpu0', reservation_mib=7500),
        }}
        account_external_reservations(devices, {}, record, is_alive=lambda pid: pid != 3)
        self.assertEqual(devices[0]['free_mib'], 20000)

    def test_reference_alias_uses_completed_train5k_without_a_new_5k_job(self):
        self.assertEqual(reference_job(dict(language='hebrew', reference_run='/batch/runs-5k/hebrew/1111')), '5k.hebrew')
        self.assertEqual(reference_job(dict(language='german', reference_run='/batch/runs-full/german/1111')), 'full.german')

    def test_lock_excludes_another_scheduler(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scheduling.lock'
            lock = SchedulingLock(path)
            lock.acquire()
            script = 'import fcntl,sys; f=open(sys.argv[1],"a"); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)'
            self.assertNotEqual(subprocess.run([sys.executable, '-c', script, str(path)], capture_output=True).returncode, 0)
            lock.release()
            self.assertEqual(subprocess.run([sys.executable, '-c', script, str(path)], capture_output=True).returncode, 0)
            lock.stream.close()

    def test_bu_adapter_keeps_reference_source_and_commits_under_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'source/runtime').mkdir(parents=True)
            reference = root / 'source/runtime/queue_bare_word.py'
            reference.write_text('''
import argparse, json, fcntl
from pathlib import Path
def query_gpus(selected):
    return {0: dict(uuid='gpu0', free_mib=20000)}, {17: ('gpu0', 3000)}
def save(path, data):
    path.write_text(json.dumps(data))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    m=json.loads(Path(a.manifest).read_text()); root=Path(m['output'])
    devices, usage=query_gpus([0])
    probe=(root/'shared.lock').open('a')
    try:
        fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise AssertionError('Shared lock was released before state commit')
    except BlockingIOError:
        pass
    save(root/'status.json',dict(jobs={},gpus=devices,status='complete'))
''')
            digest = hashlib.sha256(reference.read_bytes()).hexdigest()
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(source=str(root/'source'), output=str(root))))
            peer = root / 'td.json'
            peer.write_text(json.dumps({'jobs': {'td': dict(status='running', pid=17, gpu_uuid='gpu0', reservation_mib=8000)}}))
            # This fixture uses the current process, so /proc liveness works on the deployment server.
            import os
            record=json.loads(peer.read_text()); record['jobs']['td']['pid']=os.getpid(); peer.write_text(json.dumps(record))
            reference.write_text(reference.read_text().replace("{17: ('gpu0', 3000)}", "{"+str(os.getpid())+": ('gpu0', 3000)}"))
            digest = hashlib.sha256(reference.read_bytes()).hexdigest()
            if not Path('/proc/self/stat').exists():
                self.skipTest('BU adapter liveness requires the Linux deployment host')
            result = subprocess.run([sys.executable, str(ROOT/'runtime/queue_bu_shared.py'),
                '--manifest', str(manifest), '--td-status', str(peer), '--scheduling-lock', str(root/'shared.lock')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            state=json.loads((root/'status.json').read_text())
            self.assertEqual(state['gpus']['0']['free_mib'], 15000)
            self.assertEqual(state['reservation_peer'], str(peer))
            self.assertEqual(hashlib.sha256(reference.read_bytes()).hexdigest(), digest)


if __name__ == '__main__':
    unittest.main()
