"""Run full-data TD jobs whenever memory fits alongside the active BU batch."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.gpu_reservations import SchedulingLock, account_external_reservations, reference_job

MEMORY_ERRORS = ('out of memory', 'outofmemoryerror', 'cublas_status_alloc_failed', 'cudnn_status_alloc_failed')


def now():
    return datetime.now(timezone.utc).isoformat()


def save(file, value):
    temporary = file.with_suffix(file.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(file)


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def capacity(free, reservations, usage, headroom):
    return max(0, free - headroom - sum(max(0, reserved - usage.get(job, 0))
                                        for job, reserved in reservations.items()))


def query_gpus(selected):
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,memory.total',
                                    '--format=csv,noheader,nounits'], text=True)
    devices = {}
    for row in rows.splitlines():
        index, uuid, free, total = [part.strip() for part in row.split(',')]
        if int(index) in selected:
            devices[int(index)] = dict(index=int(index), uuid=uuid, free_mib=int(free), total_mib=int(total))
    if set(devices) != set(selected):
        raise ValueError('A configured GPU is missing')
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory',
                                    '--format=csv,noheader,nounits'], text=True)
    usage = {}
    for row in rows.splitlines():
        parts = [part.strip() for part in row.split(',')]
        if len(parts) == 3 and parts[0].isdigit() and parts[2].isdigit():
            usage[int(parts[0])] = (parts[1], int(parts[2]))
    return devices, usage


def command_for(job, stage, manifest):
    output = Path(manifest['runs']) / 'static' / job['system'] / job['language'] / 'seed_1111'
    if stage == 'scoring':
        return 'scripts/score_runs.py', ['--runs', manifest['runs'], '--scorers', manifest['scorers'],
                                       '--systems', job['system'], '--datasets', job['language']]
    arguments = ['--language', job['language'], '--data', job['data'], '--output', str(output)]
    if job['system'] == 'bu':
        return 'runtime/import_bu.py', arguments + ['--reference-run', job['reference_run']]
    arguments += ['--system', 'td', '--device', 'cuda:0']
    if (output / 'run.json').exists():
        arguments.append('--resume')
    return 'scripts/spmrl_static.py', arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    root = Path(manifest['queue'])
    source = Path(manifest['source'])
    for name, expected in manifest['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen source changed in {name}')
    for name, expected in manifest['data_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Full-data input changed in {name}')
    lock = (root / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_file = root / 'status.json'
    identity = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if status_file.exists():
        if not args.resume:
            raise ValueError('Queue already exists. Use --resume.')
        state = json.loads(status_file.read_text())
        if state['manifest_sha256'] != identity:
            raise ValueError('Queue manifest changed')
    else:
        state = dict(status='queued', started_utc=now(), manifest_sha256=identity,
                     jobs={job['id']: dict(status='queued', stage='run', attempts={},
                            reservation_mib=job['reservation_mib']) for job in manifest['jobs']})
    jobs = {job['id']: job for job in manifest['jobs']}
    active = {}
    for name, entry in state['jobs'].items():
        if entry['status'] == 'running':
            if alive(entry['pid']):
                command = Path(f'/proc/{entry["pid"]}/cmdline').read_bytes()
                if str(root).encode() not in command or b'worker.py' not in command:
                    raise ValueError('Cannot identify an existing queue worker')
                active[name] = dict(process=None, log=None)
            else:
                entry['status'] = 'queued'
    scheduling_lock = SchedulingLock(manifest.get('scheduling_lock', str(root.parent / 'spmrl-gpu-scheduling.lock')))
    state['supervisor_pid'] = os.getpid()
    save(status_file, state)
    while True:
        for name, worker in list(active.items()):
            entry = state['jobs'][name]
            if worker['process'] is not None:
                code = worker['process'].poll()
                if code is None:
                    continue
            else:
                if alive(entry['pid']):
                    continue
                exit_file = Path(entry['exit_record'])
                code = json.loads(exit_file.read_text())['exitcode'] if exit_file.exists() else 1
            if worker['log'] is not None:
                worker['log'].close()
            del active[name]
            if code == 0:
                if entry['stage'] == 'run':
                    entry.update(status='queued', stage='scoring', reservation_mib=0)
                else:
                    entry.update(status='complete', completed_utc=now())
            else:
                diagnostic = Path(entry['log_path']).read_text(errors='replace').lower()
                if jobs[name]['system'] == 'td' and entry['stage'] == 'run' and any(term in diagnostic for term in MEMORY_ERRORS):
                    entry['reservation_mib'] = max(entry['reservation_mib'] + 1024, int(entry['reservation_mib'] * 1.5))
                    entry.update(status='queued', retry_after=time.time() + 30, last_error='GPU memory retry')
                else:
                    entry.update(status='failed', error=f'Worker exited {code}', failed_utc=now())
        scheduling_lock.acquire()
        try:
            devices, usage = query_gpus(manifest['gpus'])
            bu_state = json.loads(Path(manifest['bu_status']).read_text())
            if manifest.get('coordinated_bu_required') and bu_state['status'] not in ('complete', 'finished_with_failures'):
                if bu_state.get('reservation_peer') != str(status_file) or not alive(bu_state.get('supervisor_pid', -1)):
                    raise RuntimeError('waiting for the BU supervisor to share GPU reservations')
            account_external_reservations(devices, usage, bu_state)
        except Exception as error:
            state.update(status='waiting', waiting_reason=str(error), updated_utc=now())
            save(status_file, state)
            scheduling_lock.release()
            time.sleep(manifest['poll_seconds'])
            continue
        for gpu in devices.values():
            reserved = {name: state['jobs'][name]['reservation_mib'] for name in active
                        if state['jobs'][name].get('gpu_uuid') == gpu['uuid']}
            used = {name: usage.get(state['jobs'][name]['pid'], ('', 0))[1] for name in reserved}
            gpu['available_mib'] = capacity(gpu['free_mib'], reserved, used, manifest['headroom_mib'])
            for name, value in used.items():
                state['jobs'][name]['peak_gpu_used_mib'] = max(state['jobs'][name].get('peak_gpu_used_mib', 0), value)
        state.pop('waiting_reason', None)
        pending = sorted((name for name, entry in state['jobs'].items() if entry['status'] == 'queued'),
                         key=lambda name: (state['jobs'][name]['stage'] != 'scoring', jobs[name]['system'] != 'bu',
                                           jobs[name]['training_trees']))
        for name in pending:
            job, entry = jobs[name], state['jobs'][name]
            if job['system'] == 'bu' and entry['stage'] == 'run':
                reference = bu_state['jobs'].get(reference_job(job), {})
                if reference.get('status') == 'failed':
                    entry.update(status='failed', error='Reference BU job failed')
                    continue
                if reference.get('status') != 'complete':
                    entry['waiting_reason'] = 'waiting for this language BU reference to complete'
                    continue
            if time.time() < entry.get('retry_after', 0):
                continue
            needs_gpu = job['system'] == 'td' and entry['stage'] == 'run'
            gpu = None
            if needs_gpu:
                candidates = [gpu for gpu in devices.values() if gpu['available_mib'] >= entry['reservation_mib']]
                if not candidates:
                    if entry['reservation_mib'] > max(gpu['total_mib'] for gpu in devices.values()) - manifest['headroom_mib']:
                        entry.update(status='failed', error='Memory reservation exceeds GPU capacity')
                    else:
                        entry['waiting_reason'] = 'waiting for free GPU memory'
                    continue
                gpu = max(candidates, key=lambda item: item['available_mib'])
            elif sum(not state['jobs'][key].get('gpu_uuid') for key in active) >= manifest['cpu_slots']:
                continue
            script, arguments = command_for(job, entry['stage'], manifest)
            attempt = entry['attempts'].get(entry['stage'], 0) + 1
            log_file = root / 'logs' / f'{name}.{entry["stage"]}.attempt-{attempt}.log'
            exit_file = log_file.with_suffix('.exit.json')
            command = [manifest['python'], '-u', '-B', str(source / 'runtime/worker.py'),
                       '--source', str(source), '--script', script, '--exit-record', str(exit_file),
                       '--reservation-mib', str(entry['reservation_mib'] if needs_gpu else 0), '--', *arguments]
            env = os.environ | {'CUDA_VISIBLE_DEVICES': gpu['uuid'] if gpu else '', 'OMP_NUM_THREADS': '2',
                                'MKL_NUM_THREADS': '2', 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
            stream = log_file.open('w')
            process = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            active[name] = dict(process=process, log=stream)
            entry['attempts'][entry['stage']] = attempt
            entry.update(status='running', pid=process.pid, gpu_uuid=gpu['uuid'] if gpu else None,
                         physical_gpu=gpu['index'] if gpu else None, log_path=str(log_file),
                         exit_record=str(exit_file), started_stage_utc=now())
            entry.pop('waiting_reason', None)
            if gpu:
                gpu['available_mib'] -= entry['reservation_mib']
            event = dict(time=now(), job=name, stage=entry['stage'], gpu=entry['physical_gpu'], pid=process.pid)
            with (root / 'events.jsonl').open('a') as events:
                events.write(json.dumps(event) + '\n')
            print(json.dumps(event), flush=True)
        state.update(status='running' if active else 'queued', updated_utc=now(), gpus=list(devices.values()),
                     active_jobs=list(active), regimes=['full'], seed=1111)
        if all(entry['status'] in ('complete', 'failed') for entry in state['jobs'].values()):
            state['status'] = 'complete' if all(entry['status'] == 'complete' for entry in state['jobs'].values()) else 'finished_with_failures'
            state['finished_utc'] = now()
            save(status_file, state)
            scheduling_lock.release()
            aggregate = subprocess.run([manifest['python'], '-B', str(source / 'scripts/aggregate_results.py'),
                                        '--runs', manifest['runs'], '--output', manifest['results']], cwd=source)
            state['aggregation_exitcode'] = aggregate.returncode
            save(status_file, state)
            return
        save(status_file, state)
        scheduling_lock.release()
        time.sleep(manifest['poll_seconds'])


if __name__ == '__main__':
    main()
