"""Run one frozen experiment stage and record its exit code durably."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--script', required=True)
    parser.add_argument('--reservation-mib', type=int, default=0)
    parser.add_argument('--exit-record', type=Path, required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    code = 1
    try:
        if args.reservation_mib:
            import torch
            budget = max(512, args.reservation_mib - 768) * 1024**2
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(budget / total, .98), 0)
        source = args.source.resolve()
        sys.path.insert(0, str(source / 'vendor/stanza'))
        sys.path.insert(0, str(source / 'support/spmrl'))
        sys.path.insert(0, str(source / 'scripts'))
        script = source / args.script
        arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
        sys.argv = [str(script), *arguments]
        runpy.run_path(str(script), run_name='__main__')
        code = 0
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 1
    except BaseException:
        traceback.print_exc()
    finally:
        temporary = args.exit_record.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(exitcode=code, pid=os.getpid())) + '\n')
        temporary.replace(args.exit_record)
    return code


if __name__ == '__main__':
    sys.exit(main())
