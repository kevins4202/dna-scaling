"""One interface for data sources, split construction, filtering and generation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from .registry import BY_NAME, ROOT, STAGES, source_catalog

class StageBusy(RuntimeError):
    pass

def command(stage, arguments, root=ROOT):
    source = (root/stage.source).resolve()
    if root.resolve() not in source.parents or not source.is_file():
        raise ValueError('Missing or invalid backend: '+str(source))
    executable = 'bash' if source.suffix == '.sh' else sys.executable
    return [executable, str(source), *stage.defaults, *arguments]

def describe(stage):
    return {'name':stage.name,'purpose':stage.purpose,'category':stage.category,'state':stage.state,'device':stage.device,'source':stage.source,'default_arguments':list(stage.defaults),'lock':stage.lock or None,'example':'python -m pipelines.data '+(stage.example or 'run '+stage.name)}

def run_stage(stage, arguments, root=ROOT, dry_run=False):
    if stage.state == 'stopped':
        raise ValueError('This mixed-data job was stopped by the user. Its source is retained for reference; this interface will not restart it.')
    cmd = command(stage, arguments, root)
    if dry_run:
        print(shlex.join(cmd))
        return 0
    lock = None
    try:
        if stage.lock:
            import fcntl
            path = root/stage.lock
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = path.open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise StageBusy('This stage is already queued or running: '+stage.name) from error
        # Keep each registered backend in a separate process with its original
        # __file__, working directory and argument semantics.
        return subprocess.run(cmd, cwd=root, check=False).returncode
    finally:
        if lock is not None:
            lock.close()

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    listing = sub.add_parser('list', help='List current data stages.')
    listing.add_argument('--all', action='store_true', help='Include historical and stopped stages.')
    show = sub.add_parser('show', help='Show a stage without executing its backend.')
    show.add_argument('stage', choices=sorted(BY_NAME))
    sub.add_parser('catalog', help='List all pipeline/support source files as JSON.')
    run = sub.add_parser('run', help='Run one named stage; put backend arguments after --.')
    run.add_argument('--dry-run', action='store_true', help='Print the command without creating outputs or acquiring locks.')
    run.add_argument('stage', choices=sorted(BY_NAME))
    run.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == 'list':
        for stage in STAGES:
            if args.all or stage.state == 'current':
                print(f'{stage.name:25} {stage.category:17} {stage.state:11} {stage.device:3} {stage.purpose}')
        return 0
    if args.action == 'show':
        print(json.dumps(describe(BY_NAME[args.stage]), indent=2))
        return 0
    if args.action == 'catalog':
        print(json.dumps(source_catalog(), indent=2))
        return 0
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    if arguments == ['--help']:
        print(json.dumps(describe(BY_NAME[args.stage]), indent=2))
        return 0
    try:
        return run_stage(BY_NAME[args.stage], arguments, dry_run=args.dry_run)
    except (ValueError, StageBusy) as error:
        parser.error(str(error))
