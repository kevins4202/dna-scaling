import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from pipelines.data.cli import StageBusy, run_stage
from pipelines.data.fetch import download
from pipelines.data.inspect_source import inspect_archive
from pipelines.data.registry import ROOT, STAGES, Stage, source_catalog

class Response(io.BytesIO):
    def __init__(self,data,status=200,headers=None):
        super().__init__(data);self.status=status;self.headers=headers or {}

class DataInterfaceTests(unittest.TestCase):
    def test_registered_backends_exist(self):
        for stage in STAGES:self.assertTrue((ROOT/stage.source).is_file(),stage.source)
        names={r['path'] for r in source_catalog()}
        for stage in STAGES:self.assertIn(stage.source,names)

    def test_list_and_show_do_not_import_gpu_dependencies(self):
        for args in [('list',),('show','gtdb-100m')]:
            r=subprocess.run([sys.executable,'-m','pipelines.data',*args],cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertNotIn('torch',r.stderr)
            self.assertIn('gtdb-100m',r.stdout)

    def test_backend_arguments_and_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'tool.py').write_text("import sys,json,pathlib;pathlib.Path('received.json').write_text(json.dumps(sys.argv[1:]))\n")
            stage=Stage('test','tool.py','test','test',defaults=('--fixed','value'))
            self.assertEqual(run_stage(stage,['a b','$(literal)'],root=root),0)
            self.assertEqual(json.loads((root/'received.json').read_text()),['--fixed','value','a b','$(literal)'])

    def test_dry_run_has_no_filesystem_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tool.py').write_text('raise RuntimeError("must not run")\n')
            stage=Stage('test','tool.py','test','test',lock='logs/work.lock')
            with patch('builtins.print'):self.assertEqual(run_stage(stage,[],root=root,dry_run=True),0)
            self.assertFalse((root/'logs').exists())

    def test_live_preparation_lock_prevents_duplicate_work(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tool.py').write_text('raise RuntimeError("must not run")\n')
            stage=Stage('test','tool.py','test','test',lock='work.lock')
            with (root/'work.lock').open('a') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(StageBusy):run_stage(stage,[],root=root)

    def test_stopped_mixed_job_is_reference_only(self):
        with self.assertRaises(ValueError):run_stage(next(s for s in STAGES if s.state=='stopped'),[],dry_run=True)

    def test_source_cannot_escape_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(ValueError):run_stage(Stage('test','../outside.py','test','test'),[],root=root)

class FetchTests(unittest.TestCase):
    def test_valid_existing_file_does_not_use_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input';p.write_bytes(b'abc')
            with patch('urllib.request.urlopen',side_effect=AssertionError('network')):
                download('https://example.invalid',p,hashlib.sha256(b'abc').hexdigest())

    def test_existing_mismatch_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input';p.write_bytes(b'keep')
            with self.assertRaises(ValueError):download('https://example.invalid',p,'0'*64)
            self.assertEqual(p.read_bytes(),b'keep')

    def test_http_range_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input';p.with_name('input.part').write_bytes(b'abc')
            def response(request,timeout):
                self.assertEqual(request.get_header('Range'),'bytes=3-')
                return Response(b'def',206,{'Content-Range':'bytes 3-5/6'})
            with patch('urllib.request.urlopen',side_effect=response):download('https://example.invalid',p,hashlib.sha256(b'abcdef').hexdigest(),6)
            self.assertEqual(p.read_bytes(),b'abcdef')

    def test_server_ignoring_range_restarts_partial_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input';p.with_name('input.part').write_bytes(b'abc')
            with patch('urllib.request.urlopen',return_value=Response(b'abcdef')):download('https://example.invalid',p,hashlib.sha256(b'abcdef').hexdigest(),6)
            self.assertEqual(p.read_bytes(),b'abcdef')

    def test_bad_download_never_becomes_final_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input'
            with patch('urllib.request.urlopen',return_value=Response(b'bad')):
                with self.assertRaises(ValueError):download('https://example.invalid',p,'0'*64)
            self.assertFalse(p.exists());self.assertTrue(p.with_name('input.part').exists())

    def test_complete_partial_promotes_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input';p.with_name('input.part').write_bytes(b'abc')
            with patch('urllib.request.urlopen',side_effect=AssertionError('network')):download('https://example.invalid',p,hashlib.sha256(b'abc').hexdigest(),3)
            self.assertEqual(p.read_bytes(),b'abc')

class InspectionTests(unittest.TestCase):
    def test_bounded_gzip_fasta_inspection_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'genomes.tar';raw=gzip.compress(b'>contig1\nACGTNN\n>contig2\nGG\n')
            with tarfile.open(p,'w') as tar:
                member=tarfile.TarInfo('GCA_000001.1.fasta.gz');member.size=len(raw);tar.addfile(member,io.BytesIO(raw))
            before=p.read_bytes();r=inspect_archive(p,1,1)
            self.assertEqual(r['sample_genomes'][0]['bases'],8)
            self.assertEqual(r['sample_genomes'][0]['contigs'],2)
            self.assertEqual(r['sample_genomes'][0]['non_acgt_bases'],2)
            self.assertAlmostEqual(r['sample_genomes'][0]['gc_fraction_of_acgt'],4/6)
            self.assertEqual(p.read_bytes(),before)
            child=subprocess.run([sys.executable,'-m','pipelines.data','run','gtdb-inspect','--','--archive',str(p),'--members','1','--samples','1'],cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(child.returncode,0,child.stderr)
            self.assertEqual(json.loads(child.stdout)['sample_genomes'][0]['bases'],8)

if __name__=='__main__':unittest.main()
