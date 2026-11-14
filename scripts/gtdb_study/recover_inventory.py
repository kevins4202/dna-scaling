"""Reuse the fully extracted archive after recording three upstream missing assemblies."""
import hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/gtdb-study-v1';OUT=ROOT/'reports/gtdb-5m-lr-v1'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 assert not (OUT/'dataset.json').exists() and not (OUT/'archive-complete.json').exists()
 lookup={r['assembly']:r for s in ['train','validation','test'] for r in map(json.loads,(ROOT/f'reports/gtdb-study-v1/{s}-genomes.jsonl').read_text().splitlines())}
 inventory=[json.loads(x) for x in (DATA/'inventory.jsonl.tmp').read_text().splitlines()]
 seen={g['assembly'] for g in inventory}
 assert len(inventory)==len(seen)==28174
 missing=set(lookup)-seen
 assert missing=={'GCF_026712145.1','GCF_031157395.1','GCF_031157455.1'}
 with tarfile.open(DATA/'v220_update.tar','r:') as archive:
  members=[m.name for m in archive if m.isfile()]
 assert len(members)==len(seen) and set(members)=={g['member'] for g in inventory}
 archive_sha=sha(DATA/'v220_update.tar')
 assert archive_sha=='57d25bddde11265e087938d377ba9be43ed1dc997670a232821e96b2cab97814'
 # Every member reached the end of the prior extraction; only its final coverage assertion failed.
 for name,split in [('training-candidates.jsonl','train'),('heldout-candidates.jsonl',None)]:
  with (DATA/(name+'.tmp')).open() as f:
   for line in f:
    r=json.loads(line);assert r['assembly'] in seen
    assert r['split']==lookup[r['assembly']]['split']
    assert len(r['text'])==(4097 if r['split']=='train' else 4096)
 coverage={'metadata_genomes':len(lookup),'archive_genomes':len(seen),'unavailable_assemblies':[lookup[g] for g in sorted(missing)],'policy':'Keep original split assignments; unavailable sequences are ineligible. No resplit or replacement from another split.'}
 (OUT/'archive-coverage.json').write_text(json.dumps(coverage,indent=2,sort_keys=True)+'\n')
 names=['inventory.jsonl','training-candidates.jsonl','heldout-candidates.jsonl']
 for name in names:(DATA/(name+'.tmp')).replace(DATA/name)
 cached={'genomes':len(seen),'archive_sha256':archive_sha,'files_sha256':{str((DATA/n).relative_to(ROOT)):sha(DATA/n) for n in names}}
 (OUT/'archive-complete.json').write_text(json.dumps(cached,indent=2,sort_keys=True)+'\n')
 receipt={'cause':'Upstream metadata lists three assemblies absent from the pinned raw archive','archive_hash_matches_pinned_source':True,'fully_extracted_members_reused':len(seen),'split_manifest_changes':0,'training_started':False,'policy_receipt_sha256':sha(OUT/'archive-coverage.json'),'recovery_script_sha256':sha(Path(__file__))}
 (OUT/'archive-coverage-correction.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print('ARCHIVE_COVERAGE_RECONCILED',len(seen),'no re-extraction needed',flush=True)
if __name__=='__main__':main()
