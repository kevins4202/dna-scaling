"""Independent acceptance checks for the on-disk GTDB training/evaluation corpus."""
import collections
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/gtdb-study-v1'
OUT=ROOT/'reports/gtdb-5m-lr-v1'
SPLITS=ROOT/'reports/gtdb-study-v1'

def rows(p):
    with p.open() as f:
        for line in f:
            if line.strip():yield json.loads(line)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def canonical(text):
    reverse=text.translate(str.maketrans('ACGT','TGCA'))[::-1]
    return min(text,reverse)

def main():
    dataset=json.loads((OUT/'dataset.json').read_text())
    for n,h in dataset['files_sha256'].items():assert sha(ROOT/n)==h,n
    lookup={}
    for split in ('train','validation','test'):
        for r in rows(SPLITS/(split+'-genomes.jsonl')):
            assert r['assembly'] not in lookup
            assert r['split']==split
            lookup[r['assembly']]=r
    species_sets={s:{r['group'] for r in lookup.values() if r['split']==s} for s in ('train','validation','test')}
    assert not species_sets['train']&(species_sets['validation']|species_sets['test'])
    assert not species_sets['validation']&species_sets['test']
    inventory=list(rows(DATA/'inventory.jsonl'))
    coverage=json.loads((OUT/'archive-coverage.json').read_text())
    missing={g['assembly'] for g in coverage['unavailable_assemblies']}
    assert len(inventory)==28174 and {g['assembly'] for g in inventory}==set(lookup)-missing
    assert coverage['metadata_genomes']==28177 and coverage['archive_genomes']==28174
    panels={n:list(rows(DATA/(n+'.jsonl'))) for n in ['validation','validation-quick','test']}
    def check(row,split,length):
        g=lookup[row['assembly']]
        assert g['split']==split
        for k in ['group','species','kingdom','phylum']:assert row[k]==g[k]
        assert len(row['text'])==length and set(row['text'])<=set('ACGT')
        assert row['end']-row['start']==length and row['start']>=0
    for name,panel in panels.items():
        split='test' if name=='test' else 'validation'
        assert len(panel)==(512 if name=='validation-quick' else 4096)
        assert len({r['id'] for r in panel})==len(panel)
        assert set(collections.Counter(r['assembly'] for r in panel).values())=={8}
        intervals=collections.defaultdict(list)
        for r in panel:
            check(r,split,4096)
            intervals[(r['assembly'],r['contig'])].append((r['start'],r['end']))
        for interval in intervals.values():
            a=sorted(interval)
            assert all(x[1]<=y[0] for x,y in zip(a,a[1:]))
    full={r['id']:r for r in panels['validation']}
    assert all(full[r['id']]==r for r in panels['validation-quick'])
    heldout={canonical(r['text']) for r in panels['validation']+panels['test']}
    test_hashes={canonical(r['text']) for r in panels['test']}
    assert not {canonical(r['text']) for r in panels['validation']}&test_hashes
    coordinates=list(rows(DATA/'train-5m-coordinates.jsonl'))
    assert len(coordinates)==24408
    seen=set();genomes=set()
    with (DATA/'train-5m.bin').open('rb') as stream:
        for i,r in enumerate(coordinates):
            raw=stream.read(4097)
            assert r['sample']==i and hashlib.sha256(raw).hexdigest()==r['text_sha256']
            text=raw.decode('ascii');check(dict(r,text=text),'train',4097)
            key=canonical(text[:4096])
            assert key not in heldout and key not in seen
            seen.add(key);genomes.add(r['assembly'])
        assert not stream.read(1)
    # Independently link screened query indices back to the actual selected IDs.
    seed='cis6200-gtdb-study-v1-6220'
    candidates=sorted(rows(DATA/'training-candidates.jsonl'),key=lambda r:(r['round'],hashlib.sha256((seed+'/training-order/'+r['assembly']).encode()).hexdigest()))
    bad=set()
    with (DATA/'train-vs-heldout.paf').open() as f:
        for line in f:
            x=line.rstrip().split('\t')
            if (int(x[3])-int(x[2]))/int(x[1])>=.9 and int(x[9])/max(1,int(x[10]))>=.9:
                bad.add(candidates[int(x[0][1:])]['id'])
    assert not bad&{r['id'] for r in coordinates}
    result={'verified':True,'split_genomes':dict(collections.Counter(r['split'] for r in lookup.values())),
            'training_samples':len(coordinates),'training_genomes':len(genomes),'training_tokens':len(coordinates)*4096,
            'validation_genomes':512,'quick_validation_genomes':64,'test_genomes':512,
            'checks':['bound input hashes','all archive assemblies match split manifests','species disjointness','panel counts and contiguous coordinate spans','ACGT-only content','within-panel coordinate nonoverlap','quick-panel exact subset','training binary agrees with every coordinate hash','exact/RC train-to-heldout and validation-to-test window exclusion','qualifying minimap2 hits absent from selected training windows'],
            'limitations':'No claim of zero partial homology across complete genomes; raw FASTA-to-window implementation checked on ten actual genomes in the parallelization receipt.',
            'dataset_sha256':sha(OUT/'dataset.json'),'verifier_sha256':sha(Path(__file__))}
    (OUT/'verification-data.json').write_text(json.dumps(result,indent=2)+'\n')
    print('DATA_VERIFIED',json.dumps({k:v for k,v in result.items() if k in ['training_samples','training_genomes','training_tokens']}),flush=True)
if __name__=='__main__':main()
