"""Materialize fixed genome holdouts and a 100M-token GTDB training stream."""
import collections
import concurrent.futures
import multiprocessing
import csv
import gzip
import hashlib
import heapq
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/gtdb-study-v1'
OUT = ROOT / 'reports/gtdb-study-v1'
RUN = ROOT / 'reports/gtdb-5m-lr-v1'
LOG = ROOT / 'logs/gtdb-5m-lr-v1'
SEED = 'cis6200-gtdb-study-v1-6220'
STEPS = 3051
SAMPLES = STEPS * 8
ACGT = re.compile('[ACGT]+')
TRANSLATE = str.maketrans('ACGT', 'TGCA')

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def rank(s):
    return hashlib.sha256((SEED + '/' + s).encode()).hexdigest()

def canonical(s):
    return hashlib.sha256(min(s, s.translate(TRANSLATE)[::-1]).encode()).hexdigest()

def write(p, obj):
    p = Path(p)
    t = p.with_name(p.name + '.tmp')
    t.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    t.replace(p)

def rows(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def emit(f, obj):
    f.write(json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n')

def select_genomes(candidates, n, role):
    strata = collections.defaultdict(list)
    for g in candidates:
        strata[(g['kingdom'], g['phylum'])].append(g)
    exact = {k: n * len(v) / len(candidates) for k, v in strata.items()}
    counts = {k: int(x) for k, x in exact.items()}
    while sum(counts.values()) < n:
        k = max((k for k in strata if counts[k] < len(strata[k])), key=lambda k: (exact[k]-counts[k], rank(role+'/'.join(k))))
        counts[k] += 1
    return sorted([g for k, pool in strata.items() for g in sorted(pool, key=lambda g:rank(role+'/'+g['assembly']))[:counts[k]]], key=lambda g:rank(role+'/'+g['assembly']))

def windows(seq, assembly, contig, length):
    for run in ACGT.finditer(seq):
        # A seeded phase avoids always selecting contig starts. Windows are disjoint.
        phase = int(rank('phase/'+assembly+'/'+contig+'/'+str(run.start()))[:8], 16) % length
        start = run.start() + phase
        if start + length > run.end():
            start = run.start()
        for offset in range(start, run.end()-length+1, length):
            yield (rank('window/'+assembly+'/'+contig+'/'+str(offset)), contig, offset, seq[offset:offset+length])

def parse_fasta(raw):
    name, chunks = None, []
    for line in gzip.decompress(raw).decode('ascii').splitlines():
        if line.startswith('>'):
            if name is not None:
                yield name, ''.join(chunks).upper()
            name, chunks = line[1:].split()[0], []
        else:
            chunks.append(line.strip())
    if name is not None:
        yield name, ''.join(chunks).upper()

def extract_member(task):
    member_name, g, raw = task
    assembly = g['assembly']
    length = 4097 if g['split']=='train' else 4096
    count = 2 if g['split']=='train' else 8
    best = []
    bases = gc = non_acgt = contigs = 0
    for contig, seq in parse_fasta(raw):
        contigs += 1
        bases += len(seq)
        gc += seq.count('G')+seq.count('C')
        non_acgt += len(seq)-sum(seq.count(c) for c in 'ACGT')
        proposals = heapq.nsmallest(count, windows(seq, assembly, contig, length))
        best = heapq.nsmallest(count, best+proposals)
    summary = dict(g, member=member_name, compressed_sha256=hashlib.sha256(raw).hexdigest(), bases=bases, contigs=contigs, gc_bases=gc, non_acgt_bases=non_acgt, retained_candidate_windows=len(best))
    candidates=[]
    if len(best)>=count:
        for i, (_, contig, start, text) in enumerate(best):
            candidates.append(dict(g,id=assembly+':'+contig+':'+str(start),contig=contig,start=start,end=start+length,text=text,round=i,category='gtdb_v220',source_shard='gtdb_v220',source_row=assembly))
    return summary,candidates

def inspect_archive(lookup):
    cached = RUN / 'archive-complete.json'
    if cached.exists():
        r = json.loads(cached.read_text())
        for n, h in r['files_sha256'].items():
            assert sha(ROOT/n) == h, n
        return
    archive = DATA/'v220_update.tar'
    assert archive.stat().st_size == 25597573120, 'Archive download is incomplete'
    seen = set()
    with (DATA/'inventory.jsonl.tmp').open('w') as inv, (DATA/'training-candidates.jsonl.tmp').open('w') as tr, (DATA/'heldout-candidates.jsonl.tmp').open('w') as ev:
        def consume(result):
            summary,candidates=result
            emit(inv,summary)
            for row in candidates:
                emit(tr if summary['split']=='train' else ev,row)
        pending=collections.deque()
        completed=0
        with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool, tarfile.open(archive, 'r:') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                assembly=Path(member.name).name.removesuffix('.fasta.gz')
                assert assembly in lookup and assembly not in seen,assembly
                seen.add(assembly)
                pending.append(pool.submit(extract_member,(member.name,lookup[assembly],tar.extractfile(member).read())))
                if len(pending)>=8:
                    consume(pending.popleft().result());completed+=1
                    if completed%500==0:
                        print('ARCHIVE_GENOMES',completed,'/',len(lookup),flush=True)
            while pending:
                consume(pending.popleft().result());completed+=1
    missing=set(lookup)-seen
    expected_missing={'GCF_026712145.1','GCF_031157395.1','GCF_031157455.1'}
    assert missing==expected_missing and not seen-set(lookup), 'Unexpected archive/metadata disagreement'
    write(RUN/'archive-coverage.json',{'metadata_genomes':len(lookup),'archive_genomes':len(seen),'unavailable_assemblies':[lookup[g] for g in sorted(missing)],'policy':'Keep original split assignments; unavailable sequences are ineligible. No resplit or replacement from another split.'})
    names = ['inventory.jsonl', 'training-candidates.jsonl', 'heldout-candidates.jsonl']
    for n in names:
        (DATA/(n+'.tmp')).replace(DATA/n)
    archive_sha=sha(archive)
    assert archive_sha=='57d25bddde11265e087938d377ba9be43ed1dc997670a232821e96b2cab97814', 'Pinned archive SHA256 mismatch'
    write(cached, {'genomes':len(seen), 'archive_sha256':archive_sha, 'files_sha256':{str((DATA/n).relative_to(ROOT)):sha(DATA/n) for n in names}})

def main():
    for d in (DATA, OUT, RUN, LOG):
        d.mkdir(parents=True, exist_ok=True)
    if (RUN/'dataset.json').exists():
        r = json.loads((RUN/'dataset.json').read_text())
        for n,h in r['files_sha256'].items():
            assert sha(ROOT/n)==h,n
        print('DATASET_ALREADY_FROZEN', flush=True)
        return
    lookup = {r['assembly']:r for s in ('train','validation','test') for r in rows(OUT/(s+'-genomes.jsonl'))}
    assert len(lookup)==28177
    (LOG/'preparation-status').write_text('INSPECTING_AND_EXTRACTING\n')
    inspect_archive(lookup)
    inventory = list(rows(DATA/'inventory.jsonl'))
    heldout = collections.defaultdict(list)
    for r in rows(DATA/'heldout-candidates.jsonl'):
        heldout[r['assembly']].append(r)
    candidates = {s:[g for g in inventory if g['split']==s and len(heldout[g['assembly']])==8] for s in ('validation','test')}
    assert min(map(len,candidates.values())) >= 512
    val = select_genomes(candidates['validation'],512,'full-validation')
    val_rows = [r for g in val for r in heldout[g['assembly']]]
    val_hashes = {canonical(r['text']) for r in val_rows}
    # Test sequence selection is independent of scores; exclude exact/RC copies of validation windows.
    test_candidates = [g for g in candidates['test'] if not any(canonical(r['text']) in val_hashes for r in heldout[g['assembly']])]
    assert len(test_candidates)>=512
    test = select_genomes(test_candidates,512,'test')
    test_rows = [r for g in test for r in heldout[g['assembly']]]
    quick_ids = {g['assembly'] for g in select_genomes(val,64,'quick-validation')}
    quick_rows = [r for r in val_rows if r['assembly'] in quick_ids]
    for name, panel in [('validation',val_rows),('validation-quick',quick_rows),('test',test_rows)]:
        with (DATA/(name+'.jsonl')).open('w') as f:
            for r in panel:
                emit(f,r)
    ref = DATA/'heldout-screen.fasta'
    with ref.open('w') as f:
        for i,r in enumerate(val_rows+test_rows):
            f.write('>h'+str(i)+'\n'+r['text']+'\n')
    train = sorted(rows(DATA/'training-candidates.jsonl'),key=lambda r:(r['round'],rank('training-order/'+r['assembly'])))
    queries = DATA/'training-screen.fasta'
    with queries.open('w') as f:
        for i,r in enumerate(train):
            f.write('>q'+str(i)+'\n'+r['text']+'\n')
    (LOG/'preparation-status').write_text('SCREENING_FIXED_HOLDOUT_WINDOWS\n')
    paf = DATA/'train-vs-heldout.paf'
    with paf.open('w') as f, (LOG/'sequence-screen.log').open('w') as err:
        subprocess.run(['minimap2','-x','asm10','-c','--secondary=yes','-t','4',str(ref),str(queries)],stdout=f,stderr=err,check=True)
    excluded = set()
    near_matches = []
    with paf.open() as f:
        for line in f:
            x = line.rstrip().split('\t')
            qlen, qstart, qend, matches, block = map(int,[x[1],x[2],x[3],x[9],x[10]])
            if qend-qstart >= math.ceil(.9*qlen) and matches/max(1,block)>=.9:
                idx=int(x[0][1:]);excluded.add(idx)
                near_matches.append({'candidate':idx,'heldout':x[5],'query_coverage':(qend-qstart)/qlen,'identity':matches/block})
    heldout_hashes={canonical(r['text']) for r in val_rows+test_rows}
    chosen=[]; duplicate=0; seen=set()
    for i,r in enumerate(train):
        key=canonical(r['text'][:4096])
        if i in excluded or key in heldout_hashes or key in seen:
            duplicate+=1;continue
        chosen.append(r);seen.add(key)
        if len(chosen)==SAMPLES:break
    assert len(chosen)==SAMPLES,(len(chosen),SAMPLES)
    assert all(len(r['text'])==4097 and not set(r['text'])-set('ACGT') and r['end']-r['start']==4097 for r in chosen)
    train_genomes={r['assembly'] for r in chosen}
    assert not train_genomes & {r['assembly'] for r in val_rows+test_rows}
    assert not {r['group'] for r in chosen} & {r['group'] for r in val_rows+test_rows}
    with (DATA/'train-5m.bin').open('wb') as b, (DATA/'train-5m-coordinates.jsonl').open('w') as f:
        for i,r in enumerate(chosen):
            b.write(r['text'].encode('ascii'))
            emit(f,dict({k:v for k,v in r.items() if k!='text'},sample=i,text_sha256=hashlib.sha256(r['text'].encode()).hexdigest()))
    train_panel=sorted(chosen,key=lambda r:rank('training-panel/'+r['id']))[:64]
    with (DATA/'training-panel.jsonl').open('w') as f:
        for r in train_panel:emit(f,dict(r,text=r['text'][:4096]))
    base_counts={c:sum(r['text'][1:].count(c) for r in chosen) for c in 'ACGT'}
    total_targets=sum(base_counts.values())
    frequencies={c:n/total_targets for c,n in base_counts.items()}
    baseline_nll=sum(-sum(r['text'][1:].count(c)*math.log(frequencies[c]) for c in 'ACGT')/(len(r['text'])-1) for r in val_rows)/len(val_rows)
    baselines={'training_target_base_counts':base_counts,'training_target_base_frequencies':frequencies,'fixed_validation_unigram_nll':baseline_nll,'uniform_ACGT_nll':math.log(4),'interpretation':'Base-frequency baseline fitted on training targets only; evaluated on the fixed validation panel, not test.'}
    screen={'threshold':'query aligned span >=90% of 4097 bases and alignment identity >=90%; asm10, both strands; exact/RC 4096-base dedup also applied',
            'near_match_candidate_windows':len(excluded),'qualifying_alignments':len(near_matches),'excluded_or_duplicate_encountered':duplicate,
            'limitations':'screen covers fixed heldout evaluation windows, not all homology across complete genomes; species/genome grouping supplies the primary split',
            'alignments':near_matches}
    write(RUN/'sequence-screen.json',screen)
    files=[DATA/n for n in ['train-5m.bin','train-5m-coordinates.jsonl','validation.jsonl','validation-quick.jsonl','test.jsonl','training-panel.jsonl','inventory.jsonl']]
    files += [RUN/'archive-coverage.json']
    files += [OUT/(s+'-genomes.jsonl') for s in ('train','validation','test')]+[OUT/'protocol.json',RUN/'archive-complete.json',RUN/'sequence-screen.json',Path(__file__)]
    write(RUN/'dataset.json',{
        'study':'gtdb-5m-lr-v1','scope':'GTDB v220 update cohort only; IMG/PR and older v214 excluded',
        'split_protocol_sha256':sha(OUT/'protocol.json'),'archive_genomes':len(inventory),
        'total_archive_bases':sum(g['bases'] for g in inventory),'eligible_genomes':{s:len(gs) for s,gs in candidates.items()},
        'train_samples':SAMPLES,'train_genomes':len(train_genomes),'train_context_tokens':STEPS*32768,'stored_bases_per_training_sample':4097,
        'validation_genomes':512,'validation_windows':len(val_rows),'quick_validation_genomes':64,'quick_validation_windows':len(quick_rows),'test_genomes':512,'test_windows':len(test_rows),
        'context_bases':4096,'validation_targets_per_window':4095,
        'training_order':'round 0 across eligible genomes, hash-shuffled; then round 1. Larger budgets must extend ordering and screen added windows against unchanged holdouts.',
        'normalization':'uppercase ACGT-only windows, no lowercase weighting, no EOD or cross-contig training target',
        'sequence_screen_sha256':sha(RUN/'sequence-screen.json'),'baselines':baselines,
        'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}})
    (LOG/'preparation-status').write_text('DATASET_FROZEN\n')
    print('DATASET_FROZEN',sha(RUN/'dataset.json'),'train_genomes',len(train_genomes), flush=True)

if __name__=='__main__':
    main()
