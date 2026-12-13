"""Register immutable assembly/species holdouts; does not prepare DNA or train."""
import argparse
import collections
import csv
import hashlib
import json
import pathlib
import re

REVISION = '84d2a7e690c8bb395d1f4868822dfa031ea561c6'
SEED = 'cis6200-gtdb-study-v1-6220'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rank(value):
    return hashlib.sha256((SEED + '/' + value).encode()).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n'

def allocate(strata, target, capacity):
    """Largest-remainder proportional allocation, bounded by remaining groups."""
    total = sum(len(v) for v in strata.values())
    exact = {k: target * len(v) / total for k, v in strata.items()}
    counts = {k: min(int(exact[k]), capacity[k]) for k in strata}
    while sum(counts.values()) < target:
        k = max((k for k in strata if counts[k] < capacity[k]),
                key=lambda k: (exact[k] - counts[k], rank('/'.join(k))))
        counts[k] += 1
    return counts

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--metadata', type=pathlib.Path, required=True)
    p.add_argument('--inspection', type=pathlib.Path, required=True)
    p.add_argument('--output', type=pathlib.Path, required=True)
    args = p.parse_args()
    rows = []
    with args.metadata.open(newline='') as f:
        for raw in csv.DictReader(f):
            if raw['source_dataset'] != 'GTDB_v220':
                continue
            r = {k: raw[k] for k in ('kingdom', 'phylum', 'class', 'order', 'family', 'genus', 'species', 'extra_info')}
            r['assembly'] = re.sub(r'^(GB_|RS_)', '', raw['accession_or_taxid'])
            if not re.fullmatch(r'GC[AF]_\d+\.\d+', r['assembly']) or not r['species']:
                raise ValueError('Missing assembly/species identity')
            r['group'] = r['kingdom'] + '/' + r['species']
            rows.append(r)
    assert len({r['assembly'] for r in rows}) == len(rows)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    strata = collections.defaultdict(list)
    for g, members in groups.items():
        assert len({(r['kingdom'], r['phylum']) for r in members}) == 1
        strata[(members[0]['kingdom'], members[0]['phylum'])].append(g)
    for values in strata.values():
        values.sort(key=rank)
    target = round(len(groups) * .05)
    val = allocate(strata, target, {k: len(v) for k, v in strata.items()})
    test = allocate(strata, target, {k: len(v) - val[k] for k, v in strata.items()})
    for k, values in strata.items():
        for i, g in enumerate(values):
            split = 'validation' if i < val[k] else 'test' if i < val[k]+test[k] else 'train'
            for r in groups[g]:
                r['split'] = split
    inspection = json.loads(args.inspection.read_text())
    known = {r['assembly'] for r in rows}
    for member in inspection['members']:
        if member['is_file']:
            assert pathlib.PurePosixPath(member['name']).name.removesuffix('.fasta.gz') in known
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    def write(name, value):
        path = out / name
        if path.exists() and path.read_text() != value:
            raise RuntimeError('Refusing to overwrite registered artifact: ' + str(path))
        path.write_text(value)
        outputs[name] = digest(path)
    rows.sort(key=lambda r: r['assembly'])
    for split in ('train', 'validation', 'test'):
        write(split + '-genomes.jsonl', ''.join(canonical(r) for r in rows if r['split'] == split))
    counts = dict(collections.Counter(r['split'] for r in rows))
    domains = {s: dict(collections.Counter(r['kingdom'] for r in rows if r['split']==s)) for s in counts}
    genera = {s: {r['genus'] for r in rows if r['split']==s} for s in counts}
    protocol = {
        'study': 'gtdb-study-v1', 'stage': 'metadata_split_registered_DNA_panels_not_materialized',
        'dataset': 'arcinstitute/opengenome2', 'revision': REVISION,
        'script_sha256': digest(pathlib.Path(__file__)), 'metadata_sha256': digest(args.metadata), 'inspection_sha256': digest(args.inspection),
        'scope': 'GTDB v220 update cohort only; not the older v214 archives or combined JSON category',
        'archive': 'fasta/gtdb_v220/v220_update.tar', 'archive_bytes': 25597573120,
        'seed': SEED, 'grouping': 'kingdom/species; all assembly contigs and windows inherit group split',
        'allocation': '90/5/5 approximately, largest remainder within kingdom/phylum; validation and test fixed',
        'counts': counts, 'domain_counts': domains, 'species_groups': len(groups),
        'shared_genera_train_validation': len(genera['train'] & genera['validation']),
        'shared_genera_train_test': len(genera['train'] & genera['test']),
        'heldout_scope': 'species-disjoint within this metadata cohort; genera and conserved sequences can overlap',
        'external_7b': 'not a guaranteed heldout comparison: released pretraining may include these genomes',
        'imgpr': 'excluded from primary pool until plasmid-host or sequence exclusion can be established; separate followup',
        'future_pool_rule': 'all future GTDB releases, v214 assemblies and mapped plasmids must be checked against frozen heldout species/assemblies before admission; unknown mappings excluded',
        'evaluation_recipe': {
            'context_bases': 4096, 'windows_per_genome': 8,
            'full_validation_genomes': 512, 'quick_validation_genomes': 64, 'test_genomes': 512,
            'selection': 'eligibility before loss inspection, deterministic hash ordering, kingdom/phylum stratified; quick subset of full validation',
            'windows': 'within contigs only, disjoint coordinates, ACGT-only, deterministic sampling; no cross-contig targets',
            'metric': 'ordinary unweighted next-base NLL in nats and perplexity; per-genome mean then macro average; domain breakdown and genome bootstrap',
            'status': 'recipe fixed, eligible genome IDs and coordinates pending sequence inspection; no DNA evaluation panel exists yet'},
        'training_plan': {'context_bases':4096, 'budgets':{'5M':100000000,'10M':200000000,'25M':500000000,'50M':1000000000,'100M':2000000000},
            'budget_status':'proposed, about 20 tokens per parameter is an initial heuristic rather than a DNA optimum',
            'ordering':'deterministic shuffled rounds across train genomes, distinct windows within contigs; larger budgets extend same ordering',
            'loss':'proposed ordinary unweighted next-base cross entropy, preserve case in raw data but normalize input consistently',
            'schedule':'warmup and cosine decay to 10 percent peak; learning rate selected using validation only; separate endpoints required for matched-budget schedule comparisons',
            'tracking':'live W&B plus tokens, ordinary NLL, learning rate, gradient norm, throughput, parameter count and estimated compute'},
        'remaining_before_training':['archive member inventory and hashes', 'materialize windows and counts', 'focused train versus heldout duplicate/near-match check', 'freeze actual panel coordinate hashes and final training config'],
        'no_training_launched': True}
    write('protocol.json', json.dumps(protocol, indent=2, sort_keys=True)+'\n')
    write('verification.json', json.dumps({'counts':counts, 'domain_counts':domains, 'assembly_ids_unique':True,
          'species_split_intersections':0, 'sample_archive_members_in_metadata':sum(m['is_file'] for m in inspection['members']),
          'DNA_overlap_check_complete':False, 'files':dict(outputs)},indent=2,sort_keys=True)+'\n')
    print(json.dumps({'counts':counts,'domain_counts':domains,'protocol_sha256':outputs['protocol.json']}))

if __name__ == '__main__':
    main()
