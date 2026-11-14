"""Bounded, read-only inspection of per-assembly FASTA archive members."""
import argparse,gzip,hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def inspect_archive(path,max_members=16,max_samples=4):
    members=[];samples=[]
    with tarfile.open(path,'r:') as archive:
        for m in archive:
            members.append({'name':m.name,'bytes':m.size,'file':m.isfile()})
            if m.isfile() and len(samples)<max_samples:
                raw=archive.extractfile(m).read()
                text=(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw).decode('ascii')
                headers=[line[1:] for line in text.splitlines() if line.startswith('>')]
                dna=''.join(line.strip() for line in text.splitlines() if not line.startswith('>')).upper()
                acgt=sum(dna.count(c) for c in 'ACGT')
                samples.append({'member':m.name,'compressed_sha256':hashlib.sha256(raw).hexdigest(),'bases':len(dna),'contigs':len(headers),'header_examples':headers[:2],'gc_fraction_of_acgt':(dna.count('G')+dna.count('C'))/max(1,acgt),'non_acgt_bases':len(dna)-acgt})
            if len(members)>=max_members:break
    return {'archive':str(path),'archive_bytes':Path(path).stat().st_size,'members':members,'sample_genomes':samples,'scope':'bounded inspection, not a whole-corpus representativeness estimate'}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=ROOT/'data/gtdb-study-v1/v220_update.tar')
    p.add_argument('--members',type=int,default=16);p.add_argument('--samples',type=int,default=4)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.members<1 or args.samples<0:p.error('members must be positive; samples must be nonnegative')
    report=json.dumps(inspect_archive(args.archive,args.members,args.samples),indent=2)+'\n'
    if args.output:
        if args.output.exists() and args.output.read_text()!=report:raise ValueError('Refusing to overwrite a different inspection report')
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(report)
    else:print(report,end='')
if __name__=='__main__':main()
