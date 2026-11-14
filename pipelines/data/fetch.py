"""Fetch pinned GTDB inputs; never replace an existing mismatching artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
ROOT=Path(__file__).resolve().parents[2]
REVISION='84d2a7e690c8bb395d1f4868822dfa031ea561c6'
BASE='https://huggingface.co/datasets/arcinstitute/opengenome2/resolve/'+REVISION+'/'
SOURCES=(
    {'path':'species_metadata.csv','name':'species_metadata.csv','sha256':'49ea43a34e567de7b3e98d6aca948f4929489bd4655c9f0c58d7a0d309095f48'},
    {'path':'fasta/gtdb_v220/v220_update.tar','name':'v220_update.tar','bytes':25597573120,'sha256':'57d25bddde11265e087938d377ba9be43ed1dc997670a232821e96b2cab97814'},
)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def download(url,destination,expected_sha256,expected_size=None):
    destination=Path(destination)
    if destination.exists():
        if sha(destination)!=expected_sha256:
            raise ValueError('Existing artifact differs; preserving it: '+str(destination))
        return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    partial=destination.with_name(destination.name+'.part')
    start=partial.stat().st_size if partial.exists() else 0
    if expected_size is not None and start==expected_size:
        if sha(partial)!=expected_sha256:raise ValueError('Partial download checksum mismatch: '+str(partial))
        partial.replace(destination);return destination
    headers={'User-Agent':'cis6200-data-pipeline/1'}
    if start:headers['Range']='bytes='+str(start)+'-'
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90) as response:
        status=getattr(response,'status',200)
        append=start>0 and status==206
        if append and not response.headers.get('Content-Range','').startswith('bytes '+str(start)+'-'):
            raise ValueError('Unexpected partial-download range')
        with partial.open('ab' if append else 'wb') as f:shutil.copyfileobj(response,f,1024*1024)
    if expected_size is not None and partial.stat().st_size!=expected_size:raise ValueError('Download size mismatch: '+str(partial))
    if sha(partial)!=expected_sha256:raise ValueError('Download checksum mismatch; retained partial file: '+str(partial))
    partial.replace(destination)
    return destination

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'data/gtdb-study-v1')
    p.add_argument('--metadata-only',action='store_true')
    args=p.parse_args()
    for source in SOURCES:
        if args.metadata_only and source['name']!='species_metadata.csv':continue
        path=download(BASE+source['path'],args.output/source['name'],source['sha256'],source.get('bytes'))
        print('READY',path)
    # The original bounded inspection is an input to the frozen split protocol.
    # Preserve its exact bytes instead of silently regenerating that receipt.
    source=ROOT/'manifests/gtdb-study-v1/raw-archive-inspection.json'
    destination=args.output/source.name
    if destination.exists():
        if destination.read_bytes()!=source.read_bytes():raise ValueError('Existing inspection receipt differs; preserving it')
    else:shutil.copyfile(source,destination)
if __name__=='__main__':main()
