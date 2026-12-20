"""Verify a streamed tar and the loose receipts against both cluster manifests."""
import hashlib
from pathlib import Path
import sys
import tarfile
from verify import manifest,digest

folder=Path(sys.argv[1])
root=folder/'archive'
files=manifest(root/'ARCHIVE.sha256')
if (root/'OUTPUTS.sha256').exists():
    assert manifest(root/'OUTPUTS.sha256')=={k:v for k,v in files.items() if k.startswith('output/')}
for name in list(files):
    if not name.endswith(('.npz','.npy')):
        assert digest(root/name)==files.pop(name)
assert any(n.startswith('output/cell') for n in files)
with tarfile.open(folder/'evidence.part','r|') as archive:
    for entry in archive:
        assert entry.isfile() and entry.name in files
        with archive.extractfile(entry) as f:
            h=hashlib.sha256()
            for b in iter(lambda:f.read(1024*1024),b''):
                h.update(b)
            assert h.hexdigest()==files.pop(entry.name)
assert not files
print('All streamed samples match the cluster manifest')
