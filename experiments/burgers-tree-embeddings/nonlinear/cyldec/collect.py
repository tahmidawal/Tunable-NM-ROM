"""Use the lane collector with its destination restricted to this assigned folder.

The original collector is otherwise executed unchanged, including terminal-state,
local/remote SHA256 checks and manifests/retention-cy*.json bookkeeping.
The task's write-only-here rule excludes its default LANE/results destination.
"""
import sys
from pathlib import Path
from cluster_access import enable
enable()
HERE=Path(__file__).resolve().parent;LANE=HERE.parents[1]
assert len(sys.argv)>1 and all(x.startswith('cy') and x.isalnum() for x in sys.argv[1:])
path=LANE/'cluster/collect.py';source=path.read_text()
old="target=H/'results'/name";new="target=H/'nonlinear/cyldec/out/cluster'/name"
assert source.count(old)==1
exec(compile(source.replace(old,new),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
