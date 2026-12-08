"""Separate prospective guard for round-two held-out execution."""
import common as C
import json
from pathlib import Path

EXCLUDED={'out','model','reference_statistics','frozen_protocol','re'}

def signature(config,model_sha256):
    return dict(settings={k:v for k,v in config.items() if k not in EXCLUDED},model_sha256=model_sha256)

def validate(config,model_sha256):
    if config['re']!=95.:return None
    assert config.get('frozen_protocol'),'Round-two Re95 requires its own prospective freeze'
    path=Path(config['frozen_protocol']).resolve();assert path.is_relative_to(C.HERE)
    frozen=json.loads(path.read_text());assert frozen['round']==2 and frozen['held_out_reynolds']==95.
    assert frozen['frozen_before_any_re95_score'] is True and frozen['selection_evidence']
    for name,expected in frozen['physics_sha256'].items():assert C.sha(C.HERE/name)==expected,('Changed round-two held-out physics',name)
    for name,expected in frozen['dependency_sha256'].items():assert C.sha(C.LANE/name)==expected,('Changed dependency',name)
    assert signature(config,model_sha256) in frozen['invocations'],'Unfrozen round-two held-out configuration'
    return C.sha(path)
