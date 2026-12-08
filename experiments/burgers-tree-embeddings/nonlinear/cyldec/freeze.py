"""Require a committed prospective configuration before held-out scoring.

The frozen list may contain the entire declared threshold/sensitivity ladder.
It excludes output paths and references, which cannot influence evolution.
"""
import common as C
import json
from pathlib import Path

EXCLUDED={'out','model','reference_statistics','frozen_protocol','re'}

def signature(config,model_sha256):
    return dict(settings={k:v for k,v in config.items() if k not in EXCLUDED},
                model_sha256=model_sha256)

def validate(config,model_sha256):
    if config['re']!=95.:return None
    assert config.get('frozen_protocol'),'Re95 requires a prospective frozen protocol'
    path=Path(config['frozen_protocol']).resolve()
    assert path.is_relative_to(C.HERE),'Freeze must be in the committed experiment folder'
    frozen=json.loads(path.read_text())
    assert frozen['held_out_reynolds']==95. and frozen['frozen_before_any_re95_reduced_score'] is True
    assert frozen['selection_evidence'],'Record donor/Re100 evidence used for selection'
    assert frozen['physics_sha256'],'Pin the online equations and force estimator'
    for name,expected in frozen['physics_sha256'].items():assert C.sha(C.HERE/name)==expected,('Changed held-out physics',name)
    for name,expected in frozen['dependency_sha256'].items():assert C.sha(C.LANE/name)==expected,('Changed held-out dependency',name)
    assert signature(config,model_sha256) in frozen['invocations'],'Unfrozen Re95 configuration'
    return C.sha(path)
