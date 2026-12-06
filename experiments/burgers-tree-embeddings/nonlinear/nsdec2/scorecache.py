"""Cache only untimed field rendering of exactly identical output states.

Construct one cache per fixed solver configuration. Every solver invocation and
output state is still recomputed. No approximate comparison or solution reuse
is permitted. Complete serialized bytes, not just their digest, must agree.
"""
import hashlib
import pickle
import numpy as np

POLICY='within-configuration field rendering only; identical complete output-state bytes; every solve recomputed'


def check_plain(value):
    if type(value) is np.ndarray:
        assert not value.dtype.hasobject
    elif type(value) in (dict,list,tuple):
        entries=value.items() if type(value) is dict else enumerate(value)
        for key,item in entries:
            check_plain(key);check_plain(item)
    else:
        assert type(value) in (int,float,complex,bool,str,bytes,type(None)) or isinstance(value,np.generic),type(value)
        if isinstance(value,np.generic):assert not value.dtype.hasobject


class ExactFieldCache:
    def __init__(self,fields):
        self.fields=fields;self.entries={}

    def evaluate(self,states):
        uv=[];records=[]
        for state in states:
            check_plain(state)
            blob=pickle.dumps(state,protocol=5);digest=hashlib.sha256(blob).hexdigest()
            reused=digest in self.entries
            if reused:
                original,value=self.entries[digest]
                assert blob==original,'digest collision: refuse field reuse'
            else:
                value=tuple(np.array(v,copy=True) for v in self.fields(state))
                for component in value:component.setflags(write=False)
                self.entries[digest]=(blob,value)
            uv.append(value);records.append(dict(state_sha256=digest,reused=reused))
        return uv,records
