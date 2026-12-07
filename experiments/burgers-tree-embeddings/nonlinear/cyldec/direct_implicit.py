"""Identical implicit momentum with a reused host sparse pressure factor."""
import common
import numpy as np
import jax.numpy as jnp
from atree import dg
from bench import cylinder_case as CY
from implicit import Solver as Original
import direct_pressure as DP

class Solver(Original):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.psolve=DP.make_solver();self.advance_im=self.make_implicit()
    def setup(self,l,ii,u):
        mesh=dg.Mesh(self.ref,l,ii,2,False,self.roots,self.lengths,self.bc,self.mask,2)
        pref,g,info=DP.geometry(self.ref,l,ii,self.roots,self.lengths,CY.inflow,self.pressure_degree)
        v=jnp.zeros((mesh.Lp,2,self.ref.P,self.ref.P)).at[:len(l)].set(u)
        b=g['D']@v.ravel()+g['bc'];z,_,_=self.psolve(b,jnp.zeros_like(b),g)
        v=v-(g['imass']*(g['DT']@z)).reshape(v.shape);v.block_until_ready()
        return mesh,pref,g,info,v,jnp.zeros_like(b)
