"""Mixed leaves with the same tree pressure matrix and a reused host factor."""
import common
from mixed import Solver as Original
import direct_pressure as DP
class Solver(Original):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.pressure_geometry=DP.geometry
        self.psolve=DP.make_solver();self.advance_mixed=self.make_advance_mixed()
