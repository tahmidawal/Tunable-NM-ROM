# Scope of the rollout smoke

This run checks execution paths only. Its `new_head` label deliberately loads
the existing paper checkpoint into the dense bank, because no dense-bank head
had yet been trained. Those errors have no scientific interpretation. The
separate `frozen_head` arm uses its matching original bank and is the valid
reference-reproduction control. Both span paths, operator checks, regenerated
references, and output/dense timing paths are exercised. Full development will
load the newly trained dense-bank checkpoint specified in its config.
