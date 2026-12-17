"""The refactor workload's plugins: a carve-out of a pinned tree, gated on a full run.

A control-plane carve-out changes a pinned upstream model tree by a fixed,
ordered set of patches and a set of added source files, and is proven by
running the carved model against the untouched one. The project that owns the
carve-out describes it in a manifest (``recast.carve.v1``, see
:mod:`recast.refactor.manifest`); these plugins read that manifest and never
learn the model's name for anything:

``carve``                        frontend: the manifest's component, as one Unit
``refactor.carve``               transform: the patches and files, as a Candidate
``static.no-numerics-moved``     static gate: no arithmetic statement altered or invented
``pinned-run``                   oracle: the untouched model's run, never overwritten
``fullmodel.bitwise``            gate: the carved model's run, compared bit for bit

What a run of the model needs -- the job script, the scheduler, the comparison
tool -- arrives as configuration from the project, so nothing here knows a
site, a model, or a file format.
"""
