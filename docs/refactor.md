# The refactor recipe: a carve-out of a pinned model, gated on a full run

`refactor-todo` is the workload freeCAM was abstracted from: a Python control
plane carved into a coupled model by C-interoperable adapters and an ordered
series of source patches, leaving the numerical routines where they are, and
proven by running the carved model against the untouched one at production
rank count. This page is what fills its slots, what each gate claims, and
where the claims stop.

## The plugins

| slot | plugin | what it does |
|---|---|---|
| executor | `pbs` | submits a job script with `qsub`, waits through `qstat`; refuses a Job whose `ranks`/`nodes`/`gpus` the script's `select` does not provide |
| frontend | `carve` | reads the project's carve manifest; one Unit, `component:<name>`, with the content hash of every input |
| transform | `refactor.carve` | the manifest's patches (one `Patch` per file each edits, in order) and added files, as one Candidate |
| static gate | `static.no-numerics-moved` | no arithmetic line of the upstream file altered; every added floating-point line a copy, a conversion, or declared |
| oracle | `pinned-run` | the untouched model's run directory; reused when complete, produced by a job when absent, never overwritten |
| gate | `fullmodel.bitwise` | the project's jobs (build, run) against the oracle's directory; the project's comparison read as the answer |

Nothing in them names a model, a site or an output format. The project
supplies all of that: the manifest says what the carve-out is, and the run
configuration says how its model is built, run and compared on this machine.

## The manifest

`recast.carve.v1`, written by the project (freeCAM generates its own from the
lists its build applies, so the two cannot drift):

```json
{
  "schema": "recast.carve.v1",
  "component": "pi-cam",
  "upstream": {"path": "external/model", "revision": "<commit>", "base": "components/cam"},
  "patches": ["patches/0010-control.patch", "patches/0011-phases.patch"],
  "files": [{"source": "support/hooks.F90", "target": "src/physics/cam/hooks.F90"}],
  "carved": {"path": "build/model-carved", "provenance": ".provenance.json",
             "patches_key": "applied_patches", "files_key": "installed_files",
             "revision_key": "revisions"},
  "numerics": {"declared": [
    {"file": "src/physics/cam/hooks.F90",
     "statement": "seconds = real(ticks, c_double) / real(rate, c_double)",
     "reason": "wall-clock time for the run record; not model state"}]}
}
```

Every path is relative to the run's root and stays inside it; `base` and the
targets are relative to the upstream tree. `carved` names the tree the
project's build produced and the JSON record in it saying which contents went
in, keyed by `source` path with a sha256 each -- the full-model gate holds the
run to the candidate through it. `numerics.declared` is reviewed text: a
statement without a reason is a configuration error.

## The run configuration

```json
{
  "reference_commit": "<commit>",
  "executor": "pbs",
  "stages": {
    "pbs": {"account": "<allocation>", "poll_seconds": 60},
    "carve": {"manifest": "recast/carve.json"},
    "pinned-run": {"output": "<the original run's directory>",
                   "expect": ["*.cam.h0.*.nc", "atm_in"],
                   "key_files": ["<the original executable>", "<its namelists>"]},
    "fullmodel.bitwise": {
      "job": [{"argv": ["jobs/build_image.pbs"], "env": {"IMAGE_ROOT": "{workspace}/image"}},
              {"argv": ["jobs/run_50_steps.pbs"],
               "env": {"REFERENCE_RUN": "{reference}", "RECORD_DIR": "{workspace}",
                       "IMAGE": "{workspace}/image/manifest.json"}}],
      "result": "{workspace}/compare.json", "result_key": "bfb"}
  }
}
```

A job's values may name `{root}`, `{workspace}`, `{reference}` (the oracle's
directory) and `{candidate}` (the candidate's digest); any other name in
braces is an error. Jobs run in order; one that fails ends the gate before the
run. Only the last job -- the run -- is held to the reference's rank count.

## What each gate claims, and where it stops

**`static.no-numerics-moved` earns `SAMPLED`, its kind's ceiling.** It reads
Fortran line by line, without types and without joining continuation lines.
An arithmetic line removed from an upstream file and not put back unchanged is
a failure; a line an earlier patch added and a later one rewrites is counted
as `rewritten`, since it was never the model's. Added lines are sorted as
copies of an upstream line (`verbatim`), kind conversions, declared, or --
when they carry a floating-point marker (a real literal, a floating intrinsic,
a power) and are none of those -- `undeclared`, which fails. Arithmetic
without a marker (`k = k + 1`, but also a real sum of two real variables) is
counted, not failed: without types the two read the same. Reordering
statements, or moving one within a file, is not seen. The full-model gate is
what proves the numbers.

**`fullmodel.bitwise` earns `BIT_EXACT` only against this oracle, this
compiler and this machine**, as every rung above `FAILED` does. It fails
unless the carved tree's record names exactly the candidate's patches and
files, by content, at the pinned revision -- before the jobs and again after
-- and unless the comparison says identical and the run exited cleanly. Two
things it trusts rather than checks:

- **The comparison is the project's tool.** Reading a model's output format is
  domain knowledge the engine does not import, so the run writes a JSON
  verdict and the gate reads it. The tool and its exit status are recorded
  beside the answer.
- **What the build generates from the tree is not in the Candidate.** A
  project whose build generates further sources from the carved tree
  (freeCAM's state-storage SourceMods, its instrumented `cam_comp.F90`, its
  kernel modules) has those built by the gate's own build job from the tree
  the record describes, so the image is the candidate's by construction; but
  the static gate never reads them. Declaring them as manifest files would
  bring them under it.

## freeCAM

freeCAM's manifest is `recast/carve.json`, generated by
`tools/export_recast_carve.py` from `tools/apply_pi_cam_source_patches.py`;
its run configuration comes from `tools/recast_run_config.py`, which resolves
the site the way its jobs do. On its 18 control patches and 46 support
sources the static gate finds no CAM arithmetic altered, 571 added
arithmetic lines that are copies of CAM's own, 45 conversions, 35 declared
statements (22 renamed copies of CAM lines, 10 wall-clock timings, two
boundary values and one sentinel), and 492 without a floating-point marker.

Through the whole recipe on 2026-10-12: the static gate `SAMPLED`; the pinned
original 50-step run reused; an image built from the candidate's tree into the
run's workspace (job 7794685), then the exact online 50-step run at 512 ranks
against that original, identical in all four CAM output files (job 7794746),
`BIT_EXACT`. The first attempt failed closed at the build: the build job's
default FTorch lacked the graph runner the hooks call, and the image did not
link.
