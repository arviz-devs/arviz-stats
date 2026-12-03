# Agent instructions for arviz-stats

ArviZ has an [AI usage policy](https://python.arviz.org/en/latest/contributing/ai_policy.html)
that covers all work in this repository. Read it before proposing changes. Do
not open issues or pull requests, post comments or mention maintainers on your
own. Report what you find to the person you are working with, who decides what
to submit and writes it up.

Prioritize problems that users hit when analysing real posteriors. Correctness,
simplicity, compatibility and reviewer time all count.

## Is this a bug?

- State what the function is documented to compute and who is affected. Separate
  a wrong result on valid input from unsupported input, a deliberate convention
  and a known limitation, such as a diagnostic run on fewer chains or draws than
  recommended.
- Reproduce it on current `main` through the public API, meaning the top-level
  functions or the `.azstats` accessors, on a posterior from a real model. The
  example datasets from `arviz_base.load_arviz_data` are a good start, and
  `tests/loo/roaches.nc.xz` covers harder cases for the `loo` functions.
- A failure on an array built for the purpose is not enough evidence. Constant
  draws, a handful of draws, log weights that span hundreds of units and values
  near floating point limits rarely occur in real posteriors. If results on real
  posteriors only move by floating point noise, there is nothing to fix.
- Rank findings by what a user sees. A silently wrong number on a realistic
  posterior matters most. An error raised on input nobody would pass matters
  least.
- Many functions are ports of reference implementations, such as the R packages
  `loo` and `posterior`. Read the reference source and run it on the same inputs
  before calling something a bug, and report both numbers.
- A difference from a reference is not automatically a bug. References disagree
  with each other and change between versions. The PSIS tail length, for
  example, is rounded down here and in `posterior` but up in `loo`. Which
  convention to follow is a maintainer decision, so raise it in an issue.
- Search open and closed issues and pull requests first. The problem may already
  be fixed, in progress or declined by a maintainer.
- Respect the layers described in the
  [architecture page](docs/source/background.md). The array layer works on NumPy
  arrays and axes, the DataArray layer on named dimensions, and the top-level
  functions on `DataTree` inputs. A private helper that misbehaves on input its
  public callers never pass is not broken. Problems with data conversion, labels
  or `rcParams` belong in arviz-base, and plotting problems in arviz-plots.

## Is the fix worth its cost?

- Weigh the benefit to users against the added code, tests and maintenance. Do
  not add checks or branches for input that no real analysis produces.
- When a fix follows a reference implementation, port what the reference does
  and nothing more.
- Changes to a default, to what a public argument means or to a value users see
  are design decisions even when the diff is small. Check how arviz-plots and
  other callers use the function, and propose the change in an issue first.
- Fix the cause in the layer where it lives instead of working around it in each
  caller.
- Group related findings into one report. A separate issue or pull request for
  each speculative failure costs more review time than it is worth.

Test a fix with one focused test of the failing workflow. It should fail without
the fix, take its expected value from an independent source such as a reference
implementation or a hand calculation, and sit next to the existing tests for
that function. When you report, give the user impact, the evidence and the
trade-offs briefly, and say which findings you set aside and why.

## Checks

- `tox -e check` runs the style checks and `tox -e full` runs the whole test
  suite. To run part of it, pass a path after `--`, for example
  `tox -e full -- tests/loo/test_loo.py`.
- Pytest treats warnings as errors, so a new warning on a tested path fails.
- CI also runs a `minimal` job with only NumPy and SciPy and an `xarray` job.
  Tests of the array layer live in files with no optional imports, and other
  files import optional dependencies through `importorskip` from
  `tests/helpers.py`. See the [testing guide](docs/source/contributing/testing.md).
