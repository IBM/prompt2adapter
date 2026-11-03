# Contributing

Thank you for your interest in prompt2adapter. This project is maintained by a small team, and we
keep the contribution process deliberately light.

## Scope

We are not accepting unsolicited feature contributions at this time. The project accompanies a
system demonstration paper, and we prefer to keep its surface focused on the five steps of the
demo. If you would like to propose a change, please open an issue first to discuss it before
writing any code, so we can tell you whether it fits the roadmap.

We do welcome:

- **Bug reports**, with a minimal reproduction (the run mode, the step, what you did, and the
  expected and actual result).
- **Documentation fixes**.
- **Reports of a cluster setting `configs/cluster.yaml` cannot express**, so other clusters can be
  supported without code changes.

## Reporting a bug

Open an issue describing the problem. Include the run mode (SLURM cluster, one NVIDIA GPU, or
Apple silicon), the step on the page, the server's output (`scripts/demo.sh log` or
`scripts/local.sh log`), and, for a failed job, the end of its log under `logs/`. Do not attach
run directories or model outputs that contain data you may not share.

## Proposing a change

Please raise an issue before sending a pull request, whether it is a new feature or a bug fix, so
the change can be discussed and tracked. We appreciate your effort and want to avoid a situation
where a contribution needs extensive rework, sits in the backlog, or cannot be accepted at all.

## Setup

```bash
./build_env.sh            # ./env, for CUDA
./build_env_mlx.sh        # ./env_mlx, for Apple silicon
```

Then install the lint tooling into the environment you use, for example
`uv pip install --python env/bin/python -e '.[cuda,dev]'`.

## Testing and style

Run the linter and the page check before opening a pull request:

```bash
ruff check src scripts
uv run --no-project --with esprima scripts/check_page.py
```

Match the style of the surrounding code: keep changes small and focused, and follow the existing
naming and comment conventions rather than introducing new ones. [AGENTS.md](AGENTS.md) lists the
rules the code relies on, such as the demo server never importing torch, and labeling staying
greedy and constrained. A change to a step should leave the files a run writes readable by the
other steps and by all three run modes.

## Submitting a change

1. Fork the repository and create a branch from `main`.
2. Sign off your commits (see [Legal](#legal) below).
3. Run the linter and the page check.
4. Open the pull request against `main` and describe what changed and why.

### Merge approval

The maintainers use LGTM (Looks Good To Me) in review comments to indicate acceptance. A change
needs an LGTM from a maintainer of each affected component before it is merged.

## Legal

Each source file must include a license header for the Apache Software License 2.0. Using the
SPDX format is the simplest approach, e.g.

```
# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0
```

We use the [Developer's Certificate of Origin 1.1 (DCO)](https://developercertificate.org/), the
same approach the Linux® Kernel
[community](https://elinux.org/Developer_Certificate_Of_Origin) uses, to manage code
contributions. By signing off on your commits you certify that you wrote the change, or otherwise
have the right to submit it under the project's license.

When submitting a patch for review, include a sign-off statement in the commit message:

```
Signed-off-by: John Doe <john.doe@example.com>
```

Git adds this trailer for you if you commit with `-s`:

```bash
git commit -s -m "your message"
```

Pull requests without a sign-off will fail the DCO check.

By contributing, you agree that your contributions are licensed under the project's
[Apache-2.0](LICENSE) license.
