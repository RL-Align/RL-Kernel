# RL-Kernel Coding Guidance

This repository provides deterministic, cross-hardware kernels and RL post-training
infrastructure. Before changing code, identify the layer that owns the behavior and
read the nearest existing implementation, test, contract, and documentation.

## Correctness and consistency

- Preserve the public behavior of existing callers unless the task explicitly changes it.
- Treat numerical behavior as part of the interface. Preserve dtype handling, shape
  contracts, reduction order, determinism, masking, layout, and fallback behavior.
- Reuse the repository's reference implementations, contracts, dispatch registries,
  helpers, and test fixtures. Do not create a parallel abstraction when an existing one
  already expresses the behavior.
- Keep behavior consistent across the supported backends. A backend-specific
  implementation must agree with the reference path within the existing contract and
  must not silently change dispatch eligibility.
- When changing shared code, preserve the consistency, correctness, configuration, and
  related functionality of models that are already supported. Validate the affected
  existing model paths instead of checking only the new or modified path.
- Preserve unsupported-input behavior and error messages when callers or tests rely on
  them. Add explicit validation when it prevents an invalid kernel launch or ambiguous
  dispatch decision.
- For deterministic operators, check invariance across batch or execution shapes when
  the surrounding tests use that contract. Passing a tolerance check alone does not
  establish determinism.

## Minimal changes

- Make the smallest change that fully fixes the requested behavior.
- Follow existing file ownership and naming. Avoid unrelated refactors, formatting
  churn, new dependencies, generated artifacts, and speculative features.
- Do not duplicate model, operator, backend, or dispatch logic to work around a local
  problem. Extend the existing owner when the behavior is shared.
- Keep comments for decisions and non-obvious constraints. Do not comment obvious code.
- Before committing, inspect the diff and remove unrelated changes.

## Tests

Start from the closest existing test and reuse its fixtures, input builders, tolerances,
and device markers. Add the smallest focused test that would fail before the fix and
protect the requested behavior after it.

Use this order when practical:

```bash
python -m pytest path/to/nearest_test.py -q
python -m pytest path/to/related_tests -q
```

Use the repository's existing validation entry points for operator work:

```bash
python tools/validation/operators/check_operator.py \
  --op <op> --candidate <candidate> --device <device> --dtype <dtype> \
  --batch <batch> --seq <seq>
```

Use the matching suite when the change crosses a shared boundary:

```bash
python ci/run.py layout
python ci/run.py ws1
python ci/run.py ws1-chain
python ci/run.py ws1-ascend
```

Run only the suites supported by the available hardware and environment. Report skipped
or unavailable hardware checks accurately. Do not add broad tests merely to increase
coverage. Add tests for correctness, regression risk, dispatch, contracts, or
determinism when the change affects those behaviors.

## Change workflow

1. Inspect the current implementation and its nearest tests before editing.
2. State the behavior and contract that must remain true after the change.
3. Implement the smallest coherent patch using existing patterns.
4. Run focused tests first, then the narrowest relevant repository suite.
5. Review `git diff`, including staged and unstaged changes, before committing.
6. In the PR, describe the behavior change, validation commands, results, and any
   hardware-dependent checks that could not run.

For new operators or cross-layer changes, also follow the contributor guide under
`docs/contributing/`, especially `contributor-guide.md` and `testing.md`.
