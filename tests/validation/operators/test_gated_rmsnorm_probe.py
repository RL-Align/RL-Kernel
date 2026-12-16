# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from tools.validation.operators import probe_gdn_gated_rmsnorm_dx as probe


def test_probe_diagnostic_mismatches_do_not_fail_qualification():
    assert probe.main() == 0


def test_probe_counts_required_regressions_in_exit_status(monkeypatch):
    real_op = probe.gdn_gated_rmsnorm

    def bad_candidate(*args, **kwargs):
        return 2 * real_op(*args, **kwargs)

    monkeypatch.setattr(probe, "gdn_gated_rmsnorm", bad_candidate)
    assert probe.main() == 1
