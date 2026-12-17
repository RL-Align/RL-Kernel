# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Real Miles callback contract exercised by the miles-contract CI suite."""

import pytest

from rl_engine.integrations.orchestrators.miles.install import (
    CUSTOM_MEGATRON_INIT_PATH,
    custom_megatron_init,
)


def test_miles_validates_the_callback_config():
    from miles.utils.args.custom_function import CustomFunctionConfig
    from miles.utils.function_registry import load_function

    fields = {
        "rl_kernel_miles_enabled": "1",
        "rl_kernel_attention_case": "P/R",
        "rl_kernel_ffn_case": "P/P",
        "rl_kernel_logp_case": "R/R",
        "rl_kernel_readback_dir": "/tmp/readback",
    }
    config = CustomFunctionConfig(path=CUSTOM_MEGATRON_INIT_PATH, config=fields)

    assert load_function(config.path) is custom_megatron_init
    assert config.config is not None
    assert config.config.model_dump() == fields
    assert CustomFunctionConfig.model_validate(config.model_dump()).model_dump() == {
        "path": CUSTOM_MEGATRON_INIT_PATH,
        "config": fields,
    }

    for field in fields:
        incomplete = dict(fields)
        value = incomplete.pop(field)
        with pytest.raises(ValueError, match=rf"missing fields.*{field}"):
            CustomFunctionConfig(path=config.path, config=incomplete)
        misspelled = field + "_typo"
        with pytest.raises(ValueError, match=misspelled):
            CustomFunctionConfig(path=config.path, config={**incomplete, misspelled: value})
