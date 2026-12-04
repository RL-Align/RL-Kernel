# SPDX-License-Identifier: Apache-2.0
"""INK-56: TorchTitan model packages that Miles loads by ``--titan-model-name``.

Miles resolves ``--titan-model-name <name>`` against
``_MODEL_PACKAGE_ROOTS``; ``titan_bootstrap/sitecustomize.py`` prepends this
package to that tuple when ``RLK_MILES_TITAN_MODEL_ROOT`` is set.
"""
