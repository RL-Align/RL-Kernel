# SPDX-License-Identifier: Apache-2.0
"""Batch order that does not depend on completion order, random prompt uids or hash seeds.

verl's v1 sync trainer takes the batch from TransferQueue in the order samples finished, then balances it
across data-parallel ranks and cuts micro-batches in that order. Float32 sums of micro-batch gradients
change in their last bits with that order, so two identical runs end with different small parameters.
"""  # noqa: E501

import torch
from tensordict import NonTensorData, NonTensorStack, TensorDictBase


def split_sample_key(key):
    """``{uid}_{session_id}_{index}`` -> (uid, session_id, output index); the uid has no underscore."""  # noqa: E501
    uid, session, output = key.rsplit("_", 2)
    return uid, int(session), int(output)


def canonical_key_order(keys, dataset_index):
    """Positions that sort sample keys by (dataset index of the prompt, session id, output index).

    ``dataset_index`` maps each key's uid to the prompt's dataset ``index`` field. The uid is random in every
    run, so two prompts sharing one dataset index cannot be ordered and are refused.
    """  # noqa: E501
    owner = {}
    for key in keys:
        uid = split_sample_key(key)[0]
        label = str(dataset_index[uid])
        if owner.setdefault(label, uid) != uid:
            raise ValueError(
                f"two prompts share dataset index {label!r}; no run-independent order exists"
            )
    return sorted(
        range(len(keys)),
        key=lambda i: (
            str(dataset_index[split_sample_key(keys[i])[0]]),
            *split_sample_key(keys[i])[1:],
        ),
    )


def canonical_row_order(rows, tie_keys=None):
    """Positions that sort token rows lexicographically.

    Rows with equal tokens are ordered by ``tie_keys`` (their stable sample identities); without ``tie_keys`` they
    keep their incoming order, which is the order the driver happened to produce.
    """  # noqa: E501
    if tie_keys is None:
        return sorted(range(len(rows)), key=lambda i: tuple(rows[i]))
    return sorted(range(len(rows)), key=lambda i: (tuple(rows[i]), tie_keys[i]))


def sample_identities(data):
    """(dataset index as text, replicate number) of every row, or None when the batch carries no such columns.

    The pair names the sample in every run and layout (``generated_batches.sample_key`` joins the same two values).
    """  # noqa: E501
    names = {str(name) for name in data.keys()}
    if not {"index", "session_id"} <= names:
        return None

    def plain(column):
        return [v.item() if isinstance(v, torch.Tensor) else v for v in list(column)]

    return [
        (str(i), int(s))
        for i, s in zip(plain(data["index"]), plain(data["session_id"]), strict=True)
    ]


def canonical_batch(data):
    """``data`` with its rows in token order, ties between equal rows broken by sample identity."""
    rows = [row.tolist() for row in data["input_ids"].detach().cpu().unbind()]
    order = canonical_row_order(rows, sample_identities(data))
    return data if order == list(range(len(rows))) else reorder_tensordict(data, order)


def reorder_tensordict(data, order):
    """Rebuild a TensorDict with its rows in ``order`` (jagged nested tensors cannot be indexed)."""
    index = torch.tensor(order, dtype=torch.long)
    rebuilt = {}
    for name in data.keys():
        value = data.get(name)
        if isinstance(value, NonTensorData):
            rebuilt[name] = value
        elif isinstance(value, NonTensorStack):
            rebuilt[name] = NonTensorStack(*[NonTensorData(value.tolist()[i]) for i in order])
        elif isinstance(value, torch.Tensor) and value.is_nested:
            rows = value.unbind()
            layout = value.layout if value.layout == torch.jagged else torch.strided
            rebuilt[name] = torch.nested.as_nested_tensor([rows[i] for i in order], layout=layout)
        elif isinstance(value, torch.Tensor):
            rebuilt[name] = value.index_select(0, index.to(value.device))
        elif isinstance(value, TensorDictBase):
            rebuilt[name] = reorder_tensordict(value, order)
        else:
            raise TypeError(f"cannot reorder field {name!r} of type {type(value).__name__}")
    result = type(data)(rebuilt, batch_size=data.batch_size, device=data.device)
    return result
