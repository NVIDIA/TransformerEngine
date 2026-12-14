# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Capture and replay cuDNN score modifier graph construction."""

# Only graph construction operations may run when replaying an executable's description.
_GRAPH_METHODS = {
    "abs",
    "add",
    "add_square",
    "bias",
    "binary_select",
    "ceil",
    "cmp_eq",
    "cmp_ge",
    "cmp_gt",
    "cmp_le",
    "cmp_lt",
    "cmp_neq",
    "concatenate",
    "cos",
    "div",
    "elu",
    "elu_backward",
    "erf",
    "exp",
    "floor",
    "gelu",
    "gelu_approx_tanh",
    "gelu_approx_tanh_backward",
    "gelu_backward",
    "gen_index",
    "genstats",
    "identity",
    "leaky_relu",
    "leaky_relu_backward",
    "log",
    "logical_and",
    "logical_not",
    "logical_or",
    "matmul",
    "max",
    "min",
    "mod",
    "mul",
    "neg",
    "pow",
    "reciprocal",
    "reduction",
    "relu",
    "relu_backward",
    "reshape",
    "rsqrt",
    "scale",
    "sigmoid",
    "sigmoid_backward",
    "sin",
    "slice",
    "softplus",
    "softplus_backward",
    "sqrt",
    "sub",
    "swish",
    "swish_backward",
    "tan",
    "tanh",
    "tanh_backward",
    "tensor",
    "tensor_like",
    "tensor_scalar",
    "transpose",
}
_TENSOR_METHODS = {
    "set_alignment",
    "set_data_type",
    "set_dim",
    "set_is_pass_by_value",
    "set_is_virtual",
    "set_name",
    "set_output",
    "set_ragged_offset",
    "set_ragged_offset_multiplier",
    "set_reordering_type",
    "set_stride",
    "set_uid",
    "set_vector_count_and_dimension",
}


def _unwrap(value):
    if isinstance(value, _GraphObject):
        return value._value
    if type(value) in (tuple, list):
        return type(value)(_unwrap(item) for item in value)
    if isinstance(value, dict):
        return {key: _unwrap(item) for key, item in value.items()}
    return value


class _GraphObject:
    """Forward graph and tensor calls to cuDNN while recording graph mutations."""

    def __init__(self, recorder, value, index=None):
        object.__setattr__(self, "_recorder", recorder)
        object.__setattr__(self, "_value", value)
        object.__setattr__(self, "_index", index)

    @property
    def __class__(self):
        return type(self._value)

    def __repr__(self):
        return repr(self._value)

    def __getattr__(self, name):
        method = getattr(self._value, name)
        if self._index is not None and name.startswith("get_"):
            return method
        if not callable(method):
            self._recorder.replayable = False
            return method

        def call(*args, **kwargs):
            allowed = _GRAPH_METHODS if self._index is None else _TENSOR_METHODS
            if name not in allowed:
                self._recorder.replayable = False
            result = method(*_unwrap(args), **_unwrap(kwargs))
            result = self._recorder.wrap_result(result)
            if self._recorder.replayable:
                self._recorder.record_call(self._index, name, args, kwargs, result)
            return result

        return call

    def __setattr__(self, name, value):
        self._recorder.replayable = False
        setattr(self._value, name, _unwrap(value))


class ScoreModRecorder:
    """Record one SDPA graph, including references across its modifier callbacks."""

    def __init__(self, cudnn):
        self.cudnn = cudnn
        self.replayable = True
        self.callbacks = []
        self._tensors = {}
        self._calls = []

    def _tensor(self, value):
        identity = id(value)
        if identity not in self._tensors:
            self._tensors[identity] = _GraphObject(self, value, len(self._tensors))
        return self._tensors[identity]

    def wrap_result(self, result):
        """Wrap tensor results so subsequent mutations can be recorded."""
        if isinstance(result, (tuple, list)):
            return type(result)(self.wrap_result(item) for item in result)
        if hasattr(result, "get_uid"):
            return self._tensor(result)
        return result

    def _encode(self, value):
        if isinstance(value, _GraphObject) and value._recorder is self and value._index is not None:
            return {"tensor": value._index}
        # Replay restores plain Python values, so preserve exact types in the codec.
        value_type = type(value)
        if value_type in (type(None), bool, int, float, str):
            return value
        if value_type is tuple:
            return {"tuple": [self._encode(item) for item in value]}
        if value_type is list:
            return [self._encode(item) for item in value]
        enum_type = value_type.__name__
        if getattr(self.cudnn, enum_type, None) is value_type and hasattr(value, "name"):
            return {"enum": [enum_type, value.name]}
        self.replayable = False
        return None

    def record_call(self, index, name, args, kwargs, result):
        """Save a graph or tensor call with its argument and result bindings."""
        self._calls.append(
            (
                index,
                name,
                self._encode(args),
                {key: self._encode(value) for key, value in kwargs.items()},
                self._encode(result),
            )
        )

    def wrap(self, name, callback):
        """Record a callback while evaluating it once on the graph being compiled."""
        if callback is None:
            return None

        def record(graph, score, operands):
            score = self._tensor(score)
            operands = {key: self._tensor(value) for key, value in operands.items()}
            self._calls = []
            output = callback(_GraphObject(self, graph), score, operands)
            if isinstance(output, _GraphObject) and output._recorder is self:
                self.callbacks.append(
                    (
                        name,
                        score._index,
                        {key: value._index for key, value in operands.items()},
                        self._calls,
                        output._index,
                    )
                )
            else:
                self.replayable = False
            return _unwrap(output)

        return record

    def finish(self):
        """Return the recipe and release the graph tensors held during recording."""
        self._tensors.clear()
        return self.callbacks if self.replayable and self.callbacks else None


class ScoreModReplay:
    """Recreate the recorded graph using the scores and operands supplied by cuDNN."""

    def __init__(self, cudnn, callbacks):
        self.cudnn = cudnn
        self.callbacks = iter(callbacks)
        self._tensors = {}

    def _decode(self, value):
        if isinstance(value, list):
            return [self._decode(item) for item in value]
        if isinstance(value, dict):
            if "tensor" in value:
                return self._tensors[value["tensor"]]
            if "tuple" in value:
                return tuple(self._decode(item) for item in value["tuple"])
            enum_type, member = value["enum"]
            if enum_type.startswith("_") or member.startswith("_"):
                raise RuntimeError("Invalid cuDNN score modifier enum.")
            return getattr(getattr(self.cudnn, enum_type), member)
        return value

    def _bind(self, binding, value):
        if isinstance(binding, dict) and "tuple" in binding:
            binding = binding["tuple"]
        if isinstance(binding, list):
            for item, result in zip(binding, value, strict=True):
                self._bind(item, result)
        elif isinstance(binding, dict) and "tensor" in binding:
            self._tensors[binding["tensor"]] = value

    def callback(self, name):
        """Return the cuDNN callback for a recorded modifier."""

        def replay(graph, score, operands):
            recording = next(self.callbacks, None)
            if recording is None or recording[0] != name:
                raise RuntimeError(
                    "cuDNN invoked score modifiers in a different order than recorded."
                )
            _, score_index, inputs, calls, output_index = recording
            self._tensors[score_index] = score
            self._tensors.update((index, operands[key]) for key, index in inputs.items())
            for index, method, args, kwargs, binding in calls:
                allowed = _GRAPH_METHODS if index is None else _TENSOR_METHODS
                if method not in allowed:
                    raise RuntimeError(f"Invalid cuDNN score modifier operation {method!r}.")
                target = graph if index is None else self._tensors[index]
                result = getattr(target, method)(
                    *self._decode(args),
                    **{key: self._decode(value) for key, value in kwargs.items()},
                )
                self._bind(binding, result)
            return self._tensors[output_index]

        return replay

    def check_complete(self):
        """Raise if cuDNN left any recorded modifier calls unused."""
        if next(self.callbacks, None) is not None:
            raise RuntimeError("cuDNN did not replay all recorded score modifiers.")
