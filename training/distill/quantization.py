"""Static, per-channel weight QAT using the PyTorch CPU INT8 reference backend."""

import torch
from torch.ao.quantization import get_default_qat_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_qat_fx


def example_input(spec):
    return torch.zeros(1, 3, *spec['size'])


def prepare_student(model, spec):
    torch.backends.quantized.engine = 'fbgemm'
    # Dropout is an identity at inference. Remove it from the QAT graph so the
    # final classification convolution can consume the preceding INT8 output.
    del model.decode[2]
    prepared = prepare_qat_fx(model.train(), get_default_qat_qconfig_mapping('fbgemm'),
                              (example_input(spec),))
    cat = next(node for node in prepared.graph.nodes if node.target == torch.cat)
    observers = cat.args[0]
    shared = prepared.get_submodule(observers[0].target)
    for observer in observers[1:]:
        # Quantized bilinear interpolation preserves its input scale. Observe
        # the pool projection with the concat scale before that interpolation.
        resize = observer.args[0]
        projection_observer = resize.args[0]
        prepared.set_submodule(projection_observer.target, shared)
    return prepared
