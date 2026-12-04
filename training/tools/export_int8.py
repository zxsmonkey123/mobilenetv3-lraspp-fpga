"""Export a QAT Fast-SCNN checkpoint as a CPU INT8 reference and convolution parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.ao.nn.quantized import Conv2d
from torch.ao.quantization.quantize_fx import convert_fx
from torch.utils.data import DataLoader

from distill.data import BDDDistillDataset, CLASSES, DATASET_ROOT, MEAN, STD
from distill.models import build_model
from distill.quantization import example_input, prepare_student
from distill.training import evaluate


def convolution_parameters(model, example):
    params, layers, handles = {}, {}, []

    def record(name, module, inputs, output):
        x = inputs[0]
        weight = module.weight()
        scales = weight.q_per_channel_scales()
        bias = module.bias().detach() if module.bias() is not None else torch.zeros_like(scales)
        prefix = name + '.'
        params[prefix + 'weight'] = weight.int_repr().numpy()
        params[prefix + 'weight_scale'] = scales.numpy()
        params[prefix + 'weight_zero_point'] = weight.q_per_channel_zero_points().numpy()
        params[prefix + 'bias_fp32'] = bias.numpy()
        acc_scale = scales.numpy() * x.q_scale()
        bias_int = np.rint(bias.numpy() / acc_scale)
        if not np.isfinite(bias_int).all() or (np.abs(bias_int) > 2**31 - 1).any():
            raise OverflowError(f'{name}: bias does not fit in INT32')
        params[prefix + 'bias_int32'] = bias_int.astype(np.int32)
        fraction, exponent = np.frexp(acc_scale / output.q_scale())
        multipliers = np.rint(fraction * 2**31).astype(np.int64)
        rounded_up = multipliers == 2**31
        multipliers[rounded_up] //= 2
        exponent[rounded_up] += 1
        params[prefix + 'requant_multiplier'] = multipliers.astype(np.int32)
        params[prefix + 'requant_right_shift'] = (31 - exponent).astype(np.int32)
        layers[name] = dict(
            type=type(module).__name__, shape=list(weight.shape), groups=module.groups,
            stride=list(module.stride), padding=list(module.padding), dilation=list(module.dilation),
            weight_axis=weight.q_per_channel_axis(),
            input_scale=x.q_scale(), input_zero_point=x.q_zero_point(), input_dtype=str(x.dtype),
            output_scale=output.q_scale(), output_zero_point=output.q_zero_point(),
            output_dtype=str(output.dtype),
        )

    for name, module in model.named_modules():
        if isinstance(module, Conv2d):
            handles.append(module.register_forward_hook(
                lambda module, inputs, output, name=name: record(name, module, inputs, output)))
    try:
        with torch.inference_mode():
            model(example)
    finally:
        for handle in handles:
            handle.remove()
    return params, layers


def rgb_lookup_table(input_layer):
    rgb = torch.arange(256, dtype=torch.float32)[None, :] / 255
    normalized = (rgb - torch.tensor(MEAN)[:, None]) / torch.tensor(STD)[:, None]
    return torch.quantize_per_tensor(
        normalized, input_layer['input_scale'], input_layer['input_zero_point'],
        torch.quint8).int_repr().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--limit-val', type=int)
    args = parser.parse_args()
    if args.limit_val is not None and (args.limit_val < 1 or not args.evaluate):
        parser.error('--limit-val requires --evaluate and a positive count')

    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if not state.get('qat') or state['spec']['model'] != 'fastscnn_narrow':
        parser.error('An INT8 QAT-trained Fast-SCNN checkpoint is required')
    spec = state['spec']
    float_model = build_model(spec)
    conv_count = sum(isinstance(module, torch.nn.Conv2d) for module in float_model.modules())
    prepared = prepare_student(float_model, spec)
    prepared.load_state_dict(state['model'], strict=True)
    quantized = convert_fx(prepared.eval())
    dequantized = [node for node in quantized.graph.nodes
                   if node.op == 'call_method' and node.target == 'dequantize']
    if len(dequantized) != 1 or any(node.op != 'output' for node in dequantized[0].users):
        raise RuntimeError('The converted graph has an unexpected intermediate floating-point path')
    example = example_input(spec)
    params, layers = convolution_parameters(quantized, example)
    if len(layers) != conv_count:
        raise RuntimeError(f'Only {len(layers)} of {conv_count} convolutions converted to INT8')
    params['input_rgb_lut'] = rgb_lookup_table(next(iter(layers.values())))
    graph_qparams = {
        node.target: getattr(quantized, node.target).item()
        for node in quantized.graph.nodes if node.op == 'get_attr'
        and isinstance(getattr(quantized, node.target), torch.Tensor)
        and getattr(quantized, node.target).numel() == 1
    }

    args.out.mkdir(parents=True, exist_ok=True)
    script = args.out / 'int8_reference.pt'
    traced = torch.jit.trace(quantized, example)
    traced.save(str(script))
    reloaded = torch.jit.load(str(script)).eval()
    with torch.inference_mode():
        torch.testing.assert_close(reloaded(example), quantized(example), rtol=0, atol=0)
    (args.out / 'int8_graph.txt').write_text(quantized.code, encoding='utf-8')
    np.savez(args.out / 'int8_weights.npz', **params)
    metadata = dict(input_hw=spec['size'], logits_hw=tuple(n // 8 for n in spec['size']),
                    mean_rgb=MEAN, std_rgb=STD, classes=CLASSES, layers=layers,
                    graph_qparams=graph_qparams, cpu_backend='fbgemm', float_bias_reference=True)
    if args.evaluate:
        val = BDDDistillDataset(args.dataset_root, 'val', spec['size'], limit=args.limit_val)
        metadata['validation'] = evaluate(reloaded, DataLoader(val, batch_size=1), 'cpu')
        metadata['validation_count'] = len(val)
        print(f"CPU INT8 mIoU: {metadata['validation']['mIoU']:.2f}% on {len(val)} images")
    (args.out / 'int8_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n',
                                               encoding='utf-8')
    print(f'INT8 export verified: {len(layers)} quantized convolutions in {script}')


if __name__ == '__main__':
    main()
