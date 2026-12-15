"""Software NEQ/LUT and emitted case-table check on synthetic inputs. No test data."""
import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import baseline
from logicnets.nn import ensemble_to_verilog_module, generate_truth_tables, lut_inference
from members import member_outputs, slice_model


@torch.no_grad()
def check(model, x):
    # Conversion mutates quantizer flags. Run only on a disposable physical copy.
    q = model.output_quant_layer.output_quant
    scale, _ = q.get_scale_factor_bits()
    ref = member_outputs(model, x)
    codes = (ref / scale).round()
    torch.testing.assert_close(codes * scale, ref, rtol=1e-6, atol=1e-6)
    generate_truth_tables(model)
    layer = model.ensemble[1].module_list[0]
    # Check all 4^3 addresses of one emitted XS neuron against direct NEQ.
    if (layer.fan_in, int(layer.input_quant.get_scale_factor_bits()[1])) != (3, 2):
        raise ValueError('Expected XS input precision and fan-in')
    rtl = layer.gen_neuron_verilog(0, 'probe')
    entries = re.findall(r"6'b([01]{6}): M1r = 2'b([01]{2})", rtl)
    if len(entries) != 64 or len(dict(entries)) != 64:
        raise ValueError('Incomplete neuron case table')
    levels = layer.input_quant.get_state_space()
    probes = torch.zeros(64, layer.in_features)
    for addr in range(64):
        probes[addr, layer.imask[0]] = levels[[(addr >> s) & 3 for s in (4, 2, 0)]]
    layer.apply_input_quant = False
    expected = (layer(probes)[:, 0] / layer.output_quant.get_scale_factor_bits()[0]).round()
    table = dict(entries)
    actual = torch.tensor([int(table[f'{i:06b}'], 2) for i in range(64)])
    torch.testing.assert_close(expected.long(), actual, rtol=0, atol=0)

    with TemporaryDirectory() as directory:
        ensemble_to_verilog_module(model.ensemble, 'logicnet', directory, generate_bench=False)
        generated = sorted(p.name for p in Path(directory).glob('*.v'))
    lut_inference(model)
    lut = model.hybrid_outputs(x)
    torch.testing.assert_close(lut, codes, atol=0, rtol=0)
    total = lut.sum(1)
    mismatch = (ref.sum(1).argmax(1) != total.argmax(1))
    ties = (total == total.amax(1, keepdim=True)).sum(1) > 1
    if (mismatch & ~ties).any():
        raise ValueError('Non-tied class disagreement')
    return dict(samples=len(x), members=model.num_models, matched_codes=lut.numel(),
                argmax_disagreements=int(mismatch.sum()), integer_top_ties=int(ties.sum()),
                matched_neuron_cases=len(entries), emitted_files=generated)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    source = baseline.build(json.loads(state['config'])).eval()
    source.load_state_dict(state['weights'])
    x = torch.randn(512, 16, generator=torch.Generator().manual_seed(42))
    for ids in ([2], [0, 3], range(4)):
        print(json.dumps(check(slice_model(source, ids), x)))
