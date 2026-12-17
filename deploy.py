"""Déploiement : export ONNX (vérifié), quantification int8 statique, taille, MAC, latence CPU et précision.

  python deploy.py            # tous les modèles présents dans models/

Latence : ONNX Runtime, 1 thread, lot de 1 image, médiane de 300 inférences après 30 de chauffe.
Quantification : statique (QDQ), calibrée sur 512 images d'ENTRAÎNEMENT (jamais sur le test).
La première convolution (3 canaux d'entrée) reste en float32 : quantifier l'entrée normalisée et cette couche
coûtait jusqu'à 20 points à l'étudiant (analyse couche par couche). La version « tout int8 » est aussi mesurée.
"""
import json, time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from kdx import data
from kdx.models import Logits, ResNet20, TinySepCNN, n_params

ICI = Path(__file__).resolve().parent
OUT = ICI / 'results' / 'onnx'


def macs(m):
    tot = [0]
    def h(mod, i, o):
        if isinstance(mod, torch.nn.Conv2d):
            tot[0] += o.numel() // o.shape[0] * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, torch.nn.Linear):
            tot[0] += mod.in_features * mod.out_features
    hs = [x.register_forward_hook(h) for x in m.modules() if isinstance(x, (torch.nn.Conv2d, torch.nn.Linear))]
    with torch.no_grad(): m(torch.zeros(1, 3, 32, 32))
    for x in hs: x.remove()
    return tot[0]


class Calib(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter([{'x': x[i:i + 1].numpy()} for i in range(len(x))])

    def get_next(self):
        return next(self.it, None)


def session(f, threads=1):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
    return ort.InferenceSession(str(f), o, providers=['CPUExecutionProvider'])


def precision(f, xte, yte):
    s = session(f, 4); ok = 0
    for xb, yb in data.lots(xte, yte, 500):
        ok += (s.run(None, {'x': xb.numpy()})[0].argmax(1) == yb.numpy()).sum()
    return ok / len(yte)


def latence(f):
    s = session(f, 1); x = np.random.default_rng(0).standard_normal((1, 3, 32, 32)).astype(np.float32)
    for _ in range(30): s.run(None, {'x': x})
    t = []
    for _ in range(300):
        t0 = time.perf_counter(); s.run(None, {'x': x}); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    xtr, _, xte, yte = data.charger()
    calib = data.normaliser(xtr[torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0))[:512]])
    res = []
    for pt in sorted((ICI / 'models').glob('*.pt')):
        nom = pt.stem
        m = (ResNet20() if nom.startswith('prof') else TinySepCNN())
        m.load_state_dict(torch.load(pt, weights_only=True)); m.eval()
        f32, pre, i8 = OUT / f'{nom}.onnx', OUT / f'{nom}.pre.onnx', OUT / f'{nom}.int8.onnx'
        w = Logits(m).eval()
        torch.onnx.export(w, torch.zeros(1, 3, 32, 32), f32, input_names=['x'], output_names=['logits'],
                          dynamic_axes={'x': {0: 'n'}}, opset_version=17, dynamo=False)
        with torch.no_grad():
            ecart = float(np.abs(session(f32).run(None, {'x': xte[:64].float().div(255).sub(data.MOY.view(1, 3, 1, 1)).div(data.STD.view(1, 3, 1, 1)).numpy()})[0]
                                 - m(data.normaliser(xte[:64]))[0].numpy()).max())
        quant_pre_process(str(f32), str(pre))
        premiere = next(n.name for n in onnx.load(str(pre)).graph.node if n.op_type == 'Conv')
        tout = OUT / f'{nom}.int8_tout.onnx'
        for sortie, excl in ((i8, [premiere]), (tout, [])):
            quantize_static(str(pre), str(sortie), Calib(calib), quant_format=QuantFormat.QDQ, nodes_to_exclude=excl,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
        pre.unlink()
        r = dict(nom=nom, params=n_params(m), macs=macs(m), ecart_onnx=ecart,
                 ko_fp32=round(f32.stat().st_size / 1024, 1), ko_int8=round(i8.stat().st_size / 1024, 1),
                 acc_fp32=float(precision(f32, xte, yte)), acc_int8=float(precision(i8, xte, yte)),
                 acc_int8_tout=float(precision(tout, xte, yte)),
                 ms_fp32=latence(f32), ms_int8=latence(i8))
        res.append(r); print(json.dumps(r), flush=True)
    (ICI / 'results' / 'deploiement.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
