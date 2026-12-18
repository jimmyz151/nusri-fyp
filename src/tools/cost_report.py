"""Report inference cost: Params, FLOPs and latency (read-only).

This is the standalone measurement tool for `docs/zznet-knowledge/08_Protocol/research-protocol.md` §6.  It builds the
configured network, optionally loads a trained state dict, and measures one
448x448 RGB frame at batch 1 on the requested device.  It never reads SPEED+
images or labels, never trains, and never writes into an accuracy table.

Protocol: warm-up first, then `TEST.COST_ITERS` timed frames per repeat,
`TEST.COST_REPEATS` repeats; report median and P95.  A research model that keeps
an internal auxiliary branch at inference counts that branch too, because the
measurement runs the real inference forward.

    $PY src/tools/cost_report.py --cfg configs/active/zznet-S-baseline.yaml \
        --weights checkpoints/<EXP>/model_final.pth.tar --json results/cost.json
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os

import torch

import _init_paths

from config import cfg, update_config
from nets import build_spnv2
from utils.cost import measure_cost
from utils.utils import install_warning_hygiene

install_warning_hygiene()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', required=True,
                        help='experiment configure file name')
    parser.add_argument('--weights', default=None,
                        help='optional state dict to load before measuring')
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--iters', type=int, default=None,
                        help='timed frames per repeat (default TEST.COST_ITERS)')
    parser.add_argument('--warmup', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=None)
    parser.add_argument('--no-latency', action='store_true',
                        help='skip timing, report params and FLOPs only')
    parser.add_argument('--json', default=None, help='write the report here')
    parser.add_argument('opts', default=None, nargs=argparse.REMAINDER,
                        help='Modify config options using the command-line')
    return parser.parse_args()


def main(run_cfg):
    args = parse_args()
    update_config(run_cfg, args)
    run_cfg = run_cfg.clone()
    run_cfg.defrost()
    if args.iters is not None:
        run_cfg.TEST.COST_ITERS = args.iters
    if args.warmup is not None:
        run_cfg.TEST.COST_WARMUP = args.warmup
    if args.repeats is not None:
        run_cfg.TEST.COST_REPEATS = args.repeats
    run_cfg.freeze()

    if args.device == 'auto':
        use_cuda = run_cfg.CUDA and torch.cuda.is_available()
    else:
        use_cuda = args.device == 'cuda'
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda:0') if use_cuda else torch.device('cpu')

    # Cost depends on the architecture, not on the weight values.  The backbone
    # file is therefore skipped unless a full state dict is supplied.
    init_cfg = run_cfg.clone()
    init_cfg.defrost()
    init_cfg.MODEL.BACKBONE.PRETRAINED = None
    init_cfg.MODEL.PRETRAIN_FILE = None
    init_cfg.freeze()
    model = build_spnv2(init_cfg).to(device)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location='cpu'), strict=True)

    cost = measure_cost(model, run_cfg, device,
                        with_latency=not args.no_latency)
    cost.update({'config': args.cfg, 'weights': args.weights,
                 'mode': run_cfg.MODE})
    print(json.dumps(cost, indent=2))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w') as handle:
            json.dump(cost, handle, indent=2)


if __name__ == '__main__':
    main(cfg)
