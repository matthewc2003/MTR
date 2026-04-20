import _init_path
import argparse
from pathlib import Path
import numpy as np
import torch

from mtr.config import cfg, cfg_from_yaml_file, cfg_from_list
from mtr.datasets import build_dataloader
from mtr.models import model as model_utils
from mtr.utils import common_utils


def parse_config():
    parser = argparse.ArgumentParser(description='decoder benchmark')
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--num_batches', type=int, default=10)
    parser.add_argument('--warmup_batches', type=int, default=2)
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER)

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])

    np.random.seed(1024)
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()

    batch_size = args.batch_size if args.batch_size is not None else cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU

    dataset, dataloader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        batch_size=batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=False
    )

    model = model_utils.MotionTransformer(config=cfg.MODEL)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    layer_time_sums = None
    decoder_total_sum = 0.0
    measured_batches = 0

    with torch.no_grad():
        for i, batch_dict in enumerate(dataloader):
            if i >= args.warmup_batches + args.num_batches:
                break

            _ = model(batch_dict)

            layer_stats = model.motion_decoder.forward_ret_dict.get('decoder_layer_time_stats', None)
            decoder_total_ms = model.motion_decoder.forward_ret_dict.get('decoder_total_ms', None)

            if i < args.warmup_batches:
                continue

            if layer_stats is None or decoder_total_ms is None:
                raise RuntimeError('decoder timing stats not found; check your instrumentation')

            if layer_time_sums is None:
                layer_time_sums = [0.0 for _ in range(len(layer_stats))]

            for j, stat in enumerate(layer_stats):
                layer_time_sums[j] += stat['layer_ms']

            decoder_total_sum += decoder_total_ms
            measured_batches += 1

            print(f'batch {measured_batches}: decoder_total_ms={decoder_total_ms:.3f}, layer_stats={layer_stats}')

    print('\n=== Decoder Benchmark Summary ===')
    print(f'measured_batches={measured_batches}')
    print(f'avg_decoder_total_ms={decoder_total_sum / measured_batches:.3f}')

    for j, s in enumerate(layer_time_sums):
        print(f'avg_layer_{j}_ms={s / measured_batches:.3f}')


if __name__ == '__main__':
    main()