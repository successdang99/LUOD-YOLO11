import warnings
warnings.filterwarnings('ignore')
import argparse
import logging
import math
import os
import random
import time
import sys
from copy import deepcopy
from pathlib import Path
from threading import Thread

import numpy as np
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.utils.data
import yaml
from torch.cuda import amp
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from ultralytics import YOLO
from ultralytics.utils.torch_utils import select_device
from ultralytics.nn.tasks import attempt_load_weights


def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--weights',
        type=str,
        default=r'C:\Users\Success\Desktop\Success\UOD_Webapp\models\SSI\train802\weights\best.pt',
        help='trained weights path'
    )
    parser.add_argument('--batch', type=int, default=1, help='total batch size for all GPUs')
    parser.add_argument('--imgs', nargs='+', type=int, default=[640, 640], help='[height, width] image sizes')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--warmup', default=200, type=int, help='warmup time')
    parser.add_argument('--testtime', default=1000, type=int, help='test time')
    parser.add_argument('--half', action='store_true', default=False, help='fp16 mode.')
    opt = parser.parse_args()

    device = select_device(opt.device)

    # Model
    weights = opt.weights
    if weights.endswith('.pt'):
        model = attempt_load_weights(weights, device=device, fuse=True)
        print(f'Loaded {weights}')
    else:
        model = YOLO(weights).model
        model.fuse()

    model = model.to(device)
    model.eval()

    example_inputs = torch.randn((opt.batch, 3, *opt.imgs)).to(device)

    if opt.half:
        model = model.half()
        example_inputs = example_inputs.half()

    print('begin warmup...')
    with torch.inference_mode():
        for i in tqdm(range(opt.warmup), desc='warmup....'):
            model(example_inputs)

    # Start peak-memory measurement only after warm-up.
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    print('begin test latency...')
    time_arr = []

    with torch.inference_mode():
        for i in tqdm(range(opt.testtime), desc='test latency....'):
            if device.type == 'cuda':
                torch.cuda.synchronize()

            start_time = time.time()
            model(example_inputs)

            if device.type == 'cuda':
                torch.cuda.synchronize()

            end_time = time.time()
            time_arr.append(end_time - start_time)

    std_time = np.std(time_arr)
    infer_time_per_image = np.sum(time_arr) / (opt.testtime * opt.batch)

    if device.type == 'cuda':
        peak_gpu_memory_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        memory_text = f' | Peak GPU memory:{peak_gpu_memory_mib:.1f} MiB'
    else:
        memory_text = ''

    if weights.endswith('.pt'):
        print(
            f'model weights:{opt.weights} size:{get_weight_size(opt.weights)}M '
            f'(bs:{opt.batch}) Latency:{infer_time_per_image:.5f}s '
            f'+- {std_time:.5f}s fps:{1 / infer_time_per_image:.1f}'
            f'{memory_text}'
        )
    else:
        print(
            f'model yaml:{opt.weights} (bs:{opt.batch}) '
            f'Latency:{infer_time_per_image:.5f}s +- {std_time:.5f}s '
            f'fps:{1 / infer_time_per_image:.1f}{memory_text}'
        )