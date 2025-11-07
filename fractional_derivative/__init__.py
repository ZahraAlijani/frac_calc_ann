import logging
import os
import random

import numpy as np
import torch

import wandb


def get_logger(name, logger_level=logging.DEBUG, stream_level=logging.DEBUG):
    logger = logging.getLogger(name)
    logger.setLevel(logger_level)

    FORMATTER = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # logging into console
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(FORMATTER)
    stream_handler.setLevel(stream_level)
    logger.addHandler(stream_handler)

    return logger


def set_seed(seed=42):
    # https://pytorch.org/docs/stable/notes/randomness.html
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.use_deterministic_algorithms(mode=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def disable_weight_decay_for_frac_af(named_parameters, weight_decay):
    # https://github.com/huggingface/transformers/blob/7c6cd0ac28f1b760ccb4d6e4761f13185d05d90b/src/transformers/trainer.py#L800
    # iterator to list
    named_parameters = list(named_parameters)
    frac_parameters = [name for name, _ in named_parameters if 'frac_order' in name or 'beta' in name]
    weight_decay_adjusted_params = [
        {
            'params': [p for n, p in named_parameters if n not in frac_parameters],
            'weight_decay': weight_decay,
        },
        {
            'params': [p for n, p in named_parameters if n in frac_parameters],
            'weight_decay': 0.0,
        },
    ]
    return weight_decay_adjusted_params


def log_file_wandb(path: str, name: str):
    artifact = wandb.Artifact(name, 'module')
    artifact.add_file(path)
    wandb.log_artifact(artifact)
