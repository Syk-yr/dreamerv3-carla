import torch
import numpy as np
import random
import os

to_np = lambda x: x.detach().cpu().numpy()


def convert(value, precision=32):
    value = np.array(value)
    if np.issubdtype(value.dtype, np.floating):
        dtype = {16: np.float16, 32: np.float32, 64: np.float64}[precision]
    elif np.issubdtype(value.dtype, np.signedinteger):
        dtype = {16: np.int16, 32: np.int32, 64: np.int64}[precision]
    elif np.issubdtype(value.dtype, np.uint8):
        dtype = np.uint8
    elif np.issubdtype(value.dtype, bool):
        dtype = bool
    else:
        raise NotImplementedError(value.dtype)
    return value.astype(dtype)

def symlog(x):
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)

def enable_deterministic_run():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

def tensorstats2(tensor, prefix=None):
    metrics = {
        "mean_1": to_np(torch.mean(tensor[...,0])),
        "std_1": to_np(torch.std(tensor[...,0])),
        "min_1": to_np(torch.min(tensor[...,0])),
        "max_1": to_np(torch.max(tensor[...,0])),
        "mean_2": to_np(torch.mean(tensor[...,1])),
        "std_2": to_np(torch.std(tensor[...,1])),
        "min_2": to_np(torch.min(tensor[...,1])),
        "max_2": to_np(torch.max(tensor[...,1])),
    }
    if prefix:
        metrics = {f"{prefix}_{k}": v for k, v in metrics.items()}
    return metrics

def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def tensorstats(tensor, prefix=None):
    metrics = {
        "mean": to_np(torch.mean(tensor)),
        "std": to_np(torch.std(tensor)),
        "min": to_np(torch.min(tensor)),
        "max": to_np(torch.max(tensor)),
    }
    if prefix:
        metrics = {f"{prefix}_{k}": v for k, v in metrics.items()}
    return metrics

def tensorstats2(tensor, prefix=None):
    metrics = {
        "mean_1": to_np(torch.mean(tensor[...,0])),
        "std_1": to_np(torch.std(tensor[...,0])),
        "min_1": to_np(torch.min(tensor[...,0])),
        "max_1": to_np(torch.max(tensor[...,0])),
        "mean_2": to_np(torch.mean(tensor[...,1])),
        "std_2": to_np(torch.std(tensor[...,1])),
        "min_2": to_np(torch.min(tensor[...,1])),
        "max_2": to_np(torch.max(tensor[...,1])),
    }
    if prefix:
        metrics = {f"{prefix}_{k}": v for k, v in metrics.items()}
    return metrics


def args_type(default):
    def parse_string(x):
        if default is None:
            return x
        if isinstance(default, bool):
            return bool(["False", "True"].index(x))
        if isinstance(default, int):
            return float(x) if ("e" in x or "." in x) else int(x)
        if isinstance(default, (list, tuple)):
            return tuple(args_type(default[0])(y) for y in x.split(","))
        return type(default)(x)

    def parse_object(x):
        if isinstance(default, (list, tuple)):
            return tuple(x)
        return x

    return lambda x: parse_string(x) if isinstance(x, str) else parse_object(x)
