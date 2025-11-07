import pytorch_optimizer as pto
import timm
import torch
import torch.nn as nn

from . import activation_functions, disable_weight_decay_for_frac_af, losses
from .networks import efficientnet, resnet


def get_activation_fc(name):
    """From cmd argument to class reference"""
    activation_fcs = {
        'relu': nn.ReLU,
        'swish': nn.SiLU,
        'mish': nn.Mish,
        'sig': activation_functions.Sigmoid,
        'selu': nn.SELU,
        'elu': nn.ELU,
        'prelu': activation_functions.PReLU,
        'leaky_relu': nn.LeakyReLU,
        'gelu': activation_functions.GELU,
        'falu': activation_functions.FALU,
        'frac_swish': activation_functions.FracSwish,
        'frac_mish': activation_functions.FracMish,
        'frac_sig': activation_functions.FracSig,
        'frac_gelu': activation_functions.FracGelu,
        'inter_sig': activation_functions.InterSig,
    }
    return activation_fcs[name]


def get_model(name, activation_fc, num_classes) -> nn.Module:
    """From cmd argument to class reference"""
    if 'resnet' in name:
        return getattr(resnet, name)(activation_fc, num_classes)

    elif 'effnet' in name:
        # can you untangle this? :)
        models = {f'effnet{el}': getattr(efficientnet, f'efficientnet_{el}') for el in [f'b{i}' for i in range(8)]}
        return models[name](activation_fc=activation_fc, num_classes=num_classes)

    # Grab model from timm and recursively replace its activation functions with ours
    elif 'mobilenetv4' in name:
        model = timm.create_model(name, num_classes=num_classes)
        counter = activation_functions.replace_activation_fc(model, activation_fc, nn.ReLU)
        assert counter > 0, 'Number of replaced functions is {counter} < 0'
        return model

    elif 'convnext' in name:
        model = timm.create_model(name, num_classes=num_classes, use_grn=False)
        counter = activation_functions.replace_activation_fc(model, activation_fc, timm.layers.activations.GELU)
        assert counter > 0, 'Number of replaced functions is {counter} < 0'
        return model

    elif 'eva' in name:

        model = timm.create_model(name, num_classes=num_classes)
        counter = activation_functions.replace_activation_fc(model, activation_fc, nn.modules.activation.SiLU)
        assert counter > 0, 'Number of replaced functions is {counter} < 0'
        return model

    else:
        raise ValueError()


def get_loss_fc(name: str, frac_order: float, label_smoothing: float):
    """From cmd argument to class reference"""
    loss_fcs = {
        'mse': nn.MSELoss(),
        'huber': nn.HuberLoss(),
        'ce': nn.CrossEntropyLoss(label_smoothing=label_smoothing),
        'frac_mse': losses.FracMSE(frac_order=frac_order),
        'frac_huber': losses.FracHuber(frac_order=frac_order),
        'frac_ce': losses.FracCE(frac_order=frac_order, label_smoothing=label_smoothing),
    }
    return loss_fcs[name]


def get_optimizer(name: str, lr: float, net: torch.nn.Module, wd: float = 5e-4):
    if name == 'sgd':
        params = disable_weight_decay_for_frac_af(net.named_parameters(), wd)
        optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=0.9,
        )
    elif name == 'adam':
        params = disable_weight_decay_for_frac_af(net.named_parameters(), wd)
        optimizer = torch.optim.Adam(
            params,
            lr=lr,
        )
    elif name == 'lookahead':
        params = disable_weight_decay_for_frac_af(net.named_parameters(), wd)
        optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=0.9,
        )
        optimizer = pto.Lookahead(optimizer)  # type: ignore
    elif name == 'AdamW':
        optimizer = torch.optim.AdamW(
            params=disable_weight_decay_for_frac_af(net.named_parameters(), wd),
            lr=lr,
        )
    else:
        raise ValueError(f'Unknown optimizer {name}')

    return optimizer
