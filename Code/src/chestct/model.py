from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.hub import load_state_dict_from_url


RESNET50_URL = "https://download.pytorch.org/models/resnet50-0676ba61.pth"


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class ResNetWithMCDropout(nn.Module):
    """ResNet-50 with Spatial MC Dropout after conv3_x and conv4_x.

    Torchvision stage names map to the essay terminology as:
    layer1=conv2_x, layer2=conv3_x, layer3=conv4_x, layer4=conv5_x.
    """

    def __init__(
        self,
        layers: Tuple[int, int, int, int],
        num_classes: int,
        dropout_p: float = 0.2,
        use_mc_dropout: bool = True,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[Tuple[bool, bool, bool]] = None,
        norm_layer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = (False, False, False)
        self.groups = groups
        self.base_width = width_per_group

        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(Bottleneck, 64, layers[0])
        self.layer2 = self._make_layer(
            Bottleneck, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0]
        )
        self.dropout_after_conv3 = (
            nn.Dropout2d(p=dropout_p) if use_mc_dropout and dropout_p > 0 else nn.Identity()
        )
        self.layer3 = self._make_layer(
            Bottleneck, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1]
        )
        self.dropout_after_conv4 = (
            nn.Dropout2d(p=dropout_p) if use_mc_dropout and dropout_p > 0 else nn.Identity()
        )
        self.layer4 = self._make_layer(
            Bottleneck, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2]
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_bn = nn.BatchNorm1d(512 * Bottleneck.expansion)
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

        self._init_weights()

    def _make_layer(
        self,
        block,
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = [
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation,
                norm_layer,
            )
        ]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.BatchNorm1d)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.dropout_after_conv3(x)
        x = self.layer3(x)
        x = self.dropout_after_conv4(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.feature_bn(x)
        x = self.fc(x)
        return x


class TinyCNN(nn.Module):
    """Small fallback for CPU smoke tests; not the paper model."""

    def __init__(self, num_classes: int, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_p),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_p),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_resnet50(num_classes: int, dropout_p: float, use_mc_dropout: bool) -> ResNetWithMCDropout:
    return ResNetWithMCDropout(
        layers=(3, 4, 6, 3),
        num_classes=num_classes,
        dropout_p=dropout_p,
        use_mc_dropout=use_mc_dropout,
    )


def load_imagenet_weights(model: nn.Module, cache_dir: str) -> Tuple[Iterable[str], Iterable[str]]:
    model_dir = Path(cache_dir) / "checkpoints"
    model_dir.mkdir(parents=True, exist_ok=True)
    state_dict = load_state_dict_from_url(
        RESNET50_URL,
        model_dir=str(model_dir),
        map_location="cpu",
        progress=True,
    )
    filtered = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("fc."):
            continue
        filtered[key] = value
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    return missing, unexpected


def freeze_for_paper_finetuning(model: nn.Module) -> None:
    """Freeze conv1 through conv4_x; train conv5_x, final BN and classifier."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    trainable_prefixes = ("layer4", "feature_bn", "fc", "classifier")
    for name, parameter in model.named_parameters():
        if name.startswith(trainable_prefixes):
            parameter.requires_grad = True


def set_trainable(model: nn.Module, strategy: str) -> None:
    if strategy == "paper":
        freeze_for_paper_finetuning(model)
    elif strategy == "all":
        for parameter in model.parameters():
            parameter.requires_grad = True
    elif strategy == "head":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for name, parameter in model.named_parameters():
            if name.startswith(("feature_bn", "fc", "classifier")):
                parameter.requires_grad = True
    else:
        raise ValueError(f"Unknown freeze strategy: {strategy}")


def enable_mc_dropout(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            module.train()


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def build_model(
    model_name: str,
    num_classes: int,
    dropout_p: float,
    weights: str,
    cache_dir: str,
    freeze_strategy: str,
) -> nn.Module:
    if model_name == "resnet50_mc_dropout":
        model = build_resnet50(
            num_classes=num_classes,
            dropout_p=dropout_p,
            use_mc_dropout=True,
        )
    elif model_name == "resnet50":
        model = build_resnet50(num_classes=num_classes, dropout_p=0.0, use_mc_dropout=False)
    elif model_name == "tiny_cnn":
        model = TinyCNN(num_classes=num_classes, dropout_p=dropout_p)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if weights == "imagenet":
        if model_name not in {"resnet50_mc_dropout", "resnet50"}:
            raise ValueError("ImageNet weights are only available for ResNet-50 models")
        load_imagenet_weights(model, cache_dir=cache_dir)
    elif weights != "none":
        raise ValueError(f"Unknown weights setting: {weights}")

    effective_freeze_strategy = freeze_strategy
    if model_name == "tiny_cnn" and freeze_strategy == "paper":
        effective_freeze_strategy = "all"
    set_trainable(model, effective_freeze_strategy)
    return model
