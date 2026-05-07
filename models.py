from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


def _to_kernel_tuple(kernel: Sequence[int]) -> Tuple[int, int]:
    if len(kernel) != 2:
        raise ValueError(f"Each kernel must have length 2, got {kernel}")
    kt = int(kernel[0])
    kf = int(kernel[1])
    if kt <= 0 or kf <= 0:
        raise ValueError(f"Kernel values must be > 0, got {kernel}")
    if kt % 2 == 0 or kf % 2 == 0:
        raise ValueError(f"Kernel values should be odd, got {kernel}")
    return kt, kf


def _normalize_branch_kernels(branch_kernels: Sequence[Sequence[int]]) -> List[Tuple[int, int]]:
    if len(branch_kernels) == 0:
        raise ValueError("branch_kernels cannot be empty")
    return [_to_kernel_tuple(kernel) for kernel in branch_kernels]


def _build_norm2d(channels: int) -> nn.Module:
    return nn.BatchNorm2d(channels)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class MSSEBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        branch_kernels: Sequence[Sequence[int]],
        reduction: int = 16,
        use_se: bool = True,
    ):
        super().__init__()
        kernels = _normalize_branch_kernels(branch_kernels)
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    base_channels,
                    kernel_size=(kt, kf),
                    padding=(kt // 2, kf // 2),
                    bias=False,
                )
                for kt, kf in kernels
            ]
        )
        out_channels = base_channels * len(self.branches)
        self.norm = _build_norm2d(out_channels)
        self.se = SEBlock(out_channels, reduction=reduction) if use_se else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                _build_norm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([branch(x) for branch in self.branches], dim=1)
        out = self.norm(out)
        out = self.se(out)
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class MSSEEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        stem_channels: int = 32,
        block_base_channels: Sequence[int] = (32, 64, 128),
        branch_kernels: Sequence[Sequence[int]] = ((3, 3), (7, 3), (11, 3)),
        se_reduction: int = 16,
        use_se: bool = True,
    ):
        super().__init__()
        if len(block_base_channels) != 3:
            raise ValueError("block_base_channels must have length 3")

        kernels = _normalize_branch_kernels(branch_kernels)
        n_branch = len(kernels)
        base1, base2, base3 = [int(v) for v in block_base_channels]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, kernel_size=(7, 3), padding=(3, 1), bias=False),
            _build_norm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        out1 = base1 * n_branch
        out2 = base2 * n_branch
        out3 = base3 * n_branch

        self.block1 = MSSEBlock(
            in_channels=stem_channels,
            base_channels=base1,
            branch_kernels=kernels,
            reduction=se_reduction,
            use_se=use_se,
        )
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))

        self.block2 = MSSEBlock(
            in_channels=out1,
            base_channels=base2,
            branch_kernels=kernels,
            reduction=se_reduction,
            use_se=use_se,
        )
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2))

        self.block3 = MSSEBlock(
            in_channels=out2,
            base_channels=base3,
            branch_kernels=kernels,
            reduction=se_reduction,
            use_se=use_se,
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.output_dim = out3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.pool2(x)
        x = self.block3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class MSSEClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        stem_channels: int = 32,
        block_base_channels: Sequence[int] = (32, 64, 128),
        branch_kernels: Sequence[Sequence[int]] = ((3, 3), (7, 3), (11, 3)),
        se_reduction: int = 16,
        classifier_hidden_dim: int = 256,
        dropout: float = 0.35,
        use_se: bool = True,
    ):
        super().__init__()
        self.encoder = MSSEEncoder(
            in_channels=in_channels,
            stem_channels=stem_channels,
            block_base_channels=block_base_channels,
            branch_kernels=branch_kernels,
            se_reduction=se_reduction,
            use_se=use_se,
        )
        self.fc1 = nn.Linear(self.encoder.output_dim, classifier_hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(classifier_hidden_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        base_feat = self.encoder(x)
        feat = self.drop(self.act(self.fc1(base_feat)))
        logits = self.fc2(feat)
        if return_features:
            return logits, feat
        return logits


class RawStftDualMSSE(nn.Module):
    def __init__(
        self,
        raw_in_channels: int,
        stft_in_channels: int,
        num_classes: int,
        stem_channels: int = 16,
        block_base_channels: Sequence[int] = (16, 32, 64),
        branch_kernels: Sequence[Sequence[int]] = ((3, 3), (7, 3), (11, 3)),
        se_reduction: int = 16,
        fusion_hidden_dim: int = 192,
        dropout: float = 0.4,
        raw_block_base_channels: Optional[Sequence[int]] = None,
        stft_block_base_channels: Optional[Sequence[int]] = None,
        raw_branch_kernels: Optional[Sequence[Sequence[int]]] = None,
        stft_branch_kernels: Optional[Sequence[Sequence[int]]] = None,
        use_se: bool = True,
    ):
        super().__init__()
        raw_block_base_channels = raw_block_base_channels or block_base_channels
        stft_block_base_channels = stft_block_base_channels or block_base_channels
        raw_branch_kernels = raw_branch_kernels or branch_kernels
        stft_branch_kernels = stft_branch_kernels or branch_kernels

        self.raw_encoder = MSSEEncoder(
            in_channels=raw_in_channels,
            stem_channels=stem_channels,
            block_base_channels=raw_block_base_channels,
            branch_kernels=raw_branch_kernels,
            se_reduction=se_reduction,
            use_se=use_se,
        )
        self.stft_encoder = MSSEEncoder(
            in_channels=stft_in_channels,
            stem_channels=stem_channels,
            block_base_channels=stft_block_base_channels,
            branch_kernels=stft_branch_kernels,
            se_reduction=se_reduction,
            use_se=use_se,
        )

        fusion_in_dim = self.raw_encoder.output_dim + self.stft_encoder.output_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(fusion_hidden_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, inputs: Union[Tuple[torch.Tensor, torch.Tensor], List[torch.Tensor]], return_features: bool = False):
        raw_x, stft_x = inputs
        raw_feat = self.raw_encoder(raw_x)
        stft_feat = self.stft_encoder(stft_x)
        feat = torch.cat([raw_feat, stft_feat], dim=1)

        logits = self.fusion(feat)
        if return_features:
            return logits, feat
        return logits


def build_model(
    model_name: str,
    num_classes: int,
    representation: str,
    model_params: Optional[Dict[str, Any]] = None,
    raw_in_channels: int = 1,
    stft_in_channels: int = 30,
) -> nn.Module:
    model_name = str(model_name).lower()
    if model_name != "msse_cnn":
        raise ValueError("5300_train only supports model='msse_cnn'")

    params = dict(model_params or {})

    stem_channels = int(params.get("stem_channels", 32))
    block_base_channels = params.get("block_base_channels", [32, 64, 128])
    branch_kernels = params.get("branch_kernels", [[3, 3], [7, 3], [11, 3]])
    raw_block_base_channels = params.get("raw_block_base_channels", None)
    stft_block_base_channels = params.get("stft_block_base_channels", None)
    raw_branch_kernels = params.get("raw_branch_kernels", None)
    stft_branch_kernels = params.get("stft_branch_kernels", None)
    se_reduction = int(params.get("se_reduction", 16))
    use_se = bool(params.get("use_se", True))
    classifier_hidden_dim = int(params.get("classifier_hidden_dim", 256))
    dropout = float(params.get("dropout", 0.35))

    rep = str(representation).lower()
    if rep == "raw":
        return MSSEClassifier(
            in_channels=raw_in_channels,
            num_classes=num_classes,
            stem_channels=stem_channels,
            block_base_channels=block_base_channels,
            branch_kernels=branch_kernels,
            se_reduction=se_reduction,
            classifier_hidden_dim=classifier_hidden_dim,
            dropout=dropout,
            use_se=use_se,
        )

    if rep == "stft":
        return MSSEClassifier(
            in_channels=stft_in_channels,
            num_classes=num_classes,
            stem_channels=stem_channels,
            block_base_channels=block_base_channels,
            branch_kernels=branch_kernels,
            se_reduction=se_reduction,
            classifier_hidden_dim=classifier_hidden_dim,
            dropout=dropout,
            use_se=use_se,
        )

    if rep == "raw_stft_dual":
        fusion_hidden_dim = int(params.get("fusion_hidden_dim", max(192, classifier_hidden_dim)))
        return RawStftDualMSSE(
            raw_in_channels=raw_in_channels,
            stft_in_channels=stft_in_channels,
            num_classes=num_classes,
            stem_channels=stem_channels,
            block_base_channels=block_base_channels,
            branch_kernels=branch_kernels,
            se_reduction=se_reduction,
            fusion_hidden_dim=fusion_hidden_dim,
            dropout=dropout,
            raw_block_base_channels=raw_block_base_channels,
            stft_block_base_channels=stft_block_base_channels,
            raw_branch_kernels=raw_branch_kernels,
            stft_branch_kernels=stft_branch_kernels,
            use_se=use_se,
        )

    raise ValueError("input_representation must be one of ['raw', 'stft', 'raw_stft_dual']")
