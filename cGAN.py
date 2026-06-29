import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------- helpers ---------
def kaiming_xavier_init(m: nn.Module):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.1)


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, bn=False, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=True)
        self.bn = nn.BatchNorm2d(out_ch) if bn else None
        # TF code used ReLU (despite the name "leaky_relu")
        self.act = nn.ReLU(inplace=True) if act else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x


# --------- Generator ---------
class Generator(nn.Module):
    def __init__(
        self,
        config,
        in_channels: int = 1,
        out_channels: int = 1,
        padding: int = 1,
        batch_norm: bool = False,
        pooling_mode: str = "avgpool",
    ):
        """
        Mirrors your TF Generator:
          - n_levels down, store pre-pool skip (conv2 + channel-pad residual)
          - center 3x3 (same ch)
          - n_levels up: bilinear to size (H0>>lvl), concat with skip[lvl], two 3x3 blocks
          - final 3x3: n_channels -> out_channels (linear)
        """
        super().__init__()
        self.cfg = config
        self.in_ch = in_channels
        self.out_ch = out_channels
        self.base_nc = self.cfg.n_channels
        self.levels = self.cfg.n_levels
        self.padding = padding
        self.bn = batch_norm
        assert pooling_mode in ("maxpool", "avgpool")
        self.pooling_mode = pooling_mode

        # ----- compute channel schedule for down path -----
        # level 0: in=in_channels, out=base_nc
        # level i>=1: out = 2 * prev_out
        down_in = []
        down_mid = []
        down_out = []

        in_ch_l = self.in_ch
        for lvl in range(self.levels):
            out_ch_l = self.base_nc if lvl == 0 else in_ch_l * 2
            mid_ch_l = (in_ch_l + out_ch_l) // 2
            down_in.append(in_ch_l)
            down_mid.append(mid_ch_l)
            down_out.append(out_ch_l)
            in_ch_l = out_ch_l  # next level's input

        # ----- down blocks (three 3x3 convs each) -----
        self.down_conv1 = nn.ModuleList([
            ConvBNAct(down_in[l], down_mid[l], k=3, s=1, p=self.padding, bn=self.bn, act=True)
            for l in range(self.levels)
        ])
        self.down_conv2 = nn.ModuleList([
            ConvBNAct(down_mid[l], down_mid[l], k=3, s=1, p=self.padding, bn=self.bn, act=True)
            for l in range(self.levels)
        ])
        self.down_conv3 = nn.ModuleList([
            ConvBNAct(down_mid[l], down_out[l], k=3, s=1, p=self.padding, bn=self.bn, act=True)
            for l in range(self.levels)
        ])

        # ----- center block (3x3, ch stays the same) -----
        center_ch = down_out[-1]
        self.center = ConvBNAct(center_ch, center_ch, k=3, s=1, p=self.padding, bn=self.bn, act=True)

        # ----- up blocks -----
        # At up lvl=L-1..0:
        #   input ch before concat = ch_deep (starts center_ch, then changes)
        #   skip ch = down_out[lvl]
        #   in_concat = ch_deep + skip_ch
        #   out_up = base_nc if lvl==0 else in_concat // 4
        up_incat = []
        up_mid = []
        up_out = []

        ch_deep = center_ch
        for lvl in reversed(range(self.levels)):  # L-1, ..., 0
            skip_ch = down_out[lvl]
            in_concat = ch_deep + skip_ch
            out_ch_l = self.base_nc if lvl == 0 else in_concat // 4
            mid_ch_l = (in_concat + out_ch_l) // 2
            up_incat.append(in_concat)
            up_mid.append(mid_ch_l)
            up_out.append(out_ch_l)
            ch_deep = out_ch_l  # becomes input to the next (shallower) up level

        # but we constructed reversed; flip to index by lvl in forward (lvl ascending)
        up_incat = list(reversed(up_incat))
        up_mid = list(reversed(up_mid))
        up_out = list(reversed(up_out))

        self.up_conv1 = nn.ModuleList([
            ConvBNAct(up_incat[l], up_mid[l], k=3, s=1, p=self.padding, bn=self.bn, act=True)
            for l in range(self.levels)
        ])
        self.up_conv2 = nn.ModuleList([
            ConvBNAct(up_mid[l], up_mid[l], k=3, s=1, p=self.padding, bn=self.bn, act=True)
            for l in range(self.levels)
        ])
        self.up_conv3 = nn.ModuleList([
            ConvBNAct(up_mid[l], up_out[l], k=3, s=1, p=self.padding, bn=self.bn, act=True)
            for l in range(self.levels)
        ])

        # ----- last layer 3x3: base_nc -> out_channels -----
        self.last = nn.Conv2d(self.base_nc, self.out_ch, kernel_size=3, stride=1, padding=self.padding, bias=True)

        # init like TF (xavier + bias 0.1)
        self.apply(kaiming_xavier_init)

    def _pool(self, x):
        return F.max_pool2d(x, 2, 2) if self.pooling_mode == "maxpool" else F.avg_pool2d(x, 2, 2)

    def forward(self, x):
        """
        x: [B, in_channels, H0, W0], H0 and W0 should be divisible by 2**n_levels.
        """
        B, C, H0, W0 = x.shape
        skips = []

        # ----- down path -----
        cur = x
        for lvl in range(self.levels):
            in_ch = cur.size(1)
            out_ch = self.base_nc if lvl == 0 else in_ch * 2

            y = self.down_conv1[lvl](cur)
            y = self.down_conv2[lvl](y)
            y = self.down_conv3[lvl](y)

            # channel-pad residual: pad input to out_ch on channel dim with zeros then add
            if out_ch > in_ch:
                pad = torch.zeros(B, out_ch - in_ch, y.size(2), y.size(3), device=y.device, dtype=y.dtype)
                res = torch.cat([cur, pad], dim=1)
            else:
                res = cur  # (shouldn't happen here)
            skip = y + res  # pre-pool skip
            skips.append(skip)

            # pool for next level
            cur = self._pool(skip)

        # ----- center -----
        cur = self.center(cur)

        # ----- up path -----
        # up lvl L-1..0; but our lists are lvl ascending; we’ll index lvl ascending and upsample to H0>>lvl
        for lvl in range(self.levels - 1, -1, -1):
            target_h = H0 // (2 ** lvl)
            target_w = W0 // (2 ** lvl)
            cur = F.interpolate(cur, size=(target_h, target_w), mode="bilinear", align_corners=False)

            # concat with matching skip (pre-pool) at same lvl
            cur = torch.cat([cur, skips[lvl]], dim=1)
            idx = lvl  # same indexing for up lists
            cur = self.up_conv1[idx](cur)
            cur = self.up_conv2[idx](cur)
            cur = self.up_conv3[idx](cur)

        # last 3x3, linear
        out = self.last(cur)
        return out


# --------- Discriminator ---------
class Discriminator(nn.Module):
    def __init__(
        self,
        config,
        in_channels: int = 1,
        padding: int = 1,
        batch_norm: bool = False,
        use_lsgan: bool = False,
    ):
        """
        TF Discriminator:
          conv 3x3 (in_channels -> base_nc), ReLU
          then n_blocks of:
            - conv 3x3 (ch->ch), ReLU
            - conv 3x3 stride=2 (ch->2ch), ReLU
          global average (H,W) -> 1x1
          fc ch->ch, ReLU
          fc ch->1
          sigmoid at end IF not using LSGAN (to match original TF which did sigmoid before MSE)
        """
        super().__init__()
        self.cfg = config
        self.base_nc = self.cfg.n_channels
        self.blocks = self.cfg.n_blocks
        self.bn = batch_norm
        self.use_lsgan = use_lsgan

        self.stem = ConvBNAct(in_channels, self.base_nc, k=3, s=1, p=padding, bn=self.bn, act=True)

        ch = self.base_nc
        stages = []
        for _ in range(self.blocks):
            stages.append(ConvBNAct(ch, ch, k=3, s=1, p=padding, bn=self.bn, act=True))
            stages.append(ConvBNAct(ch, ch * 2, k=3, s=2, p=padding, bn=self.bn, act=True))
            ch *= 2
        self.trunk = nn.Sequential(*stages)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(ch, ch, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(ch, 1, bias=True)
        self.apply(kaiming_xavier_init)

    def forward(self, x):
        """
        x: [B, in_channels, H, W]
        """
        y = self.stem(x)
        y = self.trunk(y)
        y = self.pool(y).flatten(1)  # [B, C]
        y = self.act(self.fc1(y))
        logits = self.fc2(y)
        return torch.sigmoid(logits) if self.use_lsgan else logits
