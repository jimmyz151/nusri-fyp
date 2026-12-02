"""SPNv3 多 session 热图集成（论文 † 口径）。

论文 † 是“3 个 session 的热图逐样本平均后再取峰值 + UDP + EPnP”，而不是对
各自解算出的 pose 求平均。因此这里在 head 输出层做逐元素平均，之后仍走
`do_valid` 的 spnv3 后处理（全部峰值 + UDP + plain EPnP），与单模型评测完全
同一条路径。
"""

import torch
import torch.nn as nn


class HeadEnsemble(nn.Module):
    """逐个 head 平均多个同构 SPNv2 模型的输出（仅推理用）。"""

    def __init__(self, models):
        super().__init__()
        if not models:
            raise ValueError('HeadEnsemble requires at least one model')

        self.models = nn.ModuleList(models)
        for m in self.models:
            for p in m.parameters():
                p.requires_grad_(False)

    def forward(self, x, is_train=False, gpu=torch.device('cpu'), **targets):
        if is_train:
            raise NotImplementedError('HeadEnsemble is inference-only')

        x = x.to(gpu, non_blocking=True)
        outs = [m(x, is_train=False, gpu=gpu) for m in self.models]

        merged = []
        for per_head in zip(*outs):
            if isinstance(per_head[0], torch.Tensor):
                merged.append(torch.stack(per_head, dim=0).mean(dim=0))
            else:
                # efficientpose 等 head 返回 tensor 元组：逐项平均
                merged.append(type(per_head[0])(
                    torch.stack(v, dim=0).mean(dim=0) for v in zip(*per_head)))
        return merged
