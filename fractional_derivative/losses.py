import torch


class FracMSE(torch.nn.modules.loss._Loss):
    def __init__(self, frac_order: float, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        assert frac_order is not None and frac_order >= 0, f'frac_order={frac_order}'
        self._mse = torch.nn.MSELoss(reduction='none')
        self._frac_order = frac_order

    def forward(self, input: torch.Tensor, target: torch.Tensor):
        mse = self._mse(input, target)
        frac_loss = torch.pow(mse, self._frac_order / 2.0)
        return torch.mean(frac_loss)


class FracHuber(torch.nn.modules.loss._Loss):
    def __init__(self, frac_order: float, delta: float = 1.0, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        assert frac_order is not None and frac_order >= 0, f'frac_order={frac_order}'
        self._frac_order = frac_order
        self._delta = torch.tensor(delta)

    def forward(self, input: torch.Tensor, target: torch.Tensor):
        diff = target - input
        # less or equal
        leq_delta = torch.where(torch.abs(diff) <= self._delta, diff, 0.0)
        leq_delta = 1.0 / 2.0 * torch.pow(torch.pow(leq_delta, 2.0), self._frac_order / 2.0)

        # greater
        g_delta = torch.where(torch.abs(diff) > self._delta, diff, 0.0)
        g_delta = self._delta * torch.pow(torch.abs(g_delta), self._frac_order / 2.0) - torch.pow(self._delta, 2) * (
            (1 - self._frac_order) / 2.0
        )

        out = torch.where(torch.abs(diff) <= self._delta, leq_delta, g_delta)
        out = torch.mean(out)
        return out


class FracCE(torch.nn.modules.loss._Loss):
    def __init__(self, frac_order: float, label_smoothing: float = 0.0, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        assert frac_order >= 0, f'frac_order={frac_order}'
        self._frac_order = frac_order
        assert label_smoothing >= 0, f'label_smoothing={label_smoothing}'
        self._smoothing = label_smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        if self._frac_order == 0:
            return torch.nn.functional.cross_entropy(pred, target, label_smoothing=self._smoothing)

        # label smoothing - start
        negative = self._smoothing / (pred.size(1) - 1)
        positive = 1 - self._smoothing + negative
        true_dist = torch.zeros_like(pred)
        true_dist.fill_(negative)
        true_dist.scatter_(1, target.data.unsqueeze(1), positive)
        # label smoothing - end

        if self._frac_order == 1:
            loss = -true_dist * pred.log_softmax(dim=-1)
        else:
            loss = -true_dist * (torch.pow(pred.softmax(dim=-1), 1 - self._frac_order) - 1) / (1 - self._frac_order)
        return loss.mean()
