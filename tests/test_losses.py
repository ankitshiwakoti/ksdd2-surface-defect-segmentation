import torch

from ksdd2.losses import BCEDiceLoss, soft_dice_score


def test_perfect_soft_dice_is_high():
    targets = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    logits = torch.where(targets == 1, torch.tensor(12.0), torch.tensor(-12.0))
    assert soft_dice_score(logits, targets).item() > 0.999


def test_bce_dice_loss_is_finite():
    logits = torch.zeros((2, 1, 8, 8), requires_grad=True)
    targets = torch.zeros((2, 1, 8, 8))
    targets[0, :, 2:4, 2:4] = 1
    loss = BCEDiceLoss()(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None

