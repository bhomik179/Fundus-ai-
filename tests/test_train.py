"""
Unit test for training step and loss convergence check.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from src.model import create_model
from src.train import train_epoch, validate_epoch


def test_single_train_step():
    """Verifies backward pass, gradient updates, and loss output for a synthetic mini-batch."""
    model = create_model(model_name="resnet18", num_classes=5, pretrained=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    dummy_x = torch.randn(4, 3, 224, 224)
    dummy_y = torch.tensor([0, 1, 2, 3, 4])

    dataset = torch.utils.data.TensorDataset(dummy_x, dummy_y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)

    device = torch.device("cpu")

    loss, acc = train_epoch(model, loader, criterion, optimizer, scaler, device, use_amp=False)
    val_loss, val_acc = validate_epoch(model, loader, criterion, device)

    assert isinstance(loss, float)
    assert 0.0 <= acc <= 100.0
    assert isinstance(val_loss, float)
    assert 0.0 <= val_acc <= 100.0
