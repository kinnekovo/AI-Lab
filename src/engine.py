import torch


def run_epoch(model, loader, criterion, device, optimizer=None, batch_transform=None):
    training = optimizer is not None
    mixed_labels = training and batch_transform is not None
    model.train(training)
    total_loss = total_correct = total_count = 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if mixed_labels:
                images, targets, _ = batch_transform(images, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            count = targets.size(0)
            total_loss += loss.item() * count
            if not mixed_labels:
                total_correct += (logits.argmax(1) == targets).sum().item()
            total_count += count
    if not total_count:
        raise ValueError("Empty data loader")
    return {"loss": total_loss / total_count,
            "accuracy": None if mixed_labels else total_correct / total_count}
