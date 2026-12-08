"""Explicit accumulation-aware sequence-classification loss for Trainer."""
import torch.nn.functional as F


def classification_loss(outputs, labels, num_items_in_batch=None):
    # Trainer supplies the actual number of labeled examples across the entire
    # accumulation window, including smaller final batches. Never average each
    # microbatch independently and then sum those averages.
    total = F.cross_entropy(outputs.logits.float(), labels, reduction='sum')
    denominator = labels.numel() if num_items_in_batch is None else num_items_in_batch
    return total / denominator
