"""Small CPU check of the Qwen classifier's LoRA head and checkpoint reload."""
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, Qwen3Config, Qwen3ForSequenceClassification

torch.set_num_threads(2)
torch.manual_seed(42)
with tempfile.TemporaryDirectory(prefix='cmsc723-model-check-', dir='/tmp') as tmp:
    root = Path(tmp)
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                        head_dim=8, num_labels=2, pad_token_id=0)
    base = Qwen3ForSequenceClassification(config)
    base.save_pretrained(root / 'base')
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=4, lora_alpha=8,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        modules_to_save=['score'],
    ))
    inputs = {'input_ids': torch.tensor([[3, 4, 5, 0], [8, 9, 0, 0]]),
              'attention_mask': torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])}
    loss = model(**inputs, labels=torch.tensor([0, 1])).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if 'score' in n)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if 'lora_' in n)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    optimizer.step()
    model.eval()
    before = model(**inputs).logits.detach()
    model.save_pretrained(root / 'adapter')
    loaded = PeftModel.from_pretrained(AutoModelForSequenceClassification.from_pretrained(root / 'base'), root / 'adapter')
    loaded.eval()
    after = loaded(**inputs).logits.detach()
    torch.testing.assert_close(before, after)
    print('QWEN_LORA_HEAD_AND_RELOAD_OK', float(loss.detach()), flush=True)
