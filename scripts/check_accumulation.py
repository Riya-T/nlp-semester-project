"""Regression check: real Qwen/PEFT Trainer gradients vs a full-batch reference."""
import copy
import json
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen3Config, Qwen3ForSequenceClassification, Trainer, TrainingArguments

from classification_loss import classification_loss


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_labels=2,
                        pad_token_id=0, attention_dropout=0.0)
    model = get_peft_model(Qwen3ForSequenceClassification(config), LoraConfig(
        task_type=TaskType.SEQ_CLS, r=4, lora_alpha=8, lora_dropout=0,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], modules_to_save=['score']))
    initial = copy.deepcopy(model.state_dict())
    results = []
    with tempfile.TemporaryDirectory(dir='/tmp') as temporary:
        trainer = Trainer(model=model, args=TrainingArguments(output_dir=temporary, use_cpu=True,
                          gradient_accumulation_steps=8, report_to='none', label_names=['labels']),
                          compute_loss_func=classification_loss)
        trainer.model_accepts_loss_kwargs = False
        trainer.optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.1)
        for sizes in ([4]*8, [4]*7+[1], [2]*16, [2,1]):
            model.load_state_dict(initial)
            model.train()
            model.zero_grad(set_to_none=True)
            count = sum(sizes)
            inputs = torch.randint(1,128,(count,7))
            labels = torch.arange(count) % 2
            F.cross_entropy(model(input_ids=inputs, attention_mask=torch.ones_like(inputs)).logits.float(), labels).backward()
            reference = {n:p.grad.clone() for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
            model.zero_grad(set_to_none=True)
            trainer.current_gradient_accumulation_steps = len(sizes)
            offset = 0
            for size in sizes:
                batch = {'input_ids':inputs[offset:offset+size], 'attention_mask':torch.ones_like(inputs[offset:offset+size]),
                         'labels':labels[offset:offset+size]}
                trainer.training_step(model,batch,num_items_in_batch=torch.tensor(count))
                offset += size
            max_diff = 0
            for name,param in model.named_parameters():
                if name in reference:
                    torch.testing.assert_close(param.grad,reference[name],rtol=3e-4,atol=3e-6)
                    max_diff=max(max_diff,(param.grad-reference[name]).abs().max().item())
            results.append({'microbatch_sizes':sizes,'total_examples':count,'max_gradient_abs_difference':max_diff})
    print(json.dumps({'status':'QWEN_ACCUMULATION_REGRESSION_PASS','cases':results},indent=2),flush=True)


if __name__ == '__main__':
    main()
