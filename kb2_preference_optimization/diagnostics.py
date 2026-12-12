"""Gradient diagnostics shared by the DPO trainers."""
import torch

def gradient_diagnostics(native, preference, parameters, weight):
    native_grads = torch.autograd.grad(native, parameters, retain_graph=True, allow_unused=True)
    dpo_grads = torch.autograd.grad(preference * weight, parameters, retain_graph=True, allow_unused=True)
    native_sq = native.new_zeros(())
    dpo_sq, dot = native_sq.clone(), native_sq.clone()
    for a, b in zip(native_grads, dpo_grads):
        if a is not None:
            native_sq = native_sq + a.detach().square().sum()
        if b is not None:
            dpo_sq = dpo_sq + b.detach().square().sum()
        if a is not None and b is not None:
            dot = dot + (a.detach() * b.detach()).sum()
    return {'native_grad_norm': float(native_sq.sqrt()), 'weighted_dpo_grad_norm': float(dpo_sq.sqrt()),
            'weighted_dpo_native_norm_ratio': float((dpo_sq / native_sq.clamp_min(1e-30)).sqrt()),
            'gradient_cosine': float(dot / (native_sq * dpo_sq).sqrt().clamp_min(1e-30))}
