"""Compare XPv4 with real Qwen2.5-0.5B-Instruct attention heads.

Run from the repository root after installing transformers==4.48.3, torch and
building code/libxpv4.so. CUDA is used for model activations; attention comparison
is CPU float32. This does NOT replace model attention or validate generation.
"""
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

sys.path.insert(0, os.path.abspath('code'))
import xpv4_torch as xp

MODEL = os.environ.get('XP_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
T = int(os.environ.get('XP_TOKENS', '1024'))
REPEATS = int(os.environ.get('XP_REPEATS', '20'))
CUTOFF = float(os.environ.get('XP_CUTOFF', '5'))
if T <= 0 or T % 256 or REPEATS < 1:
    raise ValueError('XP_TOKENS must be a positive multiple of 256; XP_REPEATS must be >= 1')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable: select GPU in Colab runtime settings')
torch.set_num_threads(2)
print('GPU:', torch.cuda.get_device_name(0), '| torch:', torch.__version__, flush=True)
print('Model:', MODEL, '| tokens:', T, '| repeats:', REPEATS, '| cutoff:', CUTOFF, flush=True)
print('XPv4 CPU, attention reference CPU FP32; model activations GPU FP16.', flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                           attn_implementation='eager').to('cuda').eval()
config = model.config
if getattr(config, 'model_type', None) != 'qwen2':
    raise ValueError('This experiment supports the Qwen2 architecture only')
head_dim = config.hidden_size // config.num_attention_heads
if head_dim != 64 or config.num_attention_heads % config.num_key_value_heads:
    raise ValueError('This XPv4 build requires head dimension 64 and valid GQA grouping')
if T > config.max_position_embeddings:
    raise ValueError('XP_TOKENS exceeds the model context limit')

text = ('Les systèmes de recherche structurent les connaissances pour retrouver les faits utiles. '
        'Une expérience rigoureuse compare ses résultats à une référence et documente ses limites. '
        'La lumière traverse les nuages, tandis que les chercheurs examinent les données. ')
seed_ids = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids
repetitions = (T + seed_ids.shape[1] - 1) // seed_ids.shape[1]
input_ids = seed_ids.repeat(1, repetitions)[:, :T].to('cuda')
attention_mask = torch.ones_like(input_ids)
layers = sorted({0, config.num_hidden_layers // 2, config.num_hidden_layers - 1})
heads = sorted({0, config.num_attention_heads // 2, config.num_attention_heads - 1})
captured = {}
hooks = []
for layer_id in layers:
    def capture(module, args, kwargs, layer_id=layer_id):
        hidden = args[0] if args else kwargs['hidden_states']
        captured[layer_id] = hidden.detach()
    hooks.append(model.model.layers[layer_id].self_attn.register_forward_pre_hook(capture, with_kwargs=True))
print('Capturing attention inputs on layers', layers, '...', flush=True)
try:
    with torch.inference_mode():
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
finally:
    for hook in hooks:
        hook.remove()
if len(captured) != len(layers):
    raise RuntimeError('Some attention inputs were not captured')

position_ids = torch.arange(T, device='cuda').unsqueeze(0)
groups = config.num_attention_heads // config.num_key_value_heads
rows = []
print('Each query is the final token attending to its complete causal prefix.', flush=True)
print('layer head kv mode arg_ref arg_xp chunks cos rel_L2 max_abs build_ms query_ms_median ref_ms_median', flush=True)
with torch.inference_mode():
    for layer_id in layers:
        attn = model.model.layers[layer_id].self_attn
        hidden = captured[layer_id]
        q = attn.q_proj(hidden).view(1, T, config.num_attention_heads, head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).view(1, T, config.num_key_value_heads, head_dim).transpose(1, 2)
        v = attn.v_proj(hidden).view(1, T, config.num_key_value_heads, head_dim).transpose(1, 2)
        cos, sin = model.model.rotary_emb(hidden, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        for head in heads:
            kv_head = head // groups
            Q = q[0, head, -1].float().cpu().contiguous()
            K = k[0, kv_head].float().cpu().contiguous()
            V = v[0, kv_head].float().cpu().contiguous()
            def reference():
                scores = torch.mv(K, Q) / math.sqrt(head_dim)
                weights = torch.softmax(scores, dim=0)
                return torch.mv(V.T, weights), int(torch.argmax(scores))
            ref, arg_ref = reference()
            ref_times = []
            for _ in range(REPEATS):
                t0 = time.perf_counter(); reference(); ref_times.append((time.perf_counter()-t0)*1000)
            for int4 in (False, True):
                t0 = time.perf_counter(); handle = xp.init(K, V, use_int4=int4); build_ms = (time.perf_counter()-t0)*1000
                try:
                    out, _, arg, chunks = xp.query(handle, Q, CUTOFF)
                    times = []
                    for _ in range(REPEATS):
                        t0 = time.perf_counter(); out, _, arg, chunks = xp.query(handle, Q, CUTOFF); times.append((time.perf_counter()-t0)*1000)
                finally:
                    xp.destroy(handle)
                rel = (torch.linalg.vector_norm(out-ref) / torch.linalg.vector_norm(ref).clamp_min(1e-12)).item()
                cosine = F.cosine_similarity(out.unsqueeze(0), ref.unsqueeze(0)).item()
                max_abs = torch.max(torch.abs(out-ref)).item()
                row = dict(layer=layer_id, head=head, kv=kv_head, mode='INT4' if int4 else 'INT8',
                           arg_ref=arg_ref, arg_xp=arg, chunks=chunks, total_chunks=T//16,
                           cosine=cosine, relative_l2=rel, max_abs=max_abs, build_ms=build_ms,
                           query_ms_median=statistics.median(times), ref_ms_median=statistics.median(ref_times))
                rows.append(row)
                print(f"{layer_id:5d} {head:4d} {kv_head:2d} {row['mode']:>4} {arg_ref:7d} {arg:6d} {chunks:4d}/{T//16} {cosine:.6f} {rel:.6f} {max_abs:.6f} {build_ms:.3f} {row['query_ms_median']:.3f} {row['ref_ms_median']:.3f}", flush=True)
        del q, k, v, hidden

import json
from datetime import datetime, timezone
report = {'model': MODEL, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
          'tokens': T, 'cutoff': CUTOFF, 'repeats': REPEATS, 'layers': layers, 'heads': heads,
          'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'results': rows}
with open('qwen_xpv4_results.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2)
print('Saved qwen_xpv4_results.json', flush=True)
print('These are isolated CPU head comparisons, not end-to-end model or T4 attention speedups.', flush=True)
