"""Qwen head diagnostics; run via notebooks/Qwen_XPv4_Diagnostic_Colab.ipynb.

The per-channel scaling is an experimental accuracy technique, NOT a certified
error bound or a replacement for integrated inference. Model on GPU; comparisons
and XPv4 on CPU. No conclusions about GPU or end-to-end speed can be drawn.
"""
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

sys.path.insert(0, os.path.abspath('code'))
import xpv4_torch as xp

MODEL = os.environ.get('XP_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
T = int(os.environ.get('XP_TOKENS', '1024'))
REPEATS = int(os.environ.get('XP_REPEATS', '20'))
if T <= 0 or T % 256 or REPEATS < 1:
    raise ValueError('XP_TOKENS must be a positive multiple of 256; XP_REPEATS >= 1')
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU runtime in Colab')
torch.set_num_threads(2)
print('GPU:', torch.cuda.get_device_name(0), '| torch:', torch.__version__, '| tokens:', T, flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                             attn_implementation='eager').to('cuda').eval()
cfg = model.config
D = cfg.hidden_size // cfg.num_attention_heads
if cfg.model_type != 'qwen2' or D != 64 or cfg.num_attention_heads % cfg.num_key_value_heads:
    raise ValueError('Requires Qwen2 with dimension 64 and a valid GQA ratio')
if T > cfg.max_position_embeddings:
    raise ValueError('XP_TOKENS exceeds model maximum context')
layers = sorted({0, cfg.num_hidden_layers // 2, cfg.num_hidden_layers - 1})
heads = sorted({0, cfg.num_attention_heads // 2, cfg.num_attention_heads - 1})
groups = cfg.num_attention_heads // cfg.num_key_value_heads

# Fixed texts are synthetic; even the varied one is not a real-world benchmark.
text = 'Les chercheurs comparent les données à une référence et décrivent leurs limites. '
paragraphs = [
    'Le train traverse la vallée alors que les voyageurs observent les montagnes.',
    'A database query retrieves documents matching the search terms and filters.',
    'En biologie, les cellules utilisent des signaux chimiques pour communiquer.',
    'The engineer measures latency, memory consumption and numerical accuracy.',
    'Un musicien écoute la mélodie avant de choisir les accords du prochain refrain.',
    'La météo change vite ; demain le vent pourrait venir du nord ou de la mer.',
    'A small program checks each result against an independent exhaustive baseline.',
    'Un jardin contient des plantes différentes et accueille plusieurs insectes.',
]
prompts = {'repetitif': text * (T + 1),
           'varie_synthetique': ' '.join(f'Passage {i}. {paragraphs[i % len(paragraphs)]}' for i in range(T))}

def metrics(out, ref):
    norm = torch.linalg.vector_norm(ref).item()
    return {'relative_l2': (torch.linalg.vector_norm(out-ref).item()/max(norm, 1e-12)),
            'reference_norm': norm,
            'max_abs': torch.max(torch.abs(out-ref)).item(),
            'cosine': F.cosine_similarity(out.unsqueeze(0), ref.unsqueeze(0), eps=1e-12).item()}

def exact(K, V, Q):
    scores = torch.mv(K, Q) / math.sqrt(D)
    weights = torch.softmax(scores, dim=0)
    return torch.mv(V.T, weights), int(torch.argmax(scores)), scores

def block_quant(X, levels):
    # Approximate XPv4 Tier-0 quantization: one max-absolute scale per 16x64
    # block. FP32 rounding/order can differ from the C implementation.
    blocks = X.reshape(-1, 16, D)
    scale = blocks.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-12) / levels
    return (torch.round(blocks / scale).clamp(-levels, levels) * scale).reshape_as(X)

def channel_transform(K, V, Q):
    # K'=K/sK, Q'=Q*sK, V'=V/sV; output restored with *sV.
    # Before quantization this is algebraically equivalent, but rounding differs.
    sk = K.abs().amax(dim=0).clamp_min(1e-6)
    sv = V.abs().amax(dim=0).clamp_min(1e-6)
    return (K/sk).contiguous(), (V/sv).contiguous(), (Q*sk).contiguous(), sv

def median_ms(fn):
    fn()  # warm-up
    samples = []
    for _ in range(REPEATS):
        t0 = time.perf_counter(); fn(); samples.append((time.perf_counter()-t0)*1000)
    return statistics.median(samples)

rows, checks = [], []
for prompt_id, text_value in prompts.items():
    ids = tokenizer(text_value, add_special_tokens=False, return_tensors='pt').input_ids
    if ids.shape[1] < T:
        raise RuntimeError('Synthetic text is shorter than XP_TOKENS')
    ids = ids[:, :T].to('cuda')
    input_hash = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    captured, hooks = {}, []
    for layer in layers:
        def before(module, args, kwargs, layer=layer):
            captured.setdefault(layer, {})['hidden'] = (args[0] if args else kwargs['hidden_states']).detach()
        def after(module, args, output, layer=layer):
            captured.setdefault(layer, {})['actual'] = output[0][:, -1, :].detach()
        hooks.append(model.model.layers[layer].self_attn.register_forward_pre_hook(before, with_kwargs=True))
        hooks.append(model.model.layers[layer].self_attn.register_forward_hook(after))
    try:
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
    finally:
        for hook in hooks: hook.remove()
    pos = torch.arange(T, device='cuda').unsqueeze(0)
    print('\nPROMPT', prompt_id, '| sha256(input token ids):', input_hash, flush=True)
    with torch.inference_mode():
        for layer in layers:
            attn = model.model.layers[layer].self_attn
            hidden = captured[layer]['hidden']
            q = attn.q_proj(hidden).view(1,T,cfg.num_attention_heads,D).transpose(1,2)
            k = attn.k_proj(hidden).view(1,T,cfg.num_key_value_heads,D).transpose(1,2)
            v = attn.v_proj(hidden).view(1,T,cfg.num_key_value_heads,D).transpose(1,2)
            cos, sin = model.model.rotary_emb(hidden, pos)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kr = k.repeat_interleave(groups, dim=1); vr = v.repeat_interleave(groups, dim=1)
            logits = torch.matmul(q[:, :, -1:, :], kr.transpose(-2,-1)) / math.sqrt(D)
            weights = torch.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype)
            manual = torch.matmul(weights, vr).transpose(1,2).contiguous().reshape(1,1,-1)
            manual = attn.o_proj(manual)[:,0,:].float().cpu()
            actual = captured[layer]['actual'].float().cpu()
            diff = metrics(manual.flatten(), actual.flatten())
            check = {'prompt': prompt_id, 'layer': layer, **diff}
            checks.append(check)
            print('RECONSTRUCTION', prompt_id, 'layer', layer, 'relative_L2', f"{diff['relative_l2']:.6g}", 'max_abs', f"{diff['max_abs']:.6g}", flush=True)
            if not math.isfinite(diff['relative_l2']) or diff['relative_l2'] > 0.03:
                raise RuntimeError('Reconstruction differs >3% from actual layer output; stop and investigate. This threshold is diagnostic, not a proof.')
            for head in heads:
                kv = head // groups
                Q = q[0,head,-1].float().cpu().contiguous()
                K = k[0,kv].float().cpu().contiguous()
                V = v[0,kv].float().cpu().contiguous()
                ref, arg, scores = exact(K,V,Q)
                ref_ms = median_ms(lambda: exact(K,V,Q))
                t0 = time.perf_counter(); Kp,Vp,Qp,sv = channel_transform(K,V,Q)
                prep_ms = (time.perf_counter()-t0)*1000
                transformed = exact(Kp,Vp,Qp)[0] * sv
                transform_error = metrics(transformed,ref)['relative_l2']
                if not math.isfinite(transform_error) or transform_error > 1e-4:
                    raise RuntimeError('Preconditioning invariance failed on FP32 reference')
                for bits in (8,4):
                    levels = 127 if bits == 8 else 7
                    Kq = block_quant(K,levels); Vq = block_quant(V,levels)
                    # Approximate decomposition, not the engine's exact arithmetic.
                    for label, kk, vv in [('K_quant_seule',Kq,V), ('V_quant_seule',K,Vq), ('KV_quant',Kq,Vq)]:
                        val = exact(kk,vv,Q)[0]
                        rows.append({'prompt':prompt_id,'layer':layer,'head':head,'bits':bits,'mode':label,
                                     **metrics(val,ref),'arg_ref':arg})
                    for label, kk, vv, qq, scale in [('XP_brut',K,V,Q,None),('XP_reequilibre',Kp,Vp,Qp,sv)]:
                        t0 = time.perf_counter(); h = xp.init(kk,vv,use_int4=(bits==4)); build = (time.perf_counter()-t0)*1000
                        try:
                            for cutoff in (5.0, 1e6):
                                def call(): return xp.query(h,qq,cutoff)
                                out, _, argxp, chunks = call()
                                qms = median_ms(call)
                                if scale is not None: out = out*scale
                                m = metrics(out,ref)
                                row = {'prompt':prompt_id,'layer':layer,'head':head,'kv_head':kv,'bits':bits,
                                       'mode':label,'cutoff':cutoff,'arg_ref':arg,'arg_xp':argxp,
                                       'ref_top_gap': (torch.topk(scores,2).values[0]-torch.topk(scores,2).values[1]).item(),
                                       'chunks':chunks,'total_chunks':T//16,'build_ms':build,
                                       'preprocess_ms':prep_ms if scale is not None else 0.0,
                                       'query_ms_median':qms,'reference_ms_median':ref_ms,
                                       'transform_relative_l2':transform_error,**m}
                                rows.append(row)
                                print(f"L{layer:02d} H{head:02d} {bits}b {label:14s} cut={cutoff:g} arg={arg}/{argxp} ck={chunks}/{T//16} rel={m['relative_l2']:.5f} cos={m['cosine']:.5f} build={build:.3f}ms prep={row['preprocess_ms']:.3f}ms q={qms:.3f}ms ref={ref_ms:.3f}ms",flush=True)
                        finally: xp.destroy(h)
            del q,k,v,kr,vr,hidden

def repo_commit():
    try: return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    except Exception: return None
report = {'model':MODEL,'model_commit':getattr(cfg,'_commit_hash',None),'repo_commit':repo_commit(),
          'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':transformers.__version__,
          'python':platform.python_version(),'cpu':platform.processor(),'tokens':T,'repeats':REPEATS,
          'timestamp_utc':datetime.now(timezone.utc).isoformat(),'reconstruction_checks':checks,'results':rows}
with open('qwen_xpv4_diagnostic.json','w',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
print('\nSaved qwen_xpv4_diagnostic.json. No guarantee of improvement or end-to-end speed.',flush=True)
