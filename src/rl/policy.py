"""Single-GPU Qwen/LoRA policy. Imported only for remote model experiments."""
from __future__ import annotations

import copy
from contextlib import contextmanager


class ContextOverflow(RuntimeError):
    pass


class Policy:
    def __init__(self, cfg, trainable=True, adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, PeftModel, get_peft_model
        self.torch, self.cfg = torch, cfg
        if not torch.cuda.is_available():
            raise RuntimeError('This configuration requires a remote CUDA GPU')
        if cfg['dtype'] == 'auto':
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        else:
            self.dtype = {'bf16': torch.bfloat16, 'fp32': torch.float32}[cfg['dtype']]
        if self.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError('GPU does not support bf16; use dtype=fp32')
        revision = cfg.get('model_revision')
        self.tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=revision,
                                                      trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(
            cfg['model_name'], revision=revision, torch_dtype=self.dtype,
            attn_implementation='sdpa', trust_remote_code=False).to('cuda')
        if base.config.model_type != 'qwen3':
            raise RuntimeError('This scored-generation implementation is validated for Qwen3 only')
        self.resolved_revision = getattr(base.config, '_commit_hash', None)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        lc = cfg['lora']
        lora = LoraConfig(r=lc['rank'], lora_alpha=lc['alpha'], lora_dropout=lc['dropout'],
                          target_modules=lc['target_modules'], bias='none', task_type='CAUSAL_LM')
        initial_adapter = cfg.get('initial_adapter')
        chosen_adapter = adapter or initial_adapter
        if chosen_adapter:
            self.model = PeftModel.from_pretrained(base, chosen_adapter, is_trainable=trainable)
        else:
            self.model = get_peft_model(base, lora)
        self.reference_adapter = None
        if initial_adapter:
            self.model.load_adapter(initial_adapter, adapter_name='reference', is_trainable=False)
            self.model.set_adapter('default')
            self.reference_adapter = 'reference'
        # Eval-mode sampling and train-mode checkpointed scoring must agree.
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        self.model.config.attention_dropout = 0.0
        self.model.config.use_cache = False
        if trainable and cfg['gradient_checkpointing']:
            self.model.enable_input_require_grads()
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.trainable = trainable

    def encode(self, messages):
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True,
                                                 add_generation_prompt=True, enable_thinking=False)
        if len(ids) > self.cfg['generation']['max_prompt_tokens']:
            raise ContextOverflow(f'Prompt has {len(ids)} tokens. No automatic truncation is allowed.')
        return ids

    def sample(self, messages, greedy=False):
        torch = self.torch
        prompt = self.encode(messages)
        ids = torch.tensor([prompt], device='cuda')
        self.model.eval()
        generation = copy.deepcopy(self.model.generation_config)
        generation.max_new_tokens = self.cfg['generation']['max_new_tokens']
        generation.do_sample = not greedy
        generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, 50 if greedy else 0
        generation.min_p, generation.typical_p, generation.repetition_penalty = None, 1.0, 1.0
        generation.no_repeat_ngram_size = 0
        generation.num_beams, generation.num_return_sequences = 1, 1
        generation.pad_token_id = self.tokenizer.pad_token_id
        generation.forced_eos_token_id, generation.forced_bos_token_id = None, None
        generation.suppress_tokens, generation.begin_suppress_tokens = None, None
        generation.min_length, generation.min_new_tokens = 0, 0
        with torch.inference_mode():
            output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                         generation_config=generation, use_cache=True,
                                         use_model_defaults=False, temperature=1.0, top_p=1.0,
                                         top_k=50 if greedy else 0)
        completion = output[0, len(prompt):].tolist()
        eos = generation.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        ended = bool(completion and completion[-1] in eos)
        return {'prompt_ids': prompt, 'completion_ids': completion,
                'raw': self.tokenizer.decode(completion, skip_special_tokens=True), 'truncated': not ended}

    def sample_batch(self, batch_messages, greedy=False):
        torch = self.torch
        prompts = [self.encode(turns) for turns in batch_messages]
        if not prompts:
            raise ValueError('Empty generation batch')
        width = max(map(len, prompts))
        ids = torch.tensor([[self.tokenizer.pad_token_id] * (width-len(p)) + p for p in prompts], device='cuda')
        mask = torch.tensor([[0] * (width-len(p)) + [1] * len(p) for p in prompts], device='cuda')
        self.model.eval()
        generation = copy.deepcopy(self.model.generation_config)
        generation.max_new_tokens = self.cfg['generation']['max_new_tokens']
        generation.do_sample = not greedy
        generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, 50 if greedy else 0
        generation.min_p, generation.typical_p, generation.repetition_penalty = None, 1.0, 1.0
        generation.no_repeat_ngram_size = 0
        generation.num_beams, generation.num_return_sequences = 1, 1
        generation.pad_token_id = self.tokenizer.pad_token_id
        generation.forced_eos_token_id, generation.forced_bos_token_id = None, None
        generation.suppress_tokens, generation.begin_suppress_tokens = None, None
        generation.min_length, generation.min_new_tokens = 0, 0
        with torch.inference_mode():
            output = self.model.generate(input_ids=ids, attention_mask=mask,
                generation_config=generation, use_cache=True, use_model_defaults=False,
                temperature=1.0, top_p=1.0, top_k=50 if greedy else 0)
        eos = generation.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        result = []
        for row, prompt in zip(output[:, width:].tolist(), prompts):
            ending = next((i for i, token in enumerate(row) if token in eos), None)
            completion = row if ending is None else row[:ending+1]
            result.append({'prompt_ids': prompt, 'completion_ids': completion,
                'raw': self.tokenizer.decode(completion, skip_special_tokens=True),
                'truncated': ending is None})
        return result

    def log_prob_sum(self, turn, reference=False, grad=False):
        """Score sampled output and EOS only. Prompt/observations receive no loss."""
        from contextlib import nullcontext
        torch = self.torch
        n = len(turn['completion_ids'])
        if not n:
            raise RuntimeError('Empty generated sequence')
        ids = torch.tensor([turn['prompt_ids'] + turn['completion_ids']], device='cuda')
        self.model.train(grad)
        ctx = self.reference_context() if reference else nullcontext()
        with ctx, (torch.enable_grad() if grad else torch.no_grad()):
            # n+1 logits include the last prompt token that predicts first output.
            logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                use_cache=False, logits_to_keep=n + 1).logits[:, :-1, :].float()
            targets = ids[:, -n:]
            logp = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            logp = logp - torch.logsumexp(logits, dim=-1)
            return logp.sum()

    def log_prob_sums(self, turns, reference=False, grad=False):
        """Right-pad causal sequences and project only sampled output positions."""
        from contextlib import nullcontext
        from .batching import score_batch_inputs
        torch = self.torch
        packed = score_batch_inputs(turns, self.tokenizer.pad_token_id)
        # Right padding is only in the causal future of real tokens. The backbone
        # can therefore use the fast causal attention path without a padding mask.
        ids=torch.tensor(packed['input_ids'],device='cuda')
        positions=torch.tensor(packed['prediction_positions'],device='cuda')
        targets=torch.tensor(packed['targets'],device='cuda')
        completion_mask=torch.tensor(packed['completion_mask'],device='cuda',dtype=torch.float32)
        self.model.train(grad)
        ctx=self.reference_context() if reference else nullcontext()
        with ctx, (torch.enable_grad() if grad else torch.no_grad()):
            base=self.model.get_base_model()
            hidden=base.model(input_ids=ids,attention_mask=None,use_cache=False).last_hidden_state
            selected=hidden.gather(1,positions.unsqueeze(-1).expand(-1,-1,hidden.shape[-1]))
            logits=base.lm_head(selected).float()
            logp=logits.gather(-1,targets.unsqueeze(-1)).squeeze(-1)-torch.logsumexp(logits,dim=-1)
            return (logp*completion_mask).sum(-1)

    @contextmanager
    def reference_context(self):
        if self.reference_adapter:
            self.model.set_adapter(self.reference_adapter)
            try:
                yield
            finally:
                self.model.set_adapter('default')
        else:
            with self.model.disable_adapter():
                yield

    def save(self, path):
        self.model.save_pretrained(path, safe_serialization=True, selected_adapters=['default'])
        self.tokenizer.save_pretrained(path)

    def info(self):
        import importlib.metadata
        torch = self.torch
        return {'gpu': torch.cuda.get_device_name(),
                'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory,
                'dtype': str(self.dtype), 'resolved_revision': self.resolved_revision,
                'reference_policy': self.cfg.get('initial_adapter') or 'unchanged_base',
                'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                'versions': {k: importlib.metadata.version(k) for k in ('torch', 'transformers', 'peft', 'accelerate')}}
