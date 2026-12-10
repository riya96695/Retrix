"""Live routing: query -> LLM answer + its confidence -> router -> route.

The LLM (Qwen2.5-7B-Instruct, the model of the final experiments) needs a GPU: run on Kaggle/Colab (T4 x2 is fine).
Set the environment variable RETRIX_LLM to use another model.
Usage:   python src/route.py "Who wrote Hamlet?"      (or no argument for an interactive loop)

The confidence features here MUST be computed exactly like in gen_conf.py
(same prompt, greedy decoding, same EOS handling), because the router was trained on those.
"""
import json
import os
import sys

import numpy as np

from common import conf_features
from train_classifier import CONF_COLS, forward

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "router.npz")
LLM_NAME = os.environ.get("RETRIX_LLM", "Qwen/Qwen2.5-7B-Instruct")


class Router:
    """Loads models/router.npz and maps confidence features -> route + probabilities."""

    def __init__(self, path=MODEL_PATH):
        z = np.load(path)
        self.P = {k: z[k] for k in ("W1", "b1", "W2", "b2")}
        self.mu, self.sd = z["mu"], z["sd"]
        self.classes = [str(c) for c in z["classes"]]

    def predict(self, feats):
        x = np.array([[float(feats[c]) for c in CONF_COLS]])
        probs = forward(self.P, (x - self.mu) / self.sd)[2][0]
        return {"route": self.classes[int(probs.argmax())],
                "probs": {c: round(float(p), 4) for c, p in zip(self.classes, probs)}}


class QwenLLM:
    """Qwen2.5-7B-Instruct (the model of the final experiments), greedy decoding, spread over the available GPUs."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from llm import DTYPE, GEN

        self.torch, self.gen_kwargs = torch, GEN
        self.tok = AutoTokenizer.from_pretrained(LLM_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=DTYPE, device_map="auto").eval()
        # `model.device` can be `meta` when Accelerate has offloaded some
        # parameters to disk. Generation inputs must start on the embedding
        # module's execution device instead.
        embedding = self.model.get_input_embeddings()
        self.device = embedding.weight.device
        if self.device.type == "meta":
            hook = getattr(embedding, "_hf_hook", None)
            execution_device = getattr(hook, "execution_device", None)

            if execution_device is None or str(execution_device) == "meta":
                embedding_name = next(
                    (name for name, module in self.model.named_modules() if module is embedding),
                    "",
                )
                device_map = getattr(self.model, "hf_device_map", {})
                matching = [
                    (name, device)
                    for name, device in device_map.items()
                    if name == "" or embedding_name == name or embedding_name.startswith(name + ".")
                ]
                matching.sort(key=lambda item: len(item[0]), reverse=True)
                execution_device = next(
                    (device for _, device in matching if str(device) not in ("disk", "meta")),
                    None,
                )

            if execution_device is None:
                execution_device = "cuda:0" if torch.cuda.is_available() else "cpu"
            elif isinstance(execution_device, int):
                execution_device = f"cuda:{execution_device}"

            self.device = torch.device(execution_device)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tok.eos_token_id}
        self.eos_ids.discard(None)

    def generate(self, prompt, max_new=None):
        """Plain greedy answer for any prompt (used by the retrieval paths in rag.py). max_new overrides the token limit."""
        torch = self.torch
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            gen = self.model.generate(**inputs, pad_token_id=self.tok.eos_token_id,
                                      **({**self.gen_kwargs, "max_new_tokens": max_new} if max_new else self.gen_kwargs))
        return self.tok.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def answer_with_confidence(self, query):
        torch = self.torch
        prompt = f"Answer in a few words, no explanation.\nQuestion: {query}"
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            gen = self.model.generate(**inputs, pad_token_id=self.tok.eos_token_id,
                                      return_dict_in_generate=True, output_scores=True,
                                      **self.gen_kwargs)
        seq = gen.sequences[0, inputs["input_ids"].shape[1]:].tolist()

        lps, first_ent = [], 0.0
        for step, tid in enumerate(seq[:len(gen.scores)]):
            logp = torch.log_softmax(gen.scores[step][0].float(), dim=-1)
            if step == 0:
                first_ent = float(-(logp.exp() * logp).sum())
            if tid in self.eos_ids:
                break
            lps.append(float(logp[tid]))
        answer = self.tok.decode([t for t in seq if t not in self.eos_ids],
                                 skip_special_tokens=True).strip()
        return answer, conf_features(lps, first_ent)


class Retrix:
    def __init__(self, llm=None, router=None):
        self.llm = llm or QwenLLM()
        self.router = router or Router()
        try:                                     # cascade router (fallback flow); falls back to the old router on any error
            import embed as E
            from transformers import AutoModel, AutoTokenizer
            from cascade import CascadeRouter
            p7 = os.path.join(os.path.dirname(MODEL_PATH), "cascade7b.npz")      # gates trained on the 7B data, if present
            self.cascade = CascadeRouter(p7) if os.path.exists(p7) else CascadeRouter()
            self._E = E
            self._etok = AutoTokenizer.from_pretrained(E.MODEL)
            self._emodel = AutoModel.from_pretrained(E.MODEL).to(E.DEVICE).eval()
        except Exception as e:
            self.cascade = None
            print(f"cascade router disabled, using the old router: {e}")

    def route(self, query):
        """Returns the dict agreed in backend/README.md."""
        answer, feats = self.llm.answer_with_confidence(query)
        if self.cascade:
            out = self.cascade.predict(feats, self._E.embed(self._etok, self._emodel, [query])[0])
        else:
            out = self.router.predict(feats)
        feats = {k: round(v, 5) if isinstance(v, float) else v for k, v in feats.items()}
        return {"route": out["route"], "probs": out["probs"],
                "hypothetical_answer": answer, "confidence": feats}
