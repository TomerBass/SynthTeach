"""Untrained-model baseline on a CUDA GPU (free Kaggle / Colab T4): the small model that learn_test fine-tunes, as
downloaded, answers the zero- and few-shot prompts of fewshot.export. Self-contained: no repo imports.

Greedy decoding with the model's own generation settings, like the LoRA runs (colab_train.generate). Those settings
include a repetition penalty (1.1), which also counts the prompt and may stop an untrained model from copying the
knob names it is given, so each prompt set also runs without it ("no penalty").

    python colab_generate.py prompts.json.gz [out.json]
"""
import gzip
import json
import sys
import time

import torch

MAX_NEW, BATCH = 600, 8


def load_prompts(path: str) -> dict:
    raw = open(path, "rb").read()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def run(data: dict, out_path: str = "predictions_untrained.json", device: str = "cuda", limit: int = 0) -> dict:
    """limit: only the first prompts of each set (a dry run)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(data["model"])
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(data["model"]).half().to(device).eval()
    results = {"model": data["model"], "max_new_tokens": MAX_NEW, "runs": {}}
    for penalty, label in ((None, ""), (1.0, ", no penalty")):
        for mode, prompts in data["prompts"].items():
            keys = list(prompts)[:limit or None]
            chat = {k: tok.apply_chat_template([{"role": "user", "content": prompts[k]}], tokenize=False,
                                               add_generation_prompt=True) for k in keys}
            keys.sort(key=lambda k: len(chat[k]))  # similar lengths together: less padding
            outs, cut, t0 = {}, 0, time.time()
            for i in range(0, len(keys), BATCH):
                b = keys[i:i + BATCH]
                enc = tok([chat[k] for k in b], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                kw = {} if penalty is None else {"repetition_penalty": penalty}
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, use_cache=True,
                                       pad_token_id=tok.pad_token_id, **kw)[:, enc["input_ids"].shape[1]:]
                cut += sum(bool((x != tok.pad_token_id).all()) and len(x) == MAX_NEW for x in g)
                outs.update(zip(b, tok.batch_decode(g, skip_special_tokens=True)))
                if (i // BATCH) % 10 == 0:
                    print(f"  {mode}{label}: {len(outs)}/{len(keys)} ({time.time() - t0:.0f} s)", flush=True)
            results["runs"][f"untrained {mode}-shot{label}"] = dict(outputs=outs, cut=cut, seconds=round(time.time() - t0))
            print(f"{mode}{label}: done, {cut} answers cut at {MAX_NEW} tokens, {time.time() - t0:.0f} s", flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f)
    return results


if __name__ == "__main__":
    run(load_prompts(sys.argv[1]), *sys.argv[2:3])
