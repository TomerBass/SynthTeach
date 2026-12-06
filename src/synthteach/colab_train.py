"""Learning-test trainer for a CUDA GPU (free Colab T4). Self-contained: no repo imports, so learn_test.py
embeds this file into the Colab notebook as is.

For each target format (raw internal values / display units) and each train-subset size, LoRA-tune the model
on the exported examples, measure the validation loss, and generate the validation edits. Writes
predictions.json, scored locally with Surge renders by `learn_test score`. Each run also saves its LoRA adapter
(adapters/<run>/ next to predictions.json: peft's adapter files + synthteach.json with the system prompt and format),
so a trained model can be used without training again.

Also runs as a script on any CUDA machine:  python colab_train.py learn_data.json.gz
"""
import base64
import gzip
import json
import math
import os
import random
import sys
import time

import torch

SIZES = [60, 120, 0]          # 0 = all train examples; subsets are nested (the first n of a fixed order)
FORMATS = ["raw", "units"]
EPOCHS, LR, SEED = 3, 2e-4, 0
BATCH, MICRO = 4, 2           # 4 examples per update, fed 2 at a time


def load_data(src: str) -> dict:
    raw = base64.b64decode(src) if not src.endswith(".gz") else open(src, "rb").read()
    return json.loads(gzip.decompress(raw))


def run(data: dict, out_path: str = "predictions.json", sizes=SIZES, formats=FORMATS, device: str = "cuda",
        min_steps: int = 60, epochs: int = EPOCHS, sample_tokens: int = 400) -> dict:
    """device/min_steps/epochs/sample_tokens are only changed for a CPU dry run of the plumbing."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert device != "cuda" or torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
    dev = device
    tok = AutoTokenizer.from_pretrained(data["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # fp32 master weights + fp16 autocast + loss scaling: the standard mixed-precision recipe (T4 has no bf16)
    base = AutoModelForCausalLM.from_pretrained(data["model"]).to(dev)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    print(f"{data['model']} on {torch.cuda.get_device_name(0) if dev == 'cuda' else dev}; "
          f"train {len(data['train'])}, val {len(data['val'])}", flush=True)

    def prompt(inp):
        return tok.apply_chat_template([{"role": "system", "content": data["system"]},
                                        {"role": "user", "content": inp}], tokenize=False, add_generation_prompt=True)

    def encode(inp, target):
        p = tok(prompt(inp), add_special_tokens=False)["input_ids"]
        t = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"]
        return p + t, [-100] * len(p) + t

    def collate(rows):
        n = max(len(x) for x, _ in rows)
        ids = torch.full((len(rows), n), tok.pad_token_id)
        lab = torch.full((len(rows), n), -100)
        att = torch.zeros((len(rows), n), dtype=torch.long)
        for i, (x, y) in enumerate(rows):
            ids[i, :len(x)], lab[i, :len(y)], att[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        return ids.to(dev), att.to(dev), lab.to(dev)

    def chunks(xs, k):
        return [xs[i:i + k] for i in range(0, len(xs), k)]

    def val_loss(model, enc):
        model.eval()
        tot = n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for b in chunks(enc, 1):  # one at a time: logits over the 152k vocabulary need ~1 GB per example
                ids, att, lab = collate(b)
                k = int((lab != -100).sum())
                tot += float(model(input_ids=ids, attention_mask=att, labels=lab).loss) * k
                n += k
        return tot / max(n, 1)

    def generate(model, inputs, max_new, stop):
        model.eval()
        tok.padding_side = "left"
        outs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for b in chunks(inputs, 8):
                enc = tok([prompt(x) for x in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                kw = dict(max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
                try:
                    g = model.generate(**enc, **kw, **(dict(stop_strings=["Explanation"], tokenizer=tok) if stop else {}))
                except TypeError:  # a transformers version without stop_strings: cut later at "Explanation:"
                    g = model.generate(**enc, **kw)
                outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        tok.padding_side = "right"
        return outs

    def train(train_io, val_enc):
        torch.manual_seed(SEED)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(base, cfg)
        model.train()
        enc = [encode(i, t) for i, t in train_io]
        steps = max(epochs * math.ceil(len(enc) / BATCH), min_steps)  # tiny subsets still get ~60 updates
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
        warm = min(10, steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else
            0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
        scaler = torch.amp.GradScaler("cuda")
        rng, order, t0, avg = random.Random(SEED), [], time.time(), None
        for s in range(steps):
            if len(order) < BATCH:
                order += rng.sample(enc, len(enc))
            b, order = order[:BATCH], order[BATCH:]
            total = 0.0
            for mb in chunks(b, MICRO):
                ids, att, lab = collate(mb)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids, attention_mask=att, labels=lab).loss * len(mb) / len(b)
                scaler.scale(loss).backward()
                total += float(loss.detach())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            avg = total if avg is None else 0.9 * avg + 0.1 * total
            if (s + 1) % 25 == 0 or s + 1 == steps:
                print(f"    step {s + 1}/{steps}  loss {avg:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        return model, steps, time.time() - t0

    def save_adapter(model, path, fmt, max_new_tokens):
        model.save_pretrained(path)
        with open(os.path.join(path, "synthteach.json"), "w") as f:
            json.dump(dict(model=data["model"], format=fmt, system=data["system"], max_new_tokens=max_new_tokens,
                           do_sample=False, stop="Explanation", export=data.get("export", {})), f, indent=1)
        print(f"    adapter -> {path}", flush=True)

    results = {"model": data["model"], "export": data.get("export", {}), "runs": {}}
    for fmt in formats:
        # "lines" (test 5): train targets start with a sound-reasoning line; val has none, so its loss is measured
        # on the plain edit (not comparable with the units run) and generation gets room for the line
        val_io = [(x["input"], x.get(fmt, x["units"])) for x in data["val"]]
        val_enc = [encode(i, t) for i, t in val_io]
        max_edit = max(len(tok(t.split("\n\nExplanation:")[0])["input_ids"]) for _, t in val_io)
        for n in sizes:
            sub = data["train"][:n] if n else data["train"]
            name = f"lora {fmt} n={len(sub)}"
            print(f"\n== {name}", flush=True)
            model, steps, secs = train([(x["input"], x[fmt]) for x in sub], val_enc)
            vl = val_loss(model, val_enc)
            t0 = time.time()
            max_new = max_edit + 40 + (160 if fmt == "lines" else 0)  # the line needs room before the edit
            outs = generate(model, [i for i, _ in val_io], max_new, stop=True)
            gen = time.time() - t0
            full = generate(model, [i for i, _ in val_io[:6]], sample_tokens, stop=False)
            print(f"    val loss {vl:.3f}; train {secs:.0f} s, generate {gen:.0f} s", flush=True)
            results["runs"][name] = dict(format=fmt, n=len(sub), steps=steps, val_loss=round(vl, 4),
                                         train_seconds=round(secs), gen_seconds=round(gen),
                                         outputs={x["key"]: o for x, o in zip(data["val"], outs)},
                                         samples={x["key"]: o for x, o in zip(data["val"][:6], full)})
            with open(out_path, "w") as f:
                json.dump(results, f)
            slug = name.replace(" ", "_").replace("=", "_")  # "lora units n=659" -> lora_units_n_659
            save_adapter(model, os.path.join(os.path.dirname(out_path) or ".", "adapters", slug), fmt, max_new)
            base = model.unload()  # remove the LoRA layers: the next run starts from the clean base model
            del model
            torch.cuda.empty_cache()
    print(f"\ndone -> {out_path}", flush=True)
    return results


if __name__ == "__main__":
    run(load_data(sys.argv[1]))
