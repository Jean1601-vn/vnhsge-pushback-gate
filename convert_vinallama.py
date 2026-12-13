"""Convert VinaLLaMA-2.7B-Chat once to sharded bfloat16 safetensors.

vilm/vinallama-2.7b-chat ships one 5.5 GB pytorch_model.bin. On the 8 GB machine used for the letter, loading it directly
kept the process swapping, so it was converted once to bf16 safetensors in about 1 GB shards (same values, rounded to
bf16 as every model in the study is run) and loaded from that folder.

Usage:
    python convert_vinallama.py OUT_FOLDER
    export VINALLAMA_DIR=OUT_FOLDER       # pushback_experiment.load() then reads the converted copy
"""
import gc
import json
import pathlib
import shutil
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

MID = "vilm/vinallama-2.7b-chat"
REVISION = "b31d5f1306494b2bf10ecb0c6031077af3f5b39a"


def main(out):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(MID, "pytorch_model.bin", revision=REVISION)
    for fn in ["config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]:
        shutil.copy(hf_hub_download(MID, fn, revision=REVISION), out / fn)
    sd = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
    written, index, shard, size = [], {}, {}, 0

    def flush():  # each shard is written as soon as it holds about 1 GB, so memory stays low
        nonlocal shard, size
        if shard:
            name = f"part-{len(written) + 1:05d}.safetensors"
            save_file(shard, str(out / name), metadata={"format": "pt"})
            written.append(name); index.update({k: name for k in shard})
            shard, size = {}, 0; gc.collect()

    for k in list(sd.keys()):
        t = sd[k].to(torch.bfloat16).contiguous()
        shard[k] = t; size += t.numel() * 2
        if size > 1.0e9:
            flush()
    flush()
    final = {nm: f"model-{i:05d}-of-{len(written):05d}.safetensors" for i, nm in enumerate(written, 1)}
    for nm, new in final.items():
        (out / nm).rename(out / new)
    total = sum((out / f).stat().st_size for f in final.values())
    json.dump({"metadata": {"total_size": total}, "weight_map": {k: final[v] for k, v in index.items()}},
              open(out / "model.safetensors.index.json", "w"))
    shards = written
    cfg = json.load(open(out / "config.json")); cfg["torch_dtype"] = "bfloat16"
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print(f"{len(shards)} shards, {total / 1e9:.2f} GB in {out}")


if __name__ == "__main__":
    main(sys.argv[1])
