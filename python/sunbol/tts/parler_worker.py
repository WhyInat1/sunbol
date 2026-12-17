"""Standalone Indic Parler-TTS worker (imports no Sunbol code, so it can run in a separate Python).

Protocol: JSON lines on stdin/stdout. First line: {"model_dir", "tokenizer_dir", "threads"}.
Then requests {"text", "description", "seed", "out"} -> {"ok": true, "sample_rate", "samples"}
with float32 little-endian samples written to the file at "out". Safety: offline,
local files only, safetensors only, no remote code, input capped.
"""

import json
import os
import sys

MAX_CHARS = 2000


def load_prompt_tokenizer(AutoTokenizer, model_dir, warnings):
    """The model card's way (AutoTokenizer defaults). Only if that fails to load, fall back to the model's own
    tokenizer.json (identical ids on all 59 probe sentences in tests/data/tokenizer_probes.txt) and say so."""
    try:
        return AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    except Exception as e:  # e.g. a protobuf runtime older than sentencepiece's generated code
        msg = ("the studio voice's text tokenizer could not be built the usual way (" + type(e).__name__
               + "); using the model's saved tokenizer file instead")
        print("sunbol: warning [tokenizer_fallback]: " + msg, file=sys.stderr, flush=True)
        warnings.append({"code": "tokenizer_fallback", "message": msg})
        return AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                                             add_prefix_space=None)


def main() -> int:
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "DO_NOT_TRACK",
              "ORT_DISABLE_TELEMETRY"):
        os.environ[k] = "1"
    cfg = json.loads(sys.stdin.readline())
    import numpy as np
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    torch.set_num_threads(int(cfg.get("threads") or 2))
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        cfg["model_dir"], local_files_only=True, use_safetensors=True, trust_remote_code=False,
        torch_dtype=getattr(torch, cfg.get("dtype", "float32")),
    ).eval()
    warnings = []
    tok = load_prompt_tokenizer(AutoTokenizer, cfg["model_dir"], warnings)
    dtok = AutoTokenizer.from_pretrained(cfg["tokenizer_dir"], local_files_only=True, trust_remote_code=False)
    sr = int(model.config.sampling_rate)
    print(json.dumps({"ok": True, "ready": True, "sample_rate": sr, "warnings": warnings}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            text = " ".join(str(req["text"]).split())[:MAX_CHARS]
            desc = str(req["description"])[:MAX_CHARS]
            torch.manual_seed(int(req.get("seed", 0)))
            d = dtok(desc, return_tensors="pt")
            p = tok(text, return_tensors="pt")
            max_new = int(req.get("max_new_tokens") or 2580)
            with torch.inference_mode():
                gen = model.generate(
                    input_ids=d.input_ids, attention_mask=d.attention_mask,
                    prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
                    max_new_tokens=max_new,
                    min_new_tokens=int(model.config.decoder.num_codebooks) + 1,
                )
            audio = gen.to(torch.float32).cpu().numpy().reshape(-1).astype("<f4")
            with open(req["out"], "wb") as f:
                f.write(audio.tobytes())
            print(json.dumps({"ok": True, "sample_rate": sr, "samples": int(audio.size)}), flush=True)
        except Exception as e:  # report, keep serving
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
