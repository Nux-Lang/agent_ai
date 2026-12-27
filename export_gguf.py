"""Export the trained nano-GPT checkpoint to GGUF (arch=gpt2) for llama.cpp.

Our model is a pre-norm GPT with learned positions, tied embeddings and no
biases. llama.cpp's gpt2 arch expects LN/Linear biases as required tensors,
so we export zero-filled biases (mathematically identical). Token strings are
converted with the GPT-2 bytes_to_unicode map so llama.cpp's builtin gpt2
BPE tokenizer round-trips byte-identically with our tokenizer.
"""

import json
import sys
import os

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import torch

import config
from tokenizer import load as load_tokenizer

OUT = "model_gguf.gguf"
DTYPE = np.float32


# GPT-2 byte <-> unicode reversible map (from openai GPT-2 encoder.py)
def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


B2U = bytes_to_unicode()


def main():
    merges, vocab_size = load_tokenizer(config.TOKENIZER_PATH)
    assert vocab_size == config.VOCAB_SIZE, "tokenizer/config vocab mismatch"

    # token id -> raw bytes
    tok_bytes = {i: bytes([i]) for i in range(256)}
    for idx, (a, b) in enumerate(sorted(merges, key=merges.get)):
        tok_bytes[256 + idx] = tok_bytes[a] + tok_bytes[b]
    assert len(tok_bytes) == vocab_size

    # token strings in GPT-2 unicode representation
    tokens = ["".join(B2U[b] for b in bs) for bs in tok_bytes.values()]
    merge_strings = [
        f"{tokens[a]} {tokens[b]}"
        for (a, b) in sorted(merges, key=merges.get)
    ]

    ckpt = torch.load("model_trained.pt", map_location="cpu", weights_only=True)
    sd = ckpt["model_state"]
    print(f"loaded checkpoint iter {ckpt['iter']} eval_loss {ckpt.get('eval_loss')}")

    E, V, C, L, H = config.N_EMBD, config.VOCAB_SIZE, config.BLOCK_SIZE, config.N_LAYER, config.N_HEAD
    F = 4 * E

    def w(name, torch_weight):
        """Linear weight -> GGUF layout (no transpose: writer reverses dims, loader wants ne={n_in, n_out})."""
        return name, np.ascontiguousarray(torch_weight.numpy().astype(DTYPE))

    tensors = []
    tensors.append(("token_embd.weight", np.ascontiguousarray(sd["tok_emb.weight"].numpy().astype(DTYPE))))
    tensors.append(("position_embd.weight", np.ascontiguousarray(sd["pos_emb.weight"].numpy().astype(DTYPE))))
    tensors.append(("output_norm.weight", np.ascontiguousarray(sd["ln_f.weight"].numpy().astype(np.float32))))
    tensors.append(("output_norm.bias", np.zeros(E, dtype=np.float32)))
    tensors.append(("output.weight", np.ascontiguousarray(sd["tok_emb.weight"].numpy().astype(DTYPE))))

    zeros = lambda *s: np.zeros(s, dtype=np.float32)
    for i in range(L):
        p = f"blk.{i}."
        tensors.append(w(p + "attn_qkv.weight", sd[f"blocks.{i}.attn.qkv.weight"]))
        tensors.append((p + "attn_qkv.bias", zeros(3 * E)))
        tensors.append(w(p + "attn_output.weight", sd[f"blocks.{i}.attn.proj.weight"]))
        tensors.append((p + "attn_output.bias", zeros(E)))
        tensors.append((p + "attn_norm.weight", np.ascontiguousarray(sd[f"blocks.{i}.ln1.weight"].numpy().astype(DTYPE))))
        tensors.append((p + "attn_norm.bias", zeros(E)))
        tensors.append(w(p + "ffn_up.weight", sd[f"blocks.{i}.mlp.fc.weight"]))
        tensors.append((p + "ffn_up.bias", zeros(F)))
        tensors.append(w(p + "ffn_down.weight", sd[f"blocks.{i}.mlp.proj.weight"]))
        tensors.append((p + "ffn_down.bias", zeros(E)))
        tensors.append((p + "ffn_norm.weight", np.ascontiguousarray(sd[f"blocks.{i}.ln2.weight"].numpy().astype(DTYPE))))
        tensors.append((p + "ffn_norm.bias", zeros(E)))

    import gguf

    writer = gguf.GGUFWriter(OUT, arch="gpt2")
    writer.add_name("agent_ai-nanogpt")
    writer.add_description("agent_ai nano code-GPT (byte-BPE, 4L/256d) exported to GGUF")
    writer.add_block_count(L)
    writer.add_context_length(C)
    writer.add_embedding_length(E)
    writer.add_feed_forward_length(F)
    writer.add_head_count(H)
    writer.add_layer_norm_eps(1e-5)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)

    # tokenizer (gpt2 byte-level BPE)
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_merges(merge_strings)
    writer.add_token_scores([float(-i) for i in range(len(tokens))])
    writer.add_token_types([gguf.TokenType.NORMAL] * len(tokens))
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    for name, arr in tensors:
        writer.add_tensor(name, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size = os.path.getsize(OUT)
    print(f"wrote {OUT}: {size/1e6:.1f} MB, {len(tensors)} tensors, vocab {vocab_size}")


if __name__ == "__main__":
    main()
