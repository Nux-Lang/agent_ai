"""Test the exported GGUF in a real GGUF interpreter (llama-cpp-python).

Checks:
1. the GGUF loads at all (architecture, tensors, tokenizer metadata)
2. llama.cpp's builtin gpt2 tokenizer round-trips text the same way
   our own byte-BPE tokenizer does (same token ids)
3. generation runs and produces text
"""

import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

from llama_cpp import Llama
from tokenizer import load as load_tokenizer, Tokenizer

merges, vocab_size = load_tokenizer(f"{REPO}/tokenizer.json")
ours = Tokenizer(merges)

llm = Llama(
    model_path=f"{REPO}/model_gguf.gguf",
    vocab_size=vocab_size,
    n_ctx=256,
    n_threads=4,
    add_bos_token=False,
    verbose=True,
)

# --- 1. tokenizer round-trip via interpreter ---
test = "def add(a, b):\n    return a + b\n"
ids_llama = llm.tokenize(test.encode("utf-8"), add_bos=False, special=False)
ids_ours = ours.encode(test)
detok = llm.detokenize(ids_llama).decode("utf-8", errors="replace")
print("\nllama ids :", ids_llama)
print("ours ids  :", ids_ours)
print("roundtrip :", detok == test)

# --- 2. generation in the interpreter ---
out = llm.create_completion(
    prompt="def ",
    max_tokens=40,
    temperature=0.8,
    top_k=40,
    stop=None,
    # llama.cpp auto-picked token 11 (a bare newline byte) as EOG; ban it so
    # we can see a few lines of output instead of an instant stop
    logit_bias={11: -100.0, 10: -100.0},
)
print("\n--- generated (GGUF via llama.cpp) ---")
print(out["choices"][0]["text"])
print("--- end ---")
