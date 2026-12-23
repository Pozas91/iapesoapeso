"""How the real GPT tokenizers cut text. Needs `tiktoken` (downloads each vocabulary once)."""

import tiktoken

ES = (
    "El gato se subió al tejado. La inteligencia artificial aprende a partir de muchísimos ejemplos, "
    "y cada palabra se convierte en números antes de entrar en la red."
)
EN = (
    "The cat climbed onto the roof. Artificial intelligence learns from a huge number of examples, "
    "and every word becomes numbers before entering the network."
)


def pieces(enc, text):
    return [enc.decode([i]) for i in enc.encode(text)]


if __name__ == "__main__":
    gpt2 = tiktoken.get_encoding("gpt2")
    merges = len(gpt2._mergeable_ranks) - 256  # every byte value first, then the learned fusions
    print(f"GPT-2: {gpt2.n_vocab} tokens = 256 bytes + {merges} fusions + {len(gpt2._special_tokens)} special")
    print("  special:", gpt2._special_tokens)

    for text in ("strawberry", " strawberry", " ferrocarril", " tejado", " 1234567"):
        print(f"  {text!r}: {pieces(gpt2, text)} ids {gpt2.encode(text)}")
    for text in ("El gato se subió al tejado.", "The cat climbed onto the roof."):
        print(f"  {text!r}: {len(gpt2.encode(text))} tokens {pieces(gpt2, text)}")
    print("  ids are just positions in a list:", {w: gpt2.encode(w) for w in (" cat", " dog", " kitten", " car")})

    # spelled out, every letter becomes a token of its own; a program just counts
    spelled = " " + "-".join("strawberry")
    letters, dashes = len("strawberry"), spelled.count("-")
    print(f"  {spelled!r}: {len(gpt2.encode(spelled))} tokens = {letters} letters + {dashes} dashes")
    print(f"    {pieces(gpt2, spelled)}")
    print(f'  "strawberry".count("r") = {"strawberry".count("r")}')

    print(
        "which models use each vocabulary:",
        {m: tiktoken.encoding_for_model(m).name for m in ("gpt2", "gpt-4", "gpt-4o", "gpt-5")},
    )
    print("same text in Spanish and English, three generations of tokenizers:")
    for name in ("gpt2", "cl100k_base", "o200k_base"):
        enc = tiktoken.get_encoding(name)
        es, en = len(enc.encode(ES)), len(enc.encode(EN))
        print(f"  {name:12s} vocabulary {enc.n_vocab:>7,} | Spanish {es} | English {en} | ratio {es / en:.2f}")

    words, chars = ES.split(), len(ES)
    print(f"the Spanish text: {len(words)} words, {chars} characters, {len(gpt2.encode(ES))} GPT-2 tokens")
