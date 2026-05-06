from __future__ import annotations


class ByteTokenizer:
    pad_token_id = 256
    eos_token_id = 257
    vocab_size = 258

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for token in ids:
            if token < 256:
                out.append(token)
            elif not skip_special_tokens:
                out.extend(str(token).encode("utf-8"))
        return bytes(out).decode("utf-8", errors="ignore")
