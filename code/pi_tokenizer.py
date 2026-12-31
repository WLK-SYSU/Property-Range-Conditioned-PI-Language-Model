"""Character tokenizer and prompt templates shared by both training stages."""

import json
import string
from pathlib import Path


SPECIAL = {"pad_token": "[PAD]", "unk_token": "[UNK]",
           "bos_token": "[BOS]", "eos_token": "[EOS]"}
DOMAIN_PROMPT = "generate psmiles"
PROMPT_WEIGHTS = (2, 1, 1, 2, 1, 1)


def conditional_prompts(bin_tag, prop_q5, prop_band):
    """Return the six prompts in Table S3, in sampling order."""
    return (
        f"gen:{bin_tag}:",
        f"gen:{bin_tag}:band={prop_band}:",
        f"gen:{bin_tag}:tg={prop_q5}:",
        f"gen:{bin_tag}:tg={prop_q5}:band={prop_band}:",
        f"generate psmiles bin {bin_tag} tg {prop_q5}",
        f"tg={prop_q5};bin={bin_tag};gen",
    )


def build_vocab(smiles):
    """Construct Table S1 from the domain corpus and the fixed alphabet."""
    chars = set("*#%()+=-./:\\[]@" + string.digits + string.ascii_letters)
    chars.update(c for text in smiles for c in text if c not in " \t\n\r")
    # Space and semicolon in prompts deliberately map to the original UNK.
    return {c: i for i, c in enumerate([*SPECIAL.values(), *sorted(chars)])}


class CharTokenizer:
    """Use the same character IDs and stopping rule in both stages."""

    def __init__(self, vocab, **special_tokens):
        self.vocab = dict(vocab)
        if sorted(self.vocab.values()) != list(range(len(self.vocab))):
            raise ValueError("Token IDs must be unique and contiguous from zero")
        self.ids_to_tokens = {i: token for token, i in self.vocab.items()}
        for name, default in SPECIAL.items():
            token = special_tokens.get(name, default)
            if token not in self.vocab:
                raise ValueError(f"Missing {name} in vocabulary: {token}")
            setattr(self, name, token)
            setattr(self, name + "_id", self.vocab[token])
        self.all_special_ids = [getattr(self, k + "_id") for k in SPECIAL]

    def __len__(self):
        return len(self.vocab)

    @property
    def vocab_size(self):
        return len(self)

    def get_vocab(self):
        return self.vocab.copy()

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def _convert_id_to_token(self, index):
        return self.ids_to_tokens.get(int(index), self.unk_token)

    def encode(self, text, add_special_tokens=True):
        ids = [self._convert_token_to_id(c) for c in text]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def __call__(self, text, max_length=None, padding=None, truncation=False,
                 return_tensors=None):
        if not isinstance(text, str):
            raise TypeError("Expected one input string")
        ids = self.encode(text)
        if truncation and max_length:
            # Reserve the final position for EOS, even for truncated targets.
            ids = ids[:-1][:max_length - 1] + [self.eos_token_id]
        if padding == "max_length" and max_length:
            ids = ids[:max_length] + [self.pad_token_id] * max(0, max_length - len(ids))
        mask = [int(i != self.pad_token_id) for i in ids]
        result = {"input_ids": ids, "attention_mask": mask}
        if return_tensors == "pt":
            import torch
            return {k: torch.tensor([v], dtype=torch.long) for k, v in result.items()}
        if return_tensors is not None:
            raise ValueError("Only return_tensors='pt' is supported")
        return result

    def decode(self, ids, skip_special_tokens=False):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return "".join(self._convert_id_to_token(i) for i in ids
                       if not skip_special_tokens or i not in self.all_special_ids)

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        tokens = {k: getattr(self, k) for k in SPECIAL}
        for name, data in [("vocab", self.vocab), ("special_tokens_map", tokens)]:
            (path / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, directory):
        path = Path(directory)
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8-sig"))
        tokens = json.loads((path / "special_tokens_map.json").read_text(encoding="utf-8-sig"))
        return cls(vocab, **tokens)
