
import json


class BPETokenizer:

    def __init__(self, tokenizer_path):

        with open(tokenizer_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.vocabulary = data["vocabulary"]
        self.merges = data["merges"]

        self.token_to_id = {
            token: idx
            for idx, token in enumerate(self.vocabulary)
        }

        self.id_to_token = {
            idx: token
            for idx, token in enumerate(self.vocabulary)
        }

        self.initial_chars = set(self.vocabulary[2:])

        self.unk_id = self.token_to_id["<UNK>"]

    def encode(self, text):

        tokens = list(text)

        # Preserve unknown characters separately
        for i, char in enumerate(tokens):

            if char not in self.initial_chars:
                tokens[i] = "<UNK>"

        # Apply BPE merges
        for left, right in self.merges:

            merged_tokens = []

            i = 0

            while i < len(tokens):

                if (
                    i < len(tokens) - 1
                    and tokens[i] == left
                    and tokens[i + 1] == right
                ):

                    merged_tokens.append(left + right)
                    i += 2

                else:

                    merged_tokens.append(tokens[i])
                    i += 1

            tokens = merged_tokens

        token_ids = [
            self.token_to_id.get(token, self.unk_id)
            for token in tokens
        ]

        return token_ids

    def decode(self, token_ids):

        tokens = []

        for token_id in token_ids:

            token = self.id_to_token.get(
                token_id,
                "<UNK>"
            )

            if token == "<PAD>":
                continue

            if token == "<UNK>":
                tokens.append("�")

            else:
                tokens.append(token)

        return "".join(tokens)
