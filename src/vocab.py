import string


class Vocabulary:

    def __init__(self):

        self.blank = "<BLANK>"

        self.characters = (
            [self.blank]
            + list(string.ascii_uppercase)
            + list(string.digits)
        )

        self.char2idx = {
            char: idx
            for idx, char in enumerate(self.characters)
        }

        self.idx2char = {
            idx: char
            for char, idx in self.char2idx.items()
        }

    def encode(self, text):

        text = text.upper()

        return [
            self.char2idx[c]
            for c in text
            if c in self.char2idx
        ]

    def decode(self, indices):

        result = []

        previous = None

        for idx in indices:

            idx = int(idx)

            if idx == 0:
                previous = None
                continue

            if idx != previous:

                result.append(
                    self.idx2char[idx]
                )

            previous = idx

        return "".join(result)

    @property
    def size(self):

        return len(self.characters)