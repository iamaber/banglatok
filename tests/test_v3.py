import json
import tempfile
import unittest
from pathlib import Path

from banglatok import Tokenizer, normalize


def _make_v3_superbpe_model() -> dict[str, object]:
    chars = [" ", "a", "m", "i", "b", "n", "g", "l", "y", "!", "।"]
    pieces: list[dict[str, object]] = [{"text": c, "score": 0.0} for c in chars]
    idx = {c: i for i, c in enumerate(chars)}
    merges: list[dict[str, int]] = []

    def add_merge(a: str, b: str) -> str:
        res = a + b
        idx[res] = len(pieces)
        pieces.append({"text": res, "score": 0.0})
        merges.append({"left": idx[a], "right": idx[b], "result": idx[res]})
        return res

    sa = add_merge(" ", "a")
    sam = add_merge(sa, "m")
    sami = add_merge(sam, "i")
    sb = add_merge(" ", "b")
    sba = add_merge(sb, "a")
    sban = add_merge(sba, "n")
    stage1_merges = len(merges)
    add_merge(sami, sban)

    return {
        "version": 3,
        "algorithm": "bpe",
        "normalization": "nfc-whitespace-v1",
        "pre_tokenizer": "unicode-v1",
        "stage1_merges": stage1_merges,
        "pieces": pieces,
        "merges": merges,
        "cache_words": [" ami", " ban"],
    }


class Version3NativeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.model_path = Path(self._tmp.name) / "v3_all3_tiny.json"
        self.model_path.write_text(json.dumps(_make_v3_superbpe_model()), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_encode_decode_batch_and_superbpe_merge(self) -> None:
        samples = [
            "ami bangla!",
            "ami ban!",
            "🚀 ami ban।",
            "500ami ban1234",
            "",
        ]
        with Tokenizer(self.model_path) as tok:
            self.assertIn(" ami ban", tok.tokenize("ami ban!"))
            self.assertEqual(tok.tokenize("ami ban!")[-1], "!")

            for text in samples:
                ids = tok.encode(text)
                self.assertEqual(tok.decode(ids), normalize(text))
                self.assertEqual(tok.count_tokens(text), len(ids))

            batch_ids = tok.encode_batch(samples)
            self.assertEqual(tok.decode_batch(batch_ids), [normalize(s) for s in samples])
            self.assertEqual(tok.count_tokens_batch(samples), [len(r) for r in batch_ids])

    def test_offsets_mapping_strips_virtual_leading_space(self) -> None:
        with Tokenizer(self.model_path) as tok:
            for text in ("ami ban!", "🚀 ami ban!", "ami"):
                norm = normalize(text)
                enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
                ids = enc["input_ids"]
                offsets = enc["offset_mapping"]
                self.assertEqual(len(ids), len(offsets))
                self.assertEqual(offsets[0], (0, 0))
                self.assertEqual(offsets[-1], (0, 0))
                self.assertEqual(offsets[-2][1], len(norm))
                reconstructed = ""
                prev_end = 0
                for start, end in offsets[1:-1]:
                    if end > prev_end:
                        reconstructed += norm[max(start, prev_end) : end]
                        prev_end = end
                self.assertEqual(reconstructed, norm)

            pair = tok("ami ban!", text_pair="ami!", return_offsets_mapping=True)
            self.assertEqual(pair["offset_mapping"][0], (0, 0))
            self.assertEqual(pair["offset_mapping"][-1], (0, 0))
            # Verify v3 offsets for padded pairs and NumPy output match list output.
            batch_pair = tok(
                ["ami ban!", "ami"],
                text_pair=["ami!", "🚀 ami ban!"],
                max_length=10,
                padding=True,
                padding_side="left",
                return_offsets_mapping=True,
            )
            try:
                import numpy as np
            except ImportError:
                np = None
            if np is not None:
                batch_pair_np = tok(
                    ["ami ban!", "ami"],
                    text_pair=["ami!", "🚀 ami ban!"],
                    max_length=10,
                    padding=True,
                    padding_side="left",
                    return_tensors="np",
                    return_offsets_mapping=True,
                )
                self.assertEqual(batch_pair_np["input_ids"].tolist(), batch_pair["input_ids"])
                self.assertEqual(
                    batch_pair_np["attention_mask"].tolist(), batch_pair["attention_mask"]
                )
                self.assertEqual(
                    [list(map(tuple, row)) for row in batch_pair_np["offset_mapping"].tolist()],
                    batch_pair["offset_mapping"],
                )

    def test_save_huggingface_matches_native_ids(self) -> None:
        try:
            from tokenizers import Tokenizer as HFTokenizer
        except ImportError:
            self.skipTest("tokenizers is not installed")

        hf_dir = Path(self._tmp.name) / "hf"
        samples = [
            "ami bangla!",
            "ami ban!",
            "🚀 ami ban।",
            "500ami ban1234",
            "  ami\tban\n",
            "",
        ]
        with Tokenizer(self.model_path) as tok:
            tok.save_huggingface(hf_dir)
            hf = HFTokenizer.from_file(str(hf_dir / "tokenizer.json"))
            hf.encode_special_tokens = True
            for text in samples:
                want = tok.encode(text)
                got = hf.encode(text, add_special_tokens=False).ids
                self.assertEqual(got, want, f"ID mismatch for {text!r}")
                self.assertEqual(hf.decode(got, skip_special_tokens=False), normalize(text))


if __name__ == "__main__":
    unittest.main()
