"""Regression tests for Version 3 (native leading-space + unicode-v1 + SuperBPE) models."""

import json
import tempfile
import unittest
from pathlib import Path

from banglatok import Tokenizer, normalize


def _make_v3_superbpe_model() -> dict[str, object]:
    """Construct a small valid Version 3 unicode-v1 + Stage-2 SuperBPE model."""
    # Single-rune alphabet: space, a, m, i, b, n, g, l, y, punctuation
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

    # Stage 1 (within-chunk) merges
    sa = add_merge(" ", "a")
    sam = add_merge(sa, "m")
    sami = add_merge(sam, "i")
    sb = add_merge(" ", "b")
    sba = add_merge(sb, "a")
    sban = add_merge(sba, "n")
    stage1_merges = len(merges)

    # Stage 2 (cross-word SuperBPE) merge: " ami" + " ban" -> " ami ban"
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
            # Verify Stage-2 SuperBPE merge actually fires across space
            self.assertIn(" ami ban", tok.tokenize("ami ban!"))
            # Verify punctuation stays unglued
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
                # Non-empty content spans must end at len(norm)
                self.assertEqual(offsets[-2][1], len(norm))
                # Reconstruct normalized text from unique non-zero spans
                reconstructed = ""
                prev_end = 0
                for start, end in offsets[1:-1]:
                    if end > prev_end:
                        reconstructed += norm[max(start, prev_end) : end]
                        prev_end = end
                self.assertEqual(reconstructed, norm)

            # Text pairs also align offsets independently for A and B
            pair = tok("ami ban!", text_pair="ami!", return_offsets_mapping=True)
            self.assertEqual(pair["offset_mapping"][0], (0, 0))
            self.assertEqual(pair["offset_mapping"][-1], (0, 0))

    def test_save_huggingface_rejected_cleanly(self) -> None:
        with Tokenizer(self.model_path) as tok:
            with self.assertRaises(ValueError):
                tok.save_huggingface(Path(self._tmp.name) / "hf")


if __name__ == "__main__":
    unittest.main()
