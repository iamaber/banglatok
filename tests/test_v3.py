import json
import tempfile
import unittest
from pathlib import Path

from banglatok import Tokenizer, normalize


def _make_v3_model(
    chars: str, stage1: list[tuple[str, str]], stage2: list[tuple[str, str]]
) -> dict[str, object]:
    pieces: list[dict[str, object]] = [{"text": c, "score": 0.0} for c in chars]
    idx = {c: i for i, c in enumerate(chars)}
    merges: list[dict[str, int]] = []

    for a, b in stage1 + stage2:
        res = a + b
        idx[res] = len(pieces)
        pieces.append({"text": res, "score": 0.0})
        merges.append({"left": idx[a], "right": idx[b], "result": idx[res]})

    return {
        "version": 3,
        "algorithm": "bpe",
        "normalization": "nfc-whitespace-v1",
        "pre_tokenizer": "unicode-v1",
        "stage1_merges": len(stage1),
        "pieces": pieces,
        "merges": merges,
    }


def _make_v3_superbpe_model(*extra_stage2: tuple[str, str]) -> dict[str, object]:
    model = _make_v3_model(
        " amibngly!।",
        [(" ", "a"), (" a", "m"), (" am", "i"), (" ", "b"), (" b", "a"), (" ba", "n")],
        [(" ami", " ban"), *extra_stage2],
    )
    model["cache_words"] = [" ami", " ban"]
    return model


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

    def _assert_hf_parity(self, tok: Tokenizer, samples: list[str]) -> None:
        try:
            from tokenizers import Tokenizer as HFTokenizer
        except ImportError:
            self.skipTest("tokenizers is not installed")

        hf_dir = Path(self._tmp.name) / "hf"
        tok.save_huggingface(hf_dir)
        hf = HFTokenizer.from_file(str(hf_dir / "tokenizer.json"))
        hf.encode_special_tokens = True
        for text in samples:
            with self.subTest(text=text):
                norm = normalize(text)
                ids = hf.encode(text, add_special_tokens=False).ids
                self.assertEqual(ids, tok.encode(text))
                self.assertEqual(hf.decode(ids, skip_special_tokens=False), norm)
                self.assertEqual(
                    hf.encode(norm, add_special_tokens=True).offsets,
                    tok(text, return_offsets_mapping=True)["offset_mapping"],
                )

    def test_save_huggingface_matches_native_ids(self) -> None:
        samples = [
            "ami bangla!",
            "ami ban!",
            "🚀 ami ban।",
            "500ami ban1234",
            "  ami\tban\n",
            "",
        ]
        with Tokenizer(self.model_path) as tok:
            self._assert_hf_parity(tok, samples)

    def test_save_huggingface_word_punct_stage2_matches_native(self) -> None:
        model = _make_v3_superbpe_model((" ban", "!"), (" ami", "।"), (" ami ban", "!"))
        wp_path = Path(self._tmp.name) / "v3_word_punct.json"
        wp_path.write_text(json.dumps(model), encoding="utf-8")

        samples = [
            "ami ban!",
            "ami ban! ami।",
            "ami ban!!",
            "ami।ami ban!",
            "ami । ban !",
            "500ami ban!1234",
            "🚀 ami।",
            "!ami ban!",
            "ami's! ami ban!",
            "",
        ]
        with Tokenizer(wp_path) as tok:
            self.assertIn(" ami ban!", tok.tokenize("ami ban!"))
            self.assertIn(" ami।", tok.tokenize("ami।ami ban!"))
            self._assert_hf_parity(tok, samples)

    def test_hf_stage2_contraction_suffix(self) -> None:
        model = _make_v3_model(
            " !'aist", [(" ", "a")], [("i", "t"), ("s", "!"), ("s", " a"), ("s a", "!")]
        )
        self.model_path.write_text(json.dumps(model), encoding="utf-8")
        with Tokenizer(self.model_path) as tok:
            self.assertEqual(tok.encode("it's!"), [260, 268, 262, 269])
            self.assertIn("s a!", tok.tokenize("it's a!"))
            self._assert_hf_parity(
                tok, ["it's!", "it's a!", "it's!!", "it's !", "it's\t a!", "'s!", "it 's!"]
            )

    def test_hf_stage1_contractions_keep_native_boundaries(self) -> None:
        model = _make_v3_model(
            " !'aersR",
            [(" ", "a"), ("'", "r"), ("'", "R"), ("'", "s")],
            [("e", "!"), ("s", "!"), ("e", " a"), ("e a", "!")],
        )
        self.model_path.write_text(json.dumps(model), encoding="utf-8")
        with Tokenizer(self.model_path) as tok:
            self.assertIn("'s", tok.tokenize("a's!"))
            self.assertIn("e a!", tok.tokenize("a'Re a!"))
            self._assert_hf_parity(
                tok, ["a's!", "a'Re a!", "a're!", "a'rea", "a'reµ", "a'reμ", "'re!", "a 're!"]
            )

    def test_hf_stage2_bengali_joiner_continuation(self) -> None:
        for joiner in ("\u200d", "\u200c"):
            with self.subTest(joiner=joiner):
                joined = "ক" + joiner
                model = _make_v3_model(
                    " aক" + joiner, [(" ", "a")], [("ক", joiner), (joined, " a")]
                )
                self.model_path.write_text(json.dumps(model), encoding="utf-8")
                with Tokenizer(self.model_path) as tok:
                    self.assertEqual(tok.encode(joined), [260, 265])
                    self.assertIn(joined + " a", tok.tokenize(joined + " a!"))
                    self._assert_hf_parity(
                        tok,
                        [
                            joined,
                            joined + " a!",
                            "a" + joined + "a",
                            "ক " + joiner + " a",
                            joiner + "ক",
                            "a" + joiner + " a",
                        ],
                    )

    def test_save_huggingface_rejects_non_portable_stage2_merges(self) -> None:
        model = _make_v3_superbpe_model(("!", " ami"))

        bad_path = Path(self._tmp.name) / "v3_bad_s2.json"
        bad_path.write_text(json.dumps(model), encoding="utf-8")
        with Tokenizer(bad_path) as tok, self.assertRaisesRegex(ValueError, "Hugging Face"):
            tok.save_huggingface(Path(self._tmp.name) / "hf_bad")

    def test_save_huggingface_rejects_joiner_outside_bengali_run(self) -> None:
        for left, right in (("a", "\u200d"), ("ক", " \u200d")):
            with self.subTest(left=left, right=right):
                model = _make_v3_model(" aক\u200d", [(" ", "\u200d")], [(left, right)])
                self.model_path.write_text(json.dumps(model), encoding="utf-8")
                with (
                    Tokenizer(self.model_path) as tok,
                    self.assertRaisesRegex(ValueError, "Hugging Face"),
                ):
                    tok.save_huggingface(Path(self._tmp.name) / "hf_bad_joiner")

    def _assert_hf_refused(self, model: dict[str, object]) -> None:
        self.model_path.write_text(json.dumps(model), encoding="utf-8")
        with Tokenizer(self.model_path) as tok, self.assertRaisesRegex(ValueError, "Hugging Face"):
            tok.save_huggingface(Path(self._tmp.name) / "hf_refused")

    def test_save_huggingface_rejects_stage1_merge_past_contraction(self) -> None:
        self._assert_hf_refused(
            _make_v3_model(" 'aist", [(" ", "a"), ("'", "s"), ("'s", " a")], [("i", "t")])
        )

    def test_save_huggingface_rejects_stage1_merge_across_space(self) -> None:
        self._assert_hf_refused(_make_v3_model(" at", [(" ", "a"), ("t", " a")], [("a", "t")]))

    def test_save_huggingface_rejects_leadspace_stage2_cross_space_stage1(self) -> None:
        for bad_stage1 in (
            [(" ", "a"), ("t", " a")],
            [(" ", "a"), ("a", " ")],
            [(" ", "a"), (" ", " ")],
        ):
            with self.subTest(bad_stage1=bad_stage1):
                model = _make_v3_model(" at", bad_stage1, [("a", "t")])
                model["pre_tokenizer"] = "leadspace"
                self.model_path.write_text(json.dumps(model), encoding="utf-8")
                with (
                    Tokenizer(self.model_path) as tok,
                    self.assertRaisesRegex(ValueError, "leadspace.*Hugging Face"),
                ):
                    tok.save_huggingface(Path(self._tmp.name) / "hf_leadspace_bad")

    def test_save_huggingface_leadspace_stage2_valid_matches_native(self) -> None:
        model = _make_v3_superbpe_model()
        model["pre_tokenizer"] = "leadspace"
        self.model_path.write_text(json.dumps(model), encoding="utf-8")
        with Tokenizer(self.model_path) as tok:
            self.assertIn(" ami ban", tok.tokenize("ami ban!"))
            self._assert_hf_parity(
                tok,
                ["ami ban!", "ami bangla!", "🚀 ami ban।", "  ami\tban\n", ""],
            )

    def test_save_huggingface_rejects_stage1_word_punct_merge(self) -> None:
        stage1 = [(" ", "a"), (" a", "m"), (" am", "i"), (" ", "b"), (" b", "a"), (" ba", "n")]
        self._assert_hf_refused(
            _make_v3_model(" amibn!", [*stage1, ("n", "!")], [(" ami", " ban"), (" ban", "!")])
        )

    def test_hf_stage1_spaced_punct_with_trailing_punct_stage2(self) -> None:
        stage1 = [(" ", "a"), (" a", "m"), (" am", "i"), (" ", "b"), (" b", "a"), (" ba", "n")]
        model = _make_v3_model(" amibn!", [*stage1, (" ", "!")], [(" ami", " ban"), (" ban", "!")])
        self.model_path.write_text(json.dumps(model), encoding="utf-8")
        with Tokenizer(self.model_path) as tok:
            self.assertIn(" !", tok.tokenize("ami !"))
            self.assertIn(" ban!", tok.tokenize("ban!"))
            self._assert_hf_parity(
                tok,
                ["ban!", "ami ban!", "ami ban !", "ami !", "! ami", "ami ban!!", "ami ! ban", "!!"],
            )


if __name__ == "__main__":
    unittest.main()
