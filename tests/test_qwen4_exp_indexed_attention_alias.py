"""Accept transformers' indexed_attention spelling for Qwen4-Exp QSA layers."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PY = (
    ROOT
    / "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py"
)
TINY_CONFIG_URL = (
    "https://huggingface.co/ybelkada/tiny-Qwen4ExpForConditionalGeneration/"
    "resolve/1603adef51ec43a4e5daea39cfe581db46a1feae/config.json"
)


def _normalize_layer_types(layer_types: list[str]) -> list[str]:
    """Mirror TextConfig.__post_init__ QSA alias normalization."""
    return [
        (
            "qwen_sparse_attention"
            if kind in {"full_attention", "indexed_attention"}
            else kind
        )
        for kind in layer_types
    ]


class Qwen4ExpIndexedAttentionAliasTests(unittest.TestCase):
    def test_text_config_source_aliases_indexed_attention(self):
        tree = ast.parse(CONFIG_PY.read_text(encoding="utf-8"))
        text_config = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "TextConfig"
        )
        post_init = next(
            node
            for node in text_config.body
            if isinstance(node, ast.FunctionDef) and node.name == "__post_init__"
        )
        aliases: set[str] = set()
        for node in ast.walk(post_init):
            if isinstance(node, ast.Set):
                values = []
                for elt in node.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        values.append(elt.value)
                if "indexed_attention" in values and "full_attention" in values:
                    aliases = set(values)
        self.assertEqual(
            aliases,
            {"full_attention", "indexed_attention"},
            "TextConfig.__post_init__ must alias both QSA spellings",
        )

    def test_tiny_checkpoint_config_normalizes(self):
        with urlopen(TINY_CONFIG_URL, timeout=60) as response:
            cfg = json.load(response)
        layer_types = cfg["text_config"]["layer_types"]
        self.assertIn("indexed_attention", layer_types)
        normalized = _normalize_layer_types(layer_types)
        unsupported = set(normalized) - {
            "linear_attention",
            "qwen_sparse_attention",
        }
        self.assertEqual(unsupported, set())
        self.assertNotIn("indexed_attention", normalized)
        self.assertIn("qwen_sparse_attention", normalized)

    def test_full_attention_spelling_still_normalizes(self):
        normalized = _normalize_layer_types(
            ["linear_attention", "full_attention", "linear_attention"]
        )
        self.assertEqual(
            normalized,
            [
                "linear_attention",
                "qwen_sparse_attention",
                "linear_attention",
            ],
        )


if __name__ == "__main__":
    unittest.main()
