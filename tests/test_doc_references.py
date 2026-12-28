"""Every file and function the documents name must exist.

The last review found the README pointing at code that was not there. A document that names a
function is a promise about the repository, so the promise is checked instead of trusted.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", ROOT / "report" / "model_selection_report.md"]

CODE_REF = re.compile(r"`(src/[a-z_]+\.py)(?:::([A-Za-z_][A-Za-z0-9_]*))?`")
PATH_REF = re.compile(r"`((?:outputs|figures)/[A-Za-z0-9_.\-]+)`")


def doc_texts():
    return {path.name: path.read_text(encoding="utf-8") for path in DOCS if path.exists()}


@pytest.mark.parametrize("doc_name,text", list(doc_texts().items()))
def test_named_modules_and_functions_exist(doc_name, text):
    for module_path, function in CODE_REF.findall(text):
        path = ROOT / module_path
        assert path.exists(), f"{doc_name} names {module_path}, which does not exist"
        if function:
            module_name = module_path.replace("/", ".")[:-3]
            module = importlib.import_module(module_name)
            assert hasattr(module, function), (
                f"{doc_name} names {module_path}::{function}, which is not defined there"
            )


@pytest.mark.parametrize("doc_name,text", list(doc_texts().items()))
def test_named_outputs_and_figures_exist(doc_name, text):
    missing = [p for p in PATH_REF.findall(text) if not (ROOT / p).exists()]
    assert not missing, f"{doc_name} names files that do not exist: {missing}"
