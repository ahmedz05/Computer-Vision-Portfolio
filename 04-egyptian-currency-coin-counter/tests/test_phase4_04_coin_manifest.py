"""Smoke-test the Project 04 Phase 4 data adapter."""
import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("phase4_adapter_04",ROOT/"prepare_coin_manifest.py")
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

def test_adapter_rejects_empty_annotation_file(tmp_path):
    source=tmp_path/"annotations.csv"
    source.write_text("image_path,coin_id,denomination,value_egp,diameter_mm,pixels_per_mm,split\n",encoding="utf-8")
    with pytest.raises(ValueError,match="No coin"):
        MODULE.prepare(source,tmp_path,tmp_path/"prepared")
