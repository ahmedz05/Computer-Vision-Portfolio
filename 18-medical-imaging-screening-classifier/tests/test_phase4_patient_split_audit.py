"""Smoke tests for the patient-level split audit."""
import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("phase4_patient_split_audit",ROOT/"audit_patient_splits.py")
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

def test_patient_leakage_is_detected(tmp_path):
    manifest=tmp_path/"manifest.csv"
    manifest.write_text("image_path,patient_id,split\\na.png,p1,train\\nb.png,p1,test\\n",encoding="utf-8")
    result=MODULE.audit(manifest)
    assert result["leakage_free"] is False
    assert result["leaked_patient_ids"]==["p1"]

def test_patient_disjoint_splits_pass(tmp_path):
    manifest=tmp_path/"manifest.csv"
    manifest.write_text("image_path,patient_id,split\\na.png,p1,train\\nb.png,p2,test\\n",encoding="utf-8")
    assert MODULE.audit(manifest)["leakage_free"] is True
