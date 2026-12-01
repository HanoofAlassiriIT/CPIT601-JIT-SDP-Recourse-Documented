
"""Configuration loading utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# تحديد مسار مجلد بيانات وإعدادات الحزمة.
# Define the package data and configuration directory.

PACKAGE_ROOT = Path(__file__).resolve().parent / "_data"


# تحديد مسار ملف الإعدادات النهائية.
# Define the final configuration file path.

FINAL_CONFIG_PATH = PACKAGE_ROOT / "configs" / "final_config.json"


# تحديد مسار ملف إعدادات مرحلة التحقق.
# Define the validation configuration file path.

VALIDATION_CONFIG_PATH = PACKAGE_ROOT / "configs" / "validation_config.json"


# قراءة إعدادات JSON وتحويلها إلى قاموس.
# Read JSON settings and return them as a dictionary.

def load_json_config(path: str | Path) -> dict[str, Any]:

    path = Path(path)

    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)

    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}")

    return data


# تحميل الإعدادات العلمية المستخدمة في التجارب النهائية.
# Load the scientific settings used in the final experiments.

def load_final_config() -> dict[str, Any]:

    return load_json_config(FINAL_CONFIG_PATH)


# تحميل إعدادات مرحلة التحقق.
# Load the validation settings.

def load_validation_config() -> dict[str, Any]:

    return load_json_config(VALIDATION_CONFIG_PATH)
