"""Frozen configuration loading and integrity utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .artifacts import (
    require_sha256,
    verify_sha256,
)

# تحديد مسار مجلد البيانات والإعدادات داخل الحزمة البرمجية.
# Find the data and settings folder inside the Python package.

PACKAGE_ROOT = Path(__file__).resolve().parent / "_data"

# تحديد مسار ملف الإعدادات النهائية المعتمدة للتجارب.
# Set the path to the final settings used in the experiments.

FINAL_CONFIG_PATH = (
    PACKAGE_ROOT
    / "configs"
    / "final_config.json"
)

# تحديد مسار ملف الإعدادات المستخدمة في مرحلة Validation.
# Set the path to the settings used during the validation stage.

VALIDATION_CONFIG_PATH = (
    PACKAGE_ROOT
    / "configs"
    / "validation_config.json"
)

# تخزين بصمة SHA-256 للإعدادات النهائية للتحقق من عدم تغيير محتوى الملف.
# Store the SHA-256 hash of the final settings to check that the file has not changed.

EXPECTED_FINAL_CONFIG_SHA256 = (
    "f1a96ed265f52b247b4ae33812f501a3"
    "be9007b9a1b2cc751dba75081d74368f"
)

# تخزين بصمة SHA-256 لإعدادات Validation للتحقق من عدم تغيير محتوى الملف.
# Store the SHA-256 hash of the validation settings to check that the file has not changed.

EXPECTED_VALIDATION_CONFIG_SHA256 = (
    "3e263487177a45ec54b103635eeeb4ad"
    "39f534ff3a9199b2e8f1e6b4db3deaab"
)

# قراءة ملف إعدادات JSON وإرجاع محتواه دون تعديل الملف الأصلي.
# Read a JSON settings file and return its content without changing the original file.

def load_json_config(
    path: str | Path,
) -> dict[str, Any]:
    """Load a JSON config without modifying the source file."""

    # تحويل المسار إلى كائن Path لتسهيل التعامل مع الملف.
    # Convert the input path into a Path object to work with the file.
    
    path = Path(path)

    # فتح الملف للقراءة باستخدام UTF-8 وتحويل محتوى JSON إلى بيانات Python.
    # Open the file using UTF-8 and convert its JSON content into Python data.
    
    with path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        data = json.load(stream)

    # التأكد من أن الإعدادات مخزنة في قاموس، وإظهار خطأ إذا كان النوع مختلفًا.
    # Check that the settings are stored in a dictionary and raise an error if they are not.
    
    if not isinstance(data, dict):
        raise TypeError(
            f"Expected JSON object in {path}"
        )

    # إرجاع قاموس الإعدادات بعد التحقق من نوعه.
    # Return the settings dictionary after checking its type.
    
    return data

# التحقق من أن ملف الإعدادات النهائية يطابق بصمة SHA-256 المرجعية.
# Check that the final settings file matches the reference SHA-256 hash.

def verify_final_config() -> bool:
    """Verify packaged FINAL_CONFIG identity."""

    # إرجاع True عند تطابق البصمتين وFalse عند اختلافهما.
    # Return True if the two hashes match and False if they are different.
    
    return verify_sha256(
        FINAL_CONFIG_PATH,
        EXPECTED_FINAL_CONFIG_SHA256,
    )

# التحقق من أن ملف إعدادات Validation يطابق بصمة SHA-256 المرجعية.
# Check that the validation settings file matches the reference SHA-256 hash.

def verify_validation_config() -> bool:
    """Verify packaged Validation config identity."""

    # مقارنة بصمة ملف إعدادات Validation بالبصمة المحفوظة.
    # Compare the validation settings file hash with the saved reference hash.
    
    return verify_sha256(
        VALIDATION_CONFIG_PATH,
        EXPECTED_VALIDATION_CONFIG_SHA256,
    )

# التحقق من سلامة ملف الإعدادات النهائية قبل تحميله واستخدامه في النظام.
# Check the integrity of the final settings file before loading and using it.

def load_final_config() -> dict[str, Any]:
    """Verify and load the frozen FINAL_CONFIG."""

    # مقارنة بصمة الملف بالبصمة المرجعية وإيقاف التنفيذ إذا كانت مختلفة.
    # Compare the file hash with the reference hash and stop if they are different.
    
    require_sha256(
        FINAL_CONFIG_PATH,
        EXPECTED_FINAL_CONFIG_SHA256,
    )

    # تحميل الإعدادات النهائية بعد نجاح التحقق من سلامة الملف.
    # Load the final settings after the file passes the integrity check.
    
    return load_json_config(
        FINAL_CONFIG_PATH
    )

# التحقق من سلامة إعدادات Validation قبل تحميلها.
# Check the integrity of the validation settings before loading them.

def load_validation_config() -> dict[str, Any]:
    """Verify and load the frozen Validation config."""

    # إيقاف التنفيذ إذا لم يطابق ملف إعدادات Validation البصمة المرجعية.
    # Stop if the validation settings file does not match the reference hash.
    
    require_sha256(
        VALIDATION_CONFIG_PATH,
        EXPECTED_VALIDATION_CONFIG_SHA256,
    )

    # إرجاع إعدادات Validation بعد نجاح التحقق من سلامة الملف.
    # Return the validation settings after the file passes the integrity check.
    
    return load_json_config(
        VALIDATION_CONFIG_PATH
    )
