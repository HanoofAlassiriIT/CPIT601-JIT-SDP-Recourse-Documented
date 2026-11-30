"""Integrity tests for frozen configuration and packaged assets."""

from pathlib import Path

import json

from cpit601_recourse.artifacts import (
    sha256_file,
)

from cpit601_recourse.config import (
    verify_final_config,
    verify_validation_config,
)

from cpit601_recourse.predictor import (
    load_project_bundle,
)

# تخزين بصمة SHA-256 المرجعية لملف الإعدادات النهائية المجمد.
# Store the expected SHA-256 hash of the frozen final configuration.

EXPECTED_FINAL_CONFIG_SHA256 = (
    "f1a96ed265f52b247b4ae33812f501a3b"
    "e9007b9a1b2cc751dba75081d74368f"
)

# تخزين البصمات المرجعية للأصول المحفوظة لمشروعي OpenStack وQt.
# Store the expected hashes of the saved OpenStack and Qt bundles.

EXPECTED_BUNDLE_SHA256 = {
    "OpenStack":
        "7469c712b9107cb7def93898674cb39e4"
        "afc55e2f0abf7cac602f717ba73c997",

    "Qt":
        "39fcdd305d65e9b8c5a1575363e5d056"
        "a4fbd32af8ce2eb3e8a4b6161a58ef0a",
}

# تحديد المسار الجذري للمستودع اعتمادًا على موقع ملف الاختبار.
# Find the repository root from the location of this test file.

def _package_root():
    return Path(
        __file__
    ).resolve().parents[
        1
    ]

# قراءة ملف معلومات الأصول وتحويل محتواه من JSON إلى قاموس.
# Read the asset manifest and convert its JSON content into a dictionary.

def _load_asset_manifest():
    path = (
        _package_root()
        / "assets/asset_manifest.json"
    )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

# التحقق من سلامة ملفات الإعدادات النهائية وإعدادات التحقق المجمدة.
# Verify the integrity of the frozen final and validation configurations.

def test_frozen_config_integrity():
    assert verify_final_config() is True

    assert verify_validation_config() is True

# التحقق من أن ملف معلومات الأصول يحافظ على الحالة العلمية المجمدة المسجلة.
# Check that the asset manifest records the frozen scientific state.

def test_asset_manifest_preserves_frozen_scientific_state():
    manifest = _load_asset_manifest()

    # مطابقة بصمة الإعدادات النهائية مع البصمة المرجعية والتأكد من تسجيل عدم إعادة التدريب.
    # Match the final configuration hash and check that no training or refit is recorded.
    
    assert manifest[
        "final_config"
    ][
        "sha256"
    ] == EXPECTED_FINAL_CONFIG_SHA256

    assert manifest[
        "training_or_refit_performed"
    ] is False

# التحقق من تطابق بصمات الأصول الفعلية مع القيم المرجعية وملف معلومات الأصول.
# Check that actual bundle hashes match the expected values and the asset manifest.

def test_packaged_bundle_hashes_match_manifest_and_frozen_values():
    manifest = _load_asset_manifest()

    package_root = _package_root()

    # فحص معلومات الأصل المحفوظ لكل مشروع ومطابقة بصمته المسجلة.
    # Check the saved bundle metadata and recorded hash for each project.
    
    for project, expected_sha256 in EXPECTED_BUNDLE_SHA256.items():
        metadata = manifest[
            "bundles"
        ][
            project
        ]

        assert metadata[
            "sha256"
        ] == expected_sha256

        # تحديد مسار الأصل والتحقق من وجوده وحساب بصمته الفعلية.
        # Find the bundle path, check that it exists, and calculate its actual hash.
        
        bundle_path = (
            package_root
            / metadata[
                "path"
            ]
        )

        assert bundle_path.exists()

        assert sha256_file(
            bundle_path
        ) == expected_sha256

# التحقق من ارتباط الأصول المحملة بالإعدادات النهائية المجمدة.
# Check that the loaded bundles reference the frozen final configuration.

def test_loaded_bundles_reference_frozen_config():

    # تحميل الأصول الخاصة بكل مشروع والتحقق من اسم المشروع وبصمة الإعدادات.
    # Load each project bundle and check its project name and configuration hash.
    
    for project in [
        "OpenStack",
        "Qt",
    ]:
        bundle = load_project_bundle(
            project
        )

        assert bundle[
            "project"
        ] == project

        assert bundle[
            "final_config_sha256"
        ] == EXPECTED_FINAL_CONFIG_SHA256

        # التأكد من وجود المكونات الأساسية المطلوبة للتنبؤ وحساب المعقولية التجريبية.
        # Check that the required prediction and plausibility components exist.
        
        for required_key in [
            "predictor",
            "scaler",
            "X_clean",
            "nn_model",
        ]:
            assert required_key in bundle
