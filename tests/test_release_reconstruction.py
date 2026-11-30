
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

# تحديد ما إذا كان اختبار إعادة بناء الأصول عبر الشبكة مفعلاً باستخدام متغير البيئة.
# Check if the network-based asset reconstruction test is enabled.

RUN_NETWORK_TESTS = (
    os.environ.get(
        "CPIT601_RUN_NETWORK_TESTS"
    )
    == "1"
)

# اختبار إعادة بناء الأصول من مصدر البيانات المثبت وتحميلها محليًا.
# تخطي الاختبار ما لم يتم تفعيل اختبارات الشبكة صراحة.
# Test asset reconstruction from the pinned data source and load the rebuilt assets.
# Skip the test unless network tests are explicitly enabled.

@pytest.mark.skipif(
    not RUN_NETWORK_TESTS,
    reason=(
        "Set CPIT601_RUN_NETWORK_TESTS=1 "
        "to run the pinned-source reconstruction test."
    ),
)
def test_pinned_source_reconstruction_and_runtime_loader(
    tmp_path,
    monkeypatch,
):

    # تحديد المسار الجذري للمستودع ومسار برنامج إعادة بناء الأصول.
    # Find the repository root and the asset reconstruction script.
    
    project_root = Path(
        __file__
    ).resolve().parents[1]

    script_path = (
        project_root
        / "scripts"
        / "prepare_assets.py"
    )

    # تحديد مجلد مؤقت لحفظ الأصول التي سيعاد بناؤها دون استبدال الأصول الأصلية.
    # Select a temporary folder for rebuilt assets without replacing the original assets.
    
    runtime_dir = (
        tmp_path
        / "runtime_assets"
    )

    # تشغيل برنامج إعادة بناء الأصول في عملية مستقلة باستخدام مفسر Python الحالي.
    # حفظ مخرجات العملية ورسائل الأخطاء للتحقق من نتيجة التنفيذ.
    # Run the asset reconstruction script in a separate process using the current Python interpreter.
    # Capture its output and error messages to check the execution result.
    
    result = subprocess.run(
        [
            sys.executable,
            str(
                script_path
            ),
            "--output-dir",
            str(
                runtime_dir
            ),
        ],
        cwd=str(
            project_root
        ),
        capture_output=True,
        text=True,
    )

    # التأكد من نجاح تنفيذ برنامج إعادة البناء وعرض تفاصيل الأخطاء إذا فشل.
    # Check that the reconstruction script succeeds and show error details if it fails.
    
    assert result.returncode == 0, (
        result.stdout
        + "\n"
        + result.stderr
    )

    # تحديد ملف معلومات الأصول المعاد بناؤها والتحقق من وجوده وقراءة محتواه.
    # Find the reconstructed asset manifest, check that it exists, and read its content.
    
    manifest_path = (
        runtime_dir
        / "reconstructed_asset_manifest.json"
    )

    assert manifest_path.exists()

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    # التأكد من تسجيل أن الأصول أعيد بناؤها محليًا وأن التكافؤ العلمي مطلوب.
    # لا يشترط التطابق الثنائي الكامل مع ملفات الأصول الأصلية.
    # Check that the manifest records local reconstruction and required scientific parity.
    # Byte-for-byte equality with the original assets is not required.
    
    assert (
        manifest[
            "asset_type"
        ]
        == "locally_reconstructed"
    )

    assert (
        manifest[
            "scientific_parity_required"
        ]
        is True
    )

    assert (
        manifest[
            "byte_identical_to_original_required"
        ]
        is False
    )

    # توجيه النظام مؤقتًا إلى مجلد الأصول المعاد بناؤها لاختبار تحميلها.
    # Temporarily point the system to the rebuilt assets folder to test loading.
    
    monkeypatch.setenv(
        "CPIT601_RUNTIME_ASSET_DIR",
        str(
            runtime_dir
        ),
    )

    # استيراد دالة تحميل أصول المشروع لاختبار الأصول المعاد بناؤها.
    # Import the project bundle loader to test the rebuilt assets.
    
    from cpit601_recourse.predictor import (
        load_project_bundle,
    )

    # تحديد الأعداد المرجعية المتوقعة للسجلات النظيفة في بيانات التطوير لكل مشروع.
    # Define the expected numbers of clean development rows for each project.
    
    expected_clean_rows = {
        "OpenStack": 6757,
        "Qt": 14124,
    }

    # تحميل الأصول المعاد بناؤها لكل مشروع والتحقق من هوية المشروع.
    # Load the rebuilt assets for each project and check the project identity.
    
    for project in [
        "OpenStack",
        "Qt",
    ]:
        bundle = load_project_bundle(
            project
        )

        assert (
            bundle[
                "project"
            ]
            == project
        )

        # التأكد من تطابق عدد السجلات النظيفة المرجعية مع العدد المتوقع للمشروع.
        # Check that the number of clean reference rows matches the expected project count.
        
        assert len(
            bundle[
                "X_clean"
            ]
        ) == expected_clean_rows[
            project
        ]

        # التأكد من أن نموذج Random Forest المعاد بناؤه يحتوي على 100 شجرة.
        # Check that the rebuilt Random Forest model contains 100 trees.
        
        assert len(
            bundle[
                "predictor"
            ].estimators_
        ) == 100

        # التحقق من البصمات المرجعية المسجلة للإعدادات النهائية ونقطة حفظ التجربة الأصلية.
        # Check the recorded hashes of the final configuration and original experiment checkpoint.
        
        assert (
            bundle[
                "final_config_sha256"
            ]
            == (
                "f1a96ed265f52b247b4ae33812f501a3"
                "be9007b9a1b2cc751dba75081d74368f"
            )
        )

        assert (
            bundle[
                "source_checkpoint_sha256"
            ]
            == (
                "5e776484a3cac4e4267fea11b2dc0c1f"
                "d9d4f7a1f954feb1ebb1772e9cb4a250"
            )
        )
