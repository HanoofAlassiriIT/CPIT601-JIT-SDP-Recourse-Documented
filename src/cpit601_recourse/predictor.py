"""Frozen predictor asset loading and prediction utilities.

This module loads trained project bundles and makes predictions.
It does not train, fit, or tune the prediction model.
"""

# تحميل النماذج المدربة مسبقًا واستخدامها للتنبؤ دون إعادة التدريب.
# Load trained models and make predictions without training them again.

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib

from .artifacts import require_sha256
from .config import (
    PACKAGE_ROOT,
    EXPECTED_FINAL_CONFIG_SHA256,
)

# تحديد المشاريع التي يدعمها النظام.
# Define the projects supported by the system.

SUPPORTED_PROJECTS = (
    "OpenStack",
    "Qt",
)

# تحديد مسار الملف الذي يحتوي على معلومات الأصول الأصلية وبصماتها.
# Set the path to the file that stores the original asset details and hashes.

ASSET_MANIFEST_PATH = (
    PACKAGE_ROOT
    / "assets"
    / "asset_manifest.json"
)

# تخزين بصمة الملف المرجعي للتحقق من عدم تغيير معلومات الأصول الأصلية.
# Store the reference file hash to check that the original asset details have not changed.

EXPECTED_ASSET_MANIFEST_SHA256 = (
    "32ca9553cf552ec28f84b2ab44fdf951"
    "e211c5895c5e16c179eeaa677f00720b"
)

# تحديد اسم متغير البيئة الذي يشير إلى مجلد الأصول المعاد بناؤها محليًا.
# Define the environment variable that points to the locally rebuilt assets.

RUNTIME_ASSET_DIR_ENV = "CPIT601_RUNTIME_ASSET_DIR"

# تخزين بصمة نقطة الحفظ الأصلية للتحقق من المعلومات المرجعية للأصول.
# Store the original checkpoint hash to check the asset source information.

EXPECTED_SOURCE_CHECKPOINT_SHA256 = (
    "5e776484a3cac4e4267fea11b2dc0c1f"
    "d9d4f7a1f954feb1ebb1772e9cb4a250"
)

# تحديد العناصر التي يجب أن تحتوي عليها حزمة الأصول لكل مشروع.
# Define the items that each project asset bundle must contain.

EXPECTED_BUNDLE_KEYS = {
    "bundle_format_version",
    "project",
    "source_checkpoint_name",
    "source_checkpoint_sha256",
    "final_config_sha256",
    "predictor",
    "scaler",
    "X_clean",
    "nn_model",
}

# تحديد ما إذا كان النظام سيستخدم الأصول الأصلية أو الأصول المعاد بناؤها محليًا.
# Decide whether to use the original assets or the locally rebuilt assets.

def _resolve_asset_context() -> tuple[Path, Path, bool]:
    """Resolve frozen or locally reconstructed runtime assets."""

    # قراءة مسار مجلد الأصول المحلية من متغير البيئة.
    # Read the local asset directory from the environment variable.
    
    runtime_dir_value = os.environ.get(
        RUNTIME_ASSET_DIR_ENV
    )

    # استخدام الأصول المعاد بناؤها إذا تم تحديد مجلدها في متغير البيئة.
    # Use the rebuilt assets if their directory is set in the environment variable.
    
    if runtime_dir_value:
        runtime_dir = Path(
            runtime_dir_value
        ).expanduser().resolve()

        manifest_path = (
            runtime_dir
            / "reconstructed_asset_manifest.json"
        )

        # إيقاف التنفيذ إذا كان ملف معلومات الأصول المحلية غير موجود.
        # Stop if the local asset manifest file does not exist.
        
        if not manifest_path.exists():
            raise FileNotFoundError(
                "Runtime asset manifest not found: "
                f"{manifest_path}"
            )

        # إرجاع مسار ملف المعلومات ومجلد الأصول، مع تحديد أن الأصول معاد بناؤها.
        # Return the manifest path and asset directory, with frozen mode set to False.
        
        return manifest_path, runtime_dir, False

    # استخدام مسارات الأصول الأصلية إذا لم يتم تحديد مجلد الأصول المحلية.
    # Use the original asset paths if no local asset directory is set.
    
    return ASSET_MANIFEST_PATH, PACKAGE_ROOT, True

# تحميل ملف معلومات الأصول المستخدمة والتحقق من سلامته عند استخدام النسخة الأصلية.
# Load the active asset manifest and check its integrity when using the original version.

def load_asset_manifest() -> dict[str, Any]:
    """Verify and load the active asset manifest."""

    # تحديد مسار ملف معلومات الأصول ومعرفة ما إذا كانت الأصول أصلية أم معاد بناؤها.
    # Find the manifest path and check whether the assets are original or rebuilt.
    
    manifest_path, _, frozen_mode = _resolve_asset_context()

    # التحقق من بصمة ملف معلومات الأصول الأصلية قبل قراءته.
    # Check the original asset manifest hash before reading the file.
    
    if frozen_mode:
        require_sha256(
            manifest_path,
            EXPECTED_ASSET_MANIFEST_SHA256,
        )

    # قراءة محتويات ملف JSON باستخدام ترميز UTF-8.
    # Read the JSON file using UTF-8 encoding.
    
    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        manifest = json.load(stream)

    # التأكد من أن معلومات الأصول مخزنة في قاموس قبل استخدامها.
    # Check that the asset information is stored in a dictionary before using it.
    
    if not isinstance(manifest, dict):
        raise TypeError(
            "Asset manifest must be a JSON object."
        )

    return manifest

# التحقق من أن اسم المشروع هو OpenStack أو Qt.
# Check that the project name is OpenStack or Qt.

def validate_project(project: str) -> str:
    """Validate an exact supported project name."""

    # رفض اسم المشروع غير المدعوم وعرض أسماء المشاريع المتاحة.
    # Reject an unsupported project name and show the available project names.
    if project not in SUPPORTED_PROJECTS:
        raise ValueError(
            "Unsupported project. "
            f"Expected one of {SUPPORTED_PROJECTS}; "
            f"received {project!r}."
        )

    return project

# تحميل حزمة الأصول الخاصة بالمشروع بعد التحقق من بصمتها ومحتوياتها ومعلومات مصدرها.
# Load the project asset bundle after checking its hash, contents, and source information.

# COMMON - Step 02: تحميل الأصول اللازمة للتنبؤ وتقييم المعقولية التجريبية.
# COMMON - Step 02: Load the assets needed for prediction and empirical plausibility.
# Next research stage: src/cpit601_recourse/api.py -> run_recourse()

def load_project_bundle(
    project: str,
) -> dict[str, Any]:
    """Load a hash-verified frozen project bundle."""

    # التحقق من اسم المشروع وتحميل ملف معلومات الأصول.
    # Validate the project name and load the asset manifest.
    
    project = validate_project(project)

    manifest = load_asset_manifest()

    # استخراج معلومات حزم الأصول والتأكد من أنها مخزنة في قاموس.
    # Get the asset bundle information and check that it is stored in a dictionary.
    
    bundles = manifest.get("bundles")

    if not isinstance(bundles, dict):
        raise RuntimeError(
            "Invalid asset manifest: missing bundles mapping."
        )

    # التأكد من وجود معلومات حزمة الأصول الخاصة بالمشروع المطلوب.
    # Check that the manifest contains the asset information for the selected project.
    
    if project not in bundles:
        raise RuntimeError(
            f"Asset manifest has no entry for {project}."
        )

    # استخراج معلومات حزمة المشروع للحصول على مسار الملف والبصمة المتوقعة.
    # Get the project bundle information to find its file path and expected hash.
    
    bundle_info = bundles[project]

    relative_path = bundle_info["path"]
    expected_sha256 = bundle_info["sha256"]

    # تحديد مجلد الأصول المستخدم لبناء المسار الكامل لملف الحزمة.
    # Find the active asset directory to build the full bundle file path.
    
    _, asset_root, frozen_mode = _resolve_asset_context()

    bundle_path = (
        asset_root
        / Path(relative_path)
    )

    # التحقق من بصمة ملف الحزمة قبل تحميل محتوياته باستخدام Joblib.
    # Check the bundle file hash before loading its contents with Joblib.
    
    require_sha256(
        bundle_path,
        expected_sha256,
    )

    # تحميل حزمة الأصول التي تحتوي على النموذج المدرب والأدوات والبيانات المرجعية.
    # Load the asset bundle containing the trained model, tools, and reference data.
    
    bundle = joblib.load(
        bundle_path
    )

    # التأكد من أن حزمة الأصول مخزنة في قاموس.
    # Check that the asset bundle is stored in a dictionary.
    
    if not isinstance(bundle, dict):
        raise TypeError(
            f"{project} bundle must be a dictionary."
        )

    # التأكد من وجود جميع العناصر المطلوبة في الحزمة دون عناصر زائدة.
    # Check that the bundle contains all required items and no extra items.
    
    if set(bundle.keys()) != EXPECTED_BUNDLE_KEYS:
        raise RuntimeError(
            f"{project} bundle structure mismatch."
        )

    # التأكد من أن حزمة الأصول تخص المشروع المطلوب.
    # Check that the asset bundle belongs to the selected project.
    
    if bundle["project"] != project:
        raise RuntimeError(
            f"{project} bundle project metadata mismatch."
        )

    # التأكد من تطابق بصمة الإعدادات المسجلة داخل الحزمة مع البصمة المرجعية.
    # Check that the settings hash stored in the bundle matches the reference hash.
    
    if (
        bundle["final_config_sha256"]
        != EXPECTED_FINAL_CONFIG_SHA256
    ):
        raise RuntimeError(
            f"{project} FINAL_CONFIG provenance mismatch."
        )

    # تحديد بصمة نقطة الحفظ المتوقعة حسب مصدر الأصول المستخدمة.
    # Select the expected checkpoint hash based on the asset source.
    
    if frozen_mode:
        expected_core_sha = (
            manifest["source_checkpoint"]["sha256"]
        )
    else:
        expected_core_sha = (
            EXPECTED_SOURCE_CHECKPOINT_SHA256
        )

    # مقارنة بصمة نقطة الحفظ المسجلة داخل الحزمة بالبصمة المرجعية.
    # Compare the checkpoint hash stored in the bundle with the reference hash.
    
    if (
        bundle["source_checkpoint_sha256"]
        != expected_core_sha
    ):
        raise RuntimeError(
            f"{project} checkpoint provenance mismatch."
        )

    # إرجاع حزمة الأصول بعد نجاح جميع عمليات التحقق.
    # Return the asset bundle after all checks pass.
    
    return bundle

# استخدام النموذج المدرب مسبقًا للتنبؤ بالتصنيف CLEAN أو DEFECTIVE.
# Use the trained model to predict the CLEAN or DEFECTIVE class.

def predict_labels(
    project: str,
    X,
):
    """Predict frozen classifier labels after strict input validation."""

    from .data import validate_input_frame

    # التحقق من صحة البيانات وترتيب الخصائص قبل استخدامها في التنبؤ.
    # Check the input data and feature order before making predictions.
    
    validated_X = validate_input_frame(
        project,
        X,
    )

    # تحميل حزمة المشروع واستخراج نموذج التنبؤ المدرب مسبقًا.
    # Load the project bundle and get the trained prediction model.
    
    bundle = load_project_bundle(
        project
    )

    predictor = bundle["predictor"]

    # التنبؤ بالتصنيف لكل سجل باستخدام النموذج الثابت دون إعادة تدريبه.
    # Predict the class of each commit using the fixed model without training it again.
    
    predictions = predictor.predict(
        validated_X
    )

    return predictions



# حساب احتمالية تصنيف كل سجل ضمن فئة DEFECTIVE باستخدام النموذج الثابت.
# Calculate the probability of the DEFECTIVE class for each commit using the fixed model.

def predict_defect_probability(
    project: str,
    X,
):
    """Return frozen-model probability of the binary defect class."""

    from .config import load_final_config
    from .data import validate_input_frame

    # التحقق من صحة البيانات قبل حساب احتمالية العيوب.
    # Check the input data before calculating defect probabilities.
    
    validated_X = validate_input_frame(
        project,
        X,
    )

    # تحميل حزمة الأصول واستخراج النموذج المدرب دون تغييره.
    # Load the asset bundle and get the trained model without changing it.
    
    bundle = load_project_bundle(
        project
    )

    predictor = bundle["predictor"]

    # تحميل الإعدادات النهائية لتحديد التصنيف المطلوب CLEAN، وقيمته 0.
    # Load the final settings to find the desired CLEAN class, which is 0.
    
    config = load_final_config()

    desired_clean_class = (
        config["predictor"]
        ["desired_recourse_class"]
    )

    # استخراج تصنيفات النموذج بالترتيب الذي يستخدمه عند إرجاع الاحتمالات.
    # Get the model classes in the order used for probability outputs.
    
    classes = list(
        predictor.classes_
    )

    # التأكد من أن النموذج يحتوي على فئتين فقط.
    # Check that the model has only two classes.
    
    if len(classes) != 2:
        raise RuntimeError(
            "Expected a binary frozen predictor."
        )

    # التأكد من وجود التصنيف CLEAN ضمن تصنيفات النموذج.
    # Check that the CLEAN class exists in the model classes.
    
    if desired_clean_class not in classes:
        raise RuntimeError(
            "Frozen desired CLEAN class is absent "
            "from predictor classes."
        )

    # تحديد فئة العيوب باستبعاد التصنيف CLEAN من تصنيفات النموذج.
    # Find the defect class by removing the CLEAN class from the model classes.
    
    defect_classes = [
        label
        for label in classes
        if label != desired_clean_class
    ]

    # التأكد من وجود تصنيف واحد فقط يمثل فئة DEFECTIVE.
    # Check that there is only one class that represents DEFECTIVE.
    
    if len(defect_classes) != 1:
        raise RuntimeError(
            "Could not identify a unique defect class."
        )

    # تحديد تصنيف DEFECTIVE وموقعه في مصفوفة الاحتمالات.
    # Find the DEFECTIVE class and its position in the probability array.
    
    defect_class = defect_classes[0]

    defect_index = classes.index(
        defect_class
    )

    # حساب احتمالات التصنيفات واستخراج احتمالية فئة DEFECTIVE فقط لكل سجل.
    # Calculate the class probabilities and keep only the DEFECTIVE probability for each commit.
    
    probabilities = predictor.predict_proba(
        validated_X
    )[:, defect_index]

    # إرجاع احتمالية وجود عيوب متوقعة لكل سجل.
    # Return the predicted defect probability for each commit.
    
    return probabilities
