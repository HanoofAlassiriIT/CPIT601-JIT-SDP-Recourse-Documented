
"""Trained model loading and prediction utilities.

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

from .config import PACKAGE_ROOT


# تحديد المشاريع التي يدعمها النظام.
# Define the projects supported by the system.

SUPPORTED_PROJECTS = (
    "OpenStack",
    "Qt",
)


# تحديد مسار الملف الذي يحتوي على معلومات الأصول ومسارات النماذج.
# Set the path to the file that stores asset information and model paths.

ASSET_MANIFEST_PATH = (
    PACKAGE_ROOT
    / "assets"
    / "asset_manifest.json"
)


# تحديد اسم متغير البيئة الذي يشير إلى مجلد الأصول المعاد بناؤها محليًا.
# Define the environment variable that points to the locally rebuilt assets.

RUNTIME_ASSET_DIR_ENV = "CPIT601_RUNTIME_ASSET_DIR"


# تحديد المكونات الأساسية المطلوبة لتحميل النموذج وحساب المعقولية التجريبية.
# Define the required prediction and empirical plausibility components.

EXPECTED_BUNDLE_KEYS = {
    "bundle_format_version",
    "project",
    "predictor",
    "scaler",
    "X_clean",
    "nn_model",
}


# تحديد موقع ملف معلومات الأصول ومجلد النموذج.
# Find the asset manifest and model directory.

def _resolve_asset_context() -> tuple[Path, Path]:

    # قراءة المسار الاختياري للأصول المحلية.
    # Read the optional local asset directory.

    runtime_dir_value = os.environ.get(
        RUNTIME_ASSET_DIR_ENV
    )

    if runtime_dir_value:

        runtime_dir = Path(
            runtime_dir_value
        ).expanduser().resolve()

        manifest_path = (
            runtime_dir
            / "reconstructed_asset_manifest.json"
        )

        # التأكد من وجود ملف معلومات الأصول المحلية.
        # Check that the local asset manifest exists.

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Asset manifest not found: {manifest_path}"
            )

        return manifest_path, runtime_dir

    # استخدام المسار الافتراضي عند عدم تحديد مجلد محلي.
    # Use the default path when no local directory is provided.

    return ASSET_MANIFEST_PATH, PACKAGE_ROOT


# قراءة ملف معلومات الأصول لتحديد مسارات النماذج.
# Read the asset manifest to find model paths.

def load_asset_manifest() -> dict[str, Any]:

    manifest_path, _ = _resolve_asset_context()

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        manifest = json.load(stream)

    # التأكد من أن معلومات الأصول مخزنة في قاموس.
    # Check that the asset information is stored in a dictionary.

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


# COMMON - Step 02: تحميل الأصول اللازمة للتنبؤ وتقييم المعقولية التجريبية.
# COMMON - Step 02: Load the assets needed for prediction and empirical plausibility.
# Next research stage: src/cpit601_recourse/api.py -> run_recourse()

def load_project_bundle(
    project: str,
) -> dict[str, Any]:

    """Load the trained model and reference assets for a project."""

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

    # استخراج معلومات حزمة المشروع للحصول على مسار الملف.
    # Get the project bundle information to find its file path.

    bundle_info = bundles[project]

    relative_path = bundle_info["path"]

    # تحديد مجلد الأصول المستخدم لبناء المسار الكامل لملف الحزمة.
    # Find the active asset directory to build the full bundle file path.

    _, asset_root = _resolve_asset_context()

    bundle_path = (
        asset_root
        / Path(relative_path)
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

    # التأكد من وجود جميع المكونات الأساسية المطلوبة في الحزمة.
    # Check that the bundle contains all required components.

    if not EXPECTED_BUNDLE_KEYS.issubset(
        bundle.keys()
    ):
        raise RuntimeError(
            f"{project} bundle is missing required components."
        )

    # التأكد من أن حزمة الأصول تخص المشروع المطلوب.
    # Check that the asset bundle belongs to the selected project.

    if bundle["project"] != project:
        raise RuntimeError(
            f"{project} bundle project metadata mismatch."
        )

    # إرجاع حزمة الأصول لاستخدامها في التنبؤ وحساب المعقولية التجريبية.
    # Return the asset bundle for prediction and empirical plausibility.

    return bundle


# استخدام النموذج المدرب مسبقًا للتنبؤ بالتصنيف CLEAN أو DEFECTIVE.
# Use the trained model to predict the CLEAN or DEFECTIVE class.

def predict_labels(
    project: str,
    X,
):

    """Predict classifier labels after input validation."""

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

    # التنبؤ بالتصنيف لكل سجل باستخدام النموذج المدرب دون إعادة تدريبه.
    # Predict the class of each commit using the trained model without training it again.

    predictions = predictor.predict(
        validated_X
    )

    return predictions


# حساب احتمالية تصنيف كل سجل ضمن فئة DEFECTIVE باستخدام النموذج المدرب.
# Calculate the probability of the DEFECTIVE class using the trained model.

def predict_defect_probability(
    project: str,
    X,
):

    """Return the predicted probability of the defect class."""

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
            "Expected a binary predictor."
        )

    # التأكد من وجود التصنيف CLEAN ضمن تصنيفات النموذج.
    # Check that the CLEAN class exists in the model classes.

    if desired_clean_class not in classes:
        raise RuntimeError(
            "The desired CLEAN class is absent "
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
    # Calculate class probabilities and keep only the DEFECTIVE probability for each commit.

    probabilities = predictor.predict_proba(
        validated_X
    )[:, defect_index]

    # إرجاع احتمالية وجود عيوب متوقعة لكل سجل.
    # Return the predicted defect probability for each commit.

    return probabilities
