"""Frozen empirical plausibility and distance calculations.

This module loads the saved plausibility tools and settings.
It scales data, calculates neighbor distances, checks empirical
plausibility, and calculates robust L1 distances.
It does not fit new models or calculate a new threshold.
"""

# استخدام أدوات المعقولية المحفوظة لحساب المسافات وتقييم الاقتراحات دون إعادة تجهيزها.
# Use saved plausibility tools to calculate distances and check candidates without fitting them again.

from __future__ import annotations

from typing import Any

from .config import load_final_config
from .data import get_feature_order
from .predictor import (
    load_project_bundle,
    validate_project,
)

# تحميل أدوات المعقولية التجريبية وإعداداتها المعتمدة للمشروع والتحقق من توافقها.
# Load the saved plausibility tools and settings for the project and check that they match.

def load_plausibility_context(
    project: str,
) -> dict[str, Any]:
    """Load and verify the frozen plausibility context."""

    # التحقق من اسم المشروع ثم تحميل حزمة الأصول والإعدادات النهائية.
    # Check the project name, then load its asset bundle and final settings.
    
    project = validate_project(project)

    bundle = load_project_bundle(
        project
    )

    config = load_final_config()

    # استخراج إعدادات المعقولية والتأكد من أنها مخزنة في قاموس.
    # Get the plausibility settings and check that they are stored in a dictionary.
    
    plausibility_config = config.get(
        "plausibility"
    )

    if not isinstance(
        plausibility_config,
        dict,
    ):
        raise RuntimeError(
            "FINAL_CONFIG plausibility section is invalid."
        )

    # استخراج عتبات المعقولية والتأكد من وجود عتبة محفوظة للمشروع المطلوب.
    # Get the plausibility thresholds and check that the selected project has a saved threshold.
    
    thresholds = plausibility_config.get(
        "threshold"
    )

    if not isinstance(
        thresholds,
        dict,
    ):
        raise RuntimeError(
            "FINAL_CONFIG plausibility thresholds are invalid."
        )

    if project not in thresholds:
        raise RuntimeError(
            f"No frozen plausibility threshold for {project}."
        )

    # تحميل عدد الجيران المعتمد k = 5 وعتبة المعقولية الخاصة بالمشروع.
    # Load the fixed number of neighbors k = 5 and the project threshold.
    
    k = plausibility_config.get("k")
    threshold = thresholds[project]

    # تحميل ترتيب الخصائص المعتمد في نموذج التنبؤ للمشروع.
    # Load the fixed feature order used by the prediction model.
    
    feature_order = get_feature_order(
        project
    )

    # استخراج RobustScaler والسجلات النظيفة الحقيقية ونموذج أقرب الجيران من الحزمة المحفوظة.
    # Get the saved RobustScaler, real clean commits, and nearest neighbor model.
    
    scaler = bundle["scaler"]
    X_clean = bundle["X_clean"]
    nn_model = bundle["nn_model"]

    # --------------------------------------------------------
    # التحقق من توافق البيانات والأدوات المحفوظة مع الإعدادات النهائية دون إعادة تدريبها.
    # Check that the saved data and tools match the final settings without fitting them again.
    # --------------------------------------------------------

    # التأكد من تطابق أسماء خصائص البيانات النظيفة وترتيبها مع الخصائص المعتمدة.
    # Check that the clean data has the correct feature names and order.
    
    if list(X_clean.columns) != feature_order:
        raise RuntimeError(
            f"{project} clean-reference schema mismatch."
        )

    # التأكد من أن RobustScaler ونموذج الجيران يستخدمان عدد الخصائص الصحيح.
    # Check that the scaler and neighbor model use the correct number of features. 
    
    if scaler.n_features_in_ != len(feature_order):
        raise RuntimeError(
            f"{project} scaler feature-count mismatch."
        )

    if nn_model.n_features_in_ != len(feature_order):
        raise RuntimeError(
            f"{project} neighbor-model feature-count mismatch."
        )

    # التأكد من أن نموذج الجيران يستخدم 5 جيران وطريقة المسافة المعتمدة Euclidean.
    # Check that the neighbor model uses 5 neighbors and Euclidean distance.
    
    if nn_model.n_neighbors != k:
        raise RuntimeError(
            f"{project} frozen k mismatch."
        )

    if str(nn_model.metric).lower() != str(
        plausibility_config["distance"]
    ).lower():
        raise RuntimeError(
            f"{project} distance-metric mismatch."
        )

    # إرجاع أدوات المعقولية والإعدادات بعد نجاح جميع عمليات التحقق.
    # Return the plausibility tools and settings after all checks pass.
    
    return {
        "project": project,
        "feature_order": list(feature_order),
        "k": k,
        "threshold": float(threshold),
        "scaler": scaler,
        "X_clean": X_clean,
        "nn_model": nn_model,
    }


# تحويل مقاييس الخصائص باستخدام RobustScaler المحفوظ دون إعادة تدريبه.
# Scale the features using the saved RobustScaler without fitting it again.

def transform_for_plausibility(
    project: str,
    X,
):
    """Transform validated inputs with the frozen clean-Development scaler."""

    import numpy as np

    from .data import validate_input_frame

    # التحقق من صحة البيانات وأسماء الخصائص وترتيبها قبل تحويلها.
    # Check the input data, feature names, and feature order before scaling.
    
    validated_X = validate_input_frame(
        project,
        X,
    )

    # تحميل أدوات المعقولية المحفوظة للمشروع المحدد.
    # Load the saved plausibility tools for the selected project.
    
    context = load_plausibility_context(
        project
    )

    # تحويل الخصائص باستخدام الوسيط والمدى الربيعي المحسوبين سابقًا من البيانات النظيفة.
    # لا يتم حساب قيم جديدة من البيانات المدخلة.
    # Scale the features using the saved median and IQR from the clean data.
    # Do not calculate new values from the input data.
    
    transformed = context["scaler"].transform(
        validated_X
    )

    # تحويل البيانات الناتجة إلى مصفوفة NumPy بقيم عددية عشرية.
    # Convert the scaled data into a NumPy array of float values.
    
    transformed = np.asarray(
        transformed,
        dtype=float,
    )

    # تحديد الأبعاد المتوقعة والتأكد من عدم تغير عدد السجلات أو الخصائص بعد التحويل.
    # Set the expected shape and check that scaling does not change the number of rows or features.
    
    expected_shape = (
        len(validated_X),
        len(context["feature_order"]),
    )

    if transformed.shape != expected_shape:
        raise RuntimeError(
            "Frozen scaler returned an unexpected shape."
        )

    # رفض البيانات الناتجة إذا احتوت على قيم مفقودة أو غير منتهية.
    # Reject the scaled data if it contains NaN or infinite values.
    
    if not np.isfinite(transformed).all():
        raise RuntimeError(
            "Frozen scaler returned non-finite values."
        )

    # إرجاع الخصائص المحولة بعد نجاح عمليات التحقق.
    # Return the scaled features after all checks pass.
    
    return transformed


# حساب متوسط المسافات الإقليدية بين كل سجل وأقرب 5 سجلات نظيفة حقيقية.
# Calculate the mean Euclidean distance from each input commit to its 5 nearest real clean commits.

def mean_knn_distance(
    project: str,
    X,
):
    """Return mean distance to frozen k nearest clean Development commits."""

    import numpy as np

    # تحويل مقاييس الخصائص قبل حساب المسافات لضمان استخدام المقاييس المرجعية نفسها.
    # Scale the features before calculating distances to use the same reference scale.
    
    transformed = transform_for_plausibility(
        project,
        X,
    )

    # تحميل نموذج الجيران المحفوظ وعدد الجيران المعتمد k = 5.
    # Load the saved neighbor model and the fixed number of neighbors k = 5.
    
    context = load_plausibility_context(
        project
    )

    k = context["k"]

    # البحث عن أقرب 5 سجلات نظيفة لكل سجل مدخل باستخدام جميع الخصائص التنبؤية المحولة.
    # الاحتفاظ بالمسافات فقط دون فهارس الجيران.
    # Find the 5 nearest clean commits using all scaled prediction features.
    # Keep only the distances, not the neighbor indices.
    
    distances, _ = context["nn_model"].kneighbors(
        transformed,
        n_neighbors=k,
        return_distance=True,
    )

    # تحويل المسافات الناتجة إلى مصفوفة عددية عشرية.
    # Convert the returned distances into an array of float values.
    
    distances = np.asarray(
        distances,
        dtype=float,
    )

    # التأكد من وجود 5 مسافات لكل سجل مدخل.
    # Check that there are 5 distances for each input commit.
    
    if distances.shape != (
        len(X),
        k,
    ):
        raise RuntimeError(
            "Frozen neighbor query returned an unexpected shape."
        )

    # التأكد من أن جميع المسافات منتهية وغير سالبة.
    # Check that all distances are finite and non-negative.
    
    if not np.isfinite(distances).all():
        raise RuntimeError(
            "Frozen neighbor query returned non-finite distances."
        )

    if (distances < 0).any():
        raise RuntimeError(
            "Frozen neighbor query returned negative distances."
        )

    # حساب متوسط المسافات الخمس لكل سجل على حدة.
    # Calculate the mean of the 5 neighbor distances for each commit.
    
    mean_distance = distances.mean(
        axis=1
    )

    return mean_distance


# حساب نسبة المعقولية بقسمة متوسط مسافات الجيران على عتبة المشروع المحفوظة.
# Calculate the plausibility ratio by dividing the mean neighbor distance by the saved project threshold.

def plausibility_ratio(
    project: str,
    X,
):
    """Return frozen empirical plausibility ratio d_k(x) / tau."""

    import numpy as np

    # حساب متوسط المسافات إلى أقرب 5 سجلات نظيفة لكل سجل مدخل.
    # Calculate the mean distance to the 5 nearest clean commits for each input commit.
    
    mean_distance = mean_knn_distance(
        project,
        X,
    )

    # تحميل عتبة المعقولية tau المعتمدة للمشروع دون إعادة حسابها.
    # Load the saved plausibility threshold tau without calculating it again.
    
    context = load_plausibility_context(
        project
    )

    threshold = float(
        context["threshold"]
    )

    # التأكد من أن العتبة قيمة منتهية وأكبر من صفر قبل استخدامها في القسمة.
    # Check that the threshold is finite and greater than zero before division.
    
    if (
        not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise RuntimeError(
            "Frozen plausibility threshold must be finite and positive."
        )

    # حساب نسبة المعقولية PR لكل سجل باستخدام المعادلة PR = mean_distance / tau.
    # Calculate the plausibility ratio for each commit using PR = mean_distance / tau.
    
    ratio = (
        np.asarray(
            mean_distance,
            dtype=float,
        )
        / threshold
    )

    # التأكد من أن نسب المعقولية الناتجة منتهية وغير سالبة.
    # Check that the calculated plausibility ratios are finite and non-negative.
    
    if not np.isfinite(ratio).all():
        raise RuntimeError(
            "Plausibility ratio contains non-finite values."
        )

    if (ratio < 0).any():
        raise RuntimeError(
            "Plausibility ratio contains negative values."
        )

    return ratio


# تحديد ما إذا كانت نسبة المعقولية أقل من أو تساوي حد القبول.
# Check whether the plausibility ratio is less than or equal to the acceptance cutoff.

def _ratio_is_accepted(
    ratio,
    cutoff: float,
):
    """Apply the frozen inclusive plausibility cutoff."""

    import numpy as np

    # تحويل نسب المعقولية إلى مصفوفة عددية لتطبيق شرط القبول على جميع السجلات.
    # Convert the plausibility ratios into a numeric array to check all commits.
    
    ratio = np.asarray(
        ratio,
        dtype=float,
    )

    # التأكد من أن نسب المعقولية وحد القبول قيم عددية منتهية.
    # Check that the plausibility ratios and the acceptance cutoff are finite.
    
    if not np.isfinite(ratio).all():
        raise ValueError(
            "Plausibility ratio must contain only finite values."
        )

    if not np.isfinite(cutoff):
        raise RuntimeError(
            "Frozen plausibility cutoff must be finite."
        )

    # قبول السجل إذا كانت نسبة المعقولية أقل من أو تساوي الحد المحدد.
    # Accept the commit if its plausibility ratio is less than or equal to the cutoff.
    
    return ratio <= cutoff

# تحديد المعقولية التجريبية لكل سجل باستخدام شرط PR <= 1.
# Check the empirical plausibility of each commit using PR <= 1.

def is_empirically_plausible(
    project: str,
    X,
):
    """Return Boolean empirical-plausibility decisions."""

    # حساب نسبة المعقولية لكل سجل باستخدام المرجع الخاص بالمشروع.
    # Calculate the plausibility ratio for each commit using the project reference data.
    
    ratio = plausibility_ratio(
        project,
        X,
    )

    # تحميل حد قبول المعقولية من الإعدادات النهائية، وقيمته 1.0.
    # Load the plausibility acceptance cutoff from the final settings, which is 1.0.
    
    config = load_final_config()

    cutoff = float(
        config["plausibility"]
        ["accept_if_ratio_leq"]
    )

    # إرجاع True للسجلات المقبولة وFalse للسجلات غير المقبولة.
    # Return True for accepted commits and False for rejected commits.
    
    return _ratio_is_accepted(
        ratio,
        cutoff,
    )


# قياس مقدار التغيير بين السجل الأصلي والاقتراح بعد تحويل مقاييس الخصائص.
# Measure the amount of change between the original commit and the candidate after scaling.

def robust_l1_distance(
    project: str,
    query_X,
    candidate_X,
):
    """Return robust L1 distance in frozen clean-scaled feature space."""

    import numpy as np

    # التأكد من وجود سجل أصلي مقابل كل اقتراح حتى تتم المقارنة بين الصفوف بشكل صحيح.
    # Check that each candidate has a matching original commit for row-by-row comparison.
    
    if len(query_X) != len(candidate_X):
        raise ValueError(
            "query_X and candidate_X must contain the same number of rows."
        )
        
    # تحويل خصائص السجل الأصلي باستخدام RobustScaler المحفوظ.
    # Scale the original commit features using the saved RobustScaler.
    
    query_scaled = transform_for_plausibility(
        project,
        query_X,
    )

    # تحويل خصائص الاقتراح باستخدام RobustScaler نفسه لضمان عدالة المقارنة.
    # Scale the candidate features using the same RobustScaler for a fair comparison.
    
    candidate_scaled = transform_for_plausibility(
        project,
        candidate_X,
    )

    # التأكد من تطابق أبعاد البيانات الأصلية والاقتراحات قبل حساب المسافة.
    # Check that the original and candidate arrays have the same shape before calculating distance.
    
    if query_scaled.shape != candidate_scaled.shape:
        raise RuntimeError(
            "Scaled query and candidate shapes do not match."
        )

    # حساب الفرق المطلق لكل خاصية بين السجل الأصلي والاقتراح بعد التحويل.
    # جمع هذه الفروق للحصول على مسافة Robust L1 لكل اقتراح.
    # Calculate the absolute difference for each scaled feature.
    # Add these differences to get the robust L1 distance for each candidate.
    
    distance = np.abs(
        candidate_scaled - query_scaled
    ).sum(axis=1)

    # التأكد من أن مسافات Robust L1 منتهية وغير سالبة.
    # Check that all robust L1 distances are finite and non-negative.
    
    if not np.isfinite(distance).all():
        raise RuntimeError(
            "Robust L1 distance contains non-finite values."
        )

    if (distance < 0).any():
        raise RuntimeError(
            "Robust L1 distance contains negative values."
        )

    # إرجاع مسافة Robust L1 لكل زوج من السجلات الأصلية والاقتراحات.
    # Return the robust L1 distance for each original commit and candidate pair.
    
    return distance
