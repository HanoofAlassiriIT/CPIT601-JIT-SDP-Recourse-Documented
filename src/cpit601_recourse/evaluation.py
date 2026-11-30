"""Unified counterfactual evaluation utilities.

This module checks changed features, intervention masks,
semantic validity, prediction validity, and empirical
plausibility. It also creates candidate-level and
commit-level evaluation results.
"""

# تقييم اقتراحات الطريقتين Proposed وDiCE باستخدام المعايير نفسها.
# Evaluate candidates from Proposed and DiCE using the same rules.

from __future__ import annotations

import numpy as np

from .config import load_final_config
from .data import get_feature_order

# تحديد الخصائص المسموح بتغييرها حسب المشروع ونوع قيود التدخل.
# Return the features that can be changed for the selected project and configuration.

# RQ3 - Step 01: تحديد الخصائص المسموح بتغييرها حسب إعداد التدخل.
# تستخدم هذه الدالة أيضًا في المقارنة الأساسية لـRQ1 وRQ2.
# RQ3 - Step 01: Define the features allowed to change under each intervention mask.
# This function also supports the primary comparison in RQ1 and RQ2.
# Configuration: src/cpit601_recourse/_data/configs/final_config.json
# Next: RQ3 - Step 02 in proposed.py and dice_baseline.py

def get_allowed_features(
    project: str,
    configuration: str,
) -> list[str]:
    """Return the frozen evaluation mask for a configuration."""
    
    # تحميل الإعدادات النهائية واستخراج قيود التدخل والتحقق من نوعها.
    # Load the final settings, get the intervention masks, and check their type.
    
    config = load_final_config()

    masks = config.get("masks")

    if not isinstance(masks, dict):
        raise RuntimeError(
            "FINAL_CONFIG masks section is invalid."
        )

    # التحقق من اسم المشروع وتحميل جميع الخصائص التنبؤية بالترتيب المعتمد.
    # Check the project name and load all prediction features in their fixed order.
    
    full_schema = get_feature_order(
        project
    )

    # إزالة المسافات الزائدة وتحويل اسم الإعداد إلى أحرف صغيرة لتسهيل المقارنة.
    # Remove extra spaces and convert the configuration name to lowercase.
    
    configuration_normalized = (
        str(configuration)
        .strip()
        .lower()
    )

    # السماح بتغيير جميع الخصائص التنبؤية عند استخدام إعداد All دون قناع تدخل.
    # Allow all prediction features to change when using the All configuration.
    
    if configuration_normalized == "all":
        return list(full_schema)

    # رفض أي إعداد غير مدعوم بعد التعامل مع إعداد All.
    # Reject any unsupported configuration after checking the All configuration.
    
    if configuration_normalized not in {
        "strict",
        "extended",
    }:
        raise ValueError(
            "Unsupported evaluation configuration. "
            "Expected 'strict', 'extended', or 'all'; "
            f"received {configuration!r}."
        )

    # التأكد من وجود قيود تدخل محفوظة للمشروع المطلوب.
    # Check that the selected project has saved intervention masks.
    
    if project not in masks:
        raise RuntimeError(
            f"No frozen masks found for {project}."
        )

    # استخراج قناع التدخل Strict أو Extended للمشروع المحدد.
    # Get the Strict or Extended intervention mask for the selected project.
    
    project_masks = masks[project]

    mask = project_masks.get(
        configuration_normalized
    )

    # التأكد من أن قناع التدخل موجود ومخزن في قائمة.
    # Check that the intervention mask exists and is stored in a list.
    
    if not isinstance(mask, list):
        raise RuntimeError(
            f"Missing frozen {configuration_normalized} "
            f"mask for {project}."
        )

    # التأكد من أن كل خاصية مسموح بتغييرها موجودة ضمن خصائص نموذج التنبؤ.
    # Check that every allowed feature exists in the prediction model features.
    
    unknown = [
        feature
        for feature in mask
        if feature not in full_schema
    ]

    if unknown:
        raise RuntimeError(
            f"Frozen mask contains unknown features: {unknown}"
        )

    # رفض قناع التدخل إذا احتوى على أسماء خصائص مكررة.
    # Reject the intervention mask if it contains duplicate feature names.
    
    if len(mask) != len(set(mask)):
        raise RuntimeError(
            "Frozen mask contains duplicate features."
        )

    # إرجاع نسخة من قائمة الخصائص المسموح بتغييرها بعد التحقق منها.
    # Return a copy of the allowed feature list after all checks pass.
    
    return list(mask)
    
# مقارنة السجل الأصلي بالاقتراح لتحديد الخصائص التي تغيرت فعليًا.
# Compare the original commit with the candidate to find the changed features.

def get_changed_features(
    query_row,
    candidate_row,
    project: str,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> list[str]:
    """Return predictor features changed relative to the query row."""

    # تحميل جميع الخصائص التنبؤية المعتمدة للمشروع قبل المقارنة.
    # Load all prediction features for the selected project before comparison.
    
    feature_order = get_feature_order(
        project
    )

    # تحديد الخصائص المطلوبة المفقودة من السجل الأصلي وإظهار خطأ عند وجودها.
    # Find missing required features in the original commit and raise an error if any are missing.
    
    missing_query = [
        feature
        for feature in feature_order
        if feature not in query_row
    ]

    if missing_query:
        raise ValueError(
            "Query row is missing predictor features: "
            f"{missing_query}"
        )

    # تحديد الخصائص المطلوبة المفقودة من الاقتراح وإظهار خطأ عند وجودها.
    # Find missing required features in the candidate and raise an error if any are missing.
    
    missing_candidate = [
        feature
        for feature in feature_order
        if feature not in candidate_row
    ]

    if missing_candidate:
        raise ValueError(
            "Candidate row is missing predictor features: "
            f"{missing_candidate}"
        )

    # إنشاء قائمة لتسجيل أسماء الخصائص التي تغيرت في الاقتراح.
    # Create a list to store the names of the changed features.
    
    changed_features = []

    # المرور على جميع الخصائص وتحويل قيم السجل الأصلي والاقتراح إلى أعداد عشرية للمقارنة.
    # Go through all features and convert the original and candidate values to floats for comparison.
    
    for feature in feature_order:
        query_value = float(
            query_row[feature]
        )

        candidate_value = float(
            candidate_row[feature]
        )

        # اعتبار الخاصية متغيرة إذا لم تكن القيمتان متقاربتين ضمن هامش السماحية المحدد.
        # السماحية النسبية 1e-6 والمطلقة 1e-8، ولا تعتبر قيم NaN متساوية.
        # Mark the feature as changed if the two values are not close enough.
        # Use a relative tolerance of 1e-6 and an absolute tolerance of 1e-8. NaN values are not equal.
        
        if not np.isclose(
            query_value,
            candidate_value,
            rtol=rtol,
            atol=atol,
            equal_nan=False,
        ):
            # إضافة اسم الخاصية إلى قائمة الخصائص المتغيرة.
            # Add the feature name to the list of changed features.
            changed_features.append(
                feature
            )

    # إرجاع أسماء جميع الخصائص التي تغيرت مقارنة بالسجل الأصلي.
    # Return the names of all features that changed from the original commit.
    
    return changed_features

# التحقق من أن الاقتراح يغير خاصية واحدة على الأقل ويلتزم بالخصائص المسموح بتغييرها.
# Check that the candidate changes at least one feature and changes only allowed features.

def evaluate_actionability(
    query_row,
    candidate_row,
    project: str,
    configuration: str,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> dict[str, object]:
    """Compute changed-feature and frozen-mask actionability diagnostics."""

    # تحديد الخصائص التي تغيرت فعليًا بين السجل الأصلي والاقتراح.
    # Find the features that changed between the original commit and the candidate.
    
    changed_features = get_changed_features(
        query_row,
        candidate_row,
        project,
        rtol=rtol,
        atol=atol,
    )

    # تحميل الخصائص المسموح بتغييرها حسب المشروع وإعداد Strict أو Extended أو All.
    # Load the allowed features for the project and the Strict, Extended, or All configuration.
    
    allowed_features = get_allowed_features(
        project,
        configuration,
    )

    # تحويل قائمة الخصائص المسموح بها إلى مجموعة لتسهيل المقارنة بين الخصائص.
    # Convert the allowed features into a set to make feature comparison easier.
    
    allowed_feature_set = set(
        allowed_features
    )

    # تحديد الخصائص التي تغيرت رغم أنها غير مسموح بتغييرها ضمن الإعداد الحالي.
    # ترتيب أسماء الخصائص المخالفة لتسهيل عرضها في النتائج.
    # Find changed features that are not allowed in the current configuration.
    # Sort their names to make the results easier to read.
    
    noncontrollable_features = sorted(
        set(changed_features)
        - allowed_feature_set
    )

    # حساب عدد الخصائص المتغيرة لاستخدامه في التقييم ومقياس Sparsity.
    # Count the changed features for evaluation and the Sparsity metric.
    
    n_changed_features = len(
        changed_features
    )

    # قبول الاقتراح من ناحية Actionability إذا تغيرت خاصية واحدة على الأقل.
    # ويجب ألا يتغير أي عنصر خارج قائمة الخصائص المسموح بها.
    # A candidate is actionable if it changes at least one feature.
    # All changed features must be allowed by the current configuration.
    
    actionable = (
        n_changed_features > 0
        and len(noncontrollable_features) == 0
    )

    # إرجاع الخصائص المتغيرة وعددها والخصائص المخالفة ونتيجة Actionability.
    # Return the changed features, their count, the disallowed features, and the actionability result.
    
    return {
        "changed_features": changed_features,
        "n_changed_features": n_changed_features,
        "noncontrollable_features": noncontrollable_features,
        "actionable": actionable,
    }

# تحميل قائمة الخصائص ذات القيم الصحيحة التي تم تحديدها سابقًا من بيانات Development.
# Load the saved list of integer-like features identified from the Development data.

def get_integer_like_features(
    project: str,
) -> list[str]:
    """Return frozen Development-derived integer-like features."""

    # تحميل الإعدادات النهائية واستخراج قواعد Semantic Validity والتحقق من نوعها.
    # Load the final settings, get the semantic validity rules, and check their type.
    
    config = load_final_config()

    semantic_config = config.get(
        "semantic_validity"
    )

    if not isinstance(
        semantic_config,
        dict,
    ):
        raise RuntimeError(
            "FINAL_CONFIG semantic_validity section is invalid."
        )

    # تحميل الخصائص التنبؤية المعتمدة للتحقق من قائمة الخصائص ذات القيم الصحيحة.
    # Load the prediction features to check the integer-like feature list.
    
    feature_order = get_feature_order(
        project
    )

    # تحديد مفتاح قائمة الخصائص ذات القيم الصحيحة حسب اسم المشروع.
    # Build the settings key for the integer-like features of the selected project.
    
    config_key = (
        f"{project}_integer_like"
    )

    # استخراج قائمة الخصائص ذات القيم الصحيحة والتأكد من وجودها وأنها من نوع قائمة.
    # Get the integer-like features and check that they are stored in a list.
    
    integer_like_features = semantic_config.get(
        config_key
    )

    if not isinstance(
        integer_like_features,
        list,
    ):
        raise RuntimeError(
            f"Missing frozen integer-like features for {project}."
        )

    # تحديد أي خاصية في القائمة لا تنتمي إلى الخصائص التنبؤية المعتمدة.
    # Find any feature in the list that is not a prediction feature.
    
    unknown = [
        feature
        for feature in integer_like_features
        if feature not in feature_order
    ]

    if unknown:
        raise RuntimeError(
            "Frozen integer-like feature list contains "
            f"unknown features: {unknown}"
        )

    # التأكد من عدم وجود أسماء خصائص مكررة في القائمة.
    # Check that the list does not contain duplicate feature names.
    
    if len(integer_like_features) != len(
        set(integer_like_features)
    ):
        raise RuntimeError(
            "Frozen integer-like feature list contains duplicates."
        )

    # إرجاع نسخة من قائمة الخصائص ذات القيم الصحيحة بعد التحقق منها.
    # Return a copy of the integer-like feature list after all checks pass.
    
    return list(
        integer_like_features
    )

# التحقق من أن جميع قيم الاقتراح منتهية وأن الخصائص المتغيرة ذات القيم الصحيحة تبقى صحيحة.
# لا يفرض هذا التحقق حدودًا دنيا أو عليا على قيم الخصائص.
# Check that all candidate values are finite and that changed integer-like features remain integers.
# This check does not apply minimum or maximum feature bounds.

def evaluate_semantic_validity(
    query_row,
    candidate_row,
    project: str,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> dict[str, object]:
    """Evaluate frozen finite-value and integer-like semantic rules."""

    # تحميل الإعدادات النهائية واستخراج قواعد الصلاحية الدلالية والتحقق من نوعها.
    # Load the final settings, get the semantic validity rules, and check their type.
    
    config = load_final_config()

    semantic_config = config.get(
        "semantic_validity"
    )

    if not isinstance(
        semantic_config,
        dict,
    ):
        raise RuntimeError(
            "FINAL_CONFIG semantic_validity section is invalid."
        )

    # التأكد من أن الإعدادات تشترط أن تكون جميع قيم الخصائص منتهية.
    # Check that the settings require all feature values to be finite.
    
    if semantic_config.get(
        "finite_values_required"
    ) is not True:
        raise RuntimeError(
            "Frozen semantic policy requires finite values."
        )

    # التأكد من أن الإعدادات تشترط بقاء الخصائص ذات القيم الصحيحة أعدادًا صحيحة عند تغييرها.
    # Check that the settings require changed integer-like features to remain integers.
    
    if semantic_config.get(
        "changed_integer_like_metrics_must_be_integer"
    ) is not True:
        raise RuntimeError(
            "Frozen semantic policy requires changed "
            "integer-like metrics to remain integer-valued."
        )

    # التأكد من عدم فرض حدود دنيا وعليا مستخرجة من البيانات على قيم الخصائص.
    # Check that minimum and maximum values from the data are not used as feature bounds.
    
    if semantic_config.get(
        "observed_min_max_bounds_used"
    ) is not False:
        raise RuntimeError(
            "Frozen semantic policy must not use "
            "observed min/max bounds."
        )

    # تحميل جميع الخصائص التنبؤية التي يجب فحصها في الاقتراح.
    # Load all prediction features that must be checked in the candidate.
    
    feature_order = get_feature_order(
        project
    )

    # تحديد الخصائص المطلوبة المفقودة من الاقتراح ورفضه إذا كانت غير مكتملة.
    # Find missing required features and reject the candidate if any are missing.
    
    missing_candidate = [
        feature
        for feature in feature_order
        if feature not in candidate_row
    ]

    if missing_candidate:
        raise ValueError(
            "Candidate row is missing predictor features: "
            f"{missing_candidate}"
        )

    # تحديد الخصائص التي تغيرت فعليًا مقارنة بالسجل الأصلي.
    # Find the features that changed from the original commit.
    
    changed_features = get_changed_features(
        query_row,
        candidate_row,
        project,
        rtol=rtol,
        atol=atol,
    )

    # تحميل قائمة الخصائص ذات القيم الصحيحة وتحويلها إلى مجموعة لتسهيل التحقق.
    # Load the integer-like features and convert them into a set for easier checking.
    
    integer_like_features = set(
        get_integer_like_features(
            project
        )
    )

    # إنشاء قائمة لتسجيل الخصائص المخالفة وتهيئة نتيجة فحص القيم المنتهية.
    # Create a list for features that break the rules and set the finite-value check to True.
    
    semantic_violation_features = []

    finite_values_ok = True

    # المرور على جميع الخصائص في الاقتراح وتحويل قيمها إلى أعداد عشرية لفحصها.
    # Go through all candidate features and convert their values to floats for checking.
    
    for feature in feature_order:
        value = float(
            candidate_row[feature]
        )

        # تسجيل الخاصية إذا كانت قيمتها NaN أو Infinity وتغيير نتيجة فحص القيم إلى False.
        # Record the feature if its value is NaN or Infinity and set the finite-value check to False.
        
        if not np.isfinite(
            value
        ):
            finite_values_ok = False

            semantic_violation_features.append(
                feature
            )

    # فحص الخصائص المتغيرة التي يجب أن تكون قيمها أعدادًا صحيحة فقط.
    # Check only changed features that are required to have integer values.
    
    for feature in changed_features:
        # تجاوز الخاصية إذا لم تكن ضمن قائمة الخصائص ذات القيم الصحيحة.
        # Skip the feature if it is not in the integer-like feature list.
        if feature not in integer_like_features:
            continue

        value = float(
            candidate_row[feature]
        )

        # تسجيل مخالفة إذا كانت القيمة غير منتهية أو ليست قريبة من عدد صحيح.
        # استخدام سماحية مطلقة مقدارها 1e-8 افتراضيًا دون سماحية نسبية.
        # Record a violation if the value is not finite or is not close to an integer.
        # Use a default absolute tolerance of 1e-8 with no relative tolerance.
        if (
            not np.isfinite(
                value
            )
            or not np.isclose(
                value,
                round(value),
                rtol=0.0,
                atol=atol,
            )
        ):
    # إزالة أسماء الخصائص المخالفة المكررة وترتيبها قبل إرجاع النتائج.
    # Remove duplicate violation names and sort them before returning the results.
            
            semantic_violation_features.append(
                feature
            )

    semantic_violation_features = sorted(
        set(
            semantic_violation_features
        )
    )

    # اعتبار نتيجة فحص المخالفات ناجحة إذا كانت قائمة الخصائص المخالفة فارغة.
    # Pass the violation check if the list of violating features is empty.
    
    discrete_semantics_ok = (
        len(semantic_violation_features) == 0
    )

    # قبول الصلاحية الدلالية إذا كانت جميع القيم منتهية ولم يتم تسجيل أي مخالفة.
    # Pass semantic validity if all values are finite and no violations were recorded.
    
    semantic_valid = (
        finite_values_ok
        and discrete_semantics_ok
    )

    # إرجاع نتائج فحص القيم المنتهية والصلاحية الدلالية وأسماء الخصائص المخالفة.
    # Return the finite-value check, semantic validity results, and violating feature names.
    
    return {
        "finite_values_ok": finite_values_ok,
        "discrete_semantics_ok": discrete_semantics_ok,
        "semantic_valid": semantic_valid,
        "semantic_violation_features": (
            semantic_violation_features
        ),
    }

# تقييم جميع الاقتراحات باستخدام شروط التقييم الموحدة.
# إرجاع نتائج كل اقتراح وملخص نتائج السجل الأصلي.
# Evaluate all candidates using the same evaluation rules.
# Return the results for each candidate and a summary for the original commit.

# COMMON - Step 05: تقييم جميع الاقتراحات باستخدام المعايير الموحدة.
# تنتج هذه الخطوة حقول النجاح والجودة المستخدمة في الأسئلة البحثية الثلاثة.
# COMMON - Step 05: Evaluate candidates using the same evaluation criteria.
# This step produces success and quality fields for all three research questions.
# RQ1: Commit-level success and coverage.
# RQ2: Quality of the best usable candidates.
# RQ3: Success under different intervention masks.
# Next analysis stage: scripts/regenerate_tables.py
# The analysis requires frozen experimental CSV results.

def evaluate_counterfactual_set(
    query,
    candidate_features,
    project: str,
    method_name: str,
    configuration: str,
    commit_id=None,
    candidate_count=np.nan,
    seed=np.nan,
    rtol: float = 1e-6,
    atol: float = 1e-8,
):
    """
    Independently evaluate generated counterfactual candidates.

    Returns
    -------
    cf_results : pandas.DataFrame
        One row per candidate with scientific evaluation fields.

    commit_result : pandas.DataFrame
        One-row commit-level summary.

    Notes
    -----
    usable_core =
        valid
        AND empirically_plausible
        AND actionable

    usable =
        usable_core
        AND semantic_valid
    """

    # استيراد أدوات التعامل مع البيانات ودوال التنبؤ والمعقولية المطلوبة للتقييم.
    # Import the data, prediction, and plausibility tools needed for evaluation.
    
    import pandas as pd

    from .config import load_final_config
    from .data import get_feature_order
    from .data import validate_input_frame
    from .plausibility import is_empirically_plausible
    from .plausibility import load_plausibility_context
    from .plausibility import mean_knn_distance
    from .plausibility import plausibility_ratio
    from .plausibility import robust_l1_distance
    from .predictor import predict_defect_probability
    from .predictor import predict_labels

    # تحميل جميع الخصائص التنبؤية بالترتيب المعتمد للمشروع.
    # Load all prediction features in the fixed order for the project.
    
    feature_order = get_feature_order(
        project
    )

    # التحقق من وجود إعداد تدخل صالح للمشروع قبل بدء التقييم.
    # Check that the project has a valid intervention configuration before evaluation.
    
    get_allowed_features(
        project,
        configuration,
    )

    # تحميل الإعدادات النهائية وتحديد التصنيف المستهدف CLEAN، وقيمته 0.
    # Load the final settings and get the desired CLEAN class, which is 0.
    
    config = load_final_config()

    desired_class = (
        config["predictor"]
        ["desired_recourse_class"]
    )

    # التأكد من أن السجل الأصلي عبارة عن DataFrame يحتوي على صف واحد فقط.
    # Check that the original commit is a DataFrame with exactly one row.
    
    if (
        not isinstance(
            query,
            pd.DataFrame,
        )
        or len(query) != 1
    ):
        raise ValueError(
            "query must be a one-row pandas DataFrame."
        )

    # التحقق من وجود جميع الخصائص التنبؤية المطلوبة في السجل الأصلي.
    # Check that the original commit contains all required prediction features.
    
    missing_query_features = [
        feature
        for feature in feature_order
        if feature not in query.columns
    ]

    if missing_query_features:
        raise ValueError(
            "query is missing predictor features: "
            + str(
                missing_query_features
            )
        )

    # إنشاء نسخة من خصائص السجل الأصلي بالترتيب المعتمد والتحقق من صلاحيتها.
    # Create a copy of the original features in the fixed order and check the data.
    
    query_features = (
        query[
            feature_order
        ]
        .copy()
    )

    validate_input_frame(
        project,
        query_features,
    )

    # استخدام فهرس السجل الأصلي كمعرف له إذا لم يتم توفير commit_id.
    # Use the original row index as the commit ID if no ID is provided.
    
    if commit_id is None:
        commit_id = (
            query_features.index[0]
        )

    # التعامل مع الحالة التي لا تعيد فيها طريقة التوليد أي اقتراحات.
    # Handle the case where the generation method returns no candidates.
    
    if (
        candidate_features is None
        or len(candidate_features) == 0
    ):
        empty_cf = pd.DataFrame()

        # تسجيل السجل كحالة غير ناجحة وجعل أعداد الاقتراحات صفرًا.
        # استخدام NaN لمقاييس أفضل اقتراح لأنه لا يوجد اقتراح قابل للتقييم.
        # Mark the commit as unsuccessful and set all candidate result counts to zero.
        # Use NaN for the best candidate metrics because no candidate exists.
        
        commit_result = pd.DataFrame(
            [
                {
                    "project": project,
                    "commit_id": commit_id,
                    "method": method_name,
                    "configuration": configuration,
                    "success": False,
                    "n_generated": 0,
                    "n_returned": 0,
                    "n_valid": 0,
                    "n_actionable": 0,
                    "n_plausible": 0,
                    "n_semantically_valid": 0,
                    "n_usable_core": 0,
                    "n_usable": 0,
                    "best_n_changes": np.nan,
                    "best_plausibility_ratio": np.nan,
                    "best_robust_l1": np.nan,
                    "best_defect_probability": np.nan,

                # تسجيل عدد المرشحين والبذرة العشوائية لأغراض التشخيص.
                # Record the candidate count and random seed for analysis.
                    
                    "candidate_count": candidate_count,
                    "seed": seed,
                }
            ]
        )

        # إرجاع جدول اقتراحات فارغ وملخص للسجل يوضح عدم نجاح الطريقة.
        # Return an empty candidate table and an unsuccessful commit summary.
        
        return (
            empty_cf,
            commit_result,
        )

    # تحويل الاقتراحات إلى DataFrame إذا لم تكن بهذا النوع بالفعل.
    # Convert the candidates to a DataFrame if needed.
    
    if not isinstance(
        candidate_features,
        pd.DataFrame,
    ):
        candidate_features = pd.DataFrame(
            candidate_features
        )

    # التأكد من وجود جميع الخصائص التنبؤية المطلوبة في الاقتراحات.
    # Check that the candidates contain all required prediction features.
    
    missing_candidate_features = [
        feature
        for feature in feature_order
        if feature not in candidate_features.columns
    ]

    if missing_candidate_features:
        raise ValueError(
            "candidate_features is missing predictor features: "
            + str(
                missing_candidate_features
            )
        )

    # إنشاء نسخة من الاقتراحات بترتيب الخصائص المعتمد وإعادة ترقيم الصفوف.
    # Copy the candidates in the fixed feature order and reset the row index.
    
    candidates = (
        candidate_features[
            feature_order
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    # تحويل قيم الخصائص إلى أعداد واستبدال القيم غير القابلة للتحويل بـ NaN.
    # Convert feature values to numbers and replace invalid values with NaN.
    
    numeric_candidates = candidates.apply(
        pd.to_numeric,
        errors="coerce",
    )

    # تحويل الاقتراحات إلى مصفوفة عددية وفحص جميع قيم كل اقتراح.
    # Convert the candidates to a numeric array and check all values in each row.
    
    candidate_array = numeric_candidates.to_numpy(
        dtype=float
    )

    # تحديد الاقتراحات التي لا تحتوي على NaN أو قيم لانهائية.
    # Mark candidates that contain no NaN or infinite values.
    
    finite_values_ok = np.isfinite(
        candidate_array
    ).all(
        axis=1
    )

    # حساب عدد الاقتراحات المستلمة للتقييم، بما فيها الاقتراحات غير الصالحة.
    # Count all candidates received for evaluation, including invalid candidates.
    
    n_candidates = len(
        numeric_candidates
    )

    predictions = np.full(
        n_candidates,
        -1,
        dtype=int,
    )

    # تهيئة مصفوفات النتائج لجميع الاقتراحات قبل بدء التقييم.
    # استخدام -1 للتصنيف غير المحسوب وNaN للمقاييس غير المحسوبة.
    # استخدام False كقيمة أولية لنتيجة المعقولية التجريبية.
    # Create result arrays for all candidates before evaluation.
    # Use -1 for missing predictions and NaN for missing metric values.
    # Set the initial empirical plausibility result to False.
    
    defect_probabilities = np.full(
        n_candidates,
        np.nan,
        dtype=float,
    )

    knn_distances = np.full(
        n_candidates,
        np.nan,
        dtype=float,
    )

    plausibility_ratios = np.full(
        n_candidates,
        np.nan,
        dtype=float,
    )

    empirical_plausible = np.zeros(
        n_candidates,
        dtype=bool,
    )

    robust_l1 = np.full(
        n_candidates,
        np.nan,
        dtype=float,
    )

    # استخراج مواقع الاقتراحات التي تحتوي على قيم عددية منتهية فقط.
    # Find the positions of candidates that contain only finite numeric values.
    
    finite_positions = np.where(
        finite_values_ok
    )[0]

    # تنفيذ التنبؤ وحساب المسافات فقط إذا وجد اقتراح صالح من ناحية القيم العددية.
    # Run prediction and distance calculations only if at least one candidate has finite values.
    
    if len(finite_positions) > 0:
        
        # إنشاء مجموعة مؤقتة من الاقتراحات ذات القيم المنتهية وإعادة ترقيم صفوفها.
        # Create a temporary set of finite candidates and reset its row index.
        
        finite_candidates = (
            numeric_candidates.iloc[
                finite_positions
            ]
            .copy()
            .reset_index(
                drop=True
            )
        )

        # التنبؤ بتصنيف كل اقتراح باستخدام نموذج Random Forest الثابت.
        # Predict the class of each candidate using the fixed Random Forest model.

        # التنبؤ بتصنيف كل اقتراح باستخدام نموذج Random Forest الثابت.
        # Predict the class of each candidate using the fixed Random Forest model.
        
        finite_predictions = predict_labels(
            project,
            finite_candidates,
        )

        # حساب احتمالية تصنيف كل اقتراح ضمن فئة DEFECTIVE.
        # Calculate the probability of the DEFECTIVE class for each candidate.
        
        finite_probabilities = predict_defect_probability(
            project,
            finite_candidates,
        )

        # حساب متوسط المسافات الإقليدية إلى أقرب 5 سجلات نظيفة حقيقية.
        # Calculate the mean Euclidean distance to the 5 nearest real clean commits.
        
        finite_knn_distances = mean_knn_distance(
            project,
            finite_candidates,
        )

        # حساب نسبة المعقولية PR بقسمة متوسط مسافات الجيران على عتبة المشروع.
        # Calculate PR by dividing the mean neighbor distance by the project threshold.
        
        finite_ratios = plausibility_ratio(
            project,
            finite_candidates,
        )

        # تحديد ما إذا كان كل اقتراح يحقق شرط المعقولية التجريبية PR <= 1.
        # Check whether each candidate meets the empirical plausibility rule PR <= 1.
        
        finite_plausible = is_empirically_plausible(
            project,
            finite_candidates,
        )

        # تكرار السجل الأصلي بعدد الاقتراحات ذات القيم المنتهية.
        # يتيح ذلك مقارنة كل اقتراح بالسجل الأصلي عند حساب Robust L1.
        # Repeat the original commit once for each finite candidate.
        # This allows each candidate to be compared with the original commit.
        
        repeated_query = pd.concat(
            [
                query_features.reset_index(
                    drop=True
                )
            ]
            * len(finite_candidates),
            ignore_index=True,
        )

        # حساب مقدار التغيير بين كل اقتراح والسجل الأصلي بعد تحويل مقاييس الخصائص.
        # Calculate the amount of change between each candidate and the original commit after scaling.
        
        finite_robust_l1 = robust_l1_distance(
            project,
            repeated_query,
            finite_candidates,
        )

        # تخزين نتائج التنبؤ والمقاييس المحسوبة في مواقع الاقتراحات الأصلية.
        # تبقى القيم الأولية دون تغيير للاقتراحات التي تحتوي على قيم غير منتهية.
        # Store the calculated predictions and metrics in their original candidate positions.
        # Keep the initial values for candidates with non-finite values.
        
        predictions[
            finite_positions
        ] = np.asarray(
            finite_predictions,
            dtype=int,
        )

        defect_probabilities[
            finite_positions
        ] = np.asarray(
            finite_probabilities,
            dtype=float,
        )

        knn_distances[
            finite_positions
        ] = np.asarray(
            finite_knn_distances,
            dtype=float,
        )

        plausibility_ratios[
            finite_positions
        ] = np.asarray(
            finite_ratios,
            dtype=float,
        )

        empirical_plausible[
            finite_positions
        ] = np.asarray(
            finite_plausible,
            dtype=bool,
        )

        robust_l1[
            finite_positions
        ] = np.asarray(
            finite_robust_l1,
            dtype=float,
        )

    # اعتبار الاقتراح صالحًا تنبؤيًا إذا كانت جميع قيمه منتهية وتصنيفه CLEAN.
    # A candidate is prediction-valid if all its values are finite and its predicted class is CLEAN.
    
    valid = (
        finite_values_ok
        &
        (
            predictions
            == desired_class
        )
    )

    # استخراج السجل الأصلي وتجهيز قوائم لتسجيل نتائج التقييم لكل اقتراح.
    # Get the original commit and prepare lists to store the evaluation results.
    
    query_row = query_features.iloc[
        0
    ]

    changed_feature_lists = []
    n_changed_features = []
    noncontrollable_feature_lists = []
    actionable = []

    discrete_semantics_ok = []
    semantic_valid = []
    semantic_violation_feature_lists = []

    # المرور على جميع الاقتراحات، بما فيها الاقتراحات التي تحتوي على قيم غير منتهية.
    # Go through all candidates, including candidates with non-finite values.
    
    for position in range(
        n_candidates
    ):
        candidate_row = numeric_candidates.iloc[
            position
        ]

        # تحديد الخصائص المتغيرة والتحقق من الالتزام بقناع التدخل المعتمد.
        # Find the changed features and check that they follow the intervention mask.
        
        actionability_result = evaluate_actionability(
            query_row,
            candidate_row,
            project,
            configuration,
            rtol=rtol,
            atol=atol,
        )

        # التحقق من أن جميع القيم منتهية وأن الخصائص المتغيرة ذات القيم الصحيحة تبقى صحيحة.
        # Check that all values are finite and changed integer-like features remain integers.
        
        semantic_result = evaluate_semantic_validity(
            query_row,
            candidate_row,
            project,
            rtol=rtol,
            atol=atol,
        )

        # تسجيل أسماء الخصائص المتغيرة وعددها والخصائص المخالفة ونتيجة Actionability.
        # Store the changed features, their count, disallowed features, and actionability result.
        
        changed_feature_lists.append(
            actionability_result[
                "changed_features"
            ]
        )

        n_changed_features.append(
            actionability_result[
                "n_changed_features"
            ]
        )

        noncontrollable_feature_lists.append(
            actionability_result[
                "noncontrollable_features"
            ]
        )

        actionable.append(
            actionability_result[
                "actionable"
            ]
        )

        # تسجيل نتائج الصلاحية الدلالية وأسماء الخصائص التي خالفت قواعدها.
        # Store the semantic validity results and the names of features that break the rules.
        
        discrete_semantics_ok.append(
            semantic_result[
                "discrete_semantics_ok"
            ]
        )

        semantic_valid.append(
            semantic_result[
                "semantic_valid"
            ]
        )

        semantic_violation_feature_lists.append(
            semantic_result[
                "semantic_violation_features"
            ]
        )

    # تحويل أعداد الخصائص المتغيرة ونتائج التقييم إلى مصفوفات NumPy.
    # Convert the changed feature counts and evaluation results into NumPy arrays.
    
    n_changed_features = np.asarray(
        n_changed_features,
        dtype=int,
    )

    actionable = np.asarray(
        actionable,
        dtype=bool,
    )

    discrete_semantics_ok = np.asarray(
        discrete_semantics_ok,
        dtype=bool,
    )

    semantic_valid = np.asarray(
        semantic_valid,
        dtype=bool,
    )

    # تحديد جميع الاقتراحات التي تحتوي على القيم نفسها في جميع الخصائص.
    # تسجيل التكرار لأغراض التشخيص دون حذف الاقتراحات أو رفضها بسبب التكرار.
    # Find all candidates that have the same values in all features.
    # Record duplicates for analysis without removing or rejecting them.
    
    duplicate = (
        numeric_candidates
        .duplicated(
            keep=False
        )
        .to_numpy()
    )

    # اعتبار الاقتراح محققًا لشروط Usable Core إذا اجتاز ثلاثة شروط.
    # الصلاحية التنبؤية والمعقولية التجريبية والالتزام بقيود التدخل.
    # A candidate passes Usable Core if it meets three conditions.
    # It must be prediction-valid, empirically plausible, and actionable.
    
    usable_core = (
        valid
        &
        empirical_plausible
        &
        actionable
    )

    # اعتبار الاقتراح قابلًا للاستخدام إذا اجتاز شروط Usable Core والصلاحية الدلالية.
    # A candidate is usable if it passes Usable Core and semantic validity.

        # COMMON - Step 05.1: تحديد الاقتراحات التي اجتازت جميع شروط قابلية الاستخدام.
    # تستخدم هذه النتيجة في الأسئلة البحثية الثلاثة.
    # COMMON - Step 05.1: Identify candidates that pass all usability checks.
    # This result is used in RQ1, RQ2, and RQ3.
    
    usable = (
        usable_core
        &
        semantic_valid
    )
    

    # تحميل عتبة المعقولية الخاصة بالمشروع لتسجيلها ضمن نتائج الاقتراحات.
    # Load the project plausibility threshold to include it in the candidate results.
    
    plausibility_context = load_plausibility_context(
        project
    )

    threshold = float(
        plausibility_context[
            "threshold"
        ]
    )

    # إنشاء قائمة لتسجيل نتائج التقييم التفصيلية لكل اقتراح.
    # Create a list to store detailed evaluation results for each candidate.
    
    cf_rows = []

    # إنشاء سجل نتائج مستقل لكل اقتراح حسب ترتيبه الأصلي عند استلامه.
    # Create one result row for each candidate in its original input order.
    
    for position in range(
        n_candidates
    ):
        cf_rows.append(
            {
                # تسجيل المشروع ومعرف السجل والطريقة والإعداد وترتيب الاقتراح.
                # Record the project, commit ID, method, configuration, and candidate rank.
                
                "project": project,
                "commit_id": commit_id,
                "method": method_name,
                "configuration": configuration,
                "cf_rank_input": position + 1,
                
                # تسجيل التصنيف المتوقع والصلاحية التنبؤية واحتمالية العيوب.
                # Record the predicted class, prediction validity, and defect probability.
                
                "prediction": int(
                    predictions[
                        position
                    ]
                ),
                "valid": bool(
                    valid[
                        position
                    ]
                ),
                "defect_probability": (
                    float(
                        defect_probabilities[
                            position
                        ]
                    )
                    if np.isfinite(
                        defect_probabilities[
                            position
                        ]
                    )
                    else np.nan
                ),
                
                # تسجيل عدد الخصائص المتغيرة وأسمائها والخصائص المخالفة ونتيجة Actionability.
                # Record the changed feature count, feature names, disallowed features, and actionability.
                
                "n_changed_features": int(
                    n_changed_features[
                        position
                    ]
                ),
                "changed_features": ", ".join(
                    changed_feature_lists[
                        position
                    ]
                ),
                "noncontrollable_features": ", ".join(
                    noncontrollable_feature_lists[
                        position
                    ]
                ),
                "actionable": bool(
                    actionable[
                        position
                    ]
                ),

                # تسجيل متوسط مسافات الجيران والعتبة ونسبة PR ونتيجة المعقولية ومسافة Robust L1.
                # Record the mean neighbor distance, threshold, PR, plausibility result, and robust L1 distance.
                
                "knn_distance": (
                    float(
                        knn_distances[
                            position
                        ]
                    )
                    if np.isfinite(
                        knn_distances[
                            position
                        ]
                    )
                    else np.nan
                ),
                "plausibility_distance": (
                    float(
                        knn_distances[
                            position
                        ]
                    )
                    if np.isfinite(
                        knn_distances[
                            position
                        ]
                    )
                    else np.nan
                ),
                "plausibility_threshold": threshold,
                "plausibility_ratio": (
                    float(
                        plausibility_ratios[
                            position
                        ]
                    )
                    if np.isfinite(
                        plausibility_ratios[
                            position
                        ]
                    )
                    else np.nan
                ),
                "empirically_plausible": bool(
                    empirical_plausible[
                        position
                    ]
                ),
                "robust_l1": (
                    float(
                        robust_l1[
                            position
                        ]
                    )
                    if np.isfinite(
                        robust_l1[
                            position
                        ]
                    )
                    else np.nan
                ),
                
                # تسجيل التكرار ونتائج الصلاحية الدلالية وأسماء الخصائص المخالفة.
                # Record duplicates, semantic validity results, and violating feature names.
                
                "duplicate": bool(
                    duplicate[
                        position
                    ]
                ),
                "finite_values_ok": bool(
                    finite_values_ok[
                        position
                    ]
                ),
                "discrete_semantics_ok": bool(
                    discrete_semantics_ok[
                        position
                    ]
                ),
                "semantic_valid": bool(
                    semantic_valid[
                        position
                    ]
                ),
                "semantic_violation_features": ", ".join(
                    semantic_violation_feature_lists[
                        position
                    ]
                ),

                # تسجيل نتيجة Usable Core والقرار النهائي بشأن قابلية استخدام الاقتراح.
                # Record the Usable Core result and the final usability decision.
                
                "usable_core": bool(
                    usable_core[
                        position
                    ]
                ),
                "usable": bool(
                    usable[
                        position
                    ]
                ),

                # تسجيل عدد المرشحين والبذرة العشوائية لأغراض التشخيص.
                # Record the candidate count and random seed for analysis.
                
                "candidate_count": candidate_count,
                "seed": seed,
            }
        )

    # تحويل نتائج الاقتراحات إلى جدول يحتوي على صف مستقل لكل اقتراح.
    # Convert the candidate results into a table with one row per candidate.
    
    cf_results = pd.DataFrame(
        cf_rows
    )

    # استخراج الاقتراحات التي اجتازت جميع شروط قابلية الاستخدام فقط.
    # Select only candidates that passed all usability checks.
    
    usable_results = (
        cf_results[
            cf_results[
                "usable"
            ]
        ]
        .copy()
    )

    # ترتيب الاقتراحات القابلة للاستخدام تصاعديًا حسب أربعة معايير.
    # عدد الخصائص المتغيرة، ثم PR، ثم Robust L1، ثم احتمالية العيوب.
    # Sort usable candidates from lowest to highest using four criteria.
    # Use the number of changes, PR, robust L1, and defect probability in this order.
    
    if len(usable_results) > 0:

        # COMMON - Step 05.2: ترتيب الاقتراحات القابلة للاستخدام لاختيار الأفضل.
        # هذه المقاييس تشكل أساس تحليل الجودة في RQ2.
        # COMMON - Step 05.2: Rank usable candidates to select the best one.
        # These metrics form the basis of the RQ2 quality analysis.
        # Analysis: scripts/regenerate_tables.py -> build_primary_paired_quality_table()
        
        usable_results = usable_results.sort_values(
            by=[
                "n_changed_features",
                "plausibility_ratio",
                "robust_l1",
                "defect_probability",
            ],
            ascending=[
                True,
                True,
                True,
                True,
            ],
        )

        # اختيار أول اقتراح بعد الترتيب بوصفه أفضل اقتراح قابل للاستخدام.
        # Select the first candidate after sorting as the best usable candidate.
        
        best = usable_results.iloc[
            0
        ]

        # استخراج المقاييس الأربعة لأفضل اقتراح لاستخدامها في نتائج السجل الأصلي.
        # Get the four quality metrics of the best candidate for the commit-level results.
        
        best_n_changes = int(
            best[
                "n_changed_features"
            ]
        )

        best_plausibility_ratio = float(
            best[
                "plausibility_ratio"
            ]
        )

        best_robust_l1 = float(
            best[
                "robust_l1"
            ]
        )

        best_defect_probability = float(
            best[
                "defect_probability"
            ]
        )

    # استخدام NaN لجميع مقاييس الجودة إذا لم يوجد أي اقتراح قابل للاستخدام.
    # Use NaN for all quality metrics if there is no usable candidate.
    
    else:
        best_n_changes = np.nan
        best_plausibility_ratio = np.nan
        best_robust_l1 = np.nan
        best_defect_probability = np.nan

    # إنشاء ملخص واحد للسجل الأصلي يحتوي على نتيجة النجاح وأعداد الاقتراحات ومقاييس أفضل اقتراح.
    # Create one summary for the original commit with its success result, candidate counts, and best quality metrics.
    
    commit_result = pd.DataFrame(
        [
            {
                "project": project,
                "commit_id": commit_id,
                "method": method_name,
                "configuration": configuration,
                
                # اعتبار السجل ناجحًا إذا وجد اقتراح واحد قابل للاستخدام على الأقل.
                # Mark the commit as successful if it has at least one usable candidate.

                # COMMON - Step 05.3: تحديد نجاح Recourse على مستوى Commit.
                # يستخدم هذا الحقل لحساب التغطية في RQ1 ومقارنة الإعدادات في RQ3.
                # COMMON - Step 05.3: Determine recourse success at commit level.
                # This field supports coverage in RQ1 and mask comparison in RQ3.
                # RQ1: scripts/regenerate_tables.py -> build_primary_paired_coverage_table()
                # RQ3: scripts/regenerate_tables.py -> build_strict_to_extended_tables()
                
                "success": bool(
                    usable.any()
                ),
                
                # تسجيل عدد الاقتراحات المستلمة وعدد الاقتراحات التي اجتازت كل شرط من شروط التقييم.
                # Record the number of received candidates and the number that passed each evaluation rule.
                
                "n_generated": int(
                    n_candidates
                ),
                "n_returned": int(
                    n_candidates
                ),
                "n_valid": int(
                    valid.sum()
                ),
                "n_actionable": int(
                    actionable.sum()
                ),
                "n_plausible": int(
                    empirical_plausible.sum()
                ),
                "n_semantically_valid": int(
                    semantic_valid.sum()
                ),
                "n_usable_core": int(
                    usable_core.sum()
                ),
                "n_usable": int(
                    usable.sum()
                ),
                
                # تسجيل مقاييس أفضل اقتراح قابل للاستخدام ضمن ملخص السجل.
                # Record the quality metrics of the best usable candidate in the commit summary.
                
                "best_n_changes": best_n_changes,
                "best_plausibility_ratio": best_plausibility_ratio,
                "best_robust_l1": best_robust_l1,
                "best_defect_probability": best_defect_probability,

                # تسجيل عدد المرشحين والبذرة العشوائية ضمن ملخص السجل.
                # Record the candidate count and random seed in the commit summary.

                "candidate_count": candidate_count,
                "seed": seed,
            }
        ]
    )

    # إرجاع جدول نتائج الاقتراحات وجدول ملخص السجل لاستخدامهما في التحليل النهائي.
    # Return the candidate results table and commit summary table for final analysis.
    
    return (
        cf_results,
        commit_result,
    )

