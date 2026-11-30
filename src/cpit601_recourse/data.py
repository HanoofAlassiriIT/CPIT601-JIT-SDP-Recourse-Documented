"""Supported-project feature schema utilities."""

from __future__ import annotations

from .config import load_final_config

# إرجاع أسماء الخصائص وترتيبها المعتمد في نموذج التنبؤ لكل مشروع.
# Return the feature names and their fixed order for each project's prediction model.

def get_feature_order(
    project: str,
) -> list[str]:
    """Return the frozen predictor feature order for a project."""

    # تحميل الإعدادات النهائية المعتمدة بعد التحقق من سلامة ملف الإعدادات.
    # Load the final settings after checking the config file integrity.
    
    config = load_final_config()

    # استخراج أسماء الخصائص وترتيبها لكل مشروع من الإعدادات النهائية.
    # Get the feature names and their order for each project from the final settings.
    
    feature_order = config.get(
        "feature_order"
    )

    # التأكد من أن ترتيب الخصائص مخزن في قاموس يربط كل مشروع بخصائصه.
    # Check that the feature order is a dictionary that maps each project to its features.
    
    if not isinstance(feature_order, dict):
        raise RuntimeError(
            "FINAL_CONFIG feature_order section is invalid."
        )

    # التأكد من أن المشروع مدعوم، وعرض أسماء المشاريع المتاحة عند إدخال اسم غير صحيح.
    # Check that the project is supported and show the available projects if the name is invalid.
    
    if project not in feature_order:
        supported = tuple(
            feature_order.keys()
        )

        raise ValueError(
            "Unsupported project. "
            f"Expected one of {supported}; "
            f"received {project!r}."
        )

    # استخراج قائمة الخصائص الخاصة بالمشروع المحدد.
    # Get the feature list for the selected project.
    
    schema = feature_order[project]

    # التأكد من أن خصائص المشروع مخزنة في قائمة مرتبة.
    # Check that the project features are stored in an ordered list.
    
    if not isinstance(schema, list):
        raise RuntimeError(
            f"{project} feature order must be a list."
        )

    # التأكد من أن جميع أسماء الخصائص عبارة عن نصوص.
    # Check that all feature names are strings.
    
    if not all(
        isinstance(name, str)
        for name in schema
    ):
        raise RuntimeError(
            f"{project} feature order contains invalid entries."
        )

    # التأكد من عدم وجود أسماء خصائص مكررة في القائمة.
    # Check that there are no duplicate feature names in the list.
    
    if len(schema) != len(set(schema)):
        raise RuntimeError(
            f"{project} feature order contains duplicates."
        )

    # إرجاع نسخة جديدة من قائمة الخصائص للحفاظ على القائمة الأصلية.
    # Return a new copy of the feature list to protect the original list.
    
    return list(schema)

# التحقق من صحة البيانات المدخلة ومطابقتها لخصائص النموذج دون تعديلها.
# Check that the input data matches the model features without changing the data.

def validate_input_frame(
    project: str,
    X,
):
    """Validate supported-project predictor input without modifying it."""

    import numpy as np
    import pandas as pd
    from pandas.api.types import is_numeric_dtype

    # الحصول على أسماء الخصائص وترتيبها المتوقع للمشروع المحدد.
    # Get the expected feature names and order for the selected project.
    
    expected = get_feature_order(project)

    # التأكد من أن البيانات المدخلة من نوع pandas DataFrame.
    # Check that the input data is a pandas DataFrame.
    
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "Input X must be a pandas DataFrame."
        )

    # التأكد من وجود سجل واحد على الأقل في البيانات المدخلة.
    # Check that the input data contains at least one row.
    
    if len(X) == 0:
        raise ValueError(
            "Input X must contain at least one row."
        )

    # استخراج أسماء الخصائص الموجودة فعليًا في البيانات المدخلة.
    # Get the actual feature names from the input data.
    
    actual = list(X.columns)

    # تحديد الخصائص المطلوبة التي لا توجد في البيانات المدخلة.
    # Find the required features that are missing from the input data.
    
    missing = [
        name
        for name in expected
        if name not in actual
    ]
    
    # تحديد الخصائص الإضافية التي لا يتوقعها نموذج التنبؤ.
    # Find extra features that the prediction model does not expect.
    
    extra = [
        name
        for name in actual
        if name not in expected
    ]

    # رفض البيانات إذا كانت تحتوي على خصائص مفقودة أو إضافية.
    # Reject the data if it has missing or extra features.
    
    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    if extra:
        raise ValueError(
            f"Unexpected features: {extra}"
        )

    # التأكد من أن ترتيب الخصائص يطابق ترتيبها المعتمد عند تدريب النموذج.
    # Check that the feature order matches the order used to train the model.
    
    if actual != expected:
        raise ValueError(
            "Feature order mismatch. "
            f"Expected {expected}; received {actual}."
        )

    # تحديد الخصائص التي لا تحتوي على نوع بيانات عددي مناسب للنموذج.
    # Find features that do not have a numeric data type.
    
    non_numeric = [
        name
        for name in expected
        if not is_numeric_dtype(X[name])
    ]

    # رفض البيانات التي تحتوي على خصائص غير عددية.
    # Reject input data that contains non-numeric features.
    
    if non_numeric:
        raise TypeError(
            f"Non-numeric features: {non_numeric}"
        )

    # إنشاء نسخة عددية من البيانات لفحص القيم دون تعديل DataFrame الأصلي.
    # Create a numeric copy of the data to check its values without changing the original DataFrame.
    
    values = X.to_numpy(
        dtype=float,
        copy=True,
    )

    # التأكد من أن جميع القيم منتهية، ورفض القيم المفقودة NaN والقيم اللانهائية.
    # Check that all values are finite and reject NaN and infinite values.
    
    if not np.isfinite(values).all():
        raise ValueError(
            "Input contains missing or non-finite values."
        )

    # إرجاع البيانات الأصلية بعد اجتياز جميع شروط التحقق.
    # Return the original data after it passes all validation checks.
    
    return X
