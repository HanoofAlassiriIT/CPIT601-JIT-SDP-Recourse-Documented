"""Invalid-input tests for the public recourse API."""

import numpy as np
import pytest

from cpit601_recourse import run_recourse

from cpit601_recourse.plausibility import (
    load_plausibility_context,
)

# تجهيز سجل صالح من السجلات النظيفة المرجعية لمشروع OpenStack لاستخدامه في الاختبارات.
# Prepare a valid query from the OpenStack clean reference rows for testing.

def _valid_openstack_query():
    context = load_plausibility_context(
        "OpenStack"
    )

    return context["X_clean"].iloc[
        [0]
    ].copy()

# اختبار رفض اسم مشروع غير مدعوم في واجهة النظام.
# Test that the system API rejects an unsupported project name.

def test_rejects_unsupported_project():
    query = _valid_openstack_query()

    # التحقق من ظهور ValueError عند تمرير اسم مشروع غير معروف.
    # Check that a ValueError is raised when an unknown project is provided.
    
    with pytest.raises(
        ValueError,
        match="Unsupported project",
    ):
        run_recourse(
            query=query,
            project="UnknownProject",
            method="Proposed",
            configuration="Strict",
        )

# اختبار رفض إعداد تدخل غير مدعوم.
# Test that an unsupported intervention configuration is rejected.

def test_rejects_unsupported_configuration():
    query = _valid_openstack_query()

    # التحقق من ظهور الخطأ المتوقع عند تمرير إعداد تدخل غير صحيح.
    # Check that the expected error is raised for an invalid configuration.
    
    with pytest.raises(
        ValueError,
        match="configuration must be Strict, Extended, or All",
    ):
        run_recourse(
            query=query,
            project="OpenStack",
            method="Proposed",
            configuration="Unsupported",
        )

# اختبار رفض السجل الذي لا يحتوي على جميع الخصائص المطلوبة لنموذج التنبؤ.
# Test that a query with a missing predictor feature is rejected.

def test_rejects_missing_predictor_feature():
    query = _valid_openstack_query()

    # حذف الخاصية la عمدًا لإنشاء مدخل غير مكتمل.
    # Remove the la feature to create an incomplete input.
    
    query = query.drop(
        columns=[
            "la"
        ]
    )

    # التحقق من ظهور الخطأ المتوقع بسبب غياب خاصية مطلوبة.
    # Check that the expected error is raised for a missing required feature.
    
    with pytest.raises(
        ValueError,
        match="query is missing predictor features",
    ):
        run_recourse(
            query=query,
            project="OpenStack",
            method="Proposed",
            configuration="Strict",
        )

# اختبار رفض السجل الذي يحتوي على قيمة مفقودة أو غير منتهية.
# Test that a query with a missing or non-finite value is rejected.

def test_rejects_nonfinite_query_value():
    query = _valid_openstack_query()

    # استبدال قيمة الخاصية la بقيمة NaN لإنشاء مدخل غير صالح.
    # Replace the la feature value with NaN to create an invalid input.
    
    query.loc[
        query.index[
            0
        ],
        "la",
    ] = np.nan

    # التحقق من ظهور الخطأ المتوقع عند تمرير قيمة غير صالحة.
    # Check that the expected error is raised for an invalid value.
    
    with pytest.raises(
        ValueError,
        match="missing or non-finite values",
    ):
        run_recourse(
            query=query,
            project="OpenStack",
            method="Proposed",
            configuration="Strict",
        )
