"""Unit tests for frozen empirical-plausibility behavior."""

import numpy as np
import pytest

from cpit601_recourse.data import get_feature_order
from cpit601_recourse.plausibility import (
    is_empirically_plausible,
    load_plausibility_context,
    mean_knn_distance,
    plausibility_ratio,
    robust_l1_distance,
)

# تحديد الحدود المرجعية المجمدة للمعقولية التجريبية لكل مشروع.
# Define the frozen empirical plausibility thresholds for each project.

EXPECTED_THRESHOLDS = {
    "OpenStack": 7.947140456773377,
    "Qt": 22.183025376655454,
}

# اختبار إعدادات المعقولية التجريبية المجمدة في مشروعي OpenStack وQt.
# Test the frozen empirical plausibility settings for OpenStack and Qt.

@pytest.mark.parametrize(
    "project",
    [
        "OpenStack",
        "Qt",
    ],
)
def test_frozen_plausibility_context(project):

    # تحميل الأصول والإعدادات اللازمة لحساب المعقولية التجريبية.
    # Load the assets and settings needed to calculate empirical plausibility.
    
    context = load_plausibility_context(
        project
    )

    # التحقق من اسم المشروع وعدد أقرب الجيران والحد المرجعي وترتيب الخصائص.
    # Check the project name, number of neighbors, threshold, and feature order.
    
    assert context["project"] == project
    assert context["k"] == 5

    assert np.isclose(
        context["threshold"],
        EXPECTED_THRESHOLDS[project],
        rtol=0.0,
        atol=1e-12,
    )

    assert context["feature_order"] == get_feature_order(
        project
    )


@pytest.mark.parametrize(
    "project",
    [
        "OpenStack",
        "Qt",
    ],
)

# اختبار اتساق مقاييس المعقولية التجريبية والمسافة في كلا المشروعين.
# Test the consistency of plausibility and distance metrics in both projects.

def test_plausibility_metrics_are_consistent(project):

    # تحميل سياق المعقولية التجريبية واختيار نسخة من أول سجل نظيف حقيقي.
    # Load the plausibility context and copy the first real clean row.
    
    context = load_plausibility_context(
        project
    )

    sample = context["X_clean"].iloc[
        [0]
    ].copy()

    # حساب متوسط مسافة أقرب الجيران ونسبة المعقولية ونتيجة قبولها.
    # Calculate the mean nearest-neighbor distance, plausibility ratio, and acceptance result.
    
    distance = mean_knn_distance(
        project,
        sample,
    )

    ratio = plausibility_ratio(
        project,
        sample,
    )

    plausible = is_empirically_plausible(
        project,
        sample,
    )

    # حساب مسافة Robust L1 بين السجل ونفسه للتحقق من أن المسافة تساوي صفرًا.
    # Calculate the Robust L1 distance between a row and itself to check that it is zero.
    
    robust_l1 = robust_l1_distance(
        project,
        sample,
        sample,
    )

    # التأكد من إرجاع قيمة واحدة لكل مقياس لأن الاختبار يستخدم سجلًا واحدًا.
    # Check that each metric returns one value because the test uses one row.
    
    assert distance.shape == (1,)
    assert ratio.shape == (1,)
    assert plausible.shape == (1,)
    assert robust_l1.shape == (1,)

    # التحقق من أن نسبة المعقولية تساوي متوسط المسافة مقسومًا على الحد المرجعي.
    # Check that the plausibility ratio equals the mean distance divided by the threshold.
    
    assert np.isclose(
        ratio[0],
        distance[0] / context["threshold"],
        rtol=1e-12,
        atol=1e-12,
    )

    # التحقق من قبول المعقولية التجريبية إذا كانت نسبة PR أقل من أو تساوي واحدًا.
    # Check that empirical plausibility is accepted when PR is at most one.
    
    assert bool(
        plausible[0]
    ) == bool(
        ratio[0] <= 1.0
    )

    # التأكد من أن المسافة بين سجلين متطابقين تساوي صفرًا ضمن هامش الدقة العددية.
    # Check that the distance between identical rows is zero within numeric tolerance.
    
    assert np.isclose(
        robust_l1[0],
        0.0,
        rtol=0.0,
        atol=1e-12,
    )
