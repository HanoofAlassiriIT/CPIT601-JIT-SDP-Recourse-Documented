"""Small end-to-end smoke test for Proposed recourse."""

import numpy as np
import pandas as pd

from cpit601_recourse import run_recourse
from cpit601_recourse.predictor import (
    load_project_bundle,
    predict_labels,
)

# إنشاء سجل اصطناعي مصنف كمعيب لاستخدامه في اختبار تشغيل النظام.
# Build a synthetic row predicted as defective for the system smoke test.

def _build_deterministic_smoke_query():

    # تحديد مشروع OpenStack وتحميل أصوله والسجلات النظيفة المرجعية.
    # Select OpenStack and load its assets and clean reference rows.
    
    project = "OpenStack"

    bundle = load_project_bundle(
        project
    )

    X_clean = bundle[
        "X_clean"
    ].reset_index(
        drop=True
    )

    # تثبيت البذرة العشوائية عند 42 لإنشاء بيانات اختبار قابلة لإعادة الإنتاج.
    # Set the random seed to 42 to create reproducible test data.
    
    rng = np.random.default_rng(
        42
    )

    # تجهيز جدول يحتوي على 2000 سجل اصطناعي بنفس خصائص البيانات المرجعية.
    # Prepare a table of 2000 synthetic rows with the same reference features.
    
    n_synthetic = 2000

    synthetic = pd.DataFrame(
        index=range(
            n_synthetic
        ),
        columns=X_clean.columns,
        dtype=float,
    )

    # اختيار قيم كل خاصية عشوائيًا وبشكل مستقل من السجلات النظيفة المرجعية مع الإرجاع.
    # Randomly sample each feature independently from the clean reference rows with replacement.
    
    for feature in X_clean.columns:
        sampled_positions = rng.integers(
            0,
            len(
                X_clean
            ),
            size=n_synthetic,
        )

        synthetic[
            feature
        ] = X_clean[
            feature
        ].to_numpy()[
            sampled_positions
        ]

    # استخدام نموذج التنبؤ لتصنيف السجلات الاصطناعية.
    # Use the prediction model to classify the synthetic rows.
    
    predictions = predict_labels(
        project,
        synthetic,
    )

    # تحديد مواقع السجلات المصنفة كمعيبة والتأكد من وجود سجل واحد على الأقل.
    # Find rows predicted as defective and check that at least one exists.
    
    defective_positions = np.where(
        np.asarray(
            predictions
        ) == 1
    )[0]

    assert len(
        defective_positions
    ) > 0

    # اختيار أول سجل مصنف كمعيب وإرجاع نسخة منه لاختبار نظام Recourse.
    # Select the first row predicted as defective and return a copy for recourse testing.
    
    smoke_position = int(
        defective_positions[
            0
        ]
    )

    query = synthetic.iloc[
        [
            smoke_position
        ]
    ].copy()

    return query

# اختبار التشغيل المتكامل للطريقة المقترحة باستخدام إعداد Strict.
# Test the complete Proposed-Strict recourse process.

def test_proposed_strict_end_to_end_smoke():

    # تجهيز سجل الاختبار وتشغيل الطريقة المقترحة من خلال واجهة النظام العامة.
    # Prepare the test query and run the proposed method through the public API.
    
    query = _build_deterministic_smoke_query()

    result = run_recourse(
        query=query,
        project="OpenStack",
        method="Proposed",
        configuration="Strict",
        commit_id="unit-test-synthetic",
    )

    # التحقق من تطابق اسم المشروع والطريقة والإعداد ومعرف سجل الاختبار.
    # Check the project, method, configuration, and test commit ID.
    
    assert result["project"] == "OpenStack"

    assert result["method"] == "Proposed-Strict"

    assert result["configuration"] == "Strict"

    assert result["commit_id"] == "unit-test-synthetic"

    # التأكد من تصنيف السجل الأصلي كمعيب ونجاح عملية Recourse.
    # Check that the original row is predicted as defective and recourse succeeds.
    
    assert int(
        result["original_prediction"]
    ) == 1

    assert bool(
        result["recourse_success"]
    ) is True

    # التأكد من إرجاع ثلاثة اقتراحات في حالة الاختبار المحددة.
    # Check that three counterfactuals are returned for this test case.
    
    assert int(
        result["n_returned_counterfactuals"]
    ) == 3

    assert len(
        result["counterfactuals"]
    ) == 3

    # التحقق من قابلية استخدام كل اقتراح والتزامه بقيود التدخل والصلاحية الدلالية.
    # التأكد من أن نسبة المعقولية التجريبية لا تتجاوز واحدًا.
    # Check each candidate's usability, actionability, and semantic validity.
    # Check that the plausibility ratio is at most one.
    
    for counterfactual in result[
        "counterfactuals"
    ]:
        assert bool(
            counterfactual["usable"]
        ) is True

        assert bool(
            counterfactual["actionable"]
        ) is True

        assert bool(
            counterfactual["semantic_valid"]
        ) is True

        assert float(
            counterfactual["plausibility_ratio"]
        ) <= 1.0
