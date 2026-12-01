"""Unit tests for frozen counterfactual evaluation behavior."""

from cpit601_recourse.evaluation import (
    evaluate_actionability,
    evaluate_semantic_validity,
    get_changed_features,
)

from cpit601_recourse.plausibility import (
    load_plausibility_context,
)

# تحميل نسخة من أول سجل نظيف حقيقي من بيانات التطوير لمشروع OpenStack لاستخدامه في الاختبارات.
# Load a copy of the first real clean OpenStack development row for testing.

def _openstack_clean_row():
    context = load_plausibility_context(
        "OpenStack"
    )

    return context["X_clean"].iloc[
        0
    ].copy()

# اختبار قبول تغيير خاصية مسموح بها ضمن قيود Strict.
# Test that a change to an allowed Strict feature is actionable.

def test_allowed_strict_change_is_actionable():

    # إنشاء اقتراح تجريبي بزيادة قيمة الخاصية la بمقدار واحد.
    # Create a test candidate by increasing the la feature by one.
    
    query = _openstack_clean_row()

    candidate = query.copy()

    candidate["la"] = (
        candidate["la"]
        + 1
    )

    # تحديد الخصائص المتغيرة وفحص الالتزام بقناع التدخل Strict.
    # Identify changed features and check the Strict intervention mask.
    
    changed = get_changed_features(
        query,
        candidate,
        "OpenStack",
    )

    actionability = evaluate_actionability(
        query,
        candidate,
        "OpenStack",
        "Strict",
    )

    # التأكد من أن la هي الخاصية الوحيدة المتغيرة وأن التغيير قابل للتنفيذ.
    # Check that la is the only changed feature and that the change is actionable.
    
    assert changed == [
        "la"
    ]

    assert actionability["changed_features"] == [
        "la"
    ]

    assert actionability["n_changed_features"] == 1

    assert actionability["noncontrollable_features"] == []

    assert actionability["actionable"] is True

# اختبار رفض تغيير خاصية غير مسموح بها ضمن قيود Strict.
# Test that a change to a disallowed Strict feature is rejected.

def test_noncontrollable_strict_change_is_rejected():

    # إنشاء اقتراح تجريبي بزيادة قيمة الخاصية nrev بمقدار واحد.
    # Create a test candidate by increasing the nrev feature by one.
    
    query = _openstack_clean_row()

    candidate = query.copy()

    candidate["nrev"] = (
        candidate["nrev"]
        + 1
    )

    # فحص التغيير باستخدام قناع التدخل Strict لمشروع OpenStack.
    # Check the change using the OpenStack Strict intervention mask.
    
    actionability = evaluate_actionability(
        query,
        candidate,
        "OpenStack",
        "Strict",
    )

    # التأكد من اكتشاف الخاصية غير المسموح بتغييرها ورفض قابلية التنفيذ.
    # Check that the disallowed feature is detected and actionability is rejected.
    
    assert actionability["changed_features"] == [
        "nrev"
    ]

    assert actionability["n_changed_features"] == 1

    assert actionability["noncontrollable_features"] == [
        "nrev"
    ]

    assert actionability["actionable"] is False

# اختبار رفض القيم الكسرية عند تغيير خاصية يجب أن تحتفظ بقيمة صحيحة.
# Test that fractional changes to integer-like features are semantically invalid.

def test_fractional_integer_like_change_is_semantically_invalid():

    # إنشاء اقتراح تجريبي بإضافة 0.5 إلى الخاصية la.
    # Create a test candidate by adding 0.5 to the la feature.
    
    query = _openstack_clean_row()

    candidate = query.copy()

    candidate["la"] = (
        candidate["la"]
        + 0.5
    )

    # فحص الصلاحية الدلالية للاقتراح بعد تغيير الخاصية.
    # Check the semantic validity of the candidate after the feature change.
    
    semantic = evaluate_semantic_validity(
        query,
        candidate,
        "OpenStack",
    )

    # التأكد من أن القيم منتهية ولكن الخاصية la تخالف شرط القيم الصحيحة.
    # Check that values are finite but la violates the integer-like feature rule.
    
    assert semantic["finite_values_ok"] is True

    assert semantic["discrete_semantics_ok"] is False

    assert semantic["semantic_valid"] is False

    assert semantic["semantic_violation_features"] == [
        "la"
    ]

# اختبار الصلاحية الدلالية لسجل نظيف لم يتم تغيير خصائصه.
# Test the semantic validity of an unchanged clean row.

def test_unchanged_clean_row_is_semantically_valid():
    query = _openstack_clean_row()

    # مقارنة السجل الأصلي بنسخة مطابقة منه دون إجراء أي تغيير.
    # Compare the original row with an identical copy without any changes.
    
    semantic = evaluate_semantic_validity(
        query,
        query.copy(),
        "OpenStack",
    )

    # التأكد من تحقق الصلاحية الدلالية وعدم وجود خصائص مخالفة.
    # Check that semantic validity passes and no feature violations exist.
    
    assert semantic["finite_values_ok"] is True

    assert semantic["discrete_semantics_ok"] is True

    assert semantic["semantic_valid"] is True

    assert semantic["semantic_violation_features"] == []


# اختبار تسجيل فشل عملية Recourse عندما لا توجد أي اقتراحات.
# Test that recourse fails when the candidate set is empty.

def test_unified_evaluator_empty_candidate_set_is_failure():
    import pandas as pd

    from cpit601_recourse.evaluation import (
        evaluate_counterfactual_set,
    )

    from cpit601_recourse.plausibility import (
        load_plausibility_context,
    )

    # تحميل سجل نظيف حقيقي وتجهيزه كمدخل للمقيّم الموحد.
    # Load a real clean row and prepare it as input for the unified evaluator.
    
    context = load_plausibility_context(
        "OpenStack"
    )

    query = context["X_clean"].iloc[
        [0]
    ].copy()

    # إنشاء جدول اقتراحات فارغ يحتوي على أسماء الخصائص المطلوبة.
    # Create an empty candidate table with the required feature names.
    
    empty_candidates = pd.DataFrame(
        columns=context["feature_order"]
    )

    # تقييم مجموعة الاقتراحات الفارغة باستخدام المقيّم الموحد.
    # Evaluate the empty candidate set using the unified evaluator.
    
    cf_level, commit_level = evaluate_counterfactual_set(
        query=query,
        candidate_features=empty_candidates,
        project="OpenStack",
        method_name="UnitTest",
        configuration="Strict",
    )

    # التأكد من أن جدول الاقتراحات فارغ وأن جدول السجلات يحتوي على نتيجة واحدة.
    # Check that the candidate table is empty and the commit table has one result.
    
    assert cf_level.shape == (
        0,
        0,
    )

    assert len(
        commit_level
    ) == 1

    # التحقق من تسجيل الفشل وأن أعداد الاقتراحات الناتجة والقابلة للاستخدام تساوي صفرًا.
    # Check that failure is recorded and all candidate counts are zero.
    
    row = commit_level.iloc[
        0
    ]

    assert bool(
        row["success"]
    ) is False

    assert int(
        row["n_generated"]
    ) == 0

    assert int(
        row["n_returned"]
    ) == 0

    assert int(
        row["n_usable"]
    ) == 0

# اختبار أن الاقتراح النظيف المطابق للسجل الأصلي قد يكون صالحًا ولكنه غير قابل للاستخدام.
# Test that an identical clean candidate can be valid but not usable.

def test_identical_clean_candidate_is_valid_but_not_usable():
    from cpit601_recourse.evaluation import (
        evaluate_counterfactual_set,
    )

    from cpit601_recourse.plausibility import (
        load_plausibility_context,
    )

    # تحميل سجل نظيف حقيقي وإنشاء اقتراح مطابق له باستخدام ترتيب الخصائص المعتمد.
    # Load a real clean row and create an identical candidate using the required feature order.
    
    context = load_plausibility_context(
        "OpenStack"
    )

    query = context["X_clean"].iloc[
        [0]
    ].copy()

    candidate = query[
        context["feature_order"]
    ].copy()

    # تقييم الاقتراح المطابق للسجل الأصلي باستخدام المقيّم الموحد.
    # Evaluate the identical candidate using the unified evaluator.
    
    cf_level, commit_level = evaluate_counterfactual_set(
        query=query,
        candidate_features=candidate,
        project="OpenStack",
        method_name="UnitTest",
        configuration="Strict",
    )

    # التأكد من وجود نتيجة واحدة للاقتراح الذي تم تقييمه.
    # Check that there is one evaluated candidate result.
    
    assert len(
        cf_level
    ) == 1

    cf_row = cf_level.iloc[
        0
    ]

    # التحقق من تصنيف الاقتراح كـ CLEAN وتحقيق المعقولية التجريبية والصلاحية الدلالية.
    # Check the CLEAN prediction, empirical plausibility, and semantic validity.
    
    assert int(
        cf_row["prediction"]
    ) == 0

    assert bool(
        cf_row["valid"]
    ) is True

    assert bool(
        cf_row["empirically_plausible"]
    ) is True

    assert bool(
        cf_row["semantic_valid"]
    ) is True

    # التأكد من عدم وجود تغييرات، مما يؤدي إلى رفض قابلية التنفيذ وقابلية الاستخدام.
    # Check that no features changed, so actionability and usability are rejected.
    
    assert int(
        cf_row["n_changed_features"]
    ) == 0

    assert bool(
        cf_row["actionable"]
    ) is False

    assert bool(
        cf_row["usable_core"]
    ) is False

    assert bool(
        cf_row["usable"]
    ) is False

    # التحقق من تسجيل فشل Recourse وأعداد الاقتراحات التي اجتازت كل معيار.
    # Check the recorded recourse failure and the candidate counts for each criterion.
    
    commit_row = commit_level.iloc[
        0
    ]

    assert bool(
        commit_row["success"]
    ) is False

    assert int(
        commit_row["n_valid"]
    ) == 1

    assert int(
        commit_row["n_plausible"]
    ) == 1

    assert int(
        commit_row["n_semantically_valid"]
    ) == 1

    assert int(
        commit_row["n_actionable"]
    ) == 0

    assert int(
        commit_row["n_usable"]
    ) == 0
