"""Descriptive statistics for commit-level recourse results."""

import numpy as np
import pandas as pd

# مقارنة نجاح الطريقتين باستخدام النتائج المرتبطة بمعرفات السجلات نفسها.
# حساب نسبة التغطية وفرق التغطية.
# Compare the success of both methods using the same commit IDs.
# Calculate coverage and coverage difference.

# RQ1 - Step 02: مطابقة السجلات وحساب تغطية الطريقتين وفرق التغطية.
# RQ1 - Step 02: Match commits and calculate coverage and coverage difference.
# Next: RQ1 - Step 03 in this file (coverage results).

def summarize_paired_binary_outcome(
    proposed_commit_results,
    dice_commit_results,
    id_column="commit_id",
    success_column="success",
):
    """Summarize paired usable-recourse success at commit level."""

    # إنشاء نسخ من نتائج الطريقتين لتجنب تعديل جداول النتائج الأصلية.
    # Copy the results of both methods to avoid changing the original tables.
    
    proposed = proposed_commit_results.copy()
    dice = dice_commit_results.copy()

    # تحديد الأعمدة المطلوبة والتأكد من وجودها في نتائج الطريقتين.
    # نحتاج إلى معرف Commit ونتيجة نجاح عملية Recourse.
    # Define the required columns and check that both result tables contain them.
    # The commit ID and recourse success result are required.
    
    required_columns = {
        id_column,
        success_column,
    }

    if not required_columns.issubset(
        proposed.columns
    ):
        raise ValueError(
            "Proposed results are missing required columns."
        )

    if not required_columns.issubset(
        dice.columns
    ):
        raise ValueError(
            "DiCE results are missing required columns."
        )

    # تحويل معرفات السجلات في نتائج الطريقتين إلى نصوص لتسهيل المطابقة.
    # Convert commit IDs in both result tables to strings for matching.
    
    proposed[id_column] = proposed[
        id_column
    ].astype(
        str
    )

    dice[id_column] = dice[
        id_column
    ].astype(
        str
    )

    # التأكد من أن كل سجل يظهر مرة واحدة فقط في نتائج كل طريقة.
    # Check that each commit appears only once in each method's results.
    
    if not proposed[
        id_column
    ].is_unique:
        raise ValueError(
            "Proposed commit IDs must be unique."
        )

    if not dice[
        id_column
    ].is_unique:
        raise ValueError(
            "DiCE commit IDs must be unique."
        )

    # التأكد من أن نتائج الطريقتين تحتوي على معرفات السجلات نفسها.
    # لا يمكن إجراء المقارنة المزدوجة باستخدام مجموعتين مختلفتين من السجلات.
    # Check that both methods contain the same commit IDs.
    # A paired comparison requires the same commits for both methods.
    
    if set(
        proposed[id_column]
    ) != set(
        dice[id_column]
    ):
        raise ValueError(
            "Paired methods must contain identical commit IDs."
        )

    # دمج نتائج نجاح الطريقتين باستخدام معرف Commit المشترك.
    # اشتراط ارتباط كل سجل من الطريقة المقترحة بسجل واحد فقط من DiCE.
    # Join the success results of both methods using the commit ID.
    # Require one matching DiCE row for each proposed method row.
    
    paired = proposed[
        [
            id_column,
            success_column,
        ]
    ].rename(
        columns={
            success_column:
                "proposed_success",
        }
    ).merge(
        dice[
            [
                id_column,
                success_column,
            ]
        ].rename(
            columns={
                success_column:
                    "dice_success",
            }
        ),
        on=id_column,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # تحويل نتائج نجاح الطريقتين إلى مصفوفات من الأعداد الصحيحة.
    # Convert the success results of both methods into integer arrays.
    
    proposed_success = paired[
        "proposed_success"
    ].astype(
        int
    ).to_numpy()

    dice_success = paired[
        "dice_success"
    ].astype(
        int
    ).to_numpy()

    # التأكد من أن نتائج النجاح بعد التحويل تحتوي فقط على 0 أو 1.
    # تمثل 0 عدم النجاح وتمثل 1 وجود اقتراح قابل للاستخدام.
    # Check that the converted success values contain only 0 or 1.
    # Zero means failure, and one means at least one usable candidate exists.
    
    if not np.isin(
        proposed_success,
        [
            0,
            1,
        ],
    ).all():
        raise ValueError(
            "Proposed success values must be binary."
        )

    if not np.isin(
        dice_success,
        [
            0,
            1,
        ],
    ).all():
        raise ValueError(
            "DiCE success values must be binary."
        )

    # حساب عدد السجلات التي نجحت فيها الطريقتان في إيجاد اقتراح قابل للاستخدام.
    # Count commits where both methods found at least one usable candidate.
    
    both_success = int(
        np.sum(
            (proposed_success == 1)
            & (dice_success == 1)
        )
    )

    # حساب عدد السجلات التي نجحت فيها الطريقة المقترحة فقط.
    # Count commits where only the proposed method succeeded.
    
    proposed_only = int(
        np.sum(
            (proposed_success == 1)
            & (dice_success == 0)
        )
    )

    # حساب عدد السجلات التي نجحت فيها طريقة DiCE فقط.
    # Count commits where only DiCE succeeded.
    
    dice_only = int(
        np.sum(
            (proposed_success == 0)
            & (dice_success == 1)
        )
    )

    # حساب عدد السجلات التي لم تجد فيها أي من الطريقتين اقتراحًا قابلًا للاستخدام.
    # Count commits where neither method found a usable candidate.
    
    both_fail = int(
        np.sum(
            (proposed_success == 0)
            & (dice_success == 0)
        )
    )

    # حساب العدد الكلي للسجلات المشتركة المستخدمة في المقارنة.
    # Count the total number of paired commits used in the comparison.
    
    n_commits = len(
        paired
    )

    # حساب نسبة السجلات الناجحة لكل طريقة باستخدام متوسط قيم النجاح الثنائية.
    # Calculate the coverage of each method using the mean of its binary success values.
    
    proposed_coverage = float(
        proposed_success.mean()
    )

    dice_coverage = float(
        dice_success.mean()
    )

    # حساب فرق النجاح لكل سجل بطرح نتيجة DiCE من نتيجة الطريقة المقترحة.
    # Calculate the paired success difference for each commit by subtracting DiCE from Proposed.
    
    differences = (
        proposed_success
        - dice_success
    )

    # حساب متوسط الفروق بين النتائج المزدوجة للحصول على فرق التغطية بين الطريقتين.
    # Calculate the mean paired difference to get the coverage difference between both methods.
    
    delta_coverage = float(
        differences.mean()
    )


    # RQ1 - Step 03: إرجاع أعداد النجاح والتغطية وفرق التغطية.
    # RQ1 - Step 03: Return success counts, coverage, and coverage difference.
    # Next: RQ1 - Step 04 in scripts/regenerate_tables.py -> write_regenerated_tables()

    return {
        "n_commits": n_commits,
        "proposed_successes": int(
            proposed_success.sum()
        ),
        "dice_successes": int(
            dice_success.sum()
        ),
        "both_success": both_success,
        "proposed_only": proposed_only,
        "dice_only": dice_only,
        "both_fail": both_fail,
        "proposed_coverage": proposed_coverage,
        "dice_coverage": dice_coverage,
        "delta_coverage": delta_coverage,
        
        # تحويل فرق التغطية من نسبة عشرية إلى نقاط مئوية بضربه في 100.
        # Convert the coverage difference into percentage points by multiplying by 100.
        
        "delta_coverage_pp": (
            100.0
            * delta_coverage
        ),
    }

# تجهيز مقارنة مزدوجة لمقاييس أفضل اقتراح قابل للاستخدام في السجلات التي نجحت فيها الطريقتان.
# Build paired quality results for commits where both methods found a usable candidate.

# RQ2 - Step 03: اختيار السجلات التي نجحت فيها الطريقتان وتجهيز مقاييس الجودة.
# RQ2 - Step 03: Select both-success commits and prepare paired quality values.
# Next: Return to scripts/regenerate_tables.py -> build_primary_paired_quality_table()
# Then: RQ2 - Step 04 in statistics.py -> summarize_paired_quality()

def build_both_success_quality_pairs(
    proposed_commit_results,
    dice_commit_results,
    id_column="commit_id",
    success_column="success",
):
    """Build one paired best-CF quality row per both-success commit."""

    # إنشاء نسخ من نتائج الطريقتين للحفاظ على الجداول الأصلية دون تعديل.
    # Copy both result tables without changing the original data.
    
    proposed = proposed_commit_results.copy()
    dice = dice_commit_results.copy()

    # ربط مقاييس الجودة الأربعة بأسماء أعمدة أفضل اقتراح في نتائج المقيّم الموحد.
    # Match the four quality metrics with the best-candidate columns from the unified evaluator.
    
    metric_map = {
        "n_changed_features":
            "best_n_changes",
        "plausibility_ratio":
            "best_plausibility_ratio",
        "robust_l1":
            "best_robust_l1",
        "defect_probability":
            "best_defect_probability",
    }

    # تحديد الأعمدة المطلوبة والتحقق من وجودها في نتائج الطريقتين.
    # Define the required columns and check that both result tables contain them.
    
    required_columns = {
        id_column,
        success_column,
        *metric_map.values(),
    }

    if not required_columns.issubset(
        proposed.columns
    ):
        raise ValueError(
            "Proposed results are missing required quality columns."
        )

    if not required_columns.issubset(
        dice.columns
    ):
        raise ValueError(
            "DiCE results are missing required quality columns."
        )

    # تحويل معرفات السجلات في نتائج الطريقتين إلى نصوص لتسهيل المطابقة.
    # Convert commit IDs in both result tables to strings for matching.
    
    proposed[id_column] = proposed[
        id_column
    ].astype(
        str
    )

    dice[id_column] = dice[
        id_column
    ].astype(
        str
    )

    # التأكد من ظهور كل سجل مرة واحدة فقط في نتائج كل طريقة.
    # Check that each commit appears only once in each method's results.
    
    if not proposed[
        id_column
    ].is_unique:
        raise ValueError(
            "Proposed commit IDs must be unique."
        )

    if not dice[
        id_column
    ].is_unique:
        raise ValueError(
            "DiCE commit IDs must be unique."
        )

    # التأكد من أن الطريقتين تم تقييمهما على مجموعة السجلات نفسها.
    # Check that both methods were evaluated on the same commits.
    
    if set(
        proposed[id_column]
    ) != set(
        dice[id_column]
    ):
        raise ValueError(
            "Paired methods must contain identical commit IDs."
        )

    # اختيار معرف السجل ونتيجة النجاح ومقاييس الجودة المطلوبة من كل طريقة.
    # Select the commit ID, success result, and required quality metrics from each method.
    
    proposed_columns = [
        id_column,
        success_column,
        *metric_map.values(),
    ]

    dice_columns = [
        id_column,
        success_column,
        *metric_map.values(),
    ]

    # دمج نتائج الطريقتين حسب معرف السجل باستخدام علاقة واحد إلى واحد.
    # إضافة لاحقة لاسم كل عمود لتمييز الطريقة التي ينتمي إليها.
    # Join both result tables by commit ID using one-to-one matching.
    # Add a suffix to each column to identify its method.
    
    paired = proposed[
        proposed_columns
    ].merge(
        dice[
            dice_columns
        ],
        on=id_column,
        how="left",
        suffixes=(
            "_proposed",
            "_dice",
        ),
        validate="one_to_one",
        sort=False,
    )

    # اختيار السجلات التي وجدت فيها كلتا الطريقتين اقتراحًا قابلًا للاستخدام.
    # Select only commits where both methods found a usable candidate.
    
    both_success = paired[
        paired[
            f"{success_column}_proposed"
        ].astype(
            bool
        )
        & paired[
            f"{success_column}_dice"
        ].astype(
            bool
        )
    ].copy()

    # إنشاء جدول جديد للمقارنات المزدوجة وإضافة معرفات السجلات ذات النجاح المشترك.
    # Create a new paired results table and add the IDs of both-success commits.
    
    output = pd.DataFrame()

    output[
        "commit_id"
    ] = both_success[
        id_column
    ].astype(
        str
    )

    # المرور على مقاييس الجودة الأربعة وتحديد اسم العمود المقابل لكل طريقة.
    # Go through the four quality metrics and find the matching column for each method.
    
    for output_metric, source_metric in metric_map.items():
        proposed_column = (
            f"{source_metric}_proposed"
        )

        dice_column = (
            f"{source_metric}_dice"
        )

        # استخراج قيم مقياس الجودة لكلتا الطريقتين وتحويلها إلى أعداد.
        # إيقاف التنفيذ إذا تعذر تحويل أي قيمة إلى عدد.
        # Get the quality values for both methods and convert them to numbers.
        # Raise an error if a value cannot be converted.
        
        output[
            f"proposed_{output_metric}"
        ] = pd.to_numeric(
            both_success[
                proposed_column
            ],
            errors="raise",
        )

        output[
            f"dice_{output_metric}"
        ] = pd.to_numeric(
            both_success[
                dice_column
            ],
            errors="raise",
        )


    # إرجاع جدول المقارنات المزدوجة بعد إعادة ترقيم صفوفه.
    # Return the paired results table after resetting its row index.
    
    return output.reset_index(
        drop=True
    )


# RQ2 - Step 04: حساب وسيط مقاييس الجودة الأربعة على السجلات ذات النجاح المشترك.
# RQ2 - Step 04: Calculate the median of the four quality metrics on both-success commits.
# Next: RQ2 - Step 05 in scripts/regenerate_tables.py -> write_regenerated_tables()

def summarize_paired_quality(
    project_pairs,
):
    """Summarize paired quality results using descriptive statistics."""

    # تحديد مقاييس الجودة الأربعة المعتمدة للإجابة عن السؤال البحثي الثاني.
    # Define the four quality metrics used to answer the second research question.
    
    metrics = [
        "n_changed_features",
        "plausibility_ratio",
        "robust_l1",
        "defect_probability",
    ]

    # إنشاء قائمة لتخزين نتائج التحليل الإحصائي لكل مقياس في كل مشروع.
    # Create a list to store statistical results for each metric and project.
    
    rows = []

    # المرور على المشاريع وتحليل مقاييس الجودة الأربعة لكل مشروع.
    # Go through each project and analyze its four quality metrics.
    
    for project, paired_df in project_pairs.items():
        for metric in metrics:
            
            # استخراج قيم مقياس الجودة لكلتا الطريقتين وتحويلها إلى مصفوفتين عدديتين.
            # Get the quality values for both methods and convert them to numeric arrays.
            
            proposed = pd.to_numeric(
                paired_df[
                    f"proposed_{metric}"
                ],
                errors="raise",
            ).to_numpy(
                dtype=float
            )

            dice = pd.to_numeric(
                paired_df[
                    f"dice_{metric}"
                ],
                errors="raise",
            ).to_numpy(
                dtype=float
            )

            # التأكد من وجود مقارنات مزدوجة ومن تساوي عدد القيم في الطريقتين.
            # Check that paired results exist and that both methods have the same number of values.
            
            if len(proposed) == 0:
                raise ValueError(
                    f"{project}: paired quality table is empty."
                )

            if len(proposed) != len(dice):
                raise ValueError(
                    f"{project}: paired quality lengths differ."
                )

            # تسجيل عدد السجلات المشتركة ووسيط كل مقياس لكل طريقة.
            # Record the number of shared-success commits and each method median.

            rows.append(
                {
                    # تسجيل اسم المشروع ومقياس الجودة وعدد المقارنات المزدوجة.
                    # Record the project, quality metric, and number of paired comparisons.
                    
                    "project":
                        project,

                    "metric":
                        metric,

                    "n_pairs":
                        int(
                            len(
                                proposed
                            )
                        ),
                    "proposed_median":
                        float(
                            np.median(
                                proposed
                            )
                        ),

                    "dice_median":
                        float(
                            np.median(
                                dice
                            )
                        ),

                }
            )

    # إرجاع جدول نتائج الجودة الوصفية.
    # Return the descriptive quality results table.

    return pd.DataFrame(rows)
