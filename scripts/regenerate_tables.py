"""Regenerate manuscript tables from frozen raw result files."""

from pathlib import Path

import pandas as pd

# إعادة إنتاج جدول النتائج الرئيسي من نتائج السجلات المجمدة.
# Regenerate the main results table from frozen commit-level results.

# RQ1 and RQ3: إعادة إنتاج نتائج التغطية الأساسية ونتائج DiCE-All الثانوية.
# RQ1 and RQ3: Regenerate primary coverage and secondary DiCE-All results.
# Output: main_results.csv through write_regenerated_tables()

def build_main_results_table(
    r_root,
):
    """Build the manuscript main-results table from commit-level files."""

    # تحويل مسار مجلد النتائج إلى كائن Path لتسهيل بناء المسارات.
    # Convert the result directory to a Path object for building file paths.

    r_root = Path(
        r_root
    )

    # تحديد ملفات النتائج المجمدة لكل مشروع وطريقة مستخدمة في الجدول الرئيسي.
    # Select the frozen result files for each project and method in the main table.
    
    inputs = [
        (
            "OpenStack",
            "Proposed-Strict",
            r_root
            / "Step_01_Proposed_Strict"
            / "openstack_proposed_strict_commit_level.csv",
        ),
        (
            "Qt",
            "Proposed-Strict",
            r_root
            / "Step_01_Proposed_Strict"
            / "qt_proposed_strict_commit_level.csv",
        ),
        (
            "OpenStack",
            "DiCE-Strict",
            r_root
            / "Step_02_DiCE_Strict"
            / "openstack_dice_strict_commit_level.csv",
        ),
        (
            "Qt",
            "DiCE-Strict",
            r_root
            / "Step_02_DiCE_Strict"
            / "qt_dice_strict_commit_level.csv",
        ),
        (
            "OpenStack",
            "DiCE-All",
            r_root
            / "Step_03_DiCE_All"
            / "openstack_dice_all_commit_level.csv",
        ),
        (
            "Qt",
            "DiCE-All",
            r_root
            / "Step_03_DiCE_All"
            / "qt_dice_all_commit_level.csv",
        ),
    ]

    # تجهيز قائمة النتائج والمرور على ملفات كل مشروع وطريقة.
    # التأكد من وجود كل ملف قبل قراءة بياناته.
    # Prepare the result list and go through each project and method file.
    # Check that each file exists before reading its data.
    
    rows = []

    for project, method, path in inputs:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing frozen raw result: {path}"
            )

        # قراءة نتائج السجلات مع المحافظة على الدقة العددية للقيم المحفوظة.
        # Read the commit results while preserving floating-point precision.
        
        commits = pd.read_csv(
            path,
            float_precision="round_trip",
        )

        # تحديد الأعمدة اللازمة لحساب التغطية ومقاييس جودة الاقتراحات.
        # إيقاف التنفيذ إذا كانت أي أعمدة مطلوبة مفقودة.
        # Define the columns needed for coverage and candidate quality metrics.
        # Stop if any required columns are missing.
        
        required_columns = {
            "project",
            "method",
            "success",
            "best_n_changes",
            "best_plausibility_ratio",
            "best_robust_l1",
            "best_defect_probability",
        }

        missing_columns = (
            required_columns
            - set(
                commits.columns
            )
        )

        if missing_columns:
            raise ValueError(
                f"{path.name} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        # تحديد السجلات التي نجحت في الحصول على اقتراح قابل للاستخدام.
        # استخراج نتائج السجلات الناجحة لحساب مقاييس الجودة.
        # Identify commits that have at least one usable candidate.
        # Select successful commits to calculate quality metrics.
        
        success = commits[
            "success"
        ].astype(
            bool
        )

        successful = commits[
            success
        ]

        # حساب العدد الكلي للسجلات وعدد السجلات التي نجحت فيها عملية Recourse.
        # Count all commits and the commits with successful recourse.
        
        n_commits = len(
            commits
        )

        successful_commits = int(
            success.sum()
        )

        # تسجيل نتائج المشروع والطريقة وأعداد السجلات ونسبة التغطية.
        # Record the project, method, commit counts, and coverage percentage.

        
        rows.append(
            {
                "project":
                    project,

                "method":
                    method,

                "n_commits":
                    n_commits,

                "successful_commits":
                    successful_commits,

                "usable_commit_coverage_pct":
                    100.0
                    * successful_commits
                    / n_commits,


                # حساب وسيط مقاييس أفضل اقتراح قابل للاستخدام لكل سجل ناجح.
                # Calculate the median best-candidate quality metrics for successful commits.
                
                "median_best_n_changes":
                    float(
                        successful[
                            "best_n_changes"
                        ].median()
                    ),

                "median_best_plausibility_ratio":
                    float(
                        successful[
                            "best_plausibility_ratio"
                        ].median()
                    ),

                "median_best_robust_l1":
                    float(
                        successful[
                            "best_robust_l1"
                        ].median()
                    ),

                "median_best_defect_probability":
                    float(
                        successful[
                            "best_defect_probability"
                        ].median()
                    ),
            }
        )

    # تحويل النتائج المجمعة إلى جدول واحد وإرجاعه.
    # Convert the collected results into one table and return it.
    
    return pd.DataFrame(
        rows
    )


# إعادة إنتاج المقارنة المزدوجة للتغطية بين Proposed-Strict وDiCE-Strict.
# Regenerate paired coverage results for Proposed-Strict and DiCE-Strict.

# RQ1 - Step 01: بداية تحليل السؤال البحثي الأول.
# قراءة نتائج Proposed-Strict وDiCE-Strict المجمدة لكل مشروع.
# RQ1 - Step 01: Start the primary usable commit coverage analysis.
# Read the frozen Proposed-Strict and DiCE-Strict results for each project.
# Next: src/cpit601_recourse/statistics.py -> summarize_paired_binary_outcome()

def build_primary_paired_coverage_table(
    r_root,
):
    """Build Proposed-Strict vs DiCE-Strict paired coverage statistics."""

    # استيراد دالة حساب التغطية وفرق التغطية وفترة الثقة واختبار McNemar.
    # Import the function for coverage, coverage difference, confidence interval, and McNemar test.

    from cpit601_recourse.statistics import (
        summarize_paired_binary_outcome,
    )

    # تجهيز مسار مجلد النتائج المجمدة.
    # Prepare the frozen results directory path.

    r_root = Path(
        r_root
    )

    # تحديد ملفات نتائج الطريقتين في كل مشروع للمقارنة الأساسية.
    # Select the result files for both methods in each project for the primary comparison.

    inputs = [
        (
            "OpenStack",
            r_root
            / "Step_01_Proposed_Strict"
            / "openstack_proposed_strict_commit_level.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "openstack_dice_strict_commit_level.csv",
        ),
        (
            "Qt",
            r_root
            / "Step_01_Proposed_Strict"
            / "qt_proposed_strict_commit_level.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "qt_dice_strict_commit_level.csv",
        ),
    ]

    # تهيئة قائمة لتجميع نتائج التغطية لكل مشروع.
    # Create a list to collect coverage results for each project.

    rows = []

    # المرور على المشاريع وقراءة نتائج الطريقتين مع المحافظة على الدقة العددية.
    # Go through the projects and read both method results while preserving numeric precision.

    for project, proposed_path, dice_path in inputs:
        proposed = pd.read_csv(
            proposed_path,
            float_precision="round_trip",
        )

        dice = pd.read_csv(
            dice_path,
            float_precision="round_trip",
        )

        # إجراء المقارنة المزدوجة باستخدام البذرة 42 و100000 عينة Bootstrap.
        # Run the paired comparison using seed 42 and 100000 bootstrap samples.

        summary = summarize_paired_binary_outcome(
            proposed,
            dice,
            bootstrap_seed=42,
            bootstrap_replicates=100000,
        )

        # إضافة اسم المشروع ونتائج المقارنة إلى القائمة.
        # Add the project name and paired comparison results to the list.

        rows.append(
            {
                "project":
                    project,
                **summary,
            }
        )

    # إرجاع جدول نتائج التغطية المزدوجة للمشاريع.
    # Return the paired coverage results table for the projects.

    return pd.DataFrame(
        rows
    )


# إعادة إنتاج المقارنة المزدوجة لجودة أفضل الاقتراحات القابلة للاستخدام.
# Regenerate the paired quality comparison of the best usable candidates.

# RQ2 - Step 01: بداية تحليل السؤال البحثي الثاني.
# تجهيز نتائج السجلات والاقتراحات المجمدة للمقارنة بين الطريقتين.
# RQ2 - Step 01: Start the recourse quality analysis.
# Prepare frozen commit-level and candidate-level results for both methods.
# Next: RQ2 - Step 02 in this file -> prepare_quality_commit_table()

def build_primary_paired_quality_table(
    r_root,
):
    """Build Proposed-Strict vs DiCE-Strict paired quality statistics."""

    
    # استيراد دوال تجهيز حالات النجاح المشترك وتحليل مقاييس الجودة.
    # Import the functions for preparing both-success pairs and analyzing quality metrics.

    from cpit601_recourse.statistics import (
        build_both_success_quality_pairs,
        summarize_paired_quality,
    )

    # تجهيز مسار مجلد النتائج المجمدة.
    # Prepare the frozen results directory path.

    r_root = Path(
        r_root
    )

    # تحديد ترتيب معايير الجودة: عدد التغييرات ثم PR ثم Robust L1 ثم احتمالية العيوب.
    # Set the ranking order: number of changes, PR, robust L1, and defect probability.

    ranking = [
        "n_changed_features",
        "plausibility_ratio",
        "robust_l1",
        "defect_probability",
    ]

    # ربط أعمدة مقاييس أفضل اقتراح بأعمدة نتائج الاقتراحات الفردية.
    # Match the best-candidate metric columns with the individual candidate columns.

    metric_columns = {
        "best_n_changes":
            "n_changed_features",
        "best_plausibility_ratio":
            "plausibility_ratio",
        "best_robust_l1":
            "robust_l1",
        "best_defect_probability":
            "defect_probability",
    }

    # تجهيز نتائج أفضل اقتراح قابل للاستخدام لكل سجل من النتائج المجمدة.
    # Prepare the best usable candidate results for each commit from frozen data.

    # RQ2 - Step 02: اختيار أفضل اقتراح قابل للاستخدام لكل سجل حسب الترتيب الموحد.
    # RQ2 - Step 02: Select the best usable candidate for each commit using the common ranking.
    # Next: Return to build_primary_paired_quality_table()
    # Then: src/cpit601_recourse/statistics.py -> build_both_success_quality_pairs()

    def prepare_quality_commit_table(
        commit_path,
        cf_path,
    ):
        # قراءة نتائج السجلات والاقتراحات باستخدام معرفات Commit نصية.
        # Read commit and candidate results using string commit IDs.

        commits = pd.read_csv(
            commit_path,
            dtype={
                "commit_id": str,
            },
            float_precision="round_trip",
        )

        cfs = pd.read_csv(
            cf_path,
            dtype={
                "commit_id": str,
            },
        )

        # اختيار الاقتراحات التي اجتازت جميع شروط قابلية الاستخدام فقط.
        # Select only candidates that passed all usability checks.

        usable = cfs[
            cfs[
                "usable"
            ].astype(
                bool
            )
        ].copy()

        # ترتيب الاقتراحات حسب معرف السجل ومعايير الجودة تصاعديًا واختيار أول اقتراح لكل سجل.
        # Sort by commit ID and ascending quality metrics, then select the first candidate for each commit.

        best = (
            usable.sort_values(
                by=[
                    "commit_id",
                    *ranking,
                ],
                ascending=True,
                kind="mergesort",
            )
            .groupby(
                "commit_id",
                sort=False,
                as_index=False,
            )
            .head(
                1
            )
            .set_index(
                "commit_id"
            )
        )

        # نسخ نتائج السجلات دون تعديل الجدول الأصلي.
        # Copy the commit results without changing the original table.

        prepared = commits.copy()

        # ربط مقاييس أفضل اقتراح بمعرف السجل؛ تبقى القيم مفقودة إذا لم يوجد اقتراح قابل للاستخدام.
        # Match the best-candidate metrics by commit ID. Values are missing when no usable candidate exists.

        for target_column, source_column in metric_columns.items():
            prepared[
                target_column
            ] = prepared[
                "commit_id"
            ].map(
                best[
                    source_column
                ]
            )

        # إرجاع نتائج السجلات بعد تحديث مقاييس أفضل اقتراح.
        # Return commit results with updated best-candidate metrics.

        return prepared

    # تحديد ملفات نتائج السجلات والاقتراحات للطريقتين في كل مشروع.
    # Select commit-level and candidate-level files for both methods in each project.

    project_inputs = [
        (
            "OpenStack",
            r_root
            / "Step_01_Proposed_Strict"
            / "openstack_proposed_strict_commit_level.csv",
            r_root
            / "Step_01_Proposed_Strict"
            / "openstack_proposed_strict_cf_level.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "openstack_dice_strict_commit_level.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "openstack_dice_strict_cf_level.csv",
        ),
        (
            "Qt",
            r_root
            / "Step_01_Proposed_Strict"
            / "qt_proposed_strict_commit_level.csv",
            r_root
            / "Step_01_Proposed_Strict"
            / "qt_proposed_strict_cf_level.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "qt_dice_strict_commit_level.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "qt_dice_strict_cf_level.csv",
        ),
    ]

    # إنشاء قاموس لتخزين المقارنات المزدوجة لكل مشروع.
    # Create a dictionary to store paired quality results by project.

    project_pairs = {}

    # المرور على ملفات كل مشروع وتجهيز مقاييس أفضل اقتراح للطريقتين.
    # Go through each project and prepare best-candidate metrics for both methods.

    for (
        project,
        proposed_commit_path,
        proposed_cf_path,
        dice_commit_path,
        dice_cf_path,
    ) in project_inputs:
        proposed = prepare_quality_commit_table(
            proposed_commit_path,
            proposed_cf_path,
        )

        dice = prepare_quality_commit_table(
            dice_commit_path,
            dice_cf_path,
        )

        # اختيار السجلات التي نجحت فيها الطريقتان وتجهيز المقارنة المزدوجة.
        # Select commits where both methods succeeded and prepare paired comparisons.

        project_pairs[
            project
        ] = build_both_success_quality_pairs(
            proposed,
            dice,
        )

    # إجراء التحليل الإحصائي للجودة باستخدام البذرة 42 و100000 عينة Bootstrap.
    # Run the quality analysis using seed 42 and 100000 bootstrap samples.

    return summarize_paired_quality(
        project_pairs,
        bootstrap_seed=42,
        bootstrap_replicates=100000,
    )






# تحليل تغير نجاح السجلات عند الانتقال من Strict إلى Extended وفحص دور ent في الاقتراحات المعادة.
# Analyze commit success from Strict to Extended and check the role of ent in returned candidates.

# RQ3 - Step 04: تحليل تغير حالة نجاح كل سجل عند توسيع قناع التدخل.
# فحص وجود اقتراحات قابلة للاستخدام تغير خاصية ent أو لا تغيرها.
# RQ3 - Step 04: Analyze changes in commit success after expanding the mask.
# Check usable candidates with and without changes to ent.
# Next: Return to build_strict_to_extended_tables() for RQ3 - Step 05.

def _build_strict_to_extended_transition(
    strict_commit_path,
    extended_commit_path,
    extended_cf_path,
):
    """Build one Strict-to-Extended commit transition table."""

    # قراءة نتائج Strict وExtended ونتائج اقتراحات Extended مع المحافظة على معرفات السجلات والدقة العددية.
    # Read Strict and Extended commit results and Extended candidates, preserving commit IDs and numeric precision.

    strict = pd.read_csv(
        strict_commit_path,
        dtype={
            "commit_id": str,
        },
        float_precision="round_trip",
    )

    extended = pd.read_csv(
        extended_commit_path,
        dtype={
            "commit_id": str,
        },
        float_precision="round_trip",
    )

    cfs = pd.read_csv(
        extended_cf_path,
        dtype={
            "commit_id": str,
        },
        float_precision="round_trip",
    )

    # التحقق من تطابق معرفات السجلات وترتيبها في الإعدادين.
    # Check that commit IDs and their order match in both configurations.

    assert strict[
        "commit_id"
    ].tolist() == extended[
        "commit_id"
    ].tolist()

    # اختيار الاقتراحات القابلة للاستخدام في إعداد Extended.
    # Select usable candidates from the Extended configuration.

    usable = cfs[
        cfs[
            "usable"
        ].astype(
            bool
        )
    ].copy()

    # تجهيز أسماء الخصائص المتغيرة كنصوص واستبدال القيم المفقودة بنص فارغ.
    # Prepare changed feature names as text and replace missing values with an empty string.

    changed_text = usable[
        "changed_features"
    ].fillna(
        ""
    ).astype(
        str
    )

    # تحديد الاقتراحات التي تغير خاصية ent كاسم مستقل وليس جزءًا من اسم آخر.
    # Find candidates that change ent as a separate feature name, not part of another name.

    usable[
        "_ent_changed"
    ] = changed_text.str.contains(
        r"(?:^|[^A-Za-z0-9_])ent(?:[^A-Za-z0-9_]|$)",
        regex=True,
    )

    # تحديد السجلات التي لها اقتراح قابل للاستخدام واحد على الأقل يغير ent.
    # Find commits with at least one usable candidate that changes ent.

    # RQ3 - Step 04A: تحديد السجلات التي تحتوي على اقتراحات قابلة للاستخدام تغير ent.
    # التمييز بينها وبين السجلات التي تحتوي على اقتراحات لا تغير ent.
    # RQ3 - Step 04A: Identify commits with usable candidates that change ent.
    # Also identify commits with usable candidates that do not change ent.
    # Next: Analyze the extended_only commit transitions in this function.

    ent_by_commit = usable.groupby(
        "commit_id"
    )[
        "_ent_changed"
    ].any()

    # تحديد السجلات التي لها اقتراح قابل للاستخدام واحد على الأقل لا يغير ent.
    # Find commits with at least one usable candidate that does not change ent.

    non_ent_by_commit = (
        usable.assign(
            _non_ent_cf=~usable[
                "_ent_changed"
            ]
        )
        .groupby(
            "commit_id"
        )[
            "_non_ent_cf"
        ]
        .any()
    )

    # إنشاء جدول يربط معرف كل سجل بنتيجة نجاحه في Strict وExtended.
    # Create a table with each commit ID and its success results in Strict and Extended.

    result = pd.DataFrame(
        {
            "commit_id":
                strict[
                    "commit_id"
                ],

            "strict_success":
                strict[
                    "success"
                ].astype(
                    bool
                ),

            "extended_success":
                extended[
                    "success"
                ].astype(
                    bool
                ),
        }
    )

    # تهيئة حالة الانتقال إلى فشل الإعدادين ثم تحديث الحالات حسب النجاح.
    # Set the initial transition to failure in both configurations, then update it using success results.

    result[
        "transition"
    ] = "both_fail"

    # تسجيل السجلات الناجحة في الإعدادين.
    # Mark commits that succeed in both configurations.

    result.loc[
        result[
            "strict_success"
        ]
        &
        result[
            "extended_success"
        ],
        "transition",
    ] = "both_success"

    # تسجيل السجلات الناجحة في Strict فقط.
    # Mark commits that succeed only in Strict.

    result.loc[
        result[
            "strict_success"
        ]
        &
        ~result[
            "extended_success"
        ],
        "transition",
    ] = "strict_only"

    # تسجيل السجلات الناجحة في Extended فقط.
    # Mark commits that succeed only in Extended.

    result.loc[
        ~result[
            "strict_success"
        ]
        &
        result[
            "extended_success"
        ],
        "transition",
    ] = "extended_only"

    # ربط وجود اقتراحات تغير ent أو لا تغيره بكل سجل؛ غياب المطابقة يعطي False.
    # Match each commit with usable candidates that change or do not change ent. Missing matches give False.

    result[
        "any_usable_ent_cf"
    ] = result[
        "commit_id"
    ].map(
        ent_by_commit
    ).eq(
        True
    )

    result[
        "any_usable_non_ent_cf"
    ] = result[
        "commit_id"
    ].map(
        non_ent_by_commit
    ).eq(
        True
    )

    # تحديد السجلات التي حققت النجاح في Extended فقط.
    # Identify commits that succeeded only in Extended.

    extended_only = (
        result[
            "transition"
        ]
        == "extended_only"
    )

    # تحديد السجلات المكتسبة التي لها اقتراح قابل للاستخدام يغير ent.
    # Identify gained commits with a usable candidate that changes ent.

    result[
        "extended_only_with_ent"
    ] = (
        extended_only
        &
        result[
            "any_usable_ent_cf"
        ]
    )

    # تحديد السجلات المكتسبة التي لها اقتراح قابل للاستخدام لا يغير ent.
    # Identify gained commits with a usable candidate that does not change ent.

    result[
        "extended_only_with_non_ent"
    ] = (
        extended_only
        &
        result[
            "any_usable_non_ent_cf"
        ]
    )

    # تحديد السجلات المكتسبة التي تغير جميع اقتراحاتها القابلة للاستخدام المعادة ent؛ لا يثبت ذلك عدم وجود بدائل أخرى.
    # Identify gained commits where all returned usable candidates change ent. This does not prove that other alternatives do not exist.

    result[
        "extended_only_ent_only_among_returned_usable"
    ] = (
        extended_only
        &
        result[
            "any_usable_ent_cf"
        ]
        &
        ~result[
            "any_usable_non_ent_cf"
        ]
    )

    # إرجاع جدول انتقال النجاح ومؤشرات استخدام ent لكل سجل.
    # Return the success transition table and ent indicators for each commit.

    return result



# إعادة إنتاج جداول الانتقال والملخصات من Strict إلى Extended لكل طريقة ومشروع.
# Regenerate Strict-to-Extended transition and summary tables for each method and project.

# RQ3 - Step 03: بداية تحليل أثر توسيع قناع التدخل من Strict إلى Extended.
# قراءة النتائج المجمدة لكل طريقة ومشروع.
# RQ3 - Step 03: Start the analysis of expanding the intervention mask.
# Read frozen Strict and Extended results for each method and project.
# Next: RQ3 - Step 04 in this file -> _build_strict_to_extended_transition()

def build_strict_to_extended_tables(
    r_root,
):
    """Build secondary Strict-to-Extended transition and summary tables."""

    # تجهيز مسار مجلد النتائج المجمدة.
    # Prepare the frozen results directory path.

    r_root = Path(
        r_root
    )

    # تحديد ملفات Strict وExtended وأسماء جداول الانتقال لكل مشروع وطريقة.
    # Select Strict and Extended files and transition table names for each project and method.

    cases = [
        (
            "OpenStack",
            "Proposed",
            "openstack_proposed_strict_to_extended_transitions.csv",
            r_root
            / "Step_01_Proposed_Strict"
            / "openstack_proposed_strict_commit_level.csv",
            r_root
            / "Step_05_Proposed_Extended"
            / "openstack_proposed_extended_commit_level.csv",
            r_root
            / "Step_05_Proposed_Extended"
            / "openstack_proposed_extended_cf_level.csv",
        ),
        (
            "Qt",
            "Proposed",
            "qt_proposed_strict_to_extended_transitions.csv",
            r_root
            / "Step_01_Proposed_Strict"
            / "qt_proposed_strict_commit_level.csv",
            r_root
            / "Step_05_Proposed_Extended"
            / "qt_proposed_extended_commit_level.csv",
            r_root
            / "Step_05_Proposed_Extended"
            / "qt_proposed_extended_cf_level.csv",
        ),
        (
            "OpenStack",
            "DiCE",
            "openstack_dice_strict_to_extended_transitions.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "openstack_dice_strict_commit_level.csv",
            r_root
            / "Step_04_DiCE_Extended"
            / "openstack_dice_extended_commit_level.csv",
            r_root
            / "Step_04_DiCE_Extended"
            / "openstack_dice_extended_cf_level.csv",
        ),
        (
            "Qt",
            "DiCE",
            "qt_dice_strict_to_extended_transitions.csv",
            r_root
            / "Step_02_DiCE_Strict"
            / "qt_dice_strict_commit_level.csv",
            r_root
            / "Step_04_DiCE_Extended"
            / "qt_dice_extended_commit_level.csv",
            r_root
            / "Step_04_DiCE_Extended"
            / "qt_dice_extended_cf_level.csv",
        ),
    ]

    # تهيئة قاموس جداول الانتقال وقائمة صفوف الملخص.
    # Prepare a dictionary of transition tables and a list of summary rows.

    transitions = {}
    summary_rows = []

    # المرور على جميع حالات المقارنة وتجهيز جدول انتقال لكل حالة.
    # Go through all comparison cases and build a transition table for each case.

    for (
        project,
        method,
        filename,
        strict_path,
        extended_path,
        extended_cf_path,
    ) in cases:
        transition = _build_strict_to_extended_transition(
            strict_path,
            extended_path,
            extended_cf_path,
        )

        # حفظ جدول الانتقال باسم الملف المحدد.
        # Store the transition table using its selected file name.

        transitions[
            filename
        ] = transition

        # حساب عدد السجلات وأعداد النجاح في Strict وExtended.
        # Count all commits and successful commits in Strict and Extended.

        n_commits = len(
            transition
        )

        strict_success = int(
            transition[
                "strict_success"
            ].sum()
        )

        extended_success = int(
            transition[
                "extended_success"
            ].sum()
        )

        # تحديد السجلات التي نجحت في Extended فقط.
        # Identify commits that succeeded only in Extended.

        extended_only = (
            transition[
                "transition"
            ]
            == "extended_only"
        )

        # إضافة ملخص للمشروع والطريقة وأعداد السجلات ونسب التغطية.
        # Add a summary of the project, method, commit counts, and coverage rates.

        # RQ3 - Step 05: تلخيص التغطية وفرق التغطية وحالات الانتقال لكل طريقة ومشروع.
        # تسجيل حالات النجاح الإضافية المرتبطة بالاقتراحات التي تغير ent أو لا تغيرها.
        # RQ3 - Step 05: Summarize coverage, coverage differences, and commit transitions.
        # Record gained commits with usable candidates with or without ent changes.
        # Next: write_regenerated_tables() in this file.

        summary_rows.append(
            {
                "project":
                    project,

                "method":
                    method,

                "n_commits":
                    n_commits,

                "strict_success":
                    strict_success,

                "strict_coverage_pct":
                    100.0
                    * strict_success
                    / n_commits,

                "extended_success":
                    extended_success,

                "extended_coverage_pct":
                    100.0
                    * extended_success
                    / n_commits,

                # حساب فرق التغطية بالنقاط المئوية بطرح Strict من Extended.
                # Calculate the coverage difference in percentage points by subtracting Strict from Extended.

                "delta_coverage_pp":
                    100.0
                    * (
                        extended_success
                        - strict_success
                    )
                    / n_commits,

                # حساب أعداد حالات الانتقال الأربع بين النجاح والفشل.
                # Count the four success and failure transition cases.

                "both_success":
                    int(
                        (
                            transition[
                                "transition"
                            ]
                            == "both_success"
                        ).sum()
                    ),

                "strict_only":
                    int(
                        (
                            transition[
                                "transition"
                            ]
                            == "strict_only"
                        ).sum()
                    ),

                "extended_only":
                    int(
                        extended_only.sum()
                    ),

                "both_fail":
                    int(
                        (
                            transition[
                                "transition"
                            ]
                            == "both_fail"
                        ).sum()
                    ),

                # حساب السجلات الناجحة في Extended التي لها اقتراحات قابلة للاستخدام مع تغيير ent أو بدونه.
                # Count successful Extended commits with usable candidates that change or do not change ent.

                "extended_success_with_any_usable_ent_cf":
                    int(
                        (
                            transition[
                                "extended_success"
                            ]
                            &
                            transition[
                                "any_usable_ent_cf"
                            ]
                        ).sum()
                    ),

                "extended_success_with_any_usable_non_ent_cf":
                    int(
                        (
                            transition[
                                "extended_success"
                            ]
                            &
                            transition[
                                "any_usable_non_ent_cf"
                            ]
                        ).sum()
                    ),

                # حساب مؤشرات استخدام ent للسجلات المكتسبة في Extended فقط.
                # Count ent usage indicators for commits gained only in Extended.

                "gained_commits_with_any_usable_ent_cf":
                    int(
                        transition[
                            "extended_only_with_ent"
                        ].sum()
                    ),

                "gained_commits_with_any_usable_non_ent_cf":
                    int(
                        transition[
                            "extended_only_with_non_ent"
                        ].sum()
                    ),

                "gained_commits_ent_only_among_returned_usable":
                    int(
                        transition[
                            "extended_only_ent_only_among_returned_usable"
                        ].sum()
                    ),
            }
        )

    # تحويل صفوف الملخص إلى جدول موحد.
    # Convert the summary rows into one table.

    summary = pd.DataFrame(
        summary_rows
    )

    # إرجاع جدول الملخص وجداول الانتقال التفصيلية.
    # Return the summary table and detailed transition tables.

    return summary, transitions



# إعادة إنتاج جداول النتائج وحفظها بصيغة CSV دون تعديل ملفات النتائج الأصلية.
# Regenerate result tables and save them as CSV files without changing the original results.

def write_regenerated_tables(
    r_root,
    output_dir,
):
    """Regenerate and write validated manuscript tables."""

    # تجهيز مساري النتائج والمخرجات وإنشاء مجلد المخرجات عند الحاجة.
    # Prepare the result and output paths and create the output directory if needed.

    r_root = Path(
        r_root
    )

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # إعادة إنتاج جدول النتائج الرئيسي وجدولي التغطية والجودة للمقارنة الأساسية.
    # Regenerate the main results and the primary coverage and quality tables.

    main_results = build_main_results_table(
        r_root
    )

    paired_coverage = build_primary_paired_coverage_table(
        r_root
    )

    paired_quality = build_primary_paired_quality_table(
        r_root
    )

    # إعادة إنتاج ملخص Strict وExtended وجداول الانتقال التفصيلية.
    # Regenerate the Strict-to-Extended summary and detailed transition tables.

    (
        extended_summary,
        transition_tables,
    ) = build_strict_to_extended_tables(
        r_root
    )

    # ربط جداول النتائج بأسماء ملفات CSV وإضافة جداول الانتقال.
    # Match result tables with CSV file names and add the transition tables.

    outputs = {
        "main_results.csv":
            main_results,

        # RQ1 - Step 05: تحديد جدول نتائج التغطية المزدوجة لحفظه.
        # RQ1 - Step 05: Select the paired coverage table for export.
        # Output: primary_paired_coverage.csv
        # Manuscript: Section 5.1 and Table 6 (coverage results).
        
        "primary_paired_coverage.csv":
            paired_coverage,

        # RQ2 - Step 06: تحديد جدول نتائج تحليل الجودة لحفظه.
        # RQ2 - Step 06: Select the paired quality table for export.
        # Output: primary_paired_quality.csv
        # Manuscript: Section 5.2 and Table 7 (descriptive quality results).
        
        "primary_paired_quality.csv":
            paired_quality,

        # RQ3 - Step 06: تحديد ملخص المقارنة بين Strict وExtended لحفظه.
        # RQ3 - Step 06: Select the Strict-to-Extended summary for export.
        # Output: strict_to_extended_summary.csv
        # Manuscript: Secondary configuration results.
        
        "strict_to_extended_summary.csv":
            extended_summary,
    }

    # RQ3 - Step 06A: إضافة جداول انتقال حالات النجاح لكل مشروع وطريقة.
    # RQ3 - Step 06A: Add the commit transition tables for each project and method.
    
    outputs.update(
        transition_tables
    )

    # تهيئة قائمة مسارات الملفات التي سيتم حفظها.
    # Create a list for the paths of saved files.

    written_paths = []

    
    # حفظ كل جدول في ملف CSV مستقل دون عمود فهرس وإضافة مساره إلى القائمة.
    # Save each table to its own CSV file without an index column and add its path to the list.

    for filename, table in outputs.items():
        path = (
            output_dir
            / filename
        )

        table.to_csv(
            path,
            index=False,
        )

        written_paths.append(
            path
        )

    # إرجاع مسارات جميع الجداول المحفوظة.
    # Return the paths of all saved tables.

    return written_paths



# قراءة خيارات تشغيل إعادة إنتاج الجداول من سطر الأوامر.
# Read table regeneration options from the command line.

def _parse_args():
    """Parse command-line arguments for table regeneration."""

    import argparse

    # إنشاء واجهة سطر الأوامر ووصف وظيفة البرنامج.
    # Create the command-line interface and describe the program.

    parser = argparse.ArgumentParser(
        description=(
            "Regenerate manuscript tables from frozen raw result files."
        )
    )

    # طلب مسار مجلد النتائج المجمدة؛ نحتفظ باسم الخيار للتوافق مع أوامر التشغيل السابقة.
    # Require the frozen results directory. Keep the option name compatible with earlier commands.

    parser.add_argument(
        "--r-root",
        required=True,
        help="Path to the frozen results directory.",
    )

    # طلب مسار مجلد حفظ الجداول المعاد إنتاجها.
    # Require the output directory for regenerated tables.

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for regenerated CSV tables.",
    )

    # إرجاع خيارات التشغيل بعد قراءتها والتحقق منها.
    # Return the parsed and validated command-line options.

    return parser.parse_args()


# تشغيل إعادة إنتاج الجداول من سطر الأوامر وعرض مسارات المخرجات.
# Run table regeneration from the command line and display output paths.

def main():
    """CLI entry point for deterministic table regeneration."""

    # قراءة خيارات التشغيل واستدعاء دالة إنشاء الجداول وحفظها.
    # Read the command-line options and call the function that builds and saves tables.

    args = _parse_args()

    written_paths = write_regenerated_tables(
        args.r_root,
        args.output_dir,
    )

    # عرض عدد الجداول المحفوظة ومساراتها.
    # Display the number of saved tables and their paths.

    print(
        f"Regenerated {len(written_paths)} tables."
    )

    for path in written_paths:
        print(
            path
        )


# تشغيل الدالة الرئيسية عند تنفيذ الملف مباشرة وليس عند استيراده.
# Run the main function when this file is executed directly, not when imported.

if __name__ == "__main__":
    main()
