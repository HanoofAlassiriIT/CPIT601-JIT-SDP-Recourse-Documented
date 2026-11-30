"""Statistical utilities for frozen commit-level recourse results."""

import numpy as np
import pandas as pd

from scipy.stats import binomtest

# حساب فترة ثقة 95% لمتوسط الفروق بين النتائج المزدوجة باستخدام Bootstrap.
# Calculate a 95% confidence interval for the mean paired difference using bootstrap.

def _paired_bootstrap_mean_ci(
    differences,
    seed=42,
    replicates=100000,
    confidence=0.95,
    batch_size=5000,
):
    """Paired bootstrap confidence interval for a mean difference."""

    # تحويل الفروق بين نتائج الطريقتين إلى مصفوفة عددية عشرية.
    # Convert the paired differences into an array of float values.
    
    values = np.asarray(
        differences,
        dtype=float,
    )

    # التأكد من أن الفروق مخزنة في مصفوفة أحادية البعد وغير فارغة.
    # Check that the differences form a non-empty one-dimensional array.
    
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(
            "differences must be a non-empty one-dimensional array."
        )

    # التأكد من أن عدد عينات Bootstrap أكبر من صفر.
    # Check that the number of bootstrap samples is greater than zero.
    
    if replicates <= 0:
        raise ValueError(
            "replicates must be positive."
        )

    # إنشاء مولد للأعداد العشوائية باستخدام البذرة المحددة، وقيمتها الافتراضية 42.
    # Create a random number generator using the given seed, which is 42 by default.
    
    rng = np.random.default_rng(
        seed
    )

    # إنشاء مصفوفة لتخزين متوسط الفروق الناتج من كل عينة Bootstrap.
    # Create an array to store the mean difference from each bootstrap sample.
    
    bootstrap_means = np.empty(
        replicates,
        dtype=float,
    )

    # إنشاء عينات Bootstrap على دفعات حتى الوصول إلى العدد المطلوب.
    # حجم الدفعة الافتراضي 5000 عينة لتقليل استهلاك الذاكرة.
    # Create bootstrap samples in batches until the required number is reached.
    # Use a default batch size of 5000 to reduce memory use.
    
    completed = 0

    while completed < replicates:
        current_batch = min(
            batch_size,
            replicates - completed,
        )

        # اختيار مواقع الفروق عشوائيًا مع السماح بتكرار اختيار الموقع نفسه.
        # تحتوي كل عينة على عدد فروق يساوي عدد السجلات الأصلية.
        # Randomly select difference indices with replacement.
        # Each sample has the same size as the original paired data.
        
        indices = rng.integers(
            0,
            len(values),
            size=(
                current_batch,
                len(values),
            ),
        )

        # استخراج الفروق المختارة وحساب متوسط كل عينة على حدة.
        # تخزين المتوسطات في المواقع المخصصة للدفعة الحالية.
        # Get the selected differences and calculate the mean of each sample.
        # Store the means in the positions for the current batch.
        
        bootstrap_means[
            completed:completed + current_batch
        ] = values[
            indices
        ].mean(
            axis=1
        )

        # تحديث عدد العينات التي تم إنشاؤها وحساب متوسطاتها.
        # Update the number of completed bootstrap samples.
        
        completed += current_batch

    # حساب مستوى الخطأ وتحديد الحدين السفلي والعلوي لفترة الثقة.
    # عند مستوى ثقة 95% نستخدم المئين 2.5 والمئين 97.5.
    # Calculate alpha and the lower and upper confidence limits.
    # For a 95% confidence interval, use the 2.5th and 97.5th percentiles.
    
    alpha = 1.0 - confidence

    lower = np.quantile(
        bootstrap_means,
        alpha / 2.0,
    )

    upper = np.quantile(
        bootstrap_means,
        1.0 - alpha / 2.0,
    )

    # إرجاع الحد السفلي والحد العلوي لفترة الثقة بصيغة عددية عشرية.
    # Return the lower and upper confidence limits as float values.
    
    return float(
        lower
    ), float(
        upper
    )

# مقارنة نجاح الطريقتين باستخدام النتائج المرتبطة بمعرفات السجلات نفسها.
# حساب نسبة التغطية وفرق التغطية وفترة الثقة واختبار McNemar.
# Compare the success of both methods using the same commit IDs.
# Calculate coverage, coverage difference, confidence interval, and McNemar test.

def summarize_paired_binary_outcome(
    proposed_commit_results,
    dice_commit_results,
    id_column="commit_id",
    success_column="success",
    bootstrap_seed=42,
    bootstrap_replicates=100000,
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

    # حساب فترة الثقة 95% لفرق التغطية باستخدام Paired Bootstrap.
    # تمرير البذرة العشوائية وعدد العينات إلى دالة Bootstrap.
    # Calculate a 95% confidence interval for the coverage difference using paired bootstrap.
    # Pass the random seed and number of samples to the bootstrap function.
    
    ci_low, ci_high = (
        _paired_bootstrap_mean_ci(
            differences,
            seed=bootstrap_seed,
            replicates=bootstrap_replicates,
        )
    )

    # حساب عدد السجلات التي نجحت فيها طريقة واحدة فقط.
    # يستخدم اختبار McNemar هذه الحالات التي تختلف فيها نتائج الطريقتين.
    # Count commits where only one method succeeded.
    # The McNemar test uses these pairs with different outcomes.
    
    discordant_pairs = (
        proposed_only
        + dice_only
    )

    # تعيين القيمة الاحتمالية إلى 1 إذا لم توجد حالات تختلف فيها نتائج الطريقتين.
    # Set the p-value to 1 if there are no discordant pairs.
    
    if discordant_pairs == 0:
        mcnemar_p = 1.0

    else:
        
        # إجراء اختبار McNemar الدقيق باستخدام الاختبار الثنائي ذي الطرفين.
        # تفترض فرضية العدم تساوي احتمال نجاح كل طريقة وحدها، أي 0.5.
        # Run the exact McNemar test using a two-sided binomial test.
        # Under the null hypothesis, each discordant outcome has a probability of 0.5.
        
        mcnemar_p = float(
            binomtest(
                proposed_only,
                n=discordant_pairs,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    # إرجاع نتائج المقارنة المزدوجة وأعداد النجاح والتغطية وفترة الثقة واختبار McNemar.
    # Return the paired comparison results, success counts, coverage, confidence interval, and McNemar test.
    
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
        "discordant_pairs": discordant_pairs,
        "proposed_coverage": proposed_coverage,
        "dice_coverage": dice_coverage,
        "delta_coverage": delta_coverage,
        
        # تحويل فرق التغطية من نسبة عشرية إلى نقاط مئوية بضربه في 100.
        # Convert the coverage difference into percentage points by multiplying by 100.
        
        "delta_coverage_pp": (
            100.0
            * delta_coverage
        ),
        "bootstrap_ci95_low": ci_low,
        "bootstrap_ci95_high": ci_high,
        
        # تحويل الحدين السفلي والعلوي لفترة الثقة إلى نقاط مئوية.
        # Convert both confidence interval limits into percentage points.
        
        "bootstrap_ci95_low_pp": (
            100.0
            * ci_low
        ),
        "bootstrap_ci95_high_pp": (
            100.0
            * ci_high
        ),
        
        # تسجيل القيمة الاحتمالية للاختبار والبذرة العشوائية وعدد عينات Bootstrap.
        # Record the test p-value, random seed, and number of bootstrap samples.
        
        "exact_mcnemar_two_sided_p": mcnemar_p,
        "bootstrap_seed": int(
            bootstrap_seed
        ),
        "bootstrap_replicates": int(
            bootstrap_replicates
        ),
    }

# تجهيز مقارنة مزدوجة لمقاييس أفضل اقتراح قابل للاستخدام في السجلات التي نجحت فيها الطريقتان.
# Build paired quality results for commits where both methods found a usable candidate.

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

        # حساب فرق مقياس الجودة لكل سجل بطرح قيمة DiCE من قيمة Proposed.
        # Calculate the paired quality difference by subtracting DiCE from Proposed.
        
        output[
            f"dice_{output_metric}"
        ] = pd.to_numeric(
            both_success[
                dice_column
            ],
            errors="raise",
        )

        output[
            f"diff_{output_metric}"
        ] = (
            output[
                f"proposed_{output_metric}"
            ]
            - output[
                f"dice_{output_metric}"
            ]
        )

    # إرجاع جدول المقارنات المزدوجة بعد إعادة ترقيم صفوفه.
    # Return the paired results table after resetting its row index.
    
    return output.reset_index(
        drop=True
    )

# حساب فترة ثقة 95% لوسيط الفروق المزدوجة باستخدام Bootstrap.
# Calculate a 95% confidence interval for the median paired difference using bootstrap.

def _paired_bootstrap_median_ci(
    differences,
    seed=42,
    replicates=100000,
    batch_size=5000,
):
    """Paired-bootstrap CI for the median paired difference."""

    # تحويل الفروق إلى مصفوفة عددية أحادية البعد والتحقق من عدم فراغها.
    # Convert the differences to a numeric array and check that it is one-dimensional and non-empty.
    
    values = np.asarray(
        differences,
        dtype=float,
    )

    if values.ndim != 1 or len(values) == 0:
        raise ValueError(
            "differences must be a non-empty one-dimensional array."
        )

    # التأكد من أن عدد عينات Bootstrap أكبر من صفر.
    # Check that the number of bootstrap samples is greater than zero.
    
    if replicates <= 0:
        raise ValueError(
            "replicates must be positive."
        )

    # إنشاء مولد عشوائي بالبذرة المحددة وتجهيز مصفوفة لتخزين الوسيط لكل عينة.
    # Create a random generator using the given seed and prepare an array for sample medians.
    
    rng = np.random.default_rng(
        seed
    )

    medians = np.empty(
        replicates,
        dtype=float,
    )

    # إنشاء عينات Bootstrap على دفعات لتقليل استهلاك الذاكرة.
    # Create bootstrap samples in batches to reduce memory use.
    
    completed = 0

    while completed < replicates:
        current_batch = min(
            batch_size,
            replicates - completed,
        )

        # اختيار مواقع الفروق عشوائيًا مع الإرجاع وبحجم يساوي حجم البيانات الأصلية.
        # Randomly sample difference indices with replacement using the original sample size.
        
        indices = rng.integers(
            0,
            len(values),
            size=(
                current_batch,
                len(values),
            ),
        )

        # حساب وسيط الفروق داخل كل عينة وتخزينه في مصفوفة النتائج.
        # Calculate the median difference for each sample and store it in the result array.
        
        medians[

        # تحديث عدد عينات Bootstrap التي تم الانتهاء من حساب وسيطها.
        # Update the number of completed bootstrap samples.
        
            completed:completed + current_batch
        ] = np.median(
            values[
                indices
            ],
            axis=1,
        )

        completed += current_batch

    # استخدام المئينين 2.5 و97.5 لوسيط العينات للحصول على فترة ثقة 95%.
    # Use the 2.5th and 97.5th percentiles of sample medians for a 95% confidence interval.
    
    lower, upper = np.quantile(
        medians,
        [
            0.025,
            0.975,
        ],
    )

    # إرجاع الحد السفلي والحد العلوي لفترة الثقة كقيم عددية عشرية.
    # Return the lower and upper confidence limits as float values.
    
    return float(
        lower
    ), float(
        upper
    )

# حساب حجم الأثر للمقارنات المزدوجة باستخدام الارتباط الرتبي الثنائي.
# Calculate the effect size using matched-pairs rank-biserial correlation.

def _matched_pairs_rank_biserial(
    differences,
):
    """Matched-pairs rank-biserial correlation."""

    # تحويل الفروق إلى مصفوفة عددية واستبعاد الفروق التي تساوي صفرًا.
    # Convert the differences to a numeric array and remove zero differences.
    
    diff = np.asarray(
        differences,
        dtype=float,
    )

    nonzero = diff[
        diff != 0
    ]

    # إرجاع حجم أثر يساوي صفرًا إذا كانت جميع الفروق تساوي صفرًا.
    # Return an effect size of zero if all differences are zero.
    
    if len(nonzero) == 0:
        return 0.0

    # ترتيب القيم المطلقة للفروق غير الصفرية من الأصغر إلى الأكبر.
    # إعطاء القيم المتساوية متوسط الرتب الخاصة بها.
    # Rank the absolute non-zero differences from smallest to largest.
    # Give tied values their average rank.
    
    ranks = (
        pd.Series(
            np.abs(
                nonzero
            )
        )
        .rank(
            method="average"
        )
        .to_numpy()
    )

    # حساب مجموع رتب الفروق الموجبة ومجموع رتب الفروق السالبة كل على حدة.
    # Calculate the rank sums for positive and negative differences separately.
    
    positive_rank_sum = float(
        ranks[
            nonzero > 0
        ].sum()
    )

    negative_rank_sum = float(
        ranks[
            nonzero < 0
        ].sum()
    )

    # جمع الرتب الموجبة والسالبة والتأكد من أن المقام لا يساوي صفرًا.
    # Add the positive and negative rank sums and check that the denominator is not zero.
    
    denominator = (
        positive_rank_sum
        + negative_rank_sum
    )

    if denominator == 0:
        return 0.0

    # حساب حجم الأثر بطرح مجموع الرتب السالبة من الموجبة والقسمة على مجموعهما.
    # Calculate the effect size by subtracting the negative rank sum from the positive rank sum.
    # Divide the result by the total rank sum.
    
    return float(
        (
            positive_rank_sum
            - negative_rank_sum
        )
        / denominator
    )

# تصحيح القيم الاحتمالية لمجموعة الاختبارات باستخدام طريقة Holm.
# Adjust a family of p-values using the Holm method.

def _holm_adjust(
    p_values,
):
    """Holm-adjust one family of p-values."""

    # تحويل القيم الاحتمالية إلى مصفوفة عددية عشرية.
    # Convert the p-values to an array of float values.
    
    p = np.asarray(
        p_values,
        dtype=float,
    )

    # تحديد ترتيب القيم الاحتمالية من الأصغر إلى الأكبر مع الاحتفاظ بمواقعها الأصلية.
    # Find the ascending order of p-values while keeping their original positions.
    
    order = np.argsort(
        p
    )

    # تجهيز مصفوفة للقيم المصححة وتهيئة أكبر قيمة مصححة سابقة بصفر.
    # Prepare an array for adjusted p-values and set the previous maximum to zero.
    
    adjusted_sorted = np.empty(
        len(p),
        dtype=float,
    )

    running_max = 0.0

    # المرور على القيم الاحتمالية المرتبة وحساب معامل التصحيح لكل قيمة.
    # Go through the sorted p-values and calculate the adjustment multiplier for each value.
    
    for rank_position, original_index in enumerate(
        order
    ):
        multiplier = (
            len(p)
            - rank_position
        )

        # ضرب القيمة الاحتمالية في عدد الاختبارات المتبقية.
        # تحديد القيمة المصححة الأولية بحد أقصى يساوي واحدًا.
        # Multiply the p-value by the number of remaining tests.
        # Limit the initial adjusted value to one.
        
        candidate = min(
            1.0,
            multiplier
            * p[
                original_index
            ],
        )

        # منع انخفاض القيمة المصححة عن أكبر قيمة مصححة سابقة.
        # Ensure the adjusted p-value is not lower than the previous maximum.
        
        running_max = max(
            running_max,
            candidate,
        )

        adjusted_sorted[
            rank_position
        ] = running_max

    # إعادة القيم الاحتمالية المصححة إلى ترتيب الاختبارات الأصلي.
    # Restore the adjusted p-values to the original test order.
    
    adjusted = np.empty(
        len(p),
        dtype=float,
    )

    for rank_position, original_index in enumerate(
        order
    ):
        adjusted[
            original_index
        ] = adjusted_sorted[
            rank_position
        ]

    # إرجاع القيم الاحتمالية المصححة بطريقة Holm.
    # Return the Holm-adjusted p-values.
    
    return adjusted

# إجراء التحليل الإحصائي المزدوج لمقاييس الجودة عبر المشاريع.
# حساب الوسيط وفترة الثقة واختبار Wilcoxon وحجم الأثر وتصحيح Holm.
# Perform paired statistical analysis of quality metrics across projects.
# Calculate medians, confidence intervals, Wilcoxon tests, effect sizes, and Holm adjustments.

def summarize_paired_quality(
    project_pairs,
    bootstrap_seed=42,
    bootstrap_replicates=100000,
):
    """Summarize the frozen paired quality family across projects."""

    # استيراد اختبار Wilcoxon للمقارنة بين نتائج الجودة المزدوجة.
    # Import the Wilcoxon test to compare paired quality results.
    
    from scipy.stats import wilcoxon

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

            # حساب الفرق بين قيم الطريقتين لكل سجل بطرح DiCE من Proposed.
            # Calculate the paired difference for each commit by subtracting DiCE from Proposed.
            
            differences = (
                proposed
                - dice
            )

            # إذا كانت جميع الفروق صفرًا، يتم تعيين إحصاء الاختبار إلى صفر والقيمة الاحتمالية إلى واحد.
            # If all differences are zero, set the test statistic to zero and the p-value to one.
            
            if np.all(
                differences == 0
            ):
                statistic = 0.0
                p_value = 1.0

            else:
                
                # إجراء اختبار Wilcoxon ثنائي الطرف للمقارنة بين قيم الطريقتين المزدوجة.
                # استبعاد الفروق الصفرية من الاختبار وعدم استخدام تصحيح الاستمرارية.
                # Run a two-sided Wilcoxon test on the paired method values.
                # Exclude zero differences and do not use continuity correction.
                
                result = wilcoxon(
                    proposed,
                    dice,
                    zero_method="wilcox",
                    correction=False,
                    alternative="two-sided",
                    method="auto",
                )

                # استخراج إحصاء اختبار Wilcoxon والقيمة الاحتمالية الناتجة.
                # Get the Wilcoxon test statistic and its p-value.
                
                statistic = float(
                    result.statistic
                )

                p_value = float(
                    result.pvalue
                )

            # حساب الربيع الأول والثالث لفروق الجودة المزدوجة لتوضيح توزيعها.
            # Calculate the first and third quartiles of the paired quality differences.
            
            q25, q75 = np.quantile(
                differences,
                [
                    0.25,
                    0.75,
                ],
            )

            # حساب فترة ثقة 95% لوسيط الفروق باستخدام Paired Bootstrap.
            # Calculate a 95% confidence interval for the median difference using paired bootstrap.
            
            ci_low, ci_high = (
                _paired_bootstrap_median_ci(
                    differences,
                    seed=bootstrap_seed,
                    replicates=bootstrap_replicates,
                )
            )

            # تسجيل نتائج التحليل الوصفي والإحصائي للمقياس الحالي في المشروع الحالي.
            # Store the descriptive and statistical results for the current metric and project.
            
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
                                differences
                            )
                        ),

                    # حساب وسيط المقياس لكل طريقة ووسيط الفروق المزدوجة بينهما.
                    # Calculate each method's median and the median of paired differences.
                    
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

                    "median_paired_difference":
                        float(
                            np.median(
                                differences
                            )
                        ),

                    # تسجيل الربيعين وحدود فترة الثقة لوسيط الفروق المزدوجة.
                    # Record the quartiles and confidence limits of the median paired difference.
                    
                    "paired_difference_q25":
                        float(
                            q25
                        ),

                    "paired_difference_q75":
                        float(
                            q75
                        ),

                    "median_difference_ci95_low":
                        ci_low,

                    "median_difference_ci95_high":
                        ci_high,

                    # حساب عدد الفروق السالبة والصفرية والموجبة لتوضيح اتجاه المقارنة.
                    # Count negative, zero, and positive differences to describe the comparison direction.
                    
                    "n_negative":
                        int(
                            np.sum(
                                differences < 0
                            )
                        ),

                    "n_zero":
                        int(
                            np.sum(
                                differences == 0
                            )
                        ),

                    "n_positive":
                        int(
                            np.sum(
                                differences > 0
                            )
                        ),

                    # تسجيل إحصاء Wilcoxon والقيمة الاحتمالية قبل التصحيح وحجم الأثر.
                    # Record the Wilcoxon statistic, raw p-value, and effect size.
                    
                    "wilcoxon_statistic":
                        statistic,

                    "wilcoxon_raw_p":
                        p_value,

                    "rank_biserial":
                        _matched_pairs_rank_biserial(
                            differences
                        ),
                }
            )

    # تحويل جميع نتائج التحليل إلى جدول واحد عبر المشاريع ومقاييس الجودة.
    # Convert all analysis results into one table across projects and quality metrics.
    
    results = pd.DataFrame(
        rows
    )

    # تطبيق تصحيح Holm على مجموعة القيم الاحتمالية لجميع المشاريع ومقاييس الجودة.
    # Apply the Holm adjustment to all p-values across projects and quality metrics.
    
    results[
        "holm_p_quality_family"
    ] = _holm_adjust(
        results[
            "wilcoxon_raw_p"
        ].to_numpy(
            dtype=float
        )
    )

    # تحديد النتائج الدالة إحصائيًا إذا كانت القيمة الاحتمالية المصححة أقل من 0.05.
    # Mark results as statistically significant if the adjusted p-value is below 0.05.
    
    results[
        "holm_significant_0_05"
    ] = (
        results[
            "holm_p_quality_family"
        ]
        < 0.05
    )

    # إرجاع جدول نتائج تحليل الجودة بعد تصحيح القيم الاحتمالية.
    # Return the quality analysis table after adjusting the p-values.
    
    return results



def build_runtime_pairs(
    proposed_commit_results,
    dice_commit_results,
    id_column="commit_id",
    runtime_column="runtime_seconds",
    expected_commit_ids=None,
):
    """Build exact paired per-query runtime observations."""

    proposed = proposed_commit_results.copy()
    dice = dice_commit_results.copy()

    required_columns = {
        id_column,
        runtime_column,
    }

    if not required_columns.issubset(
        proposed.columns
    ):
        raise ValueError(
            "Proposed results are missing required runtime columns."
        )

    if not required_columns.issubset(
        dice.columns
    ):
        raise ValueError(
            "DiCE results are missing required runtime columns."
        )

    proposed_ids = (
        proposed[
            id_column
        ]
        .astype(
            str
        )
        .tolist()
    )

    dice_ids = (
        dice[
            id_column
        ]
        .astype(
            str
        )
        .tolist()
    )

    if proposed_ids != dice_ids:
        raise ValueError(
            "Proposed and DiCE commit order must match exactly."
        )

    if expected_commit_ids is not None:
        expected_ids = [
            str(
                commit_id
            )
            for commit_id in expected_commit_ids
        ]

        if proposed_ids != expected_ids:
            raise ValueError(
                "Runtime commit order does not match the locked population."
            )

    proposed_runtime = pd.to_numeric(
        proposed[
            runtime_column
        ],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    dice_runtime = pd.to_numeric(
        dice[
            runtime_column
        ],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    if not np.isfinite(
        proposed_runtime
    ).all():
        raise ValueError(
            "Proposed runtimes must be finite."
        )

    if not np.isfinite(
        dice_runtime
    ).all():
        raise ValueError(
            "DiCE runtimes must be finite."
        )

    if not (
        proposed_runtime
        >= 0
    ).all():
        raise ValueError(
            "Proposed runtimes must be non-negative."
        )

    if not (
        dice_runtime
        >= 0
    ).all():
        raise ValueError(
            "DiCE runtimes must be non-negative."
        )

    if not (
        dice_runtime
        > 0
    ).all():
        raise ValueError(
            "DiCE runtimes must be positive for runtime ratios."
        )

    runtime_difference = (
        proposed_runtime
        - dice_runtime
    )

    runtime_ratio = (
        proposed_runtime
        / dice_runtime
    )

    return pd.DataFrame(
        {
            "commit_id":
                proposed_ids,

            "proposed_runtime_seconds":
                proposed_runtime,

            "dice_runtime_seconds":
                dice_runtime,

            "runtime_difference_seconds":
                runtime_difference,

            "runtime_ratio_proposed_over_dice":
                runtime_ratio,
        }
    )



def _summarize_runtime_project(
    project,
    paired_runtime,
    bootstrap_seed=42,
    bootstrap_replicates=100000,
):
    """Summarize frozen paired runtime outcomes for one project."""

    from scipy.stats import wilcoxon

    required_columns = {
        "proposed_runtime_seconds",
        "dice_runtime_seconds",
        "runtime_difference_seconds",
        "runtime_ratio_proposed_over_dice",
    }

    if not required_columns.issubset(
        paired_runtime.columns
    ):
        raise ValueError(
            "Paired runtime table is missing required columns."
        )

    proposed = pd.to_numeric(
        paired_runtime[
            "proposed_runtime_seconds"
        ],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    dice = pd.to_numeric(
        paired_runtime[
            "dice_runtime_seconds"
        ],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    differences = pd.to_numeric(
        paired_runtime[
            "runtime_difference_seconds"
        ],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    ratios = pd.to_numeric(
        paired_runtime[
            "runtime_ratio_proposed_over_dice"
        ],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    if len(
        proposed
    ) == 0:
        raise ValueError(
            f"{project}: paired runtime table is empty."
        )

    if not np.isfinite(
        proposed
    ).all():
        raise ValueError(
            f"{project}: Proposed runtimes must be finite."
        )

    if not np.isfinite(
        dice
    ).all():
        raise ValueError(
            f"{project}: DiCE runtimes must be finite."
        )

    if not np.isfinite(
        differences
    ).all():
        raise ValueError(
            f"{project}: runtime differences must be finite."
        )

    if not np.isfinite(
        ratios
    ).all():
        raise ValueError(
            f"{project}: runtime ratios must be finite."
        )

    if np.all(
        differences == 0
    ):
        statistic = 0.0
        raw_p = 1.0

    else:
        result = wilcoxon(
            proposed,
            dice,
            zero_method="wilcox",
            correction=False,
            alternative="two-sided",
            method="auto",
        )

        statistic = float(
            result.statistic
        )

        raw_p = float(
            result.pvalue
        )

    difference_q25, difference_q75 = np.quantile(
        differences,
        [
            0.25,
            0.75,
        ],
    )

    ratio_q25, ratio_q75 = np.quantile(
        ratios,
        [
            0.25,
            0.75,
        ],
    )

    ci_low, ci_high = _paired_bootstrap_median_ci(
        differences,
        seed=bootstrap_seed,
        replicates=bootstrap_replicates,
    )

    return {
        "project":
            project,

        "n_pairs":
            int(
                len(
                    paired_runtime
                )
            ),

        "proposed_median_runtime":
            float(
                np.median(
                    proposed
                )
            ),

        "proposed_q25_runtime":
            float(
                np.quantile(
                    proposed,
                    0.25,
                )
            ),

        "proposed_q75_runtime":
            float(
                np.quantile(
                    proposed,
                    0.75,
                )
            ),

        "proposed_mean_runtime":
            float(
                np.mean(
                    proposed
                )
            ),

        "dice_median_runtime":
            float(
                np.median(
                    dice
                )
            ),

        "dice_q25_runtime":
            float(
                np.quantile(
                    dice,
                    0.25,
                )
            ),

        "dice_q75_runtime":
            float(
                np.quantile(
                    dice,
                    0.75,
                )
            ),

        "dice_mean_runtime":
            float(
                np.mean(
                    dice
                )
            ),

        "median_paired_difference_seconds":
            float(
                np.median(
                    differences
                )
            ),

        "paired_difference_q25":
            float(
                difference_q25
            ),

        "paired_difference_q75":
            float(
                difference_q75
            ),

        "median_difference_ci95_low":
            ci_low,

        "median_difference_ci95_high":
            ci_high,

        "median_runtime_ratio_proposed_over_dice":
            float(
                np.median(
                    ratios
                )
            ),

        "runtime_ratio_q25":
            float(
                ratio_q25
            ),

        "runtime_ratio_q75":
            float(
                ratio_q75
            ),

        "n_proposed_faster":
            int(
                np.sum(
                    differences < 0
                )
            ),

        "n_equal_runtime":
            int(
                np.sum(
                    differences == 0
                )
            ),

        "n_proposed_slower":
            int(
                np.sum(
                    differences > 0
                )
            ),

        "wilcoxon_statistic":
            statistic,

        "wilcoxon_raw_p":
            raw_p,

        "rank_biserial":
            _matched_pairs_rank_biserial(
                differences
            ),

        "bootstrap_seed":
            int(
                bootstrap_seed
            ),

        "bootstrap_replicates":
            int(
                bootstrap_replicates
            ),
    }



def summarize_paired_runtime(
    project_pairs,
    bootstrap_seed=42,
    bootstrap_replicates=100000,
):
    """Summarize frozen paired runtime outcomes across projects."""

    if len(
        project_pairs
    ) == 0:
        raise ValueError(
            "project_pairs must contain at least one project."
        )

    rows = []

    for project, paired_runtime in project_pairs.items():
        rows.append(
            _summarize_runtime_project(
                project,
                paired_runtime,
                bootstrap_seed=bootstrap_seed,
                bootstrap_replicates=bootstrap_replicates,
            )
        )

    results = pd.DataFrame(
        rows
    )

    results[
        "holm_p_runtime_family"
    ] = _holm_adjust(
        results[
            "wilcoxon_raw_p"
        ].to_numpy(
            dtype=float
        )
    )

    results[
        "holm_significant_0_05"
    ] = (
        results[
            "holm_p_runtime_family"
        ]
        < 0.05
    )

    return results
