"""Frozen seeded DiCE counterfactual-generation wrapper."""

import pandas as pd

from .config import load_final_config
from .data import get_feature_order
from .data import validate_input_frame
from .evaluation import get_allowed_features


# توليد اقتراحات مضادة للواقع باستخدام مكتبة DiCE وفق الإعدادات المعتمدة في البحث.
# استخدام بذرة عشوائية محددة لكل سجل لضمان إمكانية إعادة التجربة.
# Generate counterfactuals using DiCE and the fixed research settings.
# Use a specific random seed for each query to support reproducibility.

# COMMON - Step 04B: توليد الاقتراحات باستخدام الطريقة المرجعية DiCE.
# تستخدم Strict في المقارنة الأساسية وExtended وAll في المقارنات الثانوية.
# COMMON - Step 04B: Generate candidates using the DiCE baseline.
# Use Strict for the primary comparison and Extended and All for secondary comparisons.
# Next: Return candidates to src/cpit601_recourse/api.py -> run_recourse()
# Then: COMMON - Step 05 in src/cpit601_recourse/evaluation.py

def generate_dice_counterfactuals(
    query,
    project: str,
    configuration: str,
    query_position: int,
    dice_explainer,
) -> dict[str, object]:
    """
    Generate DiCE counterfactuals under the frozen study protocol.

    Scientific DiCE settings are loaded from FINAL_CONFIG.
    The per-query seed is:
        global_seed + zero_based_query_position
    """

    # تحميل الإعدادات النهائية واستخراج إعدادات DiCE والتحقق من نوعها.
    # Load the final settings, get the DiCE settings, and check their type.
    
    config = load_final_config()

    dice_config = config.get(
        "dice"
    )

    if not isinstance(
        dice_config,
        dict,
    ):
        raise RuntimeError(
            "FINAL_CONFIG dice section is invalid."
        )

    # التأكد من أن طريقة التوليد المعتمدة في الإعدادات هي Random.
    # Check that the generation method in the settings is Random.
    
    if dice_config.get(
        "method"
    ) != "random":
        raise RuntimeError(
            "Frozen DiCE method changed."
        )

    # التأكد من أن قاعدة حساب البذرة العشوائية لم تتغير.
    # البذرة تساوي البذرة العامة مضافًا إليها موقع السجل في التجربة.
    # Check that the random seed rule has not changed.
    # Add the query position to the global seed.
    
    if dice_config.get(
        "per_query_seed_rule"
    ) != "global_seed + zero_based_query_position":
        raise RuntimeError(
            "Frozen DiCE seed rule changed."
        )

    # تحميل التصنيف المستهدف والبذرة العامة وحجم عينة البحث وعدد الاقتراحات المطلوبة.
    # التصنيف CLEAN يساوي 0، والبذرة العامة 42، وحجم العينة 1000، وعدد الاقتراحات 3.
    # Load the target class, global seed, search sample size, and requested number of counterfactuals.
    # CLEAN is 0, the global seed is 42, the sample size is 1000, and total_CFs is 3.
    
    desired_class = int(
        dice_config[
            "desired_class"
        ]
    )

    global_seed = int(
        dice_config[
            "primary_global_seed"
        ]
    )

    sample_size = int(
        dice_config[
            "sample_size"
        ]
    )

    total_cfs = int(
        dice_config[
            "total_CFs"
        ]
    )

    # التحقق من تطابق القيم الأربع مع الإعدادات العلمية الثابتة.
    # إيقاف التنفيذ إذا تغيرت أي قيمة.
    # Check that all four values match the fixed research settings.
    # Stop if any value has changed.
    
    if desired_class != 0:
        raise RuntimeError(
            "Frozen DiCE desired class changed."
        )

    if global_seed != 42:
        raise RuntimeError(
            "Frozen DiCE global seed changed."
        )

    if sample_size != 1000:
        raise RuntimeError(
            "Frozen DiCE sample_size changed."
        )

    if total_cfs != 3:
        raise RuntimeError(
            "Frozen DiCE total_CFs changed."
        )

    # التأكد من أن موقع السجل في التجربة عدد صحيح وغير سالب.
    # يبدأ ترقيم السجلات من صفر.
    # Check that the query position is a non-negative integer.
    # Query positions start from zero.
    
    if not isinstance(
        query_position,
        int,
    ):
        raise TypeError(
            "query_position must be an integer."
        )

    if query_position < 0:
        raise ValueError(
            "query_position must be zero-based and non-negative."
        )

    # التأكد من أن السجل الأصلي عبارة عن DataFrame يحتوي على صف واحد فقط.
    # Check that the original commit is a DataFrame with exactly one row.
    
    if not isinstance(
        query,
        pd.DataFrame,
    ):
        raise TypeError(
            "query must be a pandas DataFrame."
        )

    if len(query) != 1:
        raise ValueError(
            "query must contain exactly one row."
        )

    # تحميل أسماء الخصائص التنبؤية وترتيبها المعتمد للمشروع.
    # Load the prediction feature names and their fixed order for the project.
    
    feature_order = get_feature_order(
        project
    )

    # تحديد الخصائص التنبؤية المفقودة وإيقاف التنفيذ إذا كانت البيانات غير مكتملة.
    # Find missing prediction features and stop if the input data is incomplete.
    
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

    # إنشاء نسخة من الخصائص التنبؤية بالترتيب المعتمد والتحقق من صحة البيانات.
    # Copy the prediction features in their fixed order and check the input data.
    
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

    # إزالة المسافات الزائدة وتحويل اسم الإعداد إلى أحرف صغيرة لتسهيل المقارنة.
    # Remove extra spaces and convert the configuration name to lowercase.
    
    configuration_normalized = str(
        configuration
    ).strip().lower()

     # RQ3 - Step 02B: تطبيق إعداد Strict أو Extended أو All في DiCE.
    # RQ3 - Step 02B: Apply the Strict, Extended, or All configuration in DiCE.
    # Next evaluation: evaluation.py -> evaluate_counterfactual_set()
    # Later analysis: scripts/regenerate_tables.py
    # Strict vs Extended: build_strict_to_extended_tables()
    # DiCE-All results: build_main_results_table()

    # السماح بتغيير الخصائص المحددة في قناع Strict فقط.
    # Allow changes only to features in the Strict mask.

    
    if configuration_normalized == "strict":
        features_to_vary = get_allowed_features(
            project,
            "Strict",
        )

    # السماح بتغيير الخصائص المحددة في قناع Extended الذي يشمل خاصية ent.
    # Allow changes to features in the Extended mask, which includes ent.

    
    elif configuration_normalized == "extended":
        features_to_vary = get_allowed_features(
            project,
            "Extended",
        )

    # السماح لـ DiCE بتغيير جميع الخصائص التنبؤية دون تطبيق قناع تدخل.
    # Allow DiCE to change all prediction features without an intervention mask.

    elif configuration_normalized == "all":
        features_to_vary = "all"

    # رفض أي إعداد تدخل غير مدعوم.
    # Reject any unsupported configuration.

    else:
        raise ValueError(
            "configuration must be Strict, Extended, or All."
        )

    # حساب البذرة العشوائية لكل سجل بإضافة موقعه إلى البذرة العامة 42.
    # يساعد ذلك على إعادة التجربة باستخدام البذور نفسها عند ثبات ترتيب السجلات.
    # Calculate the random seed by adding the query position to the global seed of 42.
    # This helps repeat the experiment when the query order stays the same.
    
    seed = (
        global_seed
        + query_position
    )

    # تهيئة متغيرات تسجيل الأخطاء التي قد تحدث أثناء توليد الاقتراحات.
    # Prepare variables to record errors during counterfactual generation.
    
    generation_error = False
    error_message = ""

    # استخدام DiCE لتوليد ما يصل إلى 3 اقتراحات تستهدف التصنيف CLEAN.
    # تطبيق قيود الخصائص والبذرة العشوائية وحجم عينة البحث البالغ 1000.
    # Use DiCE to generate up to 3 counterfactuals targeting the CLEAN class.
    # Apply the feature constraints, random seed, and search sample size of 1000.
    
    try:
        result = dice_explainer.generate_counterfactuals(
            query_features,
            total_CFs=total_cfs,
            desired_class=desired_class,
            features_to_vary=features_to_vary,
            random_seed=seed,
            sample_size=sample_size,
            verbose=False,
        )

        # استخراج جدول الاقتراحات الناتجة للسجل الأصلي من مخرجات DiCE.
        # Get the generated counterfactual table for the original commit from the DiCE result.
        
        raw_cfs = (
            result
            .cf_examples_list[
                0
            ]
            .final_cfs_df
        )
    
    except Exception as error:

        # تسجيل خطأ التوليد ورسالة الخطأ وعدم إرجاع اقتراحات لهذه المحاولة.
        # Record the generation error and its message, and return no candidates for this attempt.
        
        generation_error = True
        error_message = str(
            error
        )
        raw_cfs = None

    # إنشاء جدول اقتراحات فارغ يحتوي على أسماء الخصائص المطلوبة إذا لم تعد DiCE أي اقتراحات.
    # Create an empty candidate table with the required feature names if DiCE returns no candidates.
    
    if (
        raw_cfs is None
        or len(raw_cfs) == 0
    ):
        counterfactuals = pd.DataFrame(
            columns=feature_order
        )

        # اختيار الخصائص التنبؤية فقط وترتيبها حسب ترتيب النموذج المعتمد.
        # تحويل القيم إلى أعداد عشرية وإعادة ترقيم صفوف الاقتراحات.
        # Keep only the prediction features in the fixed model order.
        # Convert values to floats and reset the candidate row index.
    
    else:
        counterfactuals = (
            raw_cfs[
                feature_order
            ]
            .astype(
                float
            )
            .reset_index(
                drop=True
            )
        )

    # تحديد حالة عدم العثور على اقتراحات من خلال رسالة الخطأ الصادرة من DiCE.
    # Identify the no-counterfactuals-found case from the DiCE error message.
    
    no_cf_found = (
        generation_error
        and "No counterfactuals found"
        in error_message
    )

    # تصنيف أخطاء التوليد الأخرى كأخطاء تقنية لأغراض التشخيص.
    # Mark other generation errors as technical errors for analysis.
    
    technical_error = (
        generation_error
        and not no_cf_found
    )

    # تسجيل البذرة العشوائية ونتائج الأخطاء وعدد الاقتراحات الناتجة.
    # Record the random seed, error details, and number of generated candidates.
    
    diagnostics = {
        "seed": int(
            seed
        ),
        "generation_error": bool(
            generation_error
        ),
        "error_message": error_message,
        "no_cf_found": bool(
            no_cf_found
        ),
        "technical_error": bool(
            technical_error
        ),
        "raw_generated_cfs": int(
            len(
                counterfactuals
            )
        ),
    }

    # إرجاع الاقتراحات والمعلومات التشخيصية لاستخدامها في التقييم الموحد.
    # Return the counterfactuals and diagnostic information for unified evaluation.
    
    return {
        "counterfactuals": counterfactuals,
        "diagnostics": diagnostics,
    }
