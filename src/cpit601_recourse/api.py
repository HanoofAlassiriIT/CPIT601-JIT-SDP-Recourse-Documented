"""Stable public inference API for frozen JIT-SDP recourse."""

import numpy as np
import pandas as pd

from .data import get_feature_order
from .data import validate_input_frame
from .dice_baseline import generate_dice_counterfactuals
from .evaluation import evaluate_counterfactual_set
from .predictor import predict_defect_probability
from .predictor import predict_labels
from .proposed import generate_clean_anchor_cfs


# إدارة عملية التنبؤ وتوليد الاقتراحات وتقييمها لسجل واحد.
# استخدام الطريقة والإعداد المحددين وإرجاع النتائج في قاموس منظم.
# Run prediction, counterfactual generation, and evaluation for one commit.
# Use the selected method and configuration, and return the results in a dictionary.

# COMMON - Step 03: نقطة بداية تشغيل Recourse لسجل واحد.
# التحقق من المدخلات والتنبؤ بالتصنيف واختيار طريقة توليد الاقتراحات.
# COMMON - Step 03: Start the recourse process for one commit.
# Validate input, predict its class, and select the generation method.
# Next: COMMON - Step 04A or Step 04B.
# Proposed: src/cpit601_recourse/proposed.py -> generate_clean_anchor_cfs()
# DiCE: src/cpit601_recourse/dice_baseline.py -> generate_dice_counterfactuals()

def run_recourse(
    query,
    project: str,
    method: str = "Proposed",
    configuration: str = "Strict",
    commit_id=None,
    query_position: int = 0,
    dice_explainer=None,
) -> dict[str, object]:
    """
    Run frozen prediction and counterfactual recourse for one commit.

    Parameters
    ----------
    query
        One-row pandas DataFrame containing the frozen predictor schema.
    project
        Supported project name.
    method
        "Proposed" or "DiCE".
    configuration
        "Strict", "Extended", or "All".
        Proposed supports Strict and Extended.
        DiCE supports Strict, Extended, and All.
    commit_id
        Optional identifier included in the structured output.
    query_position
        Zero-based position used only for the frozen DiCE seed rule.
    dice_explainer
        Required explicitly when method="DiCE".
        No hidden checkpoint path is used.
    """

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

    # تحديد الخصائص المطلوبة المفقودة من السجل الأصلي وإيقاف التنفيذ عند وجودها.
    # Find missing required features and stop if any are missing.
    
    missing_features = [
        feature
        for feature in feature_order
        if feature not in query.columns
    ]

    if missing_features:
        raise ValueError(
            "query is missing predictor features: "
            + str(
                missing_features
            )
        )

    # إنشاء نسخة من الخصائص التنبؤية فقط وترتيبها حسب ترتيب النموذج.
    # Copy only the prediction features in the order used by the model.
    
    query_features = (
        query[
            feature_order
        ]
        .copy()
    )

    # التحقق من ترتيب الخصائص وأن قيمها عددية ومنتهية قبل استخدامها.
    # Check the feature order and make sure all values are numeric and finite.
    
    validate_input_frame(
        project,
        query_features,
    )

    # إزالة المسافات الزائدة وتحويل اسم الطريقة والإعداد إلى أحرف صغيرة لتسهيل المقارنة.
    # Remove extra spaces and convert the method and configuration names to lowercase.
    
    method_normalized = str(
        method
    ).strip().lower()

    # تحديد الأسماء المعتمدة لإعدادات التدخل الثلاثة.
    # Define the standard names of the three intervention configurations.
    
    configuration_normalized = str(
        configuration
    ).strip().lower()

    configuration_names = {
        "strict": "Strict",
        "extended": "Extended",
        "all": "All",
    }

    # رفض أي إعداد غير مدعوم قبل تنفيذ عملية التوليد.
    # Reject any unsupported configuration before generation.
    
    if (
        configuration_normalized
        not in configuration_names
    ):
        raise ValueError(
            "configuration must be Strict, Extended, or All."
        )

    # الحصول على الاسم المعتمد للإعداد لاستخدامه في التوليد والتقييم والنتائج.
    # Get the standard configuration name for generation, evaluation, and results.
    
    configuration_name = configuration_names[
        configuration_normalized
    ]

    # استخدام النموذج الثابت لتحديد تصنيف السجل الأصلي قبل توليد الاقتراحات.
    # Use the fixed model to predict the original commit class before generating candidates.
    
    original_prediction = int(
        predict_labels(
            project,
            query_features,
        )[0]
    )

    # حساب احتمالية العيوب للسجل الأصلي للمقارنة مع احتمالات الاقتراحات الناتجة.
    # Calculate the original defect probability for comparison with the generated candidates.
    
    original_defect_probability = float(
        predict_defect_probability(
            project,
            query_features,
        )[0]
    )

    # تشغيل الطريقة المقترحة باستخدام إعداد Strict أو Extended فقط.
    # رفض إعداد All لأنه غير مدعوم في الطريقة المقترحة.
    # Run the proposed method using Strict or Extended only.
    # Reject All because the proposed method does not support it.
    
    if method_normalized == "proposed":
        if configuration_name == "All":
            raise ValueError(
                "Proposed supports Strict or Extended only."
            )

        # استدعاء الخوارزمية المقترحة لتوليد الاقتراحات باستخدام السجلات النظيفة المرجعية.
        # Call the proposed generator to create candidates using real clean anchors.
        
        generation = generate_clean_anchor_cfs(
            query=query_features,
            project=project,
            configuration=configuration_name,
        )

        # استخراج الاقتراحات الناتجة والمعلومات التشخيصية من الخوارزمية المقترحة.
        # Get the generated counterfactuals and diagnostic information.
        
        generated = generation[
            "counterfactuals"
        ]

        diagnostics = generation[
            "diagnostics"
        ]

        # إنشاء جدول فارغ بأسماء الخصائص المطلوبة إذا لم تنتج الخوارزمية أي اقتراحات.
        # Create an empty table with the required feature names if no candidates are returned.
        
        if len(
            generated
        ) == 0:
            candidate_features = pd.DataFrame(
                columns=feature_order
            )

        else:
            # استخراج قيم الخصائص لكل اقتراح وتحويلها إلى DataFrame مستقل للتقييم.
            # Extract each candidate's feature values into a separate DataFrame for evaluation.
            
            candidate_features = pd.DataFrame(
                generated[
                    "candidate"
                ].tolist()
            )

            # ترتيب الخصائص حسب ترتيب النموذج وتحويل قيمها إلى أعداد عشرية.
            # إعادة ترقيم الصفوف لتسهيل ربط الاقتراحات بنتائج تقييمها.
            # Put the features in model order and convert their values to floats.
            # Reset the row index to match candidates with their evaluation results.
            
            candidate_features = (
                candidate_features[
                    feature_order
                ]
                .astype(
                    float
                )
                .reset_index(
                    drop=True
                )
            )

        # دمج اسم الطريقة مع اسم الإعداد لتمييز نتائج Proposed-Strict وProposed-Extended.
        # Combine the method and configuration names to identify the Proposed results.
        
        method_name = (
            "Proposed-"
            + configuration_name
        )

        # تسجيل العدد الإجمالي للمرشحين الناتجين قبل التصفية والترتيب.
        # استخدام NaN للبذرة العشوائية لأن الطريقة المقترحة لا تعتمد على توليد عشوائي.
        # Record the total number of generated candidates before filtering and ranking.
        # Use NaN for the random seed because the proposed generator does not use random generation.
        
        candidate_count = int(
            diagnostics[
                "n_candidates_generated"
            ]
        )

        seed = np.nan

    # تشغيل طريقة DiCE والتأكد من توفير كائن DiCE المجهز مسبقًا.
    # Run the DiCE method and check that a prepared DiCE explainer is provided.
    
    elif method_normalized == "dice":
        if dice_explainer is None:
            raise ValueError(
                "dice_explainer is required explicitly "
                "when method='DiCE'."
            )

        # استدعاء مولد DiCE باستخدام السجل الأصلي والإعداد وموقع السجل وكائن DiCE.
        # Call the DiCE generator using the original commit, configuration, query position, and explainer.
        
        generation = generate_dice_counterfactuals(
            query=query_features,
            project=project,
            configuration=configuration_name,
            query_position=query_position,
            dice_explainer=dice_explainer,
        )

        # استخراج قيم الاقتراحات الناتجة من DiCE والمعلومات التشخيصية المرتبطة بها.
        # Get the DiCE counterfactuals and their diagnostic information.
        
        candidate_features = generation[
            "counterfactuals"
        ]

        diagnostics = generation[
            "diagnostics"
        ]

        # تحديد الاسم الكامل لطريقة DiCE حسب إعداد التدخل المستخدم.
        # Set the full DiCE method name using the selected configuration.
        
        method_name = (
            "DiCE-"
            + configuration_name
        )

        # استخراج زمن توليد اقتراحات DiCE من المعلومات التشخيصية.
        # Get the DiCE generation runtime from the diagnostics.
        
        runtime_seconds = float(
            diagnostics[
                "runtime_seconds"
            ]
        )

        # تسجيل عدد الاقتراحات الناتجة من DiCE والبذرة المستخدمة في عملية التوليد.
        # Record the number of DiCE candidates and the random seed used for generation.
        
        candidate_count = int(
            diagnostics[
                "raw_generated_cfs"
            ]
        )

        seed = int(
            diagnostics[
                "seed"
            ]
        )

    # رفض أي طريقة توليد غير Proposed أو DiCE.
    # Reject any generation method other than Proposed or DiCE.
    
    else:
        raise ValueError(
            "method must be Proposed or DiCE."
        )

    # تمرير اقتراحات الطريقة المختارة إلى المقيّم الموحد باستخدام الإعداد نفسه.
    # الحصول على نتائج كل اقتراح وملخص نتائج السجل الأصلي.
    # Pass the generated candidates to the unified evaluator using the same configuration.
    # Get the candidate-level results and the original commit summary.
    
    cf_evaluation, commit_evaluation = (
        evaluate_counterfactual_set(
            query=query_features,
            candidate_features=candidate_features,
            project=project,
            method_name=method_name,
            configuration=configuration_name,
            commit_id=commit_id,
            candidate_count=candidate_count,
            seed=seed,
        )
    )

    # استخراج ملخص التقييم الخاص بالسجل الأصلي الوحيد.
    # Get the evaluation summary for the single original commit.
    
    commit_row = commit_evaluation.iloc[
        0
    ]

    # إنشاء قائمة لتخزين الاقتراحات مع نتائج تقييم كل اقتراح.
    # Create a list to store the candidates and their evaluation results.
    
    counterfactuals = []

    # المرور على نتائج جميع الاقتراحات حسب ترتيبها في جدول التقييم.
    # Go through all candidate evaluation results in their table order.
    
    for row_index in range(
        len(
            cf_evaluation
        )
    ):
        # استخراج نتيجة تقييم الاقتراح وقيم خصائصه باستخدام موقع الصف نفسه.
        # Get the candidate evaluation results and feature values using the same row position.
        
        evaluation_row = cf_evaluation.iloc[
            row_index
        ]

        candidate_row = candidate_features.iloc[
            row_index
        ]

        # إنشاء قاموس يحتوي على قيم الاقتراح ونتائج تقييمه ومقاييس جودته.
        # Create a dictionary with the candidate values, evaluation results, and quality metrics.
        
        counterfactual_record = {
            
            # تسجيل موقع الاقتراح بدءًا من 1 وحفظ قيم جميع خصائصه التنبؤية.
            # Record the candidate position starting from 1 and store all its prediction features.
            
            "rank": int(
                row_index + 1
            ),
            "candidate": {
                feature: float(
                    candidate_row[
                        feature
                    ]
                )
                for feature in feature_order
            },

            # تسجيل أسماء الخصائص المتغيرة وعددها ونتيجة الالتزام بقيود التدخل.
            # Record the changed feature names, their count, and the actionability result.
            
            "changed_features": str(
                evaluation_row[
                    "changed_features"
                ]
            ),
            "n_changed_features": int(
                evaluation_row[
                    "n_changed_features"
                ]
            ),
            "actionable": bool(
                evaluation_row[
                    "actionable"
                ]
            ),

            # تسجيل نتيجة المعقولية ونسبة PR ومسافة Robust L1 واحتمالية العيوب.
            # Record the plausibility result, PR, robust L1 distance, and defect probability.
            
            "empirically_plausible": bool(
                evaluation_row[
                    "empirically_plausible"
                ]
            ),
            "plausibility_ratio": float(
                evaluation_row[
                    "plausibility_ratio"
                ]
            ),
            "robust_l1": float(
                evaluation_row[
                    "robust_l1"
                ]
            ),
            "defect_probability": float(
                evaluation_row[
                    "defect_probability"
                ]
            ),

            # تسجيل الصلاحية الدلالية ونتيجة Usable Core والقرار النهائي لقابلية الاستخدام.
            # Record semantic validity, the Usable Core result, and the final usability decision.
            
            "semantic_valid": bool(
                evaluation_row[
                    "semantic_valid"
                ]
            ),
            "usable_core": bool(
                evaluation_row[
                    "usable_core"
                ]
            ),
            "usable": bool(
                evaluation_row[
                    "usable"
                ]
            ),
        }

        # استخراج معلومات السجل المرجعي الذي استخدمته الطريقة المقترحة لتوليد هذا الاقتراح.
        # Get the source anchor information used by the proposed method to create this candidate.
        
        if method_normalized == "proposed":
            generated_row = generated.iloc[
                row_index
            ]

            # إضافة ترتيب السجل المرجعي ومعرف Commit الخاص به إلى نتائج الاقتراح.
            # Add the source anchor rank and commit ID to the candidate results.
            
            counterfactual_record[
                "anchor_rank"
            ] = int(
                generated_row[
                    "anchor_rank"
                ]
            )

            counterfactual_record[
                "anchor_commit_id"
            ] = str(
                generated_row[
                    "anchor_commit_id"
                ]
            )

        # إضافة الاقتراح ونتائج تقييمه إلى قائمة المخرجات النهائية.
        # Add the candidate and its evaluation results to the final output list.
        
        counterfactuals.append(
            counterfactual_record
        )

    # إنشاء قاموس جديد لتخزين المعلومات التشخيصية باستخدام أنواع بيانات Python الأساسية.
    # Create a new dictionary for diagnostics using standard Python data types.
    
    structured_diagnostics = {}

    # المرور على المعلومات التشخيصية وتحويل قيم NumPy إلى أنواع Python المقابلة.
    # الاحتفاظ بالقيم الأخرى دون تغيير.
    # Go through the diagnostics and convert NumPy values to standard Python types.
    # Keep other values unchanged.
    
    for key, value in diagnostics.items():
        if isinstance(
            value,
            (
                np.integer,
            ),
        ):
            structured_diagnostics[
                key
            ] = int(
                value
            )

        elif isinstance(
            value,
            (
                np.floating,
            ),
        ):
            structured_diagnostics[
                key
            ] = float(
                value
            )

        elif isinstance(
            value,
            (
                np.bool_,
            ),
        ):
            structured_diagnostics[
                key
            ] = bool(
                value
            )

        else:
            structured_diagnostics[
                key
            ] = value

    # إنشاء المخرجات النهائية التي تجمع معلومات السجل والطريقة ونتائج التنبؤ والتقييم.
    # Create the final output with commit details, method details, prediction, and evaluation results.
    
    output = {
        "project": project,
        "commit_id": (
            None
            if commit_id is None
            else str(
                commit_id
            )
        ),
        "method": method_name,
        "configuration": configuration_name,
        
        # تسجيل التصنيف واحتمالية العيوب للسجل الأصلي قبل توليد الاقتراحات.
        # Record the original commit class and defect probability before recourse generation.
        
        "original_prediction": original_prediction,
        "original_defect_probability":
            original_defect_probability,

        # تسجيل نجاح عملية Recourse إذا وجد اقتراح واحد قابل للاستخدام على الأقل.
        # Mark recourse as successful if at least one candidate is usable.
        
        "recourse_success": bool(
            commit_row[
                "success"
            ]
        ),

        # تسجيل عدد جميع الاقتراحات التي تم تقييمها، سواء كانت قابلة للاستخدام أم لا.
        # Record the total number of evaluated candidates, including non-usable candidates.
        
        "n_returned_counterfactuals": int(
            len(
                cf_evaluation
            )
        ),

        # إضافة قائمة الاقتراحات بعد تقييمها والمعلومات التشخيصية إلى المخرجات.
        # Add the evaluated candidates and diagnostic information to the output.
        
        "counterfactuals": counterfactuals,
        "diagnostics": structured_diagnostics,
    }

    # إضافة البذرة العشوائية ونتائج أخطاء التوليد الخاصة بطريقة DiCE.
    # Add the random seed and generation error details for the DiCE method.
    
    if method_normalized == "dice":
        output[
            "seed"
        ] = seed

        output[
            "generation_error"
        ] = bool(
            diagnostics[
                "generation_error"
            ]
        )

        output[
            "no_cf_found"
        ] = bool(
            diagnostics[
                "no_cf_found"
            ]
        )

        output[
            "technical_error"
        ] = bool(
            diagnostics[
                "technical_error"
            ]
        )

    # إرجاع نتائج التنبؤ والاقتراحات وتقييمها والمعلومات التشخيصية في قاموس واحد.
    # Return prediction results, evaluated candidates, and diagnostics in one dictionary.
    
    return output
