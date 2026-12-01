"""Frozen clean-anchor counterfactual generator."""

from itertools import combinations

import numpy as np
import pandas as pd

from .config import load_final_config
from .data import get_feature_order
from .data import validate_input_frame
from .evaluation import get_allowed_features
from .plausibility import is_empirically_plausible
from .plausibility import load_plausibility_context
from .plausibility import mean_knn_distance
from .plausibility import plausibility_ratio
from .plausibility import robust_l1_distance
from .predictor import predict_defect_probability
from .predictor import predict_labels


# توليد اقتراحات مضادة للواقع باستخدام سجلات نظيفة حقيقية وقريبة من السجل الأصلي.
# يسمح بتغيير خصائص محددة فقط وفق قيود التدخل المعتمدة.
# Generate counterfactual candidates using nearby real clean commits.
# Allow changes only to features permitted by the intervention mask.

# COMMON - Step 04A: توليد الاقتراحات بالطريقة المقترحة باستخدام السجلات النظيفة الحقيقية.
# تستخدم Strict في المقارنة الأساسية وExtended في تحليل RQ3.
# COMMON - Step 04A: Generate candidates using real clean reference commits.
# Use Strict for the primary comparison and Extended for RQ3.
# Next: Return candidates to src/cpit601_recourse/api.py -> run_recourse()
# Then: COMMON - Step 05 in src/cpit601_recourse/evaluation.py

def generate_clean_anchor_cfs(
    query,
    project: str,
    configuration: str,
) -> dict[str, object]:
    """
    Generate frozen Proposed-method counterfactual recourse.

    Candidate values are copied from nearby real clean Development
    commits and only predefined allowed features may change.

    Scientific settings are loaded from FINAL_CONFIG rather than
    exposed as tunable runtime parameters.
    """

    # تحميل الإعدادات النهائية واستخراج إعدادات الخوارزمية المقترحة.
    # التأكد من أن إعدادات التوليد مخزنة في قاموس.
    # Load the final settings and get the proposed generator settings.
    # Check that the generator settings are stored in a dictionary.
    
    config = load_final_config()

    generator_config = config.get(
        "generator"
    )

    if not isinstance(
        generator_config,
        dict,
    ):
        raise RuntimeError(
            "FINAL_CONFIG generator section is invalid."
        )

    # تحديد معايير ترتيب الاقتراحات حسب الأولوية المعتمدة في البحث.
    # عدد الخصائص المتغيرة، ثم PR، ثم Robust L1، ثم احتمالية العيوب.
    # Define the candidate ranking criteria in their fixed order.
    # Number of changes, PR, robust L1, and defect probability.
    
    expected_ranking = [
        "n_changed_features",
        "plausibility_ratio",
        "robust_l1",
        "defect_probability",
    ]

    # التأكد من أن مصدر السجلات المرجعية هو بيانات Development النظيفة الحقيقية فقط.
    # Check that the anchor pool contains only real clean Development commits.
    
    if generator_config.get(
        "anchor_pool"
    ) != "real_clean_Development_commits":
        raise RuntimeError(
            "Frozen Proposed anchor-pool configuration changed."
        )

    # التأكد من استخدام جميع الخصائص التنبؤية عند البحث عن أقرب السجلات النظيفة.
    # لا يقتصر البحث عن الجيران على الخصائص المسموح بتغييرها.
    # Check that anchor retrieval uses all prediction features.
    # Do not limit the neighbor search to the allowed features.
    
    if generator_config.get(
        "anchor_retrieval_space"
    ) != "full_predictor_feature_space":
        raise RuntimeError(
            "Frozen Proposed anchor-retrieval space changed."
        )

    # التحقق من تطابق معايير الترتيب وأولوياتها مع الإعدادات العلمية المعتمدة.
    # يجب ترتيب الاقتراحات تصاعديًا حسب كل معيار بالترتيب المحدد.
    # Check that the ranking criteria and their order match the final settings.
    # Sort candidates from lowest to highest using the fixed order.
    
    ranking = generator_config.get(
        "ranking"
    )

    if ranking != expected_ranking:
        raise RuntimeError(
            "Frozen Proposed ranking changed."
        )

    if generator_config.get(
        "ranking_direction"
    ) != "ascending_lexicographic":
        raise RuntimeError(
            "Frozen Proposed ranking direction changed."
        )

    # تحميل عدد السجلات المرجعية والحد الأقصى للتغييرات وعدد الاقتراحات النهائية.
    # Load the number of anchors, maximum feature changes, and number of returned candidates.
    
    n_anchors = int(
        generator_config[
            "n_anchors"
        ]
    )

    max_changes = int(
        generator_config[
            "max_changes"
        ]
    )

    top_k = int(
        generator_config[
            "top_k"
        ]
    )

    # إيقاف التنفيذ إذا اختلفت أي قيمة عن الإعدادات العلمية المعتمدة.
    # استخدام 20 سجلًا مرجعيًا وتغيير 3 خصائص كحد أقصى وإرجاع 3 اقتراحات كحد أقصى.
    # Stop if any value is different from the final research settings.
    # Use 20 anchors, allow up to 3 changes, and return up to 3 candidates.
    
    if n_anchors != 20:
        raise RuntimeError(
            "Frozen Proposed n_anchors changed."
        )

    if max_changes != 3:
        raise RuntimeError(
            "Frozen Proposed max_changes changed."
        )

    if top_k != 3:
        raise RuntimeError(
            "Frozen Proposed top_k changed."
        )

    # تحميل جميع الخصائص التنبؤية وتحديد الخصائص المسموح بتغييرها حسب قناع التدخل.
    # Load all prediction features and find the features allowed by the intervention mask.
    
    feature_order = get_feature_order(
        project
    )
    # RQ3 - Step 02A: تطبيق قناع Strict أو Extended في الطريقة المقترحة.
    # RQ3 - Step 02A: Apply the Strict or Extended mask in the proposed method.
    # Next evaluation: evaluation.py -> evaluate_counterfactual_set()
    # Later analysis: scripts/regenerate_tables.py -> build_strict_to_extended_tables()
    
    allowed_features = get_allowed_features(
        project,
        configuration,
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

    missing_query_features = [
        feature
        for feature in feature_order
        if feature not in query.columns
    ]

    # تحديد الخصائص التنبؤية المفقودة وإيقاف التنفيذ إذا كانت البيانات غير مكتملة.
    # Find missing prediction features and stop if the input data is incomplete.
    
    if missing_query_features:
        raise ValueError(
            "query is missing predictor features: "
            + str(
                missing_query_features
            )
        )

    # إنشاء نسخة من الخصائص التنبؤية بالترتيب المعتمد والتحقق من صحة قيمها.
    # Copy the prediction features in their fixed order and check their values.
    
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

    # استخراج الصف الوحيد للسجل الأصلي لاستخدامه عند إنشاء الاقتراحات.
    # Get the original commit row to use when creating candidates.
    
    query_row = query_features.iloc[
        0
    ]

    # تحميل البيانات النظيفة الحقيقية وأدوات المعقولية المحفوظة للمشروع.
    # Load the real clean data and saved plausibility tools for the project.
    
    context = load_plausibility_context(
        project
    )

    X_clean = context[
        "X_clean"
    ]

    scaler = context[
        "scaler"
    ]

    nn_model = context[
        "nn_model"
    ]

    # التأكد من تطابق خصائص السجلات النظيفة وترتيبها مع خصائص نموذج التنبؤ.
    # Check that the clean data has the same features and order as the prediction model.
    
    if list(
        X_clean.columns
    ) != feature_order:
        raise RuntimeError(
            "Frozen clean Development reference schema mismatch."
        )

    # تحويل جميع خصائص السجل الأصلي باستخدام RobustScaler المدرب مسبقًا.
    # Scale all original commit features using the previously fitted RobustScaler.
    
    query_scaled = scaler.transform(
        query_features
    )

    # البحث عن أقرب 20 سجلًا نظيفًا حقيقيًا باستخدام المسافة الإقليدية.
    # إذا كان عدد السجلات المتاحة أقل من 20، يتم استخدام العدد المتاح.
    # الاحتفاظ بمواقع السجلات المرجعية دون الحاجة إلى المسافات.
    # Find the 20 nearest real clean commits using Euclidean distance.
    # Use fewer anchors if fewer than 20 clean commits are available.
    # Keep the neighbor indices without keeping the distances.
    
    _, indices = nn_model.kneighbors(
        query_scaled,
        n_neighbors=min(
            n_anchors,
            len(X_clean),
        ),
    )

    # استخراج مواقع السجلات النظيفة القريبة وتسجيل عدد السجلات التي سيتم فحصها.
    # Get the nearest anchor indices and count the anchors to be examined.
    
    anchor_indices = indices[
        0
    ]

    n_anchors_examined = len(
        anchor_indices
    )

    # إنشاء قائمة لتخزين المرشحين ومعلومات السجلات المرجعية المستخدمة في توليدهم.
    # Create a list to store candidates and information about their source anchors.
    
    candidate_records = []

    # المرور على السجلات المرجعية حسب ترتيب قربها من السجل الأصلي.
    # استخراج قيم كل سجل مرجعي ومعرف Commit الخاص به.
    # Go through the anchors in order of distance from the original commit.
    # Get each anchor's feature values and commit ID.
    
    for anchor_rank, anchor_idx in enumerate(
        anchor_indices,
        start=1,
    ):
        anchor = X_clean.iloc[
            anchor_idx
        ]

        anchor_commit_id = X_clean.index[
            anchor_idx
        ]

        # اختيار الخصائص المسموح بتغييرها والتي تختلف قيمها بين السجل الأصلي والمرجع.
        # استخدام سماحية نسبية 1e-6 وسماحية مطلقة 1e-8 عند مقارنة القيم.
        # Find allowed features with different values in the original commit and the anchor.
        # Compare values using a relative tolerance of 1e-6 and an absolute tolerance of 1e-8.
        
        differing_allowed = [
            feature
            for feature in allowed_features
            if not np.isclose(
                float(
                    query_row[
                        feature
                    ]
                ),
                float(
                    anchor[
                        feature
                    ]
                ),
                rtol=1e-6,
                atol=1e-8,
                equal_nan=False,
            )
        ]

        # تحديد أكبر عدد من الخصائص التي يمكن تغييرها من السجل المرجعي الحالي.
        # يجب ألا يتجاوز عدد الخصائص المختلفة المسموح بها أو الحد الأقصى 3.
        # Find the maximum number of features that can change using the current anchor.
        # Do not exceed the number of different allowed features or the limit of 3.
        
        maximum_subset_size = min(
            max_changes,
            len(
                differing_allowed
            ),
        )

        # تجربة تغيير خاصية واحدة ثم خاصيتين ثم ثلاث خصائص حسب عدد الخصائص المتاحة.
        # Try changing one, two, and then three features, depending on the available features.
        
        for subset_size in range(
            1,
            maximum_subset_size + 1,
        ):

            # إنشاء جميع التركيبات الممكنة من الخصائص المختلفة والمسموح بتغييرها.
            # لا يتكرر اسم الخاصية داخل التركيبة الواحدة.
            # Create all possible combinations of different allowed features.
            # Each feature appears only once in a combination.
            
            for changed_features in combinations(
                differing_allowed,
                subset_size,
            ):

                # إنشاء مرشح جديد من نسخة السجل الأصلي للحفاظ على جميع القيم غير المستهدفة.
                # Create a new candidate from a copy of the original commit to keep all other values unchanged.
                
                candidate = query_row.copy()

                # استبدال قيم الخصائص المحددة بقيمها من السجل المرجعي النظيف الحالي.
                # ترك جميع الخصائص الأخرى دون تغيير.
                # Replace the selected feature values with values from the current clean anchor.
                # Keep all other features unchanged.
                
                for feature in changed_features:
                    candidate[
                        feature
                    ] = anchor[
                        feature
                    ]

                # تخزين المرشح الناتج وترتيب السجل المرجعي ومعرفه والخصائص التي تم تغييرها.
                # Store the generated candidate, anchor rank, anchor commit ID, and changed features.
                
                candidate_records.append(
                    {
                        "anchor_rank": anchor_rank,
                        "anchor_commit_id": anchor_commit_id,
                        "changed_features_tuple": changed_features,
                        "candidate": candidate,
                    }
                )

    # حساب العدد الإجمالي لجميع المرشحين الناتجين من السجلات المرجعية قبل التقييم.
    # Count all candidates generated from the anchors before evaluation.
    
    n_candidates_generated = len(
        candidate_records
    )

    # التعامل مع حالة عدم توليد أي مرشح من السجلات المرجعية.
    # Handle the case where no candidates are generated from the anchors.
    
    if n_candidates_generated == 0:

        # إرجاع جدول اقتراحات فارغ وتسجيل أعداد المرشحين بقيمة صفر.
        # تسجيل عدد السجلات المرجعية التي تم فحصها.
        # Return an empty candidate table and zero candidate counts.
        # Record the number of examined anchors.
        
        return {
            "counterfactuals": pd.DataFrame(),
            "diagnostics": {
                "n_anchors_examined": int(
                    n_anchors_examined
                ),
                "n_candidates_generated": 0,
                "n_unique_candidates": 0,
                "n_prediction_flips": 0,
                "n_plausible_all": 0,
                "n_valid_and_plausible": 0,
                "n_returned": 0,
            },
        }

    # تجميع جميع المرشحين في DataFrame وترتيب خصائصهم حسب ترتيب نموذج التنبؤ.
    # إعادة ترقيم الصفوف لتسهيل ربط كل مرشح بنتائج تقييمه.
    # Collect all candidates in a DataFrame and use the fixed prediction feature order.
    # Reset the row index to link each candidate with its evaluation results.
    
    candidates = pd.DataFrame(
        [
            record[
                "candidate"
            ]
            for record in candidate_records
        ]
    )

    candidates = (
        candidates[
            feature_order
        ]
        .reset_index(
            drop=True
        )
    )

    # حساب عدد المرشحين المختلفين لأغراض التشخيص فقط.
    # لا يتم حذف المرشحين المكررين من مجموعة المرشحين المستخدمة في التقييم.
    # Count unique candidates for analysis only.
    # Do not remove duplicate candidates from the evaluation data.
    
    n_unique_candidates = int(
        len(
            candidates.drop_duplicates()
        )
    )

    # التنبؤ بتصنيف جميع المرشحين باستخدام نموذج Random Forest الثابت.
    # Predict the class of all candidates using the fixed Random Forest model.
    
    predictions = np.asarray(
        predict_labels(
            project,
            candidates,
        ),
        dtype=int,
    )

    # حساب احتمالية تصنيف كل مرشح ضمن فئة DEFECTIVE لاستخدامها في الترتيب.
    # Calculate each candidate's DEFECTIVE probability for ranking.
    
    defect_probabilities = np.asarray(
        predict_defect_probability(
            project,
            candidates,
        ),
        dtype=float,
    )

    # اعتبار المرشح صالحًا تنبؤيًا إذا صنفه النموذج ضمن فئة CLEAN التي تساوي 0.
    # A candidate is prediction-valid if the model predicts the CLEAN class, which is 0.
    
    valid = (
        predictions == 0
    )

    # حساب متوسط المسافات الإقليدية بين كل مرشح وأقرب 5 سجلات نظيفة حقيقية.
    # Calculate the mean Euclidean distance from each candidate to its 5 nearest real clean commits.
    
    knn_distances = np.asarray(
        mean_knn_distance(
            project,
            candidates,
        ),
        dtype=float,
    )

    # حساب نسبة المعقولية لكل مرشح باستخدام متوسط مسافات الجيران وعتبة المشروع.
    # Calculate the plausibility ratio of each candidate using its mean neighbor distance and project threshold.
    
    plausibility_ratios = np.asarray(
        plausibility_ratio(
            project,
            candidates,
        ),
        dtype=float,
    )

    # تحديد المرشحين الذين يحققون شرط المعقولية التجريبية PR <= 1.
    # Find candidates that meet the empirical plausibility rule PR <= 1.
    
    plausible = np.asarray(
        is_empirically_plausible(
            project,
            candidates,
        ),
        dtype=bool,
    )

    # قبول المرشح مبدئيًا إذا كان تصنيفه المتوقع CLEAN ويحقق شرط المعقولية التجريبية.
    # يتم فحص جميع شروط قابلية الاستخدام لاحقًا بواسطة المقيّم الموحد.
    # Accept a candidate at this stage if its predicted class is CLEAN and it is empirically plausible.
    # The unified evaluator checks all usability rules later.
    
    accepted = (
        valid
        &
        plausible
    )

    # تكرار السجل الأصلي بعدد المرشحين الناتجين حتى تتم مقارنته بكل مرشح على حدة.
    # Repeat the original commit once for each generated candidate for row-by-row comparison.
    
    repeated_query = pd.concat(
        [
            query_features.reset_index(
                drop=True
            )
        ]
        * len(candidates),
        ignore_index=True,
    )

    # حساب مسافة Robust L1 بين السجل الأصلي وكل مرشح بعد تحويل مقاييس الخصائص.
    # Calculate the robust L1 distance between the original commit and each candidate after scaling.
    
    robust_l1_all = np.asarray(
        robust_l1_distance(
            project,
            repeated_query,
            candidates,
        ),
        dtype=float,
    )

    # إنشاء قائمة لتخزين نتائج المرشحين المقبولين وتحديد مواقعهم.
    # Create a list for accepted candidate results and find their row positions.
    
    evaluated = []

    accepted_indices = np.where(
        accepted
    )[0]

    # المرور على المرشحين المقبولين فقط واستخراج معلومات توليدهم وخصائصهم.
    # Go through accepted candidates only and get their generation details and feature values.
    
    for candidate_index in accepted_indices:
        record = candidate_records[
            candidate_index
        ]

        changed_features = record[
            "changed_features_tuple"
        ]

        candidate_row = candidates.iloc[
            candidate_index
        ]

        # إنشاء وصف نصي يوضح اسم كل خاصية متغيرة وقيمتها قبل التغيير وبعده.
        # عرض القيم بأربع منازل عشرية لتسهيل قراءة النتائج.
        # Create a text description of each changed feature and its old and new values.
        # Display values with four decimal places to make the results easy to read.
        
        changes_text = " | ".join(
            [
                (
                    f"{feature}: "
                    f"{float(query_row[feature]):.4f}"
                    f" → "
                    f"{float(candidate_row[feature]):.4f}"
                )
                for feature in changed_features
            ]
        )

        # تخزين معلومات السجل المرجعي والخصائص المتغيرة ومقاييس الجودة لكل مرشح مقبول.
        # الاحتفاظ بنسخة من قيم المرشح لاستخدامها في التقييم الموحد لاحقًا.
        # Store the anchor details, changed features, and quality metrics of each accepted candidate.
        # Keep a copy of the candidate values for unified evaluation later.
        
        evaluated.append(
            {
                "anchor_rank": record[
                    "anchor_rank"
                ],
                "anchor_commit_id": record[
                    "anchor_commit_id"
                ],
                "n_changed_features": len(
                    changed_features
                ),
                "changed_features": ", ".join(
                    changed_features
                ),
                "changes": changes_text,
                "defect_probability": float(
                    defect_probabilities[
                        candidate_index
                    ]
                ),
                "knn_distance": float(
                    knn_distances[
                        candidate_index
                    ]
                ),
                "plausibility_ratio": float(
                    plausibility_ratios[
                        candidate_index
                    ]
                ),
                "robust_l1": float(
                    robust_l1_all[
                        candidate_index
                    ]
                ),
                "candidate": candidate_row.copy(),
            }
        )

    # إنشاء جدول اقتراحات فارغ إذا لم يجتز أي مرشح شروط القبول الأولية.
    # Create an empty counterfactual table if no candidate passes the initial checks.
    
    if len(
        evaluated
    ) == 0:
        counterfactuals = pd.DataFrame()

    # تحويل المرشحين المقبولين إلى جدول وترتيبهم تصاعديًا حسب معايير الجودة الأربعة.
    # Convert accepted candidates into a table and rank them from lowest to highest using the four quality criteria.
    
    else:
        counterfactuals = (
            pd.DataFrame(
                evaluated
            )
            .sort_values(
                by=ranking,
                ascending=[
                    True,
                    True,
                    True,
                    True,
                ],
            )
            .reset_index(
                drop=True
            )

            # الاحتفاظ بأفضل 3 مرشحين كحد أقصى بعد الترتيب.
            # Keep up to the top 3 candidates after ranking.
            
            .head(
                top_k
            )
            .reset_index(
                drop=True
            )
        )

    # تسجيل أعداد السجلات المرجعية والمرشحين في مراحل التوليد والتقييم المختلفة.
    # Record anchor and candidate counts at different stages of generation and evaluation.
    
    diagnostics = {
        "n_anchors_examined": int(
            n_anchors_examined
        ),
        "n_candidates_generated": int(
            n_candidates_generated
        ),
        "n_unique_candidates": int(
            n_unique_candidates
        ),
        "n_prediction_flips": int(
            valid.sum()
        ),
        "n_plausible_all": int(
            plausible.sum()
        ),
        "n_valid_and_plausible": int(
            accepted.sum()
        ),
        "n_returned": int(
            len(
                counterfactuals
            )
        ),
    }

    # إرجاع أفضل الاقتراحات الناتجة والمعلومات التشخيصية لاستخدامها في المراحل التالية.
    # Return the best generated candidates and diagnostic information for the next stages.
    
    return {
        "counterfactuals": counterfactuals,
        "diagnostics": diagnostics,
    }
