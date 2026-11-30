"""Prepare CPIT601 runtime assets from verified source datasets."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
import urllib.request

from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

# تحديد المجلد الرئيسي للمشروع انطلاقًا من موقع هذا الملف.
# Resolve the project root directory relative to this script.

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

# تحديد مسار ملف الإعدادات المرجعية لإعادة بناء الأصول التجريبية.
# Locate the reference specification for reconstructing the experimental assets.

SPEC_PATH = (
    PROJECT_ROOT
    / "src"
    / "cpit601_recourse"
    / "_data"
    / "reconstruction_spec.json"
)
# حساب بصمة SHA-256 للبيانات الخام للتحقق من مطابقتها للنسخة المرجعية.
# Compute the SHA-256 digest of the raw data to verify its match with the reference version.

def sha256_bytes(
    data: bytes,
) -> str:
    return hashlib.sha256(
        data
    ).hexdigest()
    
# تحميل إعدادات إعادة البناء والتحقق من تفعيل شرط التكافؤ العلمي.
# Load the reconstruction specification and verify that scientific parity is required.

def load_reconstruction_spec() -> dict:
    
        # إيقاف التنفيذ إذا كان ملف إعدادات إعادة البناء غير موجود.
    # Stop execution if the reconstruction specification is missing.
    
    if not SPEC_PATH.exists():
        raise FileNotFoundError(
            f"Missing reconstruction specification: {SPEC_PATH}"
        )

    # قراءة إعدادات JSON وتحويلها إلى قاموس Python.
    # Read the JSON specification and deserialize it into a Python dictionary.
    
    with SPEC_PATH.open(
        "r",
        encoding="utf-8",
    ) as stream:
        spec = json.load(
            stream
        )

    # اشتراط التكافؤ العلمي مع التجربة المرجعية عند إعادة بناء الأصول.
    # Require scientific parity with the reference experiment during asset reconstruction.

    if spec.get(
        "scientific_parity_required"
    ) is not True:
        raise RuntimeError(
            "Reconstruction specification does not require scientific parity."
        )

    return spec
    
# قراءة بيانات المشروع من أرشيف محلي والتحقق من بصمة SHA-256 قبل تحويلها إلى DataFrame.
# Read the project dataset from a local archive and verify its SHA-256 before parsing it into a DataFrame.

def read_verified_project_csv(
    source_zip: Path,
    project: str,
    spec: dict,
) -> tuple[pd.DataFrame, str]:
    
    # استخراج إعدادات المشروع، بما فيها مسار ملف البيانات والبصمة المرجعية.
    # Retrieve the project configuration, including the dataset path and expected digest.
    
    project_spec = spec[
        "projects"
    ][
        project
    ]

    member = project_spec[
        "dataset_member"
    ]

    expected_sha256 = project_spec[
        "dataset_sha256"
    ]

    # قراءة محتوى CSV الخام مباشرة من الأرشيف دون استخراج جميع ملفاته.
    # Read the raw CSV bytes directly from the archive without extracting all its files.
    
    with zipfile.ZipFile(
        source_zip,
        "r",
    ) as archive:
        raw_bytes = archive.read(
            member
        )

    # حساب البصمة الفعلية ومقارنتها بالبصمة المرجعية وإيقاف التنفيذ عند الاختلاف.
    # Compute the actual digest, compare it with the reference digest, and abort on mismatch.
    
    actual_sha256 = sha256_bytes(
        raw_bytes
    )

    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"{project} source SHA256 mismatch. "
            f"Expected {expected_sha256}, got {actual_sha256}."
        )

    # تحويل البيانات المتحقق منها إلى DataFrame والتأكد من عدم فراغها.
    # Parse the verified dataset into a DataFrame and ensure it is not empty.

    frame = pd.read_csv(
        io.BytesIO(
            raw_bytes
        )
    )

    if frame.empty:
        raise RuntimeError(
            f"{project} source dataset is empty."
        )

    return frame, actual_sha256
# التحقق من بيانات OpenStack وQt داخل الأرشيف المحلي وعرض أبعاد البيانات وبصماتها.
# Validate the local OpenStack and Qt datasets and report their dimensions and SHA-256 digests.
def validate_source_zip(
    source_zip: Path,
) -> None:
    
    # التحقق من وجود أرشيف البيانات المحلي قبل محاولة قراءته.
    # Ensure that the local dataset archive exists before attempting to read it.
    
    if not source_zip.exists():
        raise FileNotFoundError(
            f"Source ZIP not found: {source_zip}"
        )

    spec = load_reconstruction_spec()

    # التحقق من بيانات كل مشروع وعرض عدد الصفوف والأعمدة والبصمة المحسوبة.
    # Validate each project's dataset and report its row count, column count, and computed digest.
    
    for project in [
        "OpenStack",
        "Qt",
    ]:
        frame, source_sha256 = read_verified_project_csv(
            source_zip=source_zip,
            project=project,
            spec=spec,
        )

        print(
            project
        )

        print(
            "  rows:",
            len(
                frame
            )
        )

        print(
            "  columns:",
            len(
                frame.columns
            )
        )

        print(
            "  source SHA256:",
            source_sha256
        )

    print()
    print(
        "Source validation: PASS"
    )
    
# تحميل بيانات المشروع من Commit مثبت في مستودع PyExplainer الرسمي والتحقق من بصمتها.
# Download the project dataset from a pinned commit in the official PyExplainer repository and verify its SHA-256 digest.
# Data source: https://github.com/awsm-research/PyExplainer

def read_verified_upstream_project_csv(
    project: str,
    spec: dict,
) -> tuple[pd.DataFrame, str]:
    
    # استخراج رابط البيانات المثبت والبصمة المرجعية للمشروع.
    # Retrieve the pinned dataset URL and the expected digest for the project.
    
    project_spec = spec[
        "projects"
    ][
        project
    ]

    url = project_spec[
        "upstream_raw_url"
    ]

    expected_sha256 = project_spec[
        "dataset_sha256"
    ]

    # إعداد طلب HTTP وتحميل محتوى البيانات الخام بمهلة اتصال مقدارها 60 ثانية.
    # Prepare the HTTP request and retrieve the raw dataset using a 60-second timeout.
    
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CPIT601-Reproducibility"
        },
    )

    with urllib.request.urlopen(
        request,
        timeout=60,
    ) as response:
        raw_bytes = response.read()
        
    # التحقق من تطابق البيانات المحملة مع البصمة المرجعية قبل استخدامها.
    # Verify that the downloaded dataset matches the reference digest before use.
    
    actual_sha256 = sha256_bytes(
        raw_bytes
    )

    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"{project} upstream SHA256 mismatch. "
            f"Expected {expected_sha256}, got {actual_sha256}."
        )

    # تحويل البيانات المتحقق منها إلى DataFrame ورفض البيانات الفارغة.
    # Parse the verified dataset into a DataFrame and reject empty datasets.
    
    frame = pd.read_csv(
        io.BytesIO(
            raw_bytes
        )
    )

    if frame.empty:
        raise RuntimeError(
            f"{project} upstream dataset is empty."
        )

    return frame, actual_sha256
    
# التحقق من بيانات OpenStack وQt المحملة من المصدر الرسمي وعرض نتائج التحقق.
# Validate the upstream OpenStack and Qt datasets and report the verification results.

def validate_upstream_sources() -> None:

    # تحميل الإعدادات المرجعية واستخراج إعدادات المشروع والإعدادات المشتركة بين المشروعين.
    # Load the reference specification and retrieve project-specific and shared settings.

    spec = load_reconstruction_spec()

    for project in [
        "OpenStack",
        "Qt",
    ]:
        frame, source_sha256 = (
            read_verified_upstream_project_csv(
                project=project,
                spec=spec,
            )
        )

        print(
            project
        )

        print(
            "  rows:",
            len(
                frame
            )
        )

        print(
            "  columns:",
            len(
                frame.columns
            )
        )

        print(
            "  SHA256 exact:",
            source_sha256
            == spec[
                "projects"
            ][
                project
            ][
                "dataset_sha256"
            ]
        )

# إعادة بناء الأصول التجريبية للمشروع وفق الإعدادات المرجعية المعتمدة.
# Reconstruct the project's experimental assets using the frozen reference settings.

# COMMON - Step 01: تجهيز البيانات والأصول العلمية المشتركة للأسئلة البحثية الثلاثة.
# تشمل الخطوة تقسيم البيانات وتطبيق SMOTE وتدريب Random Forest وتجهيز مرجع المعقولية.
# COMMON - Step 01: Prepare the shared research data and scientific assets.
# This includes data splitting, SMOTE, Random Forest, and the plausibility reference.
# Next: src/cpit601_recourse/predictor.py -> load_project_bundle()

def reconstruct_project_bundle(
    source_zip: Path | None,
    project: str,
) -> tuple[dict, pd.DataFrame, float]:
    spec = load_reconstruction_spec()

    project_spec = spec[
        "projects"
    ][
        project
    ]

    settings = spec[
        "shared_settings"
    ]

    # اختيار مصدر البيانات: المستودع الرسمي المثبت أو الأرشيف المحلي، مع التحقق من البصمة في الحالتين.
    # Select the data source: the pinned upstream repository or a local archive, verifying the digest in both cases.
    
    if source_zip is None:
        frame, _ = read_verified_upstream_project_csv(
            project=project,
            spec=spec,
        )
    else:
        frame, _ = read_verified_project_csv(
            source_zip=source_zip,
            project=project,
            spec=spec,
        )

    # حصر البيانات ضمن الفترة الزمنية المرجعية لكل مشروع وفق نطاق الدراسة في PyExplainer.
    # Restrict the dataset to the reference time window for each project, following the PyExplainer study scope.
    
    frame = frame[
        (
            frame["author_date"]
            >= project_spec["author_date_start"]
        )
        & (
            frame["author_date"]
            <= project_spec["author_date_end"]
        )
    ].copy()

    # إنشاء التصنيف الثنائي من عدد العيوب المرتبطة بالـCommit:
    # القيمة 1 عند وجود عدد عيوب موجب، و0 بخلاف ذلك، وفق المعالجة المرجعية.
    # Derive binary defect labels from the associated bug count:
    # assign 1 when bugcount is positive and 0 otherwise, following the reference preprocessing.

    frame["defect"] = (
        frame["bugcount"] > 0
    ).astype(
        int
    )

    # تحويل تاريخ الـCommit من Unix Timestamp بالثواني إلى صيغة تاريخ ووقت.
    # Convert the commit timestamp from Unix seconds to datetime format.
    
    frame["author_datetime"] = pd.to_datetime(
        frame["author_date"],
        unit="s",
    )

    # ترتيب الـCommits من الأقدم إلى الأحدث وإعادة ضبط الفهرس استعدادًا للتقسيم الزمني.
    # Sort commits chronologically and reset the index before temporal partitioning.
    
    frame = frame.sort_values(
        "author_datetime"
    ).reset_index(
        drop=True
    )

    # تحويل خاصية self المنطقية إلى تمثيل عددي مناسب للنموذج: True إلى 1 وFalse إلى 0.
    # Encode the Boolean self feature numerically: True as 1 and False as 0.
    
    frame["self"] = frame["self"].apply(
        lambda value: 1 if value is True else 0
    )

    # تحويل زمن مراجعة الـCommit من الثواني إلى الأيام.
    # Convert the commit review time from seconds to days.
    
    frame["rtime"] = (
        frame["rtime"] / 3600
    ) / 24

    # تحويل خاصية عمر التغيير age من الثواني إلى الأيام.
    # Convert the age feature from seconds to days.
    
    frame["age"] = (
        frame["age"] / 3600
    ) / 24

    # استخدام معرف الـCommit فهرسًا للبيانات للحفاظ على إمكانية تتبع كل سجل.
    # Set the commit identifier as the index to preserve traceability of individual commits.
    
    frame = frame.set_index(
        "commit_id"
    )

    # استخراج التصنيف الثنائي defect بوصفه المتغير المستهدف لنموذج التنبؤ.
    # Extract the binary defect label as the target variable for the prediction model.
    
    y = frame[
        "defect"
    ].astype(
        int
    ).copy()

    # تحديد الأعمدة المستبعدة من مصفوفة الخصائص، بما فيها التواريخ والتصنيف والمتغيرات غير المستخدمة.
    # Identify excluded columns, including timestamps, the target label, and unused variables.
    
    drop_columns = [
        "author_date",
        "author_datetime",
        "bugcount",
        "fixcount",
        "revd",
        "tcmt",
        "oexp",
        "orexp",
        "osexp",
        "osawr",
        "defect",
    ]

    # إزالة الأعمدة المستبعدة وتعويض القيم المفقودة في الخصائص بالقيمة صفر.
    # Remove excluded columns and impute missing feature values with zero.
    
    X_all = frame.drop(
        columns=drop_columns
    ).fillna(
        0
    )

    # اختيار الخصائص التنبؤية المعتمدة لكل مشروع والحفاظ على ترتيبها المرجعي.
    # Select the frozen prediction features for each project and preserve their reference order.
    
    X = X_all[
        project_spec["features"]
    ].copy()

    # تحديد نهاية الجزء الزمني الأول باستخدام 70% من إجمالي السجلات المرتبة.
    # Determine the first chronological partition boundary using 70% of the ordered records.
    
    train_end = int(
        len(X)
        * settings["official_train_fraction"]
    )

    # استخراج خصائص وتصنيفات أقدم 70% من السجلات قبل فصل Development وValidation.
    # Extract features and labels from the earliest 70% of records before separating development and validation.
    
    X_train = X.iloc[
        :train_end
    ].copy()

    y_train = y.iloc[
        :train_end
    ].copy()

    # تحديد نهاية مجموعة Development باستخدام أقدم 80% من الجزء الزمني الأول.
    # Determine the development boundary using the earliest 80% of the initial partition.
    
    development_end = int(
        len(X_train)
        * settings["development_fraction_of_train"] #0.8
    )

    # استخراج خصائص وتصنيفات مجموعة Development المستخدمة لتجهيز النموذج والأصول التجريبية.
    # Extract development features and labels for preparing the predictor and experimental assets.
    
    X_dev = X_train.iloc[
        :development_end
    ].copy()

    y_dev = y_train.iloc[
        :development_end
    ].copy()

    # إعداد SMOTE لمعالجة عدم التوازن بين الفئتين.
    # يستخدم 5 جيران لإنشاء عينات اصطناعية، مع تثبيت البذرة العشوائية عند 42.
    # Set up SMOTE to balance the two classes.
    # Use 5 neighbors to create synthetic samples and set the random seed to 42.
    
    smote = SMOTE(
        k_neighbors=settings["smote_k_neighbors"],
        random_state=settings["smote_random_state"],
    )

    # تطبيق SMOTE على بيانات Development فقط لإنشاء عينات إضافية من الفئة الأقل عددًا.
    # لا يتم تطبيقه على بيانات Validation أو Test لمنع تسرب البيانات.
    # Apply SMOTE only to the Development set to create more minority class samples.
    # Do not apply it to Validation or Test to avoid data leakage.
    
    X_dev_smote, y_dev_smote = smote.fit_resample(
        X_dev,
        y_dev,
    )

    # إعداد نموذج Random Forest للتنبؤ بالعيوب باستخدام 100 شجرة قرار.
    # تثبيت البذرة العشوائية عند 0 واستخدام جميع أنوية المعالج المتاحة.
    # Set up the Random Forest model to predict defects using 100 decision trees.
    # Set the random seed to 0 and use all available CPU cores.
    
    predictor = RandomForestClassifier(
        n_estimators=settings["rf_n_estimators"],
        random_state=settings["rf_random_state"],
        n_jobs=-1,
    )

    # تدريب نموذج Random Forest باستخدام بيانات Development بعد تطبيق SMOTE.
    # يستخدم النموذج المدرب نفسه في جميع تجارب Counterfactual Recourse.
    # Train the Random Forest model using the Development data after SMOTE.
    # Use the same trained model in all counterfactual recourse experiments.
    
    predictor.fit(
        X_dev_smote,
        y_dev_smote,
    )

    # اختيار السجلات الحقيقية الخالية من العيوب من مجموعة Development فقط.
    # التصنيف CLEAN يساوي 0، ولا نستخدم العينات الاصطناعية الناتجة عن SMOTE.
    # Select only real clean commits from the Development set.
    # CLEAN is 0. Do not use synthetic samples from SMOTE.
    
    X_clean = X_dev.loc[
        y_dev == settings["clean_reference_class"]
    ].copy()

    # إنشاء RobustScaler لتوحيد مقاييس الخصائص وتقليل تأثير القيم المتطرفة.
    # Create a RobustScaler to scale the features and reduce the effect of outliers.
    
    scaler = RobustScaler()

    # حساب الوسيط والمدى الربيعي لكل خاصية من بيانات Development النظيفة فقط.
    # ثم تحويل هذه البيانات باستخدام القيم المحسوبة.
    # Calculate the median and IQR of each feature using only clean Development data.
    # Then scale the data using these values.
    
    X_clean_scaled = scaler.fit_transform(
        X_clean
    )

    # إعداد نموذج البحث عن أقرب 6 جيران باستخدام المسافة الإقليدية.
    # نطلب 6 بدلًا من 5 لأن البحث داخل البيانات نفسها يتضمن السجل نفسه عادةً.
    # Set up the model to find the 6 nearest neighbors using Euclidean distance.
    # Request 6 instead of 5 because the search usually includes the commit itself.
    
    loo_model = NearestNeighbors(
        n_neighbors=settings["knn_k"] + 1,
        metric=settings["knn_metric"],
    )

    # تجهيز نموذج الجيران باستخدام السجلات النظيفة بعد تحويل مقاييسها.
    # Fit the neighbor model using the scaled clean commits.
    
    loo_model.fit(
        X_clean_scaled
    )

    # حساب المسافات بين كل سجل نظيف وأقرب 6 جيران له.
    # نحتفظ بالمسافات فقط لأن حساب العتبة لا يحتاج إلى فهارس الجيران.
    # Find the distances from each clean commit to its 6 nearest neighbors.
    # Keep only the distances because the threshold calculation does not need the neighbor indices.
    
    distances, _ = loo_model.kneighbors(
        X_clean_scaled
    )

    # حذف المسافة الأولى الصفرية لتطبيق Leave-One-Out.
    # حساب متوسط المسافات إلى أقرب 5 جيران لكل سجل نظيف.
    # استخدام المئين 99 لهذه المتوسطات لتحديد عتبة المعقولية tau.
    # Remove the first zero distance to apply Leave-One-Out.
    # Calculate the mean distance to the 5 nearest neighbors for each clean commit.
    # Use the 99th percentile of these means to set the plausibility threshold tau.
    
    tau = float(
        np.percentile(
            distances[
                :,
                1:
            ].mean(
                axis=1
            ),
            settings["threshold_percentile"],
        )
    )

    # إنشاء نموذج الجيران النهائي لحساب المسافة بين الاقتراحات وأقرب 5 سجلات نظيفة.
    # يستخدم النموذج المسافة الإقليدية.
    # Create the final neighbor model to measure the distance from candidates to the 5 nearest clean commits.
    # The model uses Euclidean distance.
    
    nn_model = NearestNeighbors(
        n_neighbors=settings["knn_k"],
        metric=settings["knn_metric"],
    )

    # تجهيز نموذج الجيران النهائي باستخدام البيانات النظيفة بعد تحويل مقاييسها.
    # سيستخدم هذا النموذج لاحقًا لتقييم المعقولية التجريبية للاقتراحات.
    # Fit the final neighbor model using the scaled clean data.
    # This model will be used later to check the empirical plausibility of candidates.
    
    nn_model.fit(
        X_clean_scaled
    )

    # التحقق من تطابق عدد سجلات Development النظيفة مع العدد المرجعي.
    # إيقاف التنفيذ إذا كان العدد مختلفًا.
    # Check that the number of clean Development commits matches the reference count.
    # Stop the process if the count is different.
    
    if len(X_clean) != project_spec[
        "expected_clean_development_rows"
    ]:
        raise RuntimeError(
            f"{project} clean Development row-count mismatch."
        )

    # مقارنة عتبة المعقولية المحسوبة بالعتبة المرجعية المحفوظة.
    # السماح بفارق مطلق صغير جدًا مقداره 10 أس -12 دون سماحية نسبية.
    # Compare the calculated plausibility threshold with the frozen reference value.
    # Allow a very small absolute difference of 1e-12, with no relative tolerance.
    
    if not np.isclose(
        tau,
        project_spec["reference_tau"],
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{project} frozen tau mismatch."
        )

    # تجميع النموذج المدرب والبيانات النظيفة وأدوات حساب المعقولية في حزمة واحدة.
    # Collect the trained model, clean data, and plausibility tools in one bundle.
    
    bundle = {
        "bundle_format_version": spec[
            "bundle_format_version"
        ],
        "project": project,
        "predictor": predictor,
        "X_clean": X_clean,
        "scaler": scaler,
        "nn_model": nn_model,
        
        # حفظ بصمة الإعدادات واسم وبصمة نقطة الحفظ الأصلية لتتبع مصدر الأصول.
        # Store the configuration hash, checkpoint name, and checkpoint hash to track the asset source.
        
        "final_config_sha256": spec[
            "final_config_sha256"
        ],
        "source_checkpoint_name": spec[
            "source_checkpoint"
        ][
            "name"
        ],
        "source_checkpoint_sha256": spec[
            "source_checkpoint"
        ][
            "sha256"
        ],
    }

    # إرجاع حزمة الأصول والخصائص التنبؤية الكاملة وعتبة المعقولية المحسوبة.
    # Return the asset bundle, the full prediction feature data, and the calculated plausibility threshold.
    
    return bundle, X, tau
    
# حساب بصمة SHA-256 لملف محفوظ للتحقق من سلامة محتواه.
# Calculate the SHA-256 hash of a saved file to check its integrity.

def sha256_file(
    path: Path,
) -> str:
    hasher = hashlib.sha256()

    # فتح الملف للقراءة بصيغة ثنائية وقراءته على أجزاء حجم كل منها 1 MiB.
    # يساعد ذلك على حساب البصمة دون تحميل الملف كاملًا في الذاكرة.
    # Open the file in binary mode and read it in 1 MiB chunks.
    # This helps calculate the hash without loading the whole file into memory.
    
    with path.open(
        "rb"
    ) as stream:
        while True:
            chunk = stream.read(
                1024 * 1024
            )

            if not chunk:
                break
                
            # تحديث حساب البصمة باستخدام الجزء الحالي من الملف.
            # Update the hash calculation using the current file chunk.
            
            hasher.update(
                chunk
            )

    # إرجاع بصمة الملف النهائية بصيغة نصية سداسية عشرية.
    # Return the final file hash as a hexadecimal string.
    
    return hasher.hexdigest()

# إعادة بناء أصول OpenStack وQt وحفظها مع ملف يوضح معلوماتها وبصماتها.
# Rebuild and save the OpenStack and Qt assets with a manifest that records their details and hashes.

def write_reconstructed_assets(
    source_zip: Path | None,
    output_dir: Path,
) -> dict:
    spec = load_reconstruction_spec()

    # إنشاء مجلد لحفظ الأصول التجريبية إذا لم يكن موجودًا.
    # Create a directory for the experimental assets if it does not exist.
    
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = {}

    # تحديد اسم ملف الأصول الخاص بكل مشروع.
    # Define the asset file name for each project.
    
    filenames = {
        "OpenStack": "openstack.joblib",
        "Qt": "qt.joblib",
    }

    # إعادة بناء أصول كل مشروع باستخدام البيانات والإعدادات المرجعية.
    # نحتاج هنا إلى حزمة الأصول وعتبة المعقولية فقط، لذلك نتجاهل X.
    # Rebuild each project's assets using the reference data and settings.
    # Keep the asset bundle and plausibility threshold, and ignore X.
    
    for project, filename in filenames.items():
        bundle, _, tau = reconstruct_project_bundle(
            source_zip=source_zip,
            project=project,
        )

        output_path = (
            output_dir
            / filename
        )

        # حفظ حزمة الأصول في ملف Joblib باستخدام مستوى ضغط 3.
        # Save the asset bundle to a Joblib file using compression level 3.
        
        joblib.dump(
            bundle,
            output_path,
            compress=3,
        )

        # تسجيل اسم ملف الأصول وحجمه وبصمته وبصمة البيانات وعتبة المعقولية.
        # تسجيل بصمة حزمة الأصول الأصلية للمقارنة وتتبع المصدر.
        # Record the asset file name, size, hash, dataset hash, and plausibility threshold.
        # Keep the original bundle hash for reference and traceability.
        
        records[
            project
        ] = {
            "path": filename,
            "sha256": sha256_file(
                output_path
            ),
            "size_bytes": output_path.stat().st_size,
            "dataset_sha256": spec[
                "projects"
            ][
                project
            ][
                "dataset_sha256"
            ],
            "frozen_tau": tau,
            "original_bundle_sha256": spec[
                "projects"
            ][
                project
            ][
                "original_bundle_sha256"
            ],
        }

    # إنشاء سجل يوضح مصدر الأصول المعاد بناؤها وإعداداتها ومعلومات التحقق منها.
    # نشترط التكافؤ العلمي، لكن لا نشترط تطابق الملفات الأصلية والجديدة على مستوى البايت.
    # Create a manifest with the source, settings, and verification details of the rebuilt assets.
    # Require scientific parity, but do not require the original and rebuilt files to have identical bytes.
    
    manifest = {
        "manifest_version": "1.0",
        "asset_type": "locally_reconstructed",
        "scientific_parity_required": True,
        "byte_identical_to_original_required": False,
        "final_config_sha256": spec[
            "final_config_sha256"
        ],
        "reconstruction_spec_sha256": sha256_file(
            SPEC_PATH
        ),
        "bundles": records,
    }

    manifest_path = (
        output_dir
        / "reconstructed_asset_manifest.json"
    )

    # حفظ معلومات الأصول في ملف JSON منظم باستخدام ترميز UTF-8.
    # Save the asset information in a formatted JSON file using UTF-8 encoding.

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    return manifest

# قراءة خيارات تشغيل البرنامج من سطر الأوامر.
# Read the program options from the command line.

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare CPIT601 runtime assets from "
            "verified PyExplainer source datasets."
        )
    )

    # السماح بتحديد أرشيف محلي اختياري للبيانات.
    # إذا لم يتم تحديده، تُحمّل البيانات من مستودع PyExplainer المثبت.
    # Allow the user to provide an optional local dataset archive.
    # If no archive is given, download the data from the pinned PyExplainer repository.
    
    parser.add_argument(
        "--source-zip",
        type=Path,
        required=False,
        default=None,
        help=(
            "Optional local PyExplainer replication-package ZIP. "
            "If omitted, verified datasets are downloaded from "
            "the pinned official upstream commit."
        ),
    )

    # تحديد مجلد إلزامي لحفظ الأصول المعاد بناؤها.
    # Require an output directory for the rebuilt assets.
    
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "Directory where reconstructed runtime assets "
            "will be written."
        ),
    )

    return parser.parse_args()

# إدارة عملية التحقق من البيانات وإعادة بناء الأصول وحفظها.
# Manage dataset verification, asset reconstruction, and saving.

def main() -> None:
    args = parse_args()

    # التحقق من بيانات الأرشيف المحلي إذا تم تحديده.
    # وإلا يتم التحقق من البيانات المحملة من المصدر الرسمي.
    # Verify the local archive if one is provided.
    # Otherwise, verify the datasets from the official source.
    
    if args.source_zip is not None:
        validate_source_zip(
            source_zip=args.source_zip,
        )
    else:
        print(
            "Source mode: pinned official upstream commit"
        )

        validate_upstream_sources()

    # تحويل مسار مجلد المخرجات إلى مسار كامل على الجهاز.
    # Convert the output directory path to a full path on the computer.
    
    output_dir = args.output_dir.expanduser().resolve()

    # إعادة بناء الأصول وحفظها وإرجاع معلومات الملفات الناتجة.
    # Rebuild and save the assets, then return their manifest information.
    
    manifest = write_reconstructed_assets(
        source_zip=args.source_zip,
        output_dir=output_dir,
    )

    print()
    print(
        "Runtime assets written to:",
        output_dir,
    )

    # عرض بصمات SHA-256 لحزم الأصول المحفوظة لكل مشروع.
    # Display the SHA-256 hashes of the saved asset bundles for both projects.
    
    print(
        "OpenStack SHA256:",
        manifest["bundles"]["OpenStack"]["sha256"],
    )

    print(
        "Qt SHA256:",
        manifest["bundles"]["Qt"]["sha256"],
    )

    # عرض المسار المطلوب لمتغير البيئة حتى يستطيع النظام تحميل الأصول المحفوظة.
    # Show the environment variable path so the system can load the saved assets.
    
    print()
    print(
        "Set CPIT601_RUNTIME_ASSET_DIR to:"
    )

    print(
        output_dir
    )

# تشغيل الدالة الرئيسية عند تنفيذ هذا الملف مباشرة، وليس عند استيراده.
# Run the main function when this file is executed directly, not when it is imported.

if __name__ == "__main__":
    main()
