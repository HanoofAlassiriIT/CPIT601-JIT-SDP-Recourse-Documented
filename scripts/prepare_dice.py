
"""Prepare experiment data and DiCE explainers."""

from pathlib import Path
import runpy

import pandas as pd
import dice_ml

from cpit601_recourse.predictor import load_project_bundle


# COMMON - Steps 01-03
# تحميل البيانات وتجهيزها وتقسيمها زمنيًا.
# Load, prepare, and split the data by time.

def load_experiment_data(project):

    # COMMON - Step 01
    # تحميل دوال تجهيز البيانات وإعدادات إعادة البناء.
    # Load data preparation functions and reconstruction settings.

    prepare_path = (
        Path(__file__).resolve().parent
        / "prepare_assets.py"
    )

    prepare = runpy.run_path(
        str(prepare_path)
    )

    spec = prepare["load_reconstruction_spec"]()

    project_spec = spec["projects"][project]

    settings = spec["shared_settings"]

    # تحميل بيانات المشروع من المصدر المعتمد.
    # Load the project data from the reference source.

    frame = prepare["read_upstream_project_csv"](
        project=project,
        spec=spec
    )

    # COMMON - Step 02
    # تحديد الفترة الزمنية المعتمدة للمشروع.
    # Select the reference time period for the project.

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

    # إنشاء التصنيف الثنائي للعيوب.
    # Create binary defect labels.

    frame["defect"] = (
        frame["bugcount"] > 0
    ).astype(int)

    # ترتيب سجلات Commit زمنيًا.
    # Sort commits by date.

    frame["author_datetime"] = pd.to_datetime(
        frame["author_date"],
        unit="s"
    )

    frame = frame.sort_values(
        "author_datetime"
    ).reset_index(drop=True)

    # تحويل خاصية self إلى قيم عددية.
    # Convert the self feature into numeric values.

    frame["self"] = frame["self"].apply(
        lambda value: 1 if value is True else 0
    )

    # تحويل القيم الزمنية من الثواني إلى الأيام.
    # Convert time values from seconds to days.

    frame["rtime"] = (
        frame["rtime"] / 3600
    ) / 24

    frame["age"] = (
        frame["age"] / 3600
    ) / 24

    # استخدام معرف Commit فهرسًا للبيانات.
    # Use the commit ID as the data index.

    frame = frame.set_index("commit_id")

    # اختيار الخصائص المعتمدة وتعويض القيم المفقودة.
    # Select the required features and fill missing values.

    X = frame[
        project_spec["features"]
    ].fillna(0).copy()

    y = frame["defect"].astype(int).copy()

    # COMMON - Step 03
    # تحديد حدود التقسيم الزمني.
    # Define the time-based split boundaries.

    train_end = int(
        len(X)
        * settings["official_train_fraction"]
    )

    development_end = int(
        train_end
        * settings["development_fraction_of_train"]
    )

    # إرجاع مجموعات Development وValidation وTest.
    # Return the Development, Validation, and Test sets.

    return {
        "X_dev": X.iloc[:development_end].copy(),

        "y_dev": y.iloc[:development_end].copy(),

        "X_val": X.iloc[
            development_end:train_end
        ].copy(),

        "y_val": y.iloc[
            development_end:train_end
        ].copy(),

        "X_test": X.iloc[train_end:].copy(),

        "y_test": y.iloc[train_end:].copy()
    }


# COMMON - Steps 04-06
# إنشاء مفسر DiCE باستخدام بيانات Development الحقيقية.
# Create the DiCE explainer using real Development data.

def build_dice_explainer(project, data):

    X_dev = data["X_dev"]

    y_dev = data["y_dev"]

    # COMMON - Step 04
    # تحميل نموذج التنبؤ المدرب مسبقًا.
    # Load the trained prediction model.

    bundle = load_project_bundle(project)

    predictor = bundle["predictor"]

    # COMMON - Step 05
    # التحقق من تطابق السجلات النظيفة مع المرجع المستخدم.
    # Check that the clean commits match the reference data.

    pd.testing.assert_frame_equal(
        X_dev.loc[y_dev == 0],
        bundle["X_clean"]
    )

    # COMMON - Step 06
    # تجهيز بيانات DiCE باستخدام Development دون SMOTE.
    # Prepare DiCE data using Development without SMOTE.

    dice_train = X_dev.copy()

    dice_train["defect"] = y_dev.values

    # اعتبار self خاصية فئوية في DiCE.
    # Treat self as a categorical feature in DiCE.

    continuous_features = [
        col for col in X_dev.columns
        if col != "self"
    ]

    # إنشاء واجهة البيانات الخاصة بمكتبة DiCE.
    # Create the DiCE data interface.

    dice_data = dice_ml.Data(
        dataframe=dice_train,
        continuous_features=continuous_features,
        outcome_name="defect"
    )

    # ربط نموذج Random Forest بمكتبة DiCE.
    # Connect the Random Forest model to DiCE.

    dice_model = dice_ml.Model(
        model=predictor,
        backend="sklearn"
    )

    # إنشاء مفسر DiCE باستخدام طريقة البحث العشوائي.
    # Create the DiCE explainer using random search.

    return dice_ml.Dice(
        dice_data,
        dice_model,
        method="random"
    )
