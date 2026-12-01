
"""Run the complete JIT-SDP recourse experiments."""

import argparse
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tqdm.auto import tqdm

from prepare_dice import (
    load_experiment_data,
    build_dice_explainer,
)

from cpit601_recourse import run_recourse
from cpit601_recourse.predictor import predict_labels


PROJECTS = ["OpenStack", "Qt"]


# COMMON - Experiment Step 01
# تحديد سجلات Test المصنفة فعليًا وتنبؤيًا بأنها معيبة.
# Select test commits with actual and predicted defective labels.

def select_true_positive_commits(project, data):

    X_test = data["X_test"]
    y_test = data["y_test"]

    predictions = np.asarray(
        predict_labels(project, X_test)
    )

    tp_mask = (
        (y_test.to_numpy() == 1)
        & (predictions == 1)
    )

    X_tp = X_test.loc[tp_mask].copy()

    assert X_tp.index.is_unique

    return X_tp


# RQ3 - DiCE-All preparation
# استعادة طريقة تجهيز مدخلات DiCE-All المستخدمة في التجربة الأصلية.
# Restore the original input preparation for DiCE-All.

def restore_dice_all_queries(project, X_tp):

    # حفظ وقراءة السجلات باستخدام إعدادات CSV الأصلية.
    # Write and read commits using the original CSV settings.

    csv_buffer = io.StringIO()

    X_tp.to_csv(
        csv_buffer,
        index=True,
        float_format="%.17g"
    )

    csv_buffer.seek(0)

    restored_tp = pd.read_csv(
        csv_buffer,
        index_col=0
    )

    # التحقق من ثبات معرفات السجلات وترتيب الخصائص.
    # Check commit identities and feature order.

    assert X_tp.index.equals(restored_tp.index)
    assert X_tp.columns.equals(restored_tp.columns)

    # التحقق من اتساق القيم العددية.
    # Check numerical consistency.

    np.testing.assert_allclose(
        X_tp.to_numpy(dtype=float),
        restored_tp.to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12
    )

    # التحقق من عدم تغير تصنيفات النموذج.
    # Check that model predictions remain unchanged.

    np.testing.assert_array_equal(
        predict_labels(project, X_tp),
        predict_labels(project, restored_tp)
    )

    return restored_tp


# COMMON - Experiment Step 02
# تنفيذ تجربة واحدة باستخدام الطريقة وإعداد التدخل المحددين.
# Run one experiment using the selected method and configuration.

def run_experiment(
    project,
    method,
    configuration,
    X_tp,
    results_root,
    step_folder,
    dice_explainer=None
):

    commit_records = []
    cf_records = []

    method_name = f"{method}-{configuration}"

    # ترتيب مقاييس الجودة لاختيار أفضل اقتراح قابل للاستخدام.
    # Define the quality order for selecting the best usable candidate.

    quality_columns = [
        "n_changed_features",
        "plausibility_ratio",
        "robust_l1",
        "defect_probability"
    ]

    # المرور على سجلات TP حسب ترتيبها الزمني المعتمد.
    # Process TP commits in their fixed chronological order.

    for position, commit_id in enumerate(
        tqdm(
            X_tp.index,
            desc=f"{project} {method_name}"
        )
    ):

        query = X_tp.loc[[commit_id]].copy()

        # توليد الاقتراحات وتقييمها باستخدام واجهة النظام المشتركة.
        # Generate and evaluate candidates using the shared API.

        result = run_recourse(
            query=query,
            project=project,
            method=method,
            configuration=configuration,
            commit_id=str(commit_id),
            query_position=position,
            dice_explainer=dice_explainer
        )

        # إيقاف التنفيذ عند حدوث خطأ تقني غير متوقع.
        # Stop execution if an unexpected technical error occurs.

        if result.get("technical_error", False):

            raise RuntimeError(
                f"Technical error: {project}, "
                f"{method_name}, {commit_id}"
            )

        # تسجيل جميع الاقتراحات الناتجة بعد التقييم الموحد.
        # Record all candidates after unified evaluation.

        for cf in result["counterfactuals"]:

            cf_records.append({
                "project": project,
                "method": method_name,
                "configuration": configuration,
                "commit_id": str(commit_id),
                **cf
            })

        # اختيار الاقتراحات القابلة للاستخدام فقط.
        # Select only usable counterfactuals.

        usable = [
            cf
            for cf in result["counterfactuals"]
            if cf["usable"]
        ]

        # نجاح السجل عند وجود اقتراح قابل للاستخدام واحد على الأقل.
        # Mark a commit as successful if it has at least one usable candidate.

        success = len(usable) > 0

        assert success == result["recourse_success"]

        # اختيار أفضل اقتراح حسب ترتيب مقاييس الجودة المعتمد.
        # Select the best candidate using the fixed quality order.

        best = min(
            usable,
            key=lambda cf: tuple(
                cf[column]
                for column in quality_columns
            ),
            default=None
        )

        # تسجيل النتائج على مستوى Commit.
        # Record commit-level results.

        commit_records.append({
            "project": project,
            "method": method_name,
            "configuration": configuration,
            "commit_id": str(commit_id),
            "success": success,

            "n_returned_counterfactuals":
                result["n_returned_counterfactuals"],

            "n_usable": len(usable),

            "best_n_changes":
                best["n_changed_features"]
                if best else np.nan,

            "best_plausibility_ratio":
                best["plausibility_ratio"]
                if best else np.nan,

            "best_robust_l1":
                best["robust_l1"]
                if best else np.nan,

            "best_defect_probability":
                best["defect_probability"]
                if best else np.nan
        })

    # COMMON - Experiment Step 03
    # تحويل المخرجات إلى جداول وحفظها للتحليل.
    # Convert outputs into tables and save them for analysis.

    commits = pd.DataFrame(commit_records)
    counterfactuals = pd.DataFrame(cf_records)

    output_dir = results_root / step_folder

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    prefix = (
        f"{project.lower()}_"
        f"{method.lower()}_"
        f"{configuration.lower()}"
    )

    # حفظ النتائج على مستوى Commit.
    # Save commit-level results.

    commits.to_csv(
        output_dir / f"{prefix}_commit_level.csv",
        index=False,
        float_format="%.17g"
    )

    # حفظ النتائج على مستوى Counterfactual.
    # Save counterfactual-level results.

    counterfactuals.to_csv(
        output_dir / f"{prefix}_cf_level.csv",
        index=False,
        float_format="%.17g"
    )

    # حساب وعرض نسبة التغطية القابلة للاستخدام.
    # Calculate and display usable commit coverage.

    total = len(commits)

    successful = int(
        commits["success"].sum()
    )

    coverage = 100 * successful / total

    print("\nProject:", project)
    print("Method:", method_name)
    print("Total commits:", total)
    print("Successful commits:", successful)
    print(f"Usable commit coverage: {coverage:.2f}%")

    return commits, counterfactuals


# COMMON - Experiment Step 04
# تحديد معاملات التشغيل ومسارات الملفات.
# Define command-line arguments and file paths.

def parse_args():

    parser = argparse.ArgumentParser(
        description="Run the JIT-SDP recourse experiments."
    )

    parser.add_argument(
        "--asset-dir",
        type=Path,
        required=True,
        help="Directory containing reconstructed model assets."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for experiment results."
    )

    return parser.parse_args()


# COMMON - Experiment Step 05
# إدارة تنفيذ جميع التجارب البحثية.
# Manage the execution of all research experiments.

def main():

    args = parse_args()

    asset_dir = args.asset_dir.resolve()
    results_root = args.output_dir.resolve()

    # تحديد مسار النماذج والبيانات المرجعية المعاد بناؤها.
    # Set the reconstructed model and reference data directory.

    if not asset_dir.is_dir():

        raise FileNotFoundError(
            f"Asset directory not found: {asset_dir}"
        )

    os.environ[
        "CPIT601_RUNTIME_ASSET_DIR"
    ] = str(asset_dir)

    # إنشاء مجلد جديد لمنع استبدال نتائج سابقة.
    # Create a new directory to avoid overwriting earlier results.

    results_root.mkdir(
        parents=True,
        exist_ok=False
    )

    experiment_data = {}
    tp_queries = {}
    dice_explainers = {}

    # تجهيز بيانات المشروعين وتحديد سجلات TP.
    # Prepare both projects and select TP commits.

    for project in PROJECTS:

        data = load_experiment_data(project)

        experiment_data[project] = data

        tp_queries[project] = (
            select_true_positive_commits(
                project,
                data
            )
        )

        dice_explainers[project] = (
            build_dice_explainer(
                project,
                data
            )
        )

        print(
            project,
            "TP commits:",
            len(tp_queries[project])
        )

    # تحديد التجارب حسب تسلسل التشغيل الذي تحققنا منه.
    # Define experiments in the verified execution order.

    experiments = [

        # RQ1 and RQ2 - Proposed-Strict

        (
            "Proposed",
            "Strict",
            "Step_01_Proposed_Strict"
        ),

        # RQ1 and RQ2 - DiCE-Strict

        (
            "DiCE",
            "Strict",
            "Step_02_DiCE_Strict"
        ),

        # RQ3 - Proposed-Extended

        (
            "Proposed",
            "Extended",
            "Step_05_Proposed_Extended"
        ),

        # RQ3 - DiCE-Extended

        (
            "DiCE",
            "Extended",
            "Step_04_DiCE_Extended"
        ),

        # RQ3 - DiCE-All

        (
            "DiCE",
            "All",
            "Step_03_DiCE_All"
        )
    ]

    # تنفيذ كل إعداد على المشروعين.
    # Run each configuration on both projects.

    for method, configuration, step_folder in experiments:

        for project in PROJECTS:

            X_tp = tp_queries[project]

            explainer = None

            if method == "DiCE":

                explainer = dice_explainers[project]

                # استعادة طريقة تجهيز DiCE-All الأصلية.
                # Restore the original DiCE-All preparation.

                if configuration == "All":

                    X_tp = restore_dice_all_queries(
                        project,
                        X_tp
                    )

                    # إنشاء مفسر مستقل لتجربة DiCE-All.
                    # Create a fresh explainer for DiCE-All.

                    explainer = build_dice_explainer(
                        project,
                        experiment_data[project]
                    )

            run_experiment(
                project=project,
                method=method,
                configuration=configuration,
                X_tp=X_tp,
                results_root=results_root,
                step_folder=step_folder,
                dice_explainer=explainer
            )

    print("\nAll experiments completed.")

    print("Results directory:", results_root)


# تشغيل البرنامج عند تنفيذ الملف مباشرة.
# Run the program when the file is executed directly.

if __name__ == "__main__":
    main()
