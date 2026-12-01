
"""Regenerate Figure 2 from the experiment results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# RQ3 - Figure Step 01
# قراءة نتائج التغطية من جدول التحليل المعاد إنتاجه.
# Read coverage values from the regenerated results table.

def load_coverage_data(tables_dir):

    summary_path = (
        tables_dir
        / "strict_to_extended_summary.csv"
    )

    summary = pd.read_csv(summary_path)

    # تحديد ترتيب المشاريع وإعدادات التدخل.
    # Define the order of projects and intervention settings.

    settings = [
        ("OpenStack", "Strict"),
        ("OpenStack", "Extended"),
        ("Qt", "Strict"),
        ("Qt", "Extended")
    ]

    coverage = {
        "Proposed": [],
        "DiCE": []
    }

    # استخراج قيم التغطية لكل طريقة وإعداد.
    # Extract coverage values for each method and setting.

    for project, setting in settings:

        column = (
            f"{setting.lower()}_coverage_pct"
        )

        for method in ["Proposed", "DiCE"]:

            row = summary.loc[
                (summary["project"] == project)
                & (summary["method"] == method)
            ]

            assert len(row) == 1

            coverage[method].append(
                float(row[column].iloc[0])
            )

    return settings, coverage


# RQ3 - Figure Step 02
# إنشاء الرسم البياني لمقارنة التغطية.
# Create the coverage comparison figure.

def generate_figure(settings, coverage, output_path):

    x = np.arange(len(settings))

    width = 0.32

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    # رسم أعمدة الطريقة المقترحة.
    # Draw bars for the proposed method.

    proposed_bars = ax.bar(
        x - width / 2,
        coverage["Proposed"],
        width,
        label="Proposed",
        color="#595959"
    )

    # رسم أعمدة الطريقة المرجعية DiCE.
    # Draw bars for the DiCE baseline.

    dice_bars = ax.bar(
        x + width / 2,
        coverage["DiCE"],
        width,
        label="DiCE",
        color="#B3B3B3"
    )

    # عرض نسب التغطية فوق الأعمدة.
    # Display coverage values above the bars.

    ax.bar_label(
        proposed_bars,
        fmt="%.2f",
        padding=3
    )

    ax.bar_label(
        dice_bars,
        fmt="%.2f",
        padding=3
    )

    # تحديد أسماء المشاريع وإعدادات التدخل.
    # Set project and intervention setting labels.

    ax.set_xticks(x)

    ax.set_xticklabels([
        f"{project}\n{setting}"
        for project, setting in settings
    ])

    # تحديد عناوين المحاور ونطاق التغطية.
    # Set axis labels and coverage limits.

    ax.set_ylabel(
        "(%) Usable Commit Coverage"
    )

    ax.set_xlabel(
        "Project and Intervention Setting"
    )

    ax.set_ylim(0, 105)

    ax.set_yticks(
        np.arange(0, 101, 10)
    )

    # إضافة خطوط الشبكة ومفتاح الرسم.
    # Add grid lines and the figure legend.

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False
    )

    fig.tight_layout()

    # RQ3 - Figure Step 03
    # حفظ الرسم البياني بدقة مناسبة للبحث.
    # Save the figure at a suitable research resolution.

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved:", output_path)


# COMMON - Command-line arguments
# تحديد مسارات جداول النتائج والرسم البياني.
# Define the results table and figure paths.

def parse_args():

    parser = argparse.ArgumentParser(
        description="Regenerate Figure 2."
    )

    parser.add_argument(
        "--tables-dir",
        type=Path,
        required=True,
        help="Directory containing regenerated tables."
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for Figure 2."
    )

    return parser.parse_args()


# RQ3 - Figure Step 04
# إدارة عملية قراءة النتائج وإنتاج الرسم.
# Manage result loading and figure generation.

def main():

    args = parse_args()

    settings, coverage = load_coverage_data(
        args.tables_dir.resolve()
    )

    generate_figure(
        settings,
        coverage,
        args.output.resolve()
    )

    # عرض القيم المستخدمة في الرسم للتحقق منها.
    # Display the plotted values for verification.

    figure_data = pd.DataFrame({
        "Setting": [
            f"{project} {setting}"
            for project, setting in settings
        ],
        "Proposed": coverage["Proposed"],
        "DiCE": coverage["DiCE"]
    })

    print("\nFigure 2 data:")

    print(
        figure_data.round(2).to_string(
            index=False
        )
    )


# تشغيل البرنامج عند تنفيذ الملف مباشرة.
# Run the program when the file is executed directly.

if __name__ == "__main__":
    main()
