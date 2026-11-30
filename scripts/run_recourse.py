"""Command-line interface for frozen JIT-SDP recourse."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from cpit601_recourse.api import run_recourse


# تشغيل نظام التنبؤ بالعيوب وتوليد الاقتراحات لسجل واحد من خلال سطر الأوامر.
# Run defect prediction and counterfactual recourse for one commit from the command line.

def main():

    # إنشاء واجهة لاستقبال خيارات التشغيل وعرض وصف البرنامج للمستخدم.
    # Create a command-line interface to read options and show the program description.
    
    parser = argparse.ArgumentParser(
        description=(
            "Run frozen JIT-SDP prediction and "
            "counterfactual recourse for one commit."
        )
    )

    # طلب مسار ملف CSV يحتوي على سجل واحد وخصائصه التنبؤية.
    # Require the path to a CSV file containing one commit and its prediction features.
    
    parser.add_argument(
        "--input-csv",
        required=True,
        help="Path to a one-row CSV containing predictor features.",
    )

    # تحديد المشروع الذي سيتم استخدام نموذجه المدرب مسبقًا: OpenStack أو Qt.
    # Select the project whose trained model will be used: OpenStack or Qt.
    
    parser.add_argument(
        "--project",
        required=True,
        choices=[
            "OpenStack",
            "Qt",
        ],
        help="Frozen project predictor to use.",
    )

    # اختيار طريقة توليد الاقتراحات بين Proposed وDiCE.
    # الطريقة الافتراضية هي Proposed.
    # Select Proposed or DiCE as the generation method.
    # The default method is Proposed.
    
    parser.add_argument(
        "--method",
        default="Proposed",
        choices=[
            "Proposed",
            "DiCE",
        ],
        help="Recourse method.",
    )

    # اختيار إعداد التدخل Strict أو Extended أو All.
    # الإعداد الافتراضي هو Strict، وتتحقق واجهة API من توافق الإعداد مع الطريقة.
    # Select the Strict, Extended, or All configuration.
    # The default is Strict. The API checks if the method supports the configuration.
    
    parser.add_argument(
        "--configuration",
        default="Strict",
        choices=[
            "Strict",
            "Extended",
            "All",
        ],
        help="Recourse configuration.",
    )

    # السماح بتحديد معرف السجل اختياريًا من سطر الأوامر.
    # Allow the user to provide an optional commit ID from the command line.
    
    parser.add_argument(
        "--commit-id",
        default=None,
        help=(
            "Optional commit identifier. "
            "If omitted, a commit_id column in the CSV is used when present."
        ),
    )

    # تحديد موقع السجل في التجربة لحساب البذرة العشوائية الخاصة بطريقة DiCE.
    # يبدأ الترقيم من صفر، وهو أيضًا القيمة الافتراضية.
    # Set the query position used to calculate the DiCE random seed.
    # Positions start from zero, which is also the default value.
    
    parser.add_argument(
        "--query-position",
        type=int,
        default=0,
        help=(
            "Zero-based query position used by the frozen "
            "DiCE seed rule."
        ),
    )

    # تحديد مسار كائن DiCE المحفوظ والمتوافق مع المشروع.
    # يصبح هذا المسار مطلوبًا عند اختيار طريقة DiCE.
    # Set the path to a saved DiCE explainer that is compatible with the project.
    # This path is required when the DiCE method is selected.
    
    parser.add_argument(
        "--dice-explainer",
        default=None,
        help=(
            "Path to a compatible stored DiCE explainer. "
            "Required when --method DiCE."
        ),
    )

    # تحديد مسار اختياري لحفظ النتائج في ملف JSON.
    # إذا لم يتم تحديد المسار، تعرض النتائج في سطر الأوامر.
    # Set an optional path to save the results as a JSON file.
    # If no path is given, print the results to the terminal.
    
    parser.add_argument(
        "--output-json",
        default=None,
        help=(
            "Optional output JSON path. "
            "If omitted, JSON is written to stdout."
        ),
    )

    # قراءة خيارات التشغيل التي أدخلها المستخدم والتحقق من الخيارات المطلوبة.
    # Read the user's command-line options and check the required arguments.
    
    args = parser.parse_args()

    # تجهيز مسار ملف البيانات والتأكد من وجوده قبل محاولة قراءته.
    # Prepare the input file path and check that the file exists before reading it.
    
    input_path = Path(
        args.input_csv
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    # قراءة ملف CSV وتحويل بيانات السجل إلى pandas DataFrame.
    # Read the CSV file and load the commit data into a pandas DataFrame.
    
    query_table = pd.read_csv(
        input_path
    )

    # التأكد من أن ملف البيانات يحتوي على سجل واحد فقط لأن واجهة التشغيل تعالج سجلًا واحدًا في كل مرة.
    # Check that the input file contains exactly one commit because the interface handles one commit at a time.
    
    if len(
        query_table
    ) != 1:
        raise ValueError(
            "Input CSV must contain exactly one row."
        )

    # استخدام معرف السجل المدخل من سطر الأوامر أولًا.
    # إذا لم يتم توفيره، يتم استخدام عمود commit_id من ملف CSV عند وجوده.
    # Use the commit ID provided from the command line first.
    # If none is given, use the commit_id column from the CSV file when available.
    
    commit_id = args.commit_id

    if (
        commit_id is None
        and "commit_id" in query_table.columns
    ):
        commit_id = str(
            query_table.iloc[
                0
            ][
                "commit_id"
            ]
        )

    # تهيئة كائن DiCE بقيمة None لأن الطريقة المقترحة لا تحتاج إليه.
    # Set the DiCE explainer to None because the proposed method does not need it.
    
    dice_explainer = None

    # تحميل كائن DiCE فقط عند اختيار طريقة DiCE والتأكد من توفير مساره.
    # Load the DiCE explainer only when DiCE is selected and check that its path is provided.
    
    if args.method == "DiCE":
        if args.dice_explainer is None:
            raise ValueError(
                "--dice-explainer is required when --method DiCE."
            )

        # تجهيز مسار ملف كائن DiCE والتأكد من وجوده قبل تحميله.
        # Prepare the DiCE explainer file path and check that it exists before loading it.
        
        dice_explainer_path = Path(
            args.dice_explainer
        )

        if not dice_explainer_path.exists():
            raise FileNotFoundError(
                "DiCE explainer not found: "
                + str(
                    dice_explainer_path
                )
            )

        # تحميل كائن DiCE المحفوظ مسبقًا دون إنشاء كائن جديد أو إعادة تدريب نموذج التنبؤ.
        # Load the saved DiCE explainer without creating a new explainer or training the prediction model again.
        
        dice_explainer = joblib.load(
            dice_explainer_path
        )

    # تمرير السجل الأصلي وخيارات التشغيل إلى واجهة النظام الرئيسية.
    # تنفيذ التنبؤ وتوليد الاقتراحات والتقييم الموحد وإرجاع النتائج.
    # Pass the original commit and selected options to the main API.
    # Run prediction, counterfactual generation, and unified evaluation, then return the results.
    
    result = run_recourse(
        query=query_table,
        project=args.project,
        method=args.method,
        configuration=args.configuration,
        commit_id=commit_id,
        query_position=args.query_position,
        dice_explainer=dice_explainer,
    )

    # تحويل نتائج النظام إلى نص JSON منظم مع الحفاظ على الأحرف غير الإنجليزية.
    # منع حفظ قيم NaN والقيم اللانهائية لأنها غير مدعومة في JSON القياسي.
    # Convert the results into formatted JSON and keep non-English characters.
    # Do not allow NaN or infinite values because standard JSON does not support them.
    
    output_text = json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    # عرض نتائج JSON في سطر الأوامر إذا لم يحدد المستخدم مسارًا لحفظها.
    # Print the JSON results to the terminal if no output path is provided.
    
    if args.output_json is None:
        print(
            output_text
        )

    else:

        # تجهيز مسار ملف المخرجات وإنشاء المجلدات المطلوبة إذا لم تكن موجودة.
        # Prepare the output file path and create any missing directories.
        
        output_path = Path(
            args.output_json
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # حفظ نتائج JSON في الملف المحدد باستخدام ترميز UTF-8.
        # Save the JSON results to the selected file using UTF-8 encoding.
        
        output_path.write_text(
            output_text + "\n",
            encoding="utf-8",
        )

        # إبلاغ المستخدم بنجاح حفظ النتائج وعرض مسار الملف.
        # Inform the user that the results were saved and show the file path.
        
        print(
            "Structured recourse output written to:",
            output_path,
        )

# تشغيل الدالة الرئيسية عند تنفيذ الملف مباشرة، وليس عند استيراده.
# Run the main function when this file is executed directly, not when it is imported.

if __name__ == "__main__":
    main()
