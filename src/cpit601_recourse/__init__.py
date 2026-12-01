"""CPIT 601 feasibility-aware JIT-SDP recourse package."""

# إتاحة الدالة الرئيسية للمستخدم مباشرة من الحزمة البرمجية.
# Make the main recourse function available directly from the package.

from .api import run_recourse

# تحديد رقم الإصدار الحالي للحزمة البرمجية.
# Define the current version of the Python package.

__version__ = "0.1.0"

# تحديد العناصر التي يتم تصديرها عند استيراد جميع عناصر الحزمة.
# Define which items are exported when importing all items from the package.

__all__ = [
    "run_recourse",
]
