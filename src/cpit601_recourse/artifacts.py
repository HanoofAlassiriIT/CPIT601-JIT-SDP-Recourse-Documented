"""Artifact integrity utilities for frozen research assets."""

from __future__ import annotations

import hashlib
from pathlib import Path


# تعريف خطأ خاص يُستخدم عند اختلاف بصمة الملف عن البصمة المرجعية.
# Define a special error for files that do not match the reference hash.

class ArtifactIntegrityError(RuntimeError):
    """Raised when a frozen artifact fails integrity verification."""

# حساب بصمة SHA-256 لمحتوى الملف وإرجاعها بصيغة نصية.
# Calculate the SHA-256 hash of a file and return it as a string.

def sha256_file(
    path: str | Path,
) -> str:
    """Return SHA-256 for a file."""

    # تحويل المسار المدخل إلى كائن Path للتعامل مع الملف.
    # Convert the input path to a Path object to work with the file.
    
    path = Path(path)

    # إيقاف التنفيذ إذا كان الملف المطلوب غير موجود.
    # Stop if the required file does not exist.

    if not path.exists():
        raise FileNotFoundError(
            f"Artifact does not exist: {path}"
        )

    # التأكد من أن المسار يشير إلى ملف وليس إلى مجلد.
    # Check that the path points to a file, not a directory.
    
    if not path.is_file():
        raise IsADirectoryError(
            f"Expected file artifact: {path}"
        )

    
    # إنشاء كائن لحساب بصمة SHA-256 لمحتوى الملف.
    # Create a SHA-256 object to calculate the file hash.
    
    digest = hashlib.sha256()

    # فتح الملف بصيغة ثنائية وقراءته على أجزاء حجم كل منها 1 MiB.
    # تستمر القراءة حتى نهاية الملف دون تحميله كاملًا في الذاكرة.
    # Open the file in binary mode and read it in 1 MiB chunks.
    # Read until the end without loading the whole file into memory.

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            # إضافة الجزء الحالي من الملف إلى عملية حساب البصمة.
            # Add the current file chunk to the hash calculation.
            
            digest.update(chunk)

    # إرجاع البصمة النهائية لجميع محتويات الملف بصيغة سداسية عشرية.
    # Return the final hash of the whole file as a hexadecimal string.
    
    return digest.hexdigest()

# مقارنة بصمة الملف الفعلية بالبصمة المرجعية وإرجاع نتيجة المقارنة.
# Compare the actual file hash with the reference hash and return the result.

def verify_sha256(
    path: str | Path,
    expected_sha256: str,
) -> bool:
    """Return True if a file matches the expected SHA-256."""

    # حساب بصمة محتوى الملف الحالي باستخدام الدالة السابقة.
    # Calculate the current file hash using the previous function.
    
    actual = sha256_file(path)

    # تحويل البصمة المرجعية إلى أحرف صغيرة ثم مقارنتها بالبصمة الفعلية.
    # إرجاع True عند التطابق وFalse عند الاختلاف.
    # Convert the reference hash to lowercase and compare it with the actual hash.
    # Return True if they match and False if they do not.
    
    return actual == expected_sha256.lower()

# اشتراط تطابق بصمة الملف مع البصمة المرجعية قبل السماح باستخدامه.
# Require the file hash to match the reference hash before using the file.

def require_sha256(
    path: str | Path,
    expected_sha256: str,
) -> str:
    """Verify SHA-256 or raise ArtifactIntegrityError.

    Returns the verified actual SHA-256.
    """

    # تجهيز مسار الملف المطلوب التحقق منه.
    # Prepare the path of the file to be checked.
    
    path = Path(path)

    # حساب بصمة الملف الفعلية وتجهيز البصمة المرجعية للمقارنة.
    # Calculate the actual file hash and prepare the reference hash for comparison.
    
    actual = sha256_file(path)
    expected = expected_sha256.lower()

    # إيقاف التنفيذ عند اختلاف البصمتين وعرض مسار الملف والبصمتين لتحديد سبب الخطأ.
    # Stop if the hashes do not match and show the file path and both hashes.
    
    if actual != expected:
        raise ArtifactIntegrityError(
            "Artifact integrity check failed. "
            f"path={path}; "
            f"expected_sha256={expected}; "
            f"actual_sha256={actual}"
        )

    # إرجاع بصمة الملف الفعلية بعد التأكد من مطابقتها للبصمة المرجعية.
    # Return the actual file hash after confirming that it matches the reference hash.
    
    return actual
