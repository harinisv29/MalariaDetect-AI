"""Input validation helpers for uploaded files."""

import os
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

import config


class ValidationError(Exception):
    """Raised when an uploaded file fails validation."""


def allowed_extension(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_EXTENSIONS


def validate_upload(file_storage) -> str:
    """
    Validates a Flask/Werkzeug FileStorage object.

    Checks:
        - a file was actually provided
        - filename has an allowed extension
        - content actually looks like an image (magic-byte sniffing)
        - size does not exceed config.MAX_CONTENT_LENGTH

    Returns a sanitised, secure filename. Raises ValidationError otherwise.
    """
    if file_storage is None or file_storage.filename == "":
        raise ValidationError("No file was selected for upload.")

    filename = secure_filename(file_storage.filename)
    if not filename:
        raise ValidationError("Invalid file name.")

    if not allowed_extension(filename):
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise ValidationError(f"Unsupported file type. Allowed types: {allowed}")

    # Size check (stream length)
    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    if size == 0:
        raise ValidationError("Uploaded file is empty.")
    if size > config.MAX_CONTENT_LENGTH:
        max_mb = config.MAX_CONTENT_LENGTH / (1024 * 1024)
        raise ValidationError(f"File too large. Maximum allowed size is {max_mb:.0f} MB.")

    # Verify the content is really a decodable image, not just a file
    # renamed with an image extension.
    raw = file_storage.stream.read()
    file_storage.stream.seek(0)
    try:
        Image.open(BytesIO(raw)).verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValidationError("File content does not appear to be a valid image.") from exc

    return filename
