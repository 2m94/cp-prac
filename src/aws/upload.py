"""
upload.py
----------
Uploads an image to AWS S3 and returns the file path.

This is used to store uploaded images or dataset images in the cloud.
"""

import boto3
import uuid

BUCKET_NAME = "face-rekog-bucket"   # <-- change this to your real bucket

# Initialize boto3 S3 client (uses your AWS CLI credentials)
s3 = boto3.client("s3")


def upload_to_s3(file_bytes):
    """
    Upload image file to S3 and return the S3 key.
    """

    # Generate unique filename
    file_key = f"uploads/{uuid.uuid4()}.jpg"

    # Upload to S3
    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=file_key,
        Body=file_bytes,
        ContentType="image/jpeg"
    )

    return file_key
