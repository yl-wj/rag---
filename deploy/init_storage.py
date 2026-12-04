"""Idempotently prepare application and Milvus buckets before API startup."""

import json
import os

from minio import Minio

client = Minio(
    os.environ.get("MINIO_ENDPOINT", "minio:9000"),
    access_key=os.environ["MINIO_ACCESS_KEY"],
    secret_key=os.environ["MINIO_SECRET_KEY"],
    secure=False,
)
app_bucket = os.environ.get("MINIO_BUCKET_NAME", "knowledge-base-files")
milvus_bucket = os.environ.get("MILVUS_BUCKET", "milvus")
for bucket in (app_bucket, milvus_bucket):
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
client.set_bucket_policy(app_bucket, json.dumps({
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow", "Principal": {"AWS": ["*"]},
        "Action": ["s3:GetObject"], "Resource": [f"arn:aws:s3:::{app_bucket}/*"],
    }],
}))
print("Storage buckets are ready.")
