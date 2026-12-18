"""Create private S3 buckets before starting the tracking server."""

import os
import time

import boto3
from botocore.exceptions import ClientError, EndpointConnectionError

client = boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"])
for attempt in range(60):
    try:
        for bucket in ("mlflow-artifacts", "dvc-storage"):
            try:
                client.create_bucket(Bucket=bucket)
            except ClientError as error:
                if error.response["Error"]["Code"] not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                    raise
        print("Buckets ready")
        break
    except EndpointConnectionError:
        if attempt == 59:
            raise
        time.sleep(2)
