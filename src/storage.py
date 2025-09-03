import boto3
from botocore.exceptions import ClientError
from src.config import Settings

class S3Storage:
    def __init__(self, config: Settings):
        self.s3 = boto3.client(
            's3',
            aws_access_key_id=config.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
            region_name=config.AWS_DEFAULT_REGION
        )
        self.bucket = config.S3_BUCKET_NAME

    def upload_file(self, file_content: bytes, key: str) -> bool:
        try:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=file_content)
            return True
        except ClientError as e:
            print(f"S3 upload error: {e}")
            return False

    def download_file(self, key: str) -> bytes:
        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=key)
            return response['Body'].read()
        except ClientError as e:
            print(f"S3 download error: {e}")
            return b""

    def list_files(self, prefix: str = "") -> list:
        try:
            response = self.s3.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
            return [item['Key'] for item in response.get('Contents', [])]
        except ClientError as e:
            print(f"S3 list error: {e}")
            return [] 