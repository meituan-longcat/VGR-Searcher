"""Temporary signed access to private Alibaba Cloud OSS query images."""

import base64
from uuid import uuid4

from net import FrameworkError


def upload_query_image(encoded_jpeg, cfg):
    import oss2

    if not all((cfg.oss_access_key_id, cfg.oss_access_key_secret, cfg.oss_region, cfg.oss_bucket)):
        raise FrameworkError("Missing OSS bucket, region, or access credentials.")
    if not cfg.oss_endpoint.startswith("https://"):
        raise FrameworkError("OSS_ENDPOINT must be a public HTTPS endpoint.")
    try:
        auth = oss2.AuthV4(cfg.oss_access_key_id, cfg.oss_access_key_secret)
        bucket = oss2.Bucket(auth, cfg.oss_endpoint, cfg.oss_bucket, region=cfg.oss_region, connect_timeout=30)
        key = f"images/{uuid4().hex}.jpg"
        bucket.put_object(key, base64.b64decode(encoded_jpeg, validate=True),
                          headers={"Content-Type": "image/jpeg"})
        return bucket.sign_url("GET", key, 3600)
    except Exception as exc:
        raise FrameworkError(f"OSS image upload failed ({type(exc).__name__}).") from None
