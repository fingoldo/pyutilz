"""Helpers for uploading/downloading files to/from Google Cloud Storage and Amazon S3."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
logger=logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import os
from os.path import exists
from time import sleep
from typing import Any as _Any, Optional as _Optional

from pyutilz.core.atomic_write import replace_with_retry

# --------------------------------------------------------------------------------------------------------------
# Inits
# --------------------------------------------------------------------------------------------------------------

s3: _Any = None
S3_BUCKET_NAME: _Optional[str] = None  # To be configured by user

# --------------------------------------------------------------------------------------------------------------
# Google cloud storage
# --------------------------------------------------------------------------------------------------------------


# pause between polls of a model artifact that is not ready yet.
_POLL_SLEEP_SECONDS = 10
# consecutive failed downloads of one object before get_from_s3_or_cache gives up and raises.
_MAX_DOWNLOAD_ATTEMPTS = 5
# archives of one object that cannot be unpacked before it gives up: each of them was a whole download.
_MAX_UNPACK_ATTEMPTS = 5

def _gcp_storage_bucket(bucket_name, acc_file):
    """Open a GCS bucket handle using a service-account JSON key file.

    2026-08-02 near-duplicate-function-body finding: gcp_storage_upload_blob and
    gcp_storage_download_blob independently duplicated this client/bucket setup;
    extracted so a future change (retry config, a different auth path) lands once.
    """
    from google.cloud import storage

    storage_client = storage.Client.from_service_account_json(acc_file)
    return storage_client.bucket(bucket_name)


def gcp_storage_upload_blob(bucket_name: str, source_file_name: str, destination_blob_name: str, acc_file: str) -> None:
    """Upload a local file to a GCS bucket using a service-account JSON key file."""
    bucket = _gcp_storage_bucket(bucket_name, acc_file)
    blob = bucket.blob(destination_blob_name)
    blob.upload_from_filename(source_file_name)

    logger.info("File %s uploaded to %s.", source_file_name, destination_blob_name)


def gcp_storage_download_blob(bucket_name: str, source_blob_name: str, destination_file_name: str, acc_file: str) -> None:
    """Download a blob from a GCS bucket to a local file using a service-account JSON key file."""
    bucket = _gcp_storage_bucket(bucket_name, acc_file)

    # Construct a client side representation of a blob.
    # Note `Bucket.blob` differs from `Bucket.get_blob` as it doesn't retrieve
    # any content from Google Cloud Storage. As we don't need additional data,
    # using `Bucket.blob` is preferred here.
    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)

    logger.info("Blob %s downloaded to %s.", source_blob_name, destination_file_name)


# --------------------------------------------------------------------------------------------------------------
# Amazon cloud storage
# --------------------------------------------------------------------------------------------------------------

def connect_to_s3(file: str = "settings.ini") -> _Optional[_Any]:
    """Read AWS credentials from the ``[S3]`` section of a config file and open an S3 resource.

    Sets the module-level ``s3`` global to the created boto3 S3 resource and returns it.
    Returns None with a warning (leaving ``s3`` unset) if the file does not hold both credentials. What boto3 finds by itself (the environment,
    ``~/.aws/credentials``, the role of the machine) is not used in their place, because it may belong to another account; a program that wants to work
    with it sets ``cloud.s3 = boto3.resource("s3")``.
    """
    global s3
    import boto3
    from pyutilz.text.strings import read_config_file

    # Regression fix: `object=globals()` made read_config_file() write into THIS MODULE's
    # global namespace dict, not the local variables `aws_access_key_id`/`aws_secret_access_key`
    # declared just below -- Python resolves those names as the function's own local bindings
    # (compile-time scoping) throughout the whole function body, which the globals() mutation
    # never touched. boto3.Session() below was therefore ALWAYS called with (None, None),
    # silently falling back to ambient credentials (env vars / ~/.aws/credentials / an IAM
    # role) if any existed, or raising NoCredentialsError on the first real S3 call otherwise --
    # regardless of what settings.ini actually contained.
    creds: dict = {}
    s3 = None
    read_config_file(file=file, object=creds, section="S3", variables="aws_access_key_id,aws_secret_access_key")
    missing = [name for name in ("aws_access_key_id", "aws_secret_access_key") if not creds.get(name)]
    if missing:
        logger.warning("Not connected to S3: no %s in section [S3] of %s", " and no ".join(missing), file)
        return None
    s3 = boto3.Session(**creds).resource("s3")
    return s3


def _require_s3() -> _Any:
    """The client that :func:`connect_to_s3` has set; raises RuntimeError when there is none."""
    if s3 is None:
        raise RuntimeError("pyutilz.cloud.cloud.s3 is not set; call connect_to_s3() first")
    return s3


def s3_file_exists(key: str, bucket: str) -> bool:
    """Check whether an object with the given key exists in an S3 bucket (via a HEAD request)."""
    # Regression fix: a blanket `except Exception: return False` conflated a genuine "object
    # missing" 404 (the case this function is meant to report) with the module-level `s3`
    # global being None (connect_to_s3() never called, or it failed) -- an AttributeError on
    # `s3.meta` -- and with real botocore auth/network errors. All three previously looked
    # identical to a caller, masking the real root cause behind a misleading "not found" log
    # message and (in get_from_s3_or_cache()) an indefinite polling loop for a file that could
    # never appear "uploaded" no matter how long the wait, because the client was never
    # actually configured/reachable.
    client = _require_s3().meta.client
    try:
        from botocore.exceptions import ClientError

        client.head_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
            return False
        raise
    else:
        return True

def get_from_s3_or_cache(local_object_path: str, s3_object_path: str, temp_dir: str) -> None:
    """
    Gets an object from s3 or local filesystem (including zipped version).
    If not found even on s3, reports and starts waiting cycle until expected object is uploaded.

    Raises RuntimeError when a download is needed and :func:`connect_to_s3` has not been called, after 5 failed downloads in a row, and after 5
    archives that cannot be unpacked; FileNotFoundError when the archive does not hold the object.
    """
    if S3_BUCKET_NAME is None:
        raise ValueError("pyutilz.cloud.cloud.S3_BUCKET_NAME must be configured before calling get_from_s3_or_cache()")
    download_failures = 0
    unpack_failures = 0
    while not exists(local_object_path):
        bDownload = True
        if s3_object_path.endswith(".zip") and exists(local_object_path + ".zip"):
            logger.info("Zipped version of %s found in local FS", s3_object_path)
            bDownload = False

        if bDownload:
            _require_s3()  # not a failed download: no attempt and no pause can help
            try:
                _download_model_from_s3(local_object_path, s3_object_path, S3_BUCKET_NAME)
            except Exception as e:
                # A persistent error (bad IAM perms, always-corrupt object) must end in an exception, not an endless poll.
                download_failures += 1
                if download_failures >= _MAX_DOWNLOAD_ATTEMPTS:
                    raise RuntimeError(f"Giving up on {s3_object_path!r} from bucket {S3_BUCKET_NAME!r} after {download_failures} failed downloads") from e
                sleep(_POLL_SLEEP_SECONDS)
            else:
                download_failures = 0
        else:
            unpack_error = _unpack_local_zip(local_object_path, s3_object_path, temp_dir)
            if unpack_error is not None:
                # Counted apart from the downloads: when the object itself is damaged, every download succeeds and brings the same archive.
                unpack_failures += 1
                if unpack_failures >= _MAX_UNPACK_ATTEMPTS:
                    raise RuntimeError(
                        f"Giving up on {s3_object_path!r} from bucket {S3_BUCKET_NAME!r} after {unpack_failures} archives that cannot be unpacked"
                    ) from unpack_error
                sleep(_POLL_SLEEP_SECONDS)


def _download_model_from_s3(local_object_path: str, s3_object_path: str, bucket: str) -> None:
    """Download ``s3_object_path`` from ``bucket`` (to ``<local>.zip`` for a zip key) when it exists, else warn and sleep.

    A failed download is logged at ERROR and re-raised; the caller owns the retry budget and the pause.
    """
    # If file exists in our s3
    if s3_file_exists(s3_object_path, bucket):
        # Load model from our s3
        try:
            if s3_object_path.endswith(".zip"):
                s3.meta.client.download_file(Bucket=bucket, Key=s3_object_path, Filename=local_object_path + ".zip")
            else:
                s3.meta.client.download_file(Bucket=bucket, Key=s3_object_path, Filename=local_object_path)
        except Exception as e:
            # A persistent per-object failure (bad IAM perms, always-corrupt remote
            # object) previously retried with only network-RTT pacing -- no backoff --
            # unlike this function's two sibling failure branches ("not found in bucket"
            # and "corrupt zip", both `sleep(10)`). Matching them here closes the same
            # busy-loop risk class already fixed in those two branches.
            logger.error("Error while downloading model %s from bucket %s: %s", s3_object_path, bucket, e)
            raise
        else:
            logger.info("Downloaded model %s from bucket %s", s3_object_path, bucket)
    else:
        logger.warning("Model %s not found in bucket %s", s3_object_path, bucket)
        sleep(_POLL_SLEEP_SECONDS)


def _move_into(source: str, target: str) -> None:
    """Move what is in the folder ``source`` into the folder ``target``; files that are there already are replaced."""
    for name in os.listdir(source):
        moved, place = os.path.join(source, name), os.path.join(target, name)
        if os.path.isdir(moved) and os.path.isdir(place):
            _move_into(moved, place)
        else:
            replace_with_retry(moved, place)


def _unpack_whole(archive: str, target: str) -> None:
    """Unpack ``archive`` into the folder ``target``, all of it or, when it is damaged, nothing.

    An archive is unpacked file by file, and a damaged file is noticed at its end. Unpacked in place it would stay behind, and the caller, who looks only
    whether the object exists, would take it for the object, as would another process in the middle of the unpacking.
    """
    import shutil
    import tempfile

    os.makedirs(target, exist_ok=True)
    unpacked = tempfile.mkdtemp(prefix=".unpacking-", dir=target)
    try:
        shutil.unpack_archive(archive, unpacked)
        _move_into(unpacked, target)
    finally:
        shutil.rmtree(unpacked, ignore_errors=True)


def _unpack_local_zip(local_object_path: str, s3_object_path: str, temp_dir: str) -> _Optional[Exception]:
    """Unpack the local ``<local>.zip`` into ``temp_dir``; fail loudly if the object still does not appear there.

    An archive that cannot be unpacked is logged and removed, and the error is returned; the caller owns the count and the pause.
    """
    if s3_object_path.endswith(".zip"):
        if exists(local_object_path + ".zip"):
            # unpack it
            try:
                _unpack_whole(local_object_path + ".zip", temp_dir)
            except Exception as e:
                # Regression fix: previously neither removed the corrupted zip nor
                # slept -- the `while not exists(local_object_path):` loop immediately
                # re-entered with the exact same on-disk state (unpack always fails the
                # same way), an unbounded zero-delay busy loop pinning a CPU core at
                # 100% forever. Removing the corrupted file lets the next iteration
                # re-download it instead, after the caller's pause.
                logger.error("Error while unpacking model from bucket %s: %s", local_object_path + ".zip", e)
                try:
                    os.remove(local_object_path + ".zip")
                except OSError as remove_err:
                    logger.error("Could not remove corrupted archive %s: %s", local_object_path + ".zip", remove_err)
                return e
            else:
                logger.info("Unzipped model from archive %s", local_object_path + ".zip")
                os.remove(local_object_path + ".zip")
                # The archive is extracted to temp_dir, which need not be the parent of
                # local_object_path, and nothing verified the object actually appeared
                # there. When it did not, the enclosing `while not exists(...)` loop simply
                # re-downloaded, re-unpacked and re-deleted forever with no sleep on the
                # success path -- an unbounded S3 download loop incurring real transfer
                # charges. Fail loudly instead: no amount of retrying changes an archive
                # whose internal layout does not match the caller's expectation.
                if not exists(local_object_path):
                    raise FileNotFoundError(
                        f"get_from_s3_or_cache: archive {s3_object_path} was unpacked into {temp_dir!r} "
                        f"but {local_object_path!r} still does not exist -- check the archive layout "
                        f"and that temp_dir is the directory the object is expected in"
                    )
    return None
