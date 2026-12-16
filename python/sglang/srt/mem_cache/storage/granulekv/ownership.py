"""An advisory exclusive owner for this deployment's direct-SSD adapter."""

import fcntl
import os
import stat
from pathlib import Path

LOCK_PATH = Path("/home/xhk/llm-inference/.granulekv-0000-49-00-0.lock")


def claim_device(path=LOCK_PATH):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    handle = os.fdopen(fd, "r+")
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
            raise RuntimeError(
                "GranuleKV lock must be a regular file owned by this user"
            )
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle
