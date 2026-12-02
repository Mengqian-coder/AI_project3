"""校验 CIFAR-10；官方压缩包支持断点续传，校验通过后再解压。"""

import hashlib
import http.client
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

CIFAR10_ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"


def _matches_md5(path, expected):
    path = Path(path)
    if not path.is_file():
        return False
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def download_archive(url, path, md5, attempts=5, timeout=30):
    """保留已下载字节；正确处理续传、服务器忽略 Range 和不完整连接。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _matches_md5(path, md5):
        return path
    if attempts < 1:
        raise ValueError("attempts 必须为正数")
    last_error = None
    for attempt in range(1, attempts + 1):
        offset = path.stat().st_size if path.exists() else 0
        headers = {"User-Agent": "CIFAR10-lab/1.0", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        print(f"下载尝试 {attempt}/{attempts}，已保存 {offset / 1024**2:.1f} MiB", flush=True)
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                length = response.headers.get("Content-Length")
                expected = int(length) if length is not None else None
                total, mode = expected, "wb"
                if response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if match is None:
                        raise OSError("服务器返回了无效的 Content-Range")
                    start, end, total = map(int, match.groups())
                    if start != offset or not start <= end < total:
                        raise OSError("服务器返回的续传位置不一致")
                    if expected is not None and expected != end - start + 1:
                        raise OSError("服务器返回的分段长度不一致")
                    expected, mode = end - start + 1, "ab"
                elif response.status != 200:
                    raise OSError(f"意外的 HTTP 状态码: {response.status}")
                # 忽略续传而返回200时用wb覆盖，不能追加整个压缩包。
                received, last_progress = 0, time.monotonic()
                with path.open(mode) as stream:
                    while True:
                        try:
                            chunk = response.read(1024 * 1024)
                        except http.client.IncompleteRead as error:
                            stream.write(error.partial)
                            raise
                        if not chunk:
                            break
                        stream.write(chunk)
                        received += len(chunk)
                        if time.monotonic() - last_progress >= 5:
                            saved = stream.tell()
                            progress = f"{saved / total:.1%}" if total else f"{saved / 1024**2:.1f} MiB"
                            print(f"下载进度: {progress}", flush=True)
                            last_progress = time.monotonic()
                if expected is not None and received != expected:
                    raise OSError(f"连接提前结束: {received}/{expected} 字节")
                if total is not None and path.stat().st_size < total:
                    raise OSError("只收到部分内容，将继续续传")
            if _matches_md5(path, md5):
                return path
            path.write_bytes(b"")
            raise OSError("完整压缩包 MD5 不匹配，下一次重新下载")
        except urllib.error.HTTPError as error:
            if error.code == 416:
                path.write_bytes(b"")
            last_error = error
            error.close()
        except (OSError, http.client.HTTPException) as error:
            last_error = error
        print(f"本次未完成: {last_error}", flush=True)
        if attempt < attempts:
            time.sleep(min(attempt, 3))
    raise RuntimeError(f"下载未完成；已保留 {path}，恢复网络后可重新运行续传。") from last_error


def ensure_cifar10(data_dir):
    """已有数据逐文件校验；缺失时复用或下载官方压缩包，再解压。"""
    from torchvision.datasets import CIFAR10
    from torchvision.datasets.utils import extract_archive

    data_dir = Path(data_dir)
    folder = data_dir / CIFAR10.base_folder
    files = [*CIFAR10.train_list, *CIFAR10.test_list, (CIFAR10.meta["filename"], CIFAR10.meta["md5"])]
    if all(_matches_md5(folder / name, md5) for name, md5 in files):
        return
    archive = download_archive(CIFAR10.url, data_dir / CIFAR10.filename, CIFAR10.tgz_md5)
    print("数据包校验通过，正在解压 CIFAR-10...", flush=True)
    extract_archive(str(archive), str(data_dir))
    if not all(_matches_md5(folder / name, md5) for name, md5 in files):
        raise RuntimeError("解压后的数据文件校验失败，请检查磁盘空间。")
