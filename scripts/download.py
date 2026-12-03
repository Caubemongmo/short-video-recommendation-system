import os
import argparse
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse, unquote
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

MAX_NON_TXT_WORKERS = 3


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            for key, value in attrs:
                if key.lower() == "href" and value:
                    self.links.append(value)


def create_session(username, password, pool_size=4):
    session = requests.Session()
    session.auth = (username, password)

    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=retry,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def effective_workers(requested_workers, extensions):
    """Enforce the dataset's <=3 concurrent connection rule for non-.txt files."""
    non_txt = [ext for ext in extensions if ext.lower() != ".txt"]
    if non_txt and requested_workers > MAX_NON_TXT_WORKERS:
        return MAX_NON_TXT_WORKERS
    return requested_workers


def get_file_size(session, url):
    """Get file size via HEAD, falling back to a 1-byte range GET if needed."""
    try:
        response = session.head(url, allow_redirects=True, timeout=30)
        if response.status_code == 405:
            with session.get(
                url,
                headers={"Range": "bytes=0-0"},
                stream=True,
                allow_redirects=True,
                timeout=30,
            ) as r:
                r.raise_for_status()
                content_range = r.headers.get("Content-Range", "")
                if "/" in content_range:
                    total = content_range.rsplit("/", 1)[-1]
                    return int(total) if total.isdigit() else None
                return None

        response.raise_for_status()
        size = response.headers.get("Content-Length")
        return int(size) if size and size.isdigit() else None

    except (requests.RequestException, ValueError) as e:
        print(f"[SIZE ERROR] {url}: {e}")
        return None


def download_file(session, url, output_dir, force=False):
    """Download one file safely using a temporary .part file."""
    filename = os.path.basename(unquote(urlparse(url).path))
    if not filename:
        return f"[FAILED] {url}: invalid filename"

    filepath = os.path.join(output_dir, filename)
    partpath = f"{filepath}.part"

    if os.path.exists(filepath) and not force:
        return f"[SKIPPED] {filename} (already exists)"

    if os.path.exists(partpath):
        os.remove(partpath)

    try:
        with session.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()

            with open(partpath, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        os.replace(partpath, filepath)
        return f"[DOWNLOADED] {filename}"

    except (requests.RequestException, OSError) as e:
        if os.path.exists(partpath):
            os.remove(partpath)
        return f"[FAILED] {filename}: {e}"


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Flexible dataset downloader")
    parser.add_argument(
        "--base-url",
        default="https://fi.ee.tsinghua.edu.cn/datasets/short-video-dataset/raw_file/",
        help="Dataset directory URL",
    )
    parser.add_argument(
        "--username",
        default=os.getenv("DATA_USERNAME"),
        help="Username for HTTP authentication (or set DATA_USERNAME)",
    )
    parser.add_argument(
        "--password",
        default=os.getenv("DATA_PASSWORD"),
        help="Password for HTTP authentication (or set DATA_PASSWORD)",
    )
    parser.add_argument(
        "--list",
        default="tsinghua_dataset/processed/files_to_download.txt",
        help="TXT file containing filenames",
    )
    parser.add_argument(
        "--output",
        default="tsinghua_dataset/mp4_sample",
        help="Output directory",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".mp4"],
        help="File extensions to include",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview files without downloading",
    )
    parser.add_argument(
        "--size",
        action="store_true",
        help="Calculate total size without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files even if they already exist",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_NON_TXT_WORKERS,
        help=f"Number of concurrent workers (capped at {MAX_NON_TXT_WORKERS} for non-.txt files)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of files to process",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not args.username:
        parser.error("DATA_USERNAME is missing (set in .env or pass --username)")
    if not args.password:
        parser.error("DATA_PASSWORD is missing (set in .env or pass --password)")

    args.extensions = [
        ext if ext.startswith(".") else "." + ext
        for ext in args.extensions
    ]

    workers = effective_workers(args.workers, args.extensions)
    if workers != args.workers:
        print(
            f"Capping workers from {args.workers} to {workers} "
            "to comply with the <=3 connection limit for non-.txt files."
        )

    os.makedirs(args.output, exist_ok=True)

    # 1. Fetch directory listing
    print(f"Fetching directory: {args.base_url}")
    with create_session(args.username, args.password, pool_size=workers) as session:
        response = session.get(args.base_url, timeout=60)
        response.raise_for_status()

        html_parser = LinkParser()
        html_parser.feed(response.text)

        links = []
        for link in html_parser.links:
            path = unquote(urlparse(link).path)
            if any(path.lower().endswith(ext.lower()) for ext in args.extensions):
                links.append(link)

        links = list(dict.fromkeys(links))
        print(f"Found {len(links)} files on server.")

        # 2. Filter using TXT file
        if args.list:
            if not os.path.exists(args.list):
                parser.error(f"File list not found: {args.list}")

            with open(args.list, "r", encoding="utf-8-sig") as f:
                selected_files = {
                    os.path.basename(unquote(line.strip()))
                    for line in f
                    if line.strip()
                }

            links = [
                link
                for link in links
                if os.path.basename(unquote(urlparse(link).path)) in selected_files
            ]
            print(f"Filtered to {len(links)} files.")

        # 3. Apply limit
        if args.limit is not None:
            links = links[: args.limit]
            print(f"Limited to {len(links)} files.")

        if not links:
            print("No files to process.")
            return

        # 4. Calculate total size
        if args.size:
            print("\nCalculating file sizes...")
            total_size = 0
            unknown_size = []

            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(get_file_size, session, urljoin(args.base_url, link)): link
                    for link in links
                }
                for future in as_completed(futures):
                    link = futures[future]
                    size = future.result()
                    if size is None:
                        unknown_size.append(link)
                    else:
                        total_size += size

            print("\n========== SIZE SUMMARY ==========")
            print(f"Number of files: {len(links)}")
            print(f"Known total: {total_size / 1024**3:.2f} GiB")
            print(f"Known total: {total_size / 1024**2:.2f} MiB")
            print(f"Unknown sizes: {len(unknown_size)}")
            print("==================================")

            if not args.dry_run:
                return

        # 5. Dry run
        if args.dry_run:
            print("\n========== DRY RUN ==========")
            for i, link in enumerate(links, 1):
                print(f"{i}. {link}")
            print(f"\nTotal files that would be downloaded: {len(links)}")
            print("No files were downloaded.")
            return

        # 6. Download files
        print(f"\nStarting download of {len(links)} files...")
        print(f"Output directory: {args.output}")
        print(f"Workers: {workers}")

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    download_file,
                    session,
                    urljoin(args.base_url, link),
                    args.output,
                    args.force,
                )
                for link in links
            ]
            for future in as_completed(futures):
                print(future.result())

    print("\nDownload complete!")


if __name__ == "__main__":
    main()