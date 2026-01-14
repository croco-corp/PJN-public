import logging
from pathlib import Path

import pandas as pd
import requests


def download_files_from_csv(
    data_csv: str, outdir: str, url_column: str, file_ext: str, timeout: int = 10
) -> Path:
    """
    Download files from URLs specified in a CSV file.
    Args:
        data_csv: Path to CSV file containing 'video_id' and URL column
        outdir: Directory to save downloaded files
        url_column: Name of the column containing file URLs
        file_ext: Extension for the saved files
    """
    data_csv_path = Path(data_csv)
    df = pd.read_csv(data_csv_path)
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    for _, row in df.iterrows():
        file_url: str = row[url_column]
        video_id: str = ""
        if file_url.endswith(".vtt"):
            if file_url.startswith("https://www.korpuspjm.uw.edu.pl/assets/movies-subs/"):
                video_id = file_url.removeprefix("https://www.korpuspjm.uw.edu.pl/assets/movies-subs/").removesuffix(f".{file_ext}")
            elif file_url.startswith("https://huggingface.co/datasets/zamog/pjm_dialogs/resolve/main/translations/"):
                video_id = file_url.removeprefix("https://huggingface.co/datasets/zamog/pjm_dialogs/resolve/main/translations/").removesuffix(f".{file_ext}")
            else:
                video_id = Path(file_url).stem 
        else: 
            if file_url.startswith("https://www.korpuspjm.uw.edu.pl/assets/movies/"):
                video_id = file_url.removeprefix("https://www.korpuspjm.uw.edu.pl/assets/movies/").removesuffix(f".{file_ext}")
            elif file_url.startswith("https://huggingface.co/datasets/zamog/pjm_dialogs/resolve/main/videos/"):
                video_id = file_url.removeprefix("https://huggingface.co/datasets/zamog/pjm_dialogs/resolve/main/videos/").removesuffix(f".{file_ext}")
            else:
                video_id = Path(file_url).stem 
        dest = outdir_path / f"{video_id}.{file_ext}"

        if dest.exists():
            logging.info(f"SKIP (exists) {dest}")
            continue

        logging.info(f"Downloading: {file_url} -> {dest}")
        try:
            with session.get(file_url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            logging.info("  -> OK")
        except Exception as exc:
            logging.error(f"  -> FAILED: {exc}")
            try:
                if dest.exists():
                    dest.unlink()
            except Exception:
                pass

    return outdir_path


def download_vtt(data_csv: str, outdir: str) -> Path:
    return download_files_from_csv(
        data_csv, outdir, url_column="subtitles_url", file_ext="vtt"
    )


def download_videos(data_csv: str, outdir: str) -> Path:
    return download_files_from_csv(
        data_csv, outdir, url_column="video_url", file_ext="mp4", timeout=60
    )

def get_paths_dict(directory: str, file_ext: str) -> dict[str, Path]:
    """
    Get a dictionary mapping file IDs to their paths in a directory.

    Args:
        directory: Directory to search for files
        file_ext: File extension to filter by (e.g., 'mp4', 'vtt')

    Returns:
        Dictionary mapping file IDs (stem) to their full Path
    """
    directory_path = Path(directory)
    paths = list(directory_path.glob(f"*.{file_ext}"))
    paths_dict = {p.stem: p for p in paths}
    return paths_dict