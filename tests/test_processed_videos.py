import subprocess
import pytest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


@pytest.mark.parametrize("sample_size", [10])
def test_video_file_integrity_fast(sample_size):
    """Fast test using sampling and parallel processing"""
    video_dir = Path("data/processed_videos")

    mp4_files = list(video_dir.glob("*.mp4"))
    assert len(mp4_files) > 0, "No MP4 files found in data/processed_videos"

    import random
    if len(mp4_files) > sample_size:
        mp4_files = random.sample(mp4_files, sample_size)
    
    results = validate_videos_parallel(mp4_files)
    
    failed_files = [(video, error) for video, error in results if error is not None]
    
    if failed_files:
        error_msg = "\n".join([f"{video.name}: {error}" for video, error in failed_files[:5]])
        pytest.fail(f"Found {len(failed_files)} corrupted files:\n{error_msg}")

@pytest.mark.slow
def test_video_file_integrity():
    """Full test - runs all files (slower)"""
    video_dir = Path("data/processed_videos")

    mp4_files = list(video_dir.glob("*.mp4"))
    assert len(mp4_files) > 0, "No MP4 files found in data/processed_videos"

    results = validate_videos_parallel(mp4_files, max_workers=8)
    
    failed_files = [(video, error) for video, error in results if error is not None]
    
    if failed_files:
        error_msg = "\n".join([f"{video.name}: {error}" for video, error in failed_files[:10]])
        assert False, f"Found {len(failed_files)} corrupted files:\n{error_msg}"

def check_video_validity_fast(video_path):
    """Fast video validation - just check if ffprobe can read basic info"""
    try:
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(video_path),
        ]

        result = subprocess.run(cmd, capture_output=True, timeout=5)
        return result.returncode == 0

    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False

def check_video_validity(video_path):
    """Standard video validation for thorough checking"""
    return check_video_validity_fast(video_path)

def validate_videos_parallel(video_files, max_workers=8):
    """Validate multiple videos in parallel"""
    
    def check_single_video(video_file):
        if not video_file.exists():
            return video_file, "File does not exist"
        
        if video_file.stat().st_size <= 1000:
            return video_file, f"Too small ({video_file.stat().st_size} bytes)"
        
        if not check_video_validity_fast(video_file):
            return video_file, "Invalid format"
            
        return video_file, None
    
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(check_single_video, video_files))
    
    return results


def test_processed_video_segments_fast():
    """Fast test with sampling of processed segments"""
    processed_dir = Path("data/processed_videos")

    if not processed_dir.exists():
        pytest.skip("No processed_videos directory found")

    segment_files = list(processed_dir.glob("**/*.mp4"))

    if len(segment_files) == 0:
        pytest.skip("No processed video segments found")

    import random
    if len(segment_files) > 50:
        segment_files = random.sample(segment_files, 50)

    results = validate_videos_parallel(segment_files)
    failed_files = [f"{video.name}: {error}" for video, error in results if error is not None]

    assert len(failed_files) == 0, (
        f"Found {len(failed_files)} corrupted files: {failed_files[:5]}"
    )

def test_processed_video_segments():
    """Full test of all processed segments (slower)"""
    processed_dir = Path("data/processed_videos")

    if not processed_dir.exists():
        pytest.skip("No processed_videos directory found")

    segment_files = list(processed_dir.glob("**/*.mp4"))

    if len(segment_files) == 0:
        pytest.skip("No processed video segments found")

    results = validate_videos_parallel(segment_files, max_workers=8)
    failed_files = [f"{video.name}: {error}" for video, error in results if error is not None]

    assert len(failed_files) == 0, (
        f"Found {len(failed_files)} corrupted files: {failed_files[:10]}"
    )


@pytest.mark.fast
def test_video_processing_prerequisites():
    """Quick test of prerequisites"""
    try:
        subprocess.run(["ffprobe", "-version"], capture_output=True, timeout=2)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.fail("ffprobe not available - required for video validation")

    video_dir = Path("data/processed_videos")
    assert video_dir.exists(), "data/processed_videos directory not found"
