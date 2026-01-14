from pathlib import Path
from typing import Optional, Dict, List, Tuple
import subprocess
import logging
import webvtt
from concurrent.futures import ProcessPoolExecutor, as_completed

logger = logging.getLogger(__name__)

class VideoProcessorError(Exception):
    """Base error for video processing failures."""

class OffsetError(VideoProcessorError):
    """Could not determine x offset for a video."""

class FFmpegError(VideoProcessorError):
    """FFmpeg subprocess failed."""

class VideoProcessor:
    def __init__(self, model, max_workers: int = 4):
        self.model = model
        self.max_workers = max_workers
    
    def get_x_offset(self, video_path: Path, new_width: float) -> Optional[float]:
        """Get x offset for cropping using ML model."""
        try:
            frame_stream = self.model(video_path.absolute(), stream=True, classes=[0])
            result = next(frame_stream, None)
            
            if not result or not getattr(result, "boxes", None):
                logger.debug(f"No detection results for {video_path}")
                return None
                
            xywh = result.boxes.xywh
            if len(xywh) == 0:
                return None
                
            x_center = float(xywh[0][0])
            x_offset = x_center - (new_width / 2.0)
            return max(0.0, x_offset)
            
        except Exception:
            logger.exception(f"Error getting x_offset for {video_path}")
            return None
    
    def process_video_segment_safe(self, video_path: Path, start_time: float, end_time: float, 
                                 output_path: Path, x_offset: Optional[float] = None, 
                                 new_width: float = 360) -> Tuple[bool, str]:
        """
        Process a single video segment with robust error handling.
        Uses software encoding instead of hardware acceleration.
        """
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            cmd = [
                "ffmpeg", "-y",  
                "-i", str(video_path),
                "-ss", str(start_time),  
                "-t", str(end_time - start_time),  
                "-c:v", "libx264",  
                "-crf", "23",  
                "-preset", "medium",  
                "-an",  
            ]
            
            
            if x_offset is not None and x_offset > 0:
                cmd.extend(["-vf", f"crop={int(new_width)}:in_h:{int(x_offset)}:0"])
            
            cmd.append(str(output_path))
            
            logger.debug(f"FFmpeg command: {' '.join(cmd)}")
            
            
            subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=120,  
                check=True
            )
            
            
            if output_path.exists() and output_path.stat().st_size > 1000:  
                return True, f"Success: {output_path.stat().st_size} bytes"
            else:
                return False, "Output file is empty or too small"
                
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr if e.stderr else str(e)
            logger.error(f"FFmpeg error for {output_path}: {error_msg}")
            return False, f"FFmpeg error: {error_msg}"
        except subprocess.TimeoutExpired:
            logger.error(f"FFmpeg timeout for {output_path}")
            return False, "FFmpeg timeout"
        except Exception as e:
            logger.error(f"Unexpected error for {output_path}: {str(e)}")
            return False, f"Unexpected error: {str(e)}"

    def process_video_batch(self, video_path: Path, segments: List[Tuple[float, float, str]], 
                          outdir: Path, new_width: float = 360, 
                          timeout: Optional[float] = None) -> List[Dict[str, str]]:
        """Process all segments from one video sequentially with error handling."""
        if not segments:
            return []
        
        outdir.mkdir(parents=True, exist_ok=True)
        
        
        x_offset = self.get_x_offset(video_path, new_width)
        if x_offset is None:
            logger.warning(f"No x_offset found for {video_path}, proceeding without crop")
        
        video_segments = []
        successful = 0
        failed = 0
        
        for idx, (start, end, text) in enumerate(segments):
            segment_path = outdir / f"{video_path.stem}_segment_{idx + 1:03d}.mp4"
            
            
            if segment_path.exists() and segment_path.stat().st_size > 1000:
                logger.debug(f"Segment exists, skipping: {segment_path.name}")
                video_segments.append({"segment_path": str(segment_path), "text": text})
                continue
            
            
            success, message = self.process_video_segment_safe(
                video_path, start, end, segment_path, x_offset, new_width
            )
            
            if success:
                video_segments.append({"segment_path": str(segment_path), "text": text})
                successful += 1
                logger.debug(f"Successfully processed segment {idx+1}: {message}")
            else:
                failed += 1
                logger.error(f"Failed to process segment {idx+1}: {message}")
                
                if segment_path.exists():
                    try:
                        segment_path.unlink()
                    except Exception:
                        pass
        
        logger.info(f"Video {video_path.name}: {successful} successful, {failed} failed out of {len(segments)} segments")
        return video_segments

def load_segments_from_vtt(vtt_path: Path, save_gap: float = 0.5) -> List[Tuple[float, float, str]]:
    """Load segments from VTT file with padding."""
    segments = []
    try:
        vtt = webvtt.read(str(vtt_path))
        
        for caption in vtt:
            text = caption.text.strip()
            if text:
                start = max(0, caption.start_in_seconds - save_gap)
                end = caption.end_in_seconds + save_gap
                segments.append((start, end, text))
    except Exception as e:
        logger.error(f"Failed to load VTT {vtt_path}: {e}")
    
    return segments

def load_all_segments(vtt_paths: Dict[str, Path], save_gap: float = 0.5) -> Dict[str, List[Tuple[float, float, str]]]:
    """Load segments from multiple VTT files."""
    return {
        key: load_segments_from_vtt(vtt_path, save_gap) 
        for key, vtt_path in vtt_paths.items()
    }

def process_videos_parallel(processor: VideoProcessor, 
                          video_paths: Dict[str, Path],
                          segments_dict: Dict[str, List[Tuple[float, float, str]]],
                          outdir: Path,
                          new_width: float = 360) -> List[Dict[str, str]]:
    """Process multiple videos in parallel."""
    all_segments = []
    
    tasks = []
    for key, video_path in video_paths.items():
        segments = segments_dict.get(key, [])
        if segments:
            tasks.append((key, video_path, segments, outdir, new_width))
    
    if not tasks:
        logger.warning("No tasks to process")
        return all_segments
    
    logger.info(f"Processing {len(tasks)} videos with up to {processor.max_workers} workers")
    
    with ProcessPoolExecutor(max_workers=processor.max_workers) as executor:
        futures = {
            executor.submit(
                processor.process_video_batch, 
                video_path, segments, outdir, new_width
            ): key 
            for key, video_path, segments, outdir, new_width in tasks
        }
        
        for future in as_completed(futures):
            key = futures[future]
            try:
                result = future.result()
                all_segments.extend(result)
                logger.info(f"Completed processing for {key}")
            except Exception as e:
                logger.error(f"Failed to process {key}: {e}")
    
    return all_segments

def process_videos_from_vtts(model, 
                           video_paths: Dict[str, Path],
                           vtt_paths: Dict[str, Path], 
                           outdir: str | Path,
                           new_width: float = 360,
                           save_gap: float = 0.5,
                           max_workers: int = 4) -> List[Dict[str, str]]:
    """
    Complete pipeline: VTT -> segments -> processed videos.
    
    Args:
        model: ML model for object detection
        video_paths: Dict mapping keys to video file paths
        vtt_paths: Dict mapping same keys to VTT subtitle paths  
        outdir: Output directory for segments
        new_width: Width for cropping
        save_gap: Padding time around segments
        max_workers: Parallel processing workers
    
    Returns:
        List of processed segment info dicts
    """
    if isinstance(outdir, str):
        outdir = Path(outdir)

    logger.info("Starting video processing pipeline")
    logger.info(f"Videos: {len(video_paths)}, VTTs: {len(vtt_paths)}")
    logger.info(f"Output directory: {outdir}")
    logger.info(f"Max workers: {max_workers}")

    processor = VideoProcessor(model, max_workers)
    segments_dict = load_all_segments(vtt_paths, save_gap)
    
    
    total_segments = sum(len(segments) for segments in segments_dict.values())
    logger.info(f"Total segments to process: {total_segments}")
    
    return process_videos_parallel(
        processor, video_paths, segments_dict, outdir, new_width
    )