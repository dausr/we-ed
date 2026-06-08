"""
Batch processing system for generating music videos from multiple MP3 files.
Processes all songs in a directory with optional progress tracking and resumption.
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import concurrent.futures
from director import MusicVideoDirector

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class BatchProcessor:
    """Process multiple MP3 files into music videos."""
    
    def __init__(self, songs_dir: str, clips_dir: str, output_dir: str = "./output",
                 max_workers: int = 1, resume: bool = True):
        """
        Initialize batch processor.
        
        Args:
            songs_dir: Directory containing MP3 files
            clips_dir: Directory containing video clips
            output_dir: Output directory for generated videos
            max_workers: Number of parallel jobs (1 recommended due to GPU/CPU limits)
            resume: Resume from checkpoint if available
        """
        self.songs_dir = Path(songs_dir)
        self.clips_dir = Path(clips_dir)
        self.output_dir = Path(output_dir)
        self.max_workers = max(1, max_workers)  # Typically 1 for video processing
        self.resume = resume
        
        # Create directories if they don't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.log_file = self.output_dir / "batch_processing.log"
        self._setup_logging()
        
        # State tracking
        self.checkpoint_file = self.output_dir / ".batch_checkpoint.json"
        self.state = self._load_checkpoint() if resume else {"completed": [], "failed": []}
        
        logger.info(f"Batch processor initialized: {songs_dir} -> {output_dir}")
    
    def _setup_logging(self):
        """Setup file and console logging."""
        handler = logging.FileHandler(self.log_file)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    def _load_checkpoint(self) -> Dict:
        """Load processing state from checkpoint."""
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")
        return {"completed": [], "failed": []}
    
    def _save_checkpoint(self):
        """Save current processing state."""
        try:
            with open(self.checkpoint_file, 'w') as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save checkpoint: {e}")
    
    def get_mp3_files(self) -> List[Path]:
        """Get all MP3 files from songs directory."""
        mp3_files = sorted(self.songs_dir.glob("**/*.mp3"))
        
        if not mp3_files:
            logger.warning(f"No MP3 files found in {self.songs_dir}")
            return []
        
        logger.info(f"Found {len(mp3_files)} MP3 files")
        return mp3_files
    
    def process_single_song(self, mp3_path: Path) -> Dict:
        """
        Process a single MP3 file into a music video.
        
        Returns:
            Dict with status, output_path, error (if any)
        """
        try:
            mp3_name = mp3_path.stem
            output_name = f"{mp3_name}.mp4"
            
            logger.info(f"Starting: {mp3_name}")
            
            # Initialize director
            director = MusicVideoDirector(
                str(mp3_path),
                str(self.clips_dir),
                str(self.output_dir)
            )
            
            # Run the video generation
            output_video = director.run(output_name)
            
            result = {
                "mp3": str(mp3_path),
                "output": output_video,
                "status": "success",
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Completed: {mp3_name} -> {output_video}")
            self.state["completed"].append(result)
            
            return result
        
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Failed: {mp3_path} - {error_msg}")
            
            result = {
                "mp3": str(mp3_path),
                "status": "failed",
                "error": error_msg,
                "timestamp": datetime.now().isoformat()
            }
            
            self.state["failed"].append(result)
            return result
    
    def process_batch(self, parallel: bool = False) -> Dict:
        """
        Process all MP3 files in batch.
        
        Args:
            parallel: Enable parallel processing (not recommended for video)
        
        Returns:
            Summary dict with success/failure counts
        """
        mp3_files = self.get_mp3_files()
        
        # Filter out already completed files
        remaining_files = [
            f for f in mp3_files
            if str(f) not in self.state["completed"]
        ]
        
        if not remaining_files:
            logger.info("All files already processed!")
            return self._get_summary()
        
        logger.info(f"Processing {len(remaining_files)} file(s) ({len(self.state['completed'])} already done)")
        
        results = []
        
        if parallel and self.max_workers > 1:
            # Parallel processing
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(self.process_single_song, mp3): mp3
                    for mp3 in remaining_files
                }
                
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    results.append(result)
                    self._save_checkpoint()
        else:
            # Sequential processing (recommended)
            for i, mp3_file in enumerate(remaining_files, 1):
                logger.info(f"[{i}/{len(remaining_files)}]")
                result = self.process_single_song(mp3_file)
                results.append(result)
                self._save_checkpoint()
        
        return self._get_summary()
    
    def _get_summary(self) -> Dict:
        """Get processing summary."""
        summary = {
            "total_completed": len(self.state["completed"]),
            "total_failed": len(self.state["failed"]),
            "total_processed": len(self.state["completed"]) + len(self.state["failed"]),
            "success_rate": (
                len(self.state["completed"]) / 
                max(1, len(self.state["completed"]) + len(self.state["failed"]))
            ) * 100,
            "completed_files": self.state["completed"],
            "failed_files": self.state["failed"]
        }
        
        logger.info(
            f"\n{'='*60}\n"
            f"BATCH PROCESSING SUMMARY\n"
            f"{'='*60}\n"
            f"Total Completed: {summary['total_completed']}\n"
            f"Total Failed: {summary['total_failed']}\n"
            f"Success Rate: {summary['success_rate']:.1f}%\n"
            f"{'='*60}"
        )
        
        return summary
    
    def retry_failed(self) -> Dict:
        """Retry processing of previously failed files."""
        if not self.state["failed"]:
            logger.info("No failed files to retry")
            return self._get_summary()
        
        logger.info(f"Retrying {len(self.state['failed'])} failed file(s)")
        failed_files = [Path(f["mp3"]) for f in self.state["failed"]]
        
        # Clear failed state and reprocess
        self.state["failed"] = []
        
        for mp3_file in failed_files:
            result = self.process_single_song(mp3_file)
            self._save_checkpoint()
        
        return self._get_summary()
    
    def generate_report(self) -> str:
        """Generate a text report of batch processing results."""
        summary = self._get_summary()
        
        report = (
            f"WE-ED-IT Batch Processing Report\n"
            f"Generated: {datetime.now().isoformat()}\n"
            f"\n"
            f"SUMMARY\n"
            f"-------\n"
            f"Total Songs Processed: {summary['total_processed']}\n"
            f"Successful: {summary['total_completed']}\n"
            f"Failed: {summary['total_failed']}\n"
            f"Success Rate: {summary['success_rate']:.1f}%\n"
            f"\n"
        )
        
        if summary["completed_files"]:
            report += "COMPLETED FILES\n"
            report += "---------------\n"
            for item in summary["completed_files"]:
                report += f"✓ {Path(item['mp3']).name} -> {item['output']}\n"
            report += "\n"
        
        if summary["failed_files"]:
            report += "FAILED FILES\n"
            report += "------------\n"
            for item in summary["failed_files"]:
                report += f"✗ {Path(item['mp3']).name}: {item.get('error', 'Unknown error')}\n"
        
        return report
    
    def save_report(self, report_path: Optional[str] = None) -> str:
        """Save report to file."""
        if report_path is None:
            report_path = self.output_dir / "batch_report.txt"
        else:
            report_path = Path(report_path)
        
        report = self.generate_report()
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Report saved to {report_path}")
        return str(report_path)


def main():
    """Command-line interface for batch processing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="WE-ED-IT: Batch Music Video Generator"
    )
    parser.add_argument(
        "songs_dir",
        help="Directory containing MP3 files"
    )
    parser.add_argument(
        "clips_dir",
        help="Directory containing video clips"
    )
    parser.add_argument(
        "-o", "--output",
        default="./output",
        help="Output directory for generated videos (default: ./output)"
    )
    parser.add_argument(
        "-p", "--parallel",
        action="store_true",
        help="Enable parallel processing (not recommended; default: sequential)"
    )
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)"
    )
    parser.add_argument(
        "-r", "--retry",
        action="store_true",
        help="Retry previously failed files"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh (ignore checkpoint)"
    )
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = BatchProcessor(
        args.songs_dir,
        args.clips_dir,
        args.output,
        max_workers=args.workers,
        resume=not args.no_resume
    )
    
    # Process batch
    if args.retry:
        summary = processor.retry_failed()
    else:
        summary = processor.process_batch(parallel=args.parallel)
    
    # Generate and save report
    processor.save_report()
    
    # Print summary
    print("\n" + processor.generate_report())


if __name__ == "__main__":
    main()
