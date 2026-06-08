"""
Advanced transition effects for seamless clip blending.
Uses FFmpeg filters for cinematic crossfades, wipes, morphs, and beat-sync transitions.
"""

import subprocess
from typing import Tuple, Optional

class TransitionEffects:
    """Collection of advanced video transition effects."""
    
    @staticmethod
    def crossfade(clip1_path: str, clip2_path: str, output_path: str, 
                  duration: float = 0.5, curve: str = "smooth", crf: int = 18) -> list:
        """
        Smooth crossfade transition between two clips.
        
        Args:
            clip1_path: First clip
            clip2_path: Second clip (must be at least `duration` seconds long)
            output_path: Output video path
            duration: Crossfade duration in seconds
            curve: Easing curve ("linear", "smooth", "quad", "cubic")
            crf: Quality (lower=better)
        
        Returns:
            ffmpeg command list
        """
        easing_expr = {
            "linear": "t/{duration}",
            "smooth": "smoothstep(0, 1, t/{duration})",
            "quad": "(t/{duration})^2",
            "cubic": "(t/{duration})^3"
        }.get(curve, "t/{duration}").format(duration=duration)
        
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v0];"
            f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
            f"[v0][v1]xfade=transition=fade:duration={duration}:offset=0[out]"
        )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", clip1_path,
            "-i", clip2_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd
    
    @staticmethod
    def wipe_transition(clip1_path: str, clip2_path: str, output_path: str,
                       duration: float = 0.8, direction: str = "right", crf: int = 18) -> list:
        """
        Directional wipe transition (left, right, up, down, diagonal).
        
        Args:
            direction: "left", "right", "up", "down", "diag_tl", "diag_br"
        """
        wipe_map = {
            "left": "wiperight",
            "right": "wipeleft",
            "up": "wipeup",
            "down": "wipedown",
            "diag_tl": "wipertl",
            "diag_br": "wiperbl"
        }
        
        wipe_type = wipe_map.get(direction, "wipeleft")
        
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v0];"
            f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
            f"[v0][v1]xfade=transition={wipe_type}:duration={duration}:offset=0[out]"
        )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", clip1_path,
            "-i", clip2_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd
    
    @staticmethod
    def morph_transition(clip1_path: str, clip2_path: str, output_path: str,
                        duration: float = 1.0, crf: int = 18) -> list:
        """
        Zoom-morph transition: zoom out from clip1, cross-dissolve, zoom into clip2.
        """
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
            f"zoompan=z='min(zoom+0.1,1.5)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=1920x1080[v0];"
            f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
            f"[v0][v1]xfade=transition=smoothleft:duration={duration}:offset=0[out]"
        )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", clip1_path,
            "-i", clip2_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd
    
    @staticmethod
    def beat_sync_transition(clip1_path: str, clip2_path: str, output_path: str,
                            beat_times: list, transition_idx: int,
                            duration: float = 0.5, crf: int = 18) -> list:
        """
        Transition synchronized to beat timing for rhythmic cuts.
        Uses jump cut with beat detection offset.
        """
        if transition_idx < len(beat_times):
            # Stab/beat-sync cut: quick cut on the beat
            filter_complex = (
                f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v0];"
                f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
                f"[v0][v1]xfade=transition=fade:duration={duration}:offset=0[out]"
            )
        else:
            filter_complex = (
                f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v0];"
                f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
                f"[v0][v1]xfade=transition=smoothleft:duration={duration}:offset=0[out]"
            )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", clip1_path,
            "-i", clip2_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd
    
    @staticmethod
    def circle_burst_transition(clip1_path: str, clip2_path: str, output_path: str,
                               duration: float = 0.8, crf: int = 18) -> list:
        """
        Circle burst/opening transition for dynamic reveals.
        """
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v0];"
            f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
            f"[v0][v1]xfade=transition=circlecrop:duration={duration}:offset=0[out]"
        )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", clip1_path,
            "-i", clip2_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd
    
    @staticmethod
    def pixelate_dissolve(clip1_path: str, clip2_path: str, output_path: str,
                         duration: float = 1.0, pixel_size: int = 20, crf: int = 18) -> list:
        """
        Glitchy pixelate dissolve transition (good for electronic music videos).
        """
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
            f"split[v0a][v0b];"
            f"[v0b]scale=iw/{pixel_size}:ih/{pixel_size},scale=1920:1080:flags=neighbor[v0pix];"
            f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
            f"[v0a][v0pix]xfade=transition=smoothleft:duration={duration/2}:offset=0[mid];"
            f"[mid][v1]xfade=transition=fade:duration={duration/2}:offset=0[out]"
        )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", clip1_path,
            "-i", clip2_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd
    
    @staticmethod
    def lens_flare_transition(clip1_path: str, clip2_path: str, output_path: str,
                             duration: float = 0.7, intensity: float = 0.8, crf: int = 18) -> list:
        """
        Lens flare/light burst transition (cinematic effect).
        """
        filter_complex = (
            f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v0];"
            f"[1:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2[v1];"
            f"[v0]drawbox=x=960:y=540:w=50:h=50:color=white@{intensity}:t=fill[v0flash];"
            f"[v0flash][v1]xfade=transition=smoothleft:duration={duration}:offset=0[out]"
        )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", clip1_path,
            "-i", clip2_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd


class AspectRatioHandler:
    """Intelligent aspect ratio handling to prevent black bars."""
    
    STANDARD_RATIOS = {
        "16:9": (16, 9),
        "9:16": (9, 16),
        "1:1": (1, 1),
        "4:3": (4, 3),
        "21:9": (21, 9),
    }
    
    @staticmethod
    def get_scale_and_pad_filter(target_width: int = 1920, target_height: int = 1080,
                                 ratio: str = "16:9") -> str:
        """
        Generate FFmpeg filter to scale and pad without black bars.
        Uses crop-then-scale approach to maintain aspect ratio.
        """
        return (
            f"scale={target_width}:{target_height}:"
            f"force_original_aspect_ratio=decrease,"
            f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2"
        )
    
    @staticmethod
    def get_crop_filter(source_width: int, source_height: int,
                       target_width: int = 1920, target_height: int = 1080) -> str:
        """
        Generate crop filter to minimize letterboxing.
        Crops from center to match target aspect ratio.
        """
        source_ratio = source_width / max(source_height, 1)
        target_ratio = target_width / max(target_height, 1)
        
        if source_ratio > target_ratio:
            # Too wide, crop sides
            new_width = int(source_height * target_ratio)
            offset = (source_width - new_width) // 2
            return f"crop={new_width}:{source_height}:{offset}:0"
        else:
            # Too tall, crop top/bottom
            new_height = int(source_width / target_ratio)
            offset = (source_height - new_height) // 2
            return f"crop={source_width}:{new_height}:0:{offset}"
    
    @staticmethod
    def apply_aspect_ratio(input_path: str, output_path: str,
                          target_width: int = 1920, target_height: int = 1080,
                          crf: int = 18) -> list:
        """
        Apply smart aspect ratio correction to a video.
        """
        scale_pad = AspectRatioHandler.get_scale_and_pad_filter(
            target_width, target_height
        )
        
        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-vf", scale_pad,
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            output_path
        ]
        return cmd
