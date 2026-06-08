import os
import cv2
import numpy as np
from scipy.spatial.distance import cosine
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

class EnhancedClipPool:
    """
    Semantic clip selection with multi-dimensional feature matching.
    Combines visual, temporal, and contextual features for intelligent clip selection.
    """
    
    def __init__(self, pool_dir, cache_vectors=True):
        self.pool_dir = pool_dir
        self.clips = []
        self.vectors = {}  # clip_path -> feature_vector
        self.metadata = {}  # clip_path -> metadata dict
        self.recently_used = []
        self.usage_count = defaultdict(int)
        self.cache_file = os.path.join(pool_dir, ".clip_cache.npy")
        
        self._load_and_analyze(cache_vectors)
    
    def _load_and_analyze(self, use_cache=True):
        """Load clips and compute semantic vectors with optional caching."""
        cache_data = None
        if use_cache and os.path.exists(self.cache_file):
            try:
                cache_data = np.load(self.cache_file, allow_pickle=True).item()
                logger.info(f"Loaded cached clip data from {self.cache_file}")
            except Exception as e:
                logger.warning(f"Cache load failed: {e}, recomputing...")
        
        for fname in sorted(os.listdir(self.pool_dir)):
            if fname.lower().endswith(('.mp4', '.mov', '.avi', '.mkv')):
                path = os.path.join(self.pool_dir, fname)
                
                if cache_data and path in cache_data:
                    self.vectors[path] = cache_data[path]['vector']
                    self.metadata[path] = cache_data[path]['metadata']
                else:
                    vec, meta = self._compute_semantic_vector(path)
                    self.vectors[path] = vec
                    self.metadata[path] = meta
                
                self.clips.append(path)
        
        logger.info(f"Loaded {len(self.clips)} clips from pool")
        
        # Save cache
        if use_cache and len(self.vectors) > 0:
            cache_data = {
                path: {'vector': self.vectors[path], 'metadata': self.metadata[path]}
                for path in self.clips
            }
            try:
                np.save(self.cache_file, cache_data)
            except Exception as e:
                logger.warning(f"Cache save failed: {e}")
    
    def _compute_semantic_vector(self, clip_path):
        """
        Extract comprehensive semantic features from clip:
        - Color histogram (HSV)
        - Motion energy
        - Scene brightness
        - Color saturation
        - Temporal consistency
        """
        try:
            cap = cv2.VideoCapture(clip_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0
            
            hist_sum = None
            motion_sum = 0.0
            brightness_sum = 0.0
            saturation_sum = 0.0
            frame_count_sampled = 0
            prev_frame = None
            
            frame_idx = 0
            sample_rate = max(1, frame_count // 30)  # Sample ~30 frames
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_idx % sample_rate == 0:
                    frame_count_sampled += 1
                    
                    # HSV color histogram
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
                    hist = cv2.normalize(hist, hist).flatten()
                    if hist_sum is None:
                        hist_sum = hist
                    else:
                        hist_sum += hist
                    
                    # Brightness (V channel mean)
                    brightness_sum += np.mean(hsv[:,:,2])
                    
                    # Saturation (S channel mean)
                    saturation_sum += np.mean(hsv[:,:,1])
                    
                    # Motion (optical flow approximation via frame difference)
                    if prev_frame is not None:
                        gray_curr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                        diff = cv2.absdiff(gray_curr, gray_prev)
                        motion_sum += np.mean(diff)
                    
                    prev_frame = frame.copy() if frame_idx % (sample_rate * 5) == 0 else prev_frame
                
                frame_idx += 1
            
            cap.release()
            
            # Normalize features
            if hist_sum is None or frame_count_sampled == 0:
                return np.zeros(72), {'duration': 0, 'resolution': (0, 0)}
            
            hist_norm = hist_sum / frame_count_sampled
            brightness = brightness_sum / frame_count_sampled / 255.0  # Normalize to [0, 1]
            saturation = saturation_sum / frame_count_sampled / 255.0
            motion = motion_sum / max(1, frame_count_sampled - 1) / 255.0
            
            # Combine all features: [color_hist(64) + brightness + saturation + motion + duration + aspect_ratio]
            aspect_ratio = width / height if height > 0 else 1.0
            aspect_ratio = min(aspect_ratio, 2.0) / 2.0  # Normalize to [0, 1]
            duration_norm = min(duration, 60.0) / 60.0  # Normalize to [0, 1]
            
            feature_vector = np.concatenate([
                hist_norm,  # 64 dims
                [brightness, saturation, motion, duration_norm, aspect_ratio]  # 5 dims
            ])
            
            metadata = {
                'duration': duration,
                'resolution': (width, height),
                'fps': fps,
                'frame_count': frame_count,
                'brightness': brightness,
                'saturation': saturation,
                'motion': motion
            }
            
            return feature_vector, metadata
        
        except Exception as e:
            logger.error(f"Error processing {clip_path}: {e}")
            return np.zeros(69), {'duration': 0, 'resolution': (0, 0)}
    
    def select_best_clip(self, duration, audio_context, mood_vector=None, avoid_reuse=True, top_k=1):
        """
        Select best clip using multi-criteria matching:
        - Audio context similarity (energy, bass, beat regularity)
        - Mood/mood semantic matching
        - Duration compatibility
        - Usage frequency (avoid overuse)
        - Visual diversity
        """
        if not self.clips:
            raise ValueError("No clips available in pool")
        
        scores = []
        
        for clip_path in self.clips:
            if avoid_reuse and clip_path in self.recently_used[-3:]:
                score = -1000
            else:
                clip_vec = self.vectors[clip_path]
                meta = self.metadata[clip_path]
                
                # 1. Color/visual similarity to mood (cosine distance)
                visual_sim = 1.0 - cosine(clip_vec[:64], audio_context.get('color_vector', np.zeros(64)) if isinstance(audio_context, dict) else np.zeros(64))
                
                # 2. Energy/motion alignment
                clip_motion = clip_vec[66]  # motion feature
                context_energy = audio_context.get('energy', 0.5) if isinstance(audio_context, dict) else 0.5
                motion_alignment = 1.0 - abs(clip_motion - context_energy)
                
                # 3. Duration compatibility (prefer similar length, but flexible)
                clip_duration = meta['duration']
                if clip_duration > 0:
                    duration_diff = abs(clip_duration - duration) / max(clip_duration, duration)
                    duration_match = max(0, 1.0 - duration_diff * 0.5)  # Softer penalty
                else:
                    duration_match = 0.5
                
                # 4. Usage balance (prefer less-used clips)
                usage_penalty = self.usage_count[clip_path] * 0.1
                
                # 5. Mood context match (if provided)
                mood_score = 0.5
                if mood_vector is not None:
                    mood_score = 1.0 - cosine(clip_vec[:64], mood_vector[:64])
                
                # Combined score with weights
                score = (
                    visual_sim * 0.25 +
                    motion_alignment * 0.20 +
                    duration_match * 0.25 +
                    mood_score * 0.20 +
                    (1.0 - usage_penalty) * 0.10
                )
            
            scores.append((score, clip_path))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[0], reverse=True)
        
        # Select from top-k to add diversity
        selected_idx = np.random.choice(min(top_k, len(scores)), size=1)[0]
        chosen_path = scores[selected_idx][1]
        
        # Track usage
        self.recently_used.append(chosen_path)
        self.usage_count[chosen_path] += 1
        
        if len(self.recently_used) > 10:
            self.recently_used.pop(0)
        
        logger.info(f"Selected clip: {os.path.basename(chosen_path)} (score: {scores[selected_idx][0]:.3f})")
        
        return chosen_path
    
    def get_clips_by_mood(self, mood_vector, limit=5):
        """Get top clips matching a specific mood vector."""
        similarities = []
        for clip_path in self.clips:
            clip_vec = self.vectors[clip_path]
            sim = 1.0 - cosine(clip_vec[:64], mood_vector[:64])
            similarities.append((sim, clip_path))
        
        similarities.sort(key=lambda x: x[0], reverse=True)
        return [path for _, path in similarities[:limit]]
    
    def reset_usage(self):
        """Reset usage counters for all clips."""
        self.usage_count.clear()
        self.recently_used.clear()
        logger.info("Usage counters reset")
