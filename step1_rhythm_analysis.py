# -*- coding: utf-8 -*-
"""
Step 1: Rhythm Point Analysis Engine for Zoomer Rocky Dance
Requires: NumPy only (pip install numpy)
Python: 3.12.x recommended
"""

import os
import sys
import json
import numpy as np

# ============================================
# USER CONFIGURATION - EDIT HERE
# ============================================

# List of audio files to analyze (supports multiple files)
AUDIO_FILES = [
    r"D:\Dance\Pup-Pup-Boogie.wav",
    r"D:\Dance\Paw-Patro.wav",
]

# Output directory for all generated files
OUTPUT_DIR = r"D:\Dance"

# ============================================
# END OF USER CONFIGURATION
# ============================================

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Analysis parameters
CONFIG = {
    'sr': 22050,
    'frame_size': 2048,
    'hop_size': 512,
    'n_fft': 2048,
    'freq_bands': {
        'sub':    (20, 60),
        'kick':   (60, 120),
        'bass':   (120, 250),
        'low_mid':(250, 500),
        'mid':    (500, 2000),
        'high':   (2000, 8000),
        'air':    (8000, 11025)
    },
    'onset_threshold': 1.5,
    'onset_min_interval': 0.08,
    'bpm_range': (80, 180),
    'section_window': 4.0,
}


def hann_window(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))


def stft(y, n_fft, hop_size):
    n_frames = 1 + (len(y) - n_fft) // hop_size
    window = hann_window(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop_size][:n_frames]
    frames = frames * window
    stft_matrix = np.fft.rfft(frames, n=n_fft, axis=1)
    magnitude = np.abs(stft_matrix)
    return magnitude.T


def freq_to_bin(freq, sr, n_fft):
    return int(round(freq * n_fft / sr))


def moving_average(x, window_size):
    return np.convolve(x, np.ones(window_size)/window_size, mode='same')


def local_maxima(x, min_distance):
    peaks = []
    for i in range(1, len(x)-1):
        if x[i] > x[i-1] and x[i] > x[i+1]:
            if not peaks or (i - peaks[-1]) >= min_distance:
                peaks.append(i)
    return np.array(peaks)


def analyze_spectrum(y, sr, n_fft, hop_size):
    print("  [1/5] Computing STFT...")
    spec = stft(y, n_fft, hop_size)
    n_frames = spec.shape[1]
    times = np.arange(n_frames) * hop_size / sr
    
    band_energy = {}
    for name, (f_low, f_high) in CONFIG['freq_bands'].items():
        bin_low = max(0, freq_to_bin(f_low, sr, n_fft))
        bin_high = min(spec.shape[0], freq_to_bin(f_high, sr, n_fft))
        energy = np.sum(spec[bin_low:bin_high, :], axis=0)
        band_energy[name] = energy
    
    total_energy = np.sum(spec, axis=0)
    return times, spec, band_energy, total_energy


def detect_onsets_band(energy, times, threshold_mult, min_interval_sec, sr, hop_size):
    log_energy = np.log1p(energy)
    diff = np.diff(log_energy, prepend=log_energy[0])
    diff = np.maximum(diff, 0)
    
    window_frames = int(1.0 * sr / hop_size)
    local_mean = moving_average(diff, window_frames)
    threshold = local_mean * threshold_mult
    
    peaks = []
    min_interval_frames = int(min_interval_sec * sr / hop_size)
    
    for i in range(1, len(diff)-1):
        if diff[i] > threshold[i] and diff[i] > diff[i-1] and diff[i] > diff[i+1]:
            if not peaks or (i - peaks[-1]) >= min_interval_frames:
                peaks.append(i)
    
    peak_times = times[peaks] if peaks else np.array([])
    peak_strength = diff[peaks] / np.max(diff) if peaks and np.max(diff) > 0 else np.array([])
    return peak_times, peak_strength


def detect_all_onsets(band_energy, total_energy, times, sr, hop_size):
    print("  [2/5] Detecting onsets...")
    all_events = []
    
    for band_name, energy in band_energy.items():
        peak_times, peak_strength = detect_onsets_band(
            energy, times, CONFIG['onset_threshold'], CONFIG['onset_min_interval'], sr, hop_size
        )
        for t, s in zip(peak_times, peak_strength):
            all_events.append({
                'time': round(float(t), 4),
                'type': 'onset',
                'band': band_name,
                'strength': round(float(s), 3),
                'priority': 1
            })
    
    peak_times_total, peak_strength_total = detect_onsets_band(
        total_energy, times, CONFIG['onset_threshold'] * 1.2, CONFIG['onset_min_interval'], sr, hop_size
    )
    for t, s in zip(peak_times_total, peak_strength_total):
        all_events.append({
            'time': round(float(t), 4),
            'type': 'onset',
            'band': 'full',
            'strength': round(float(s), 3),
            'priority': 2
        })
    
    all_events.sort(key=lambda x: x['time'])
    
    # Deduplicate within 80ms
    filtered = []
    for event in all_events:
        if not filtered:
            filtered.append(event)
        else:
            last = filtered[-1]
            if abs(event['time'] - last['time']) < 0.08:
                if event['strength'] > last['strength']:
                    filtered[-1] = event
            else:
                filtered.append(event)
    return filtered


def estimate_bpm_acf(total_energy, sr, hop_size):
    print("  [3/5] Estimating BPM...")
    centered = total_energy - np.mean(total_energy)
    n = len(centered)
    
    min_lag_sec = 60.0 / CONFIG['bpm_range'][1]
    max_lag_sec = 60.0 / CONFIG['bpm_range'][0]
    min_lag = int(min_lag_sec * sr / hop_size)
    max_lag = int(max_lag_sec * sr / hop_size)
    
    acf = np.correlate(centered, centered, mode='full')
    acf = acf[n-1:]
    
    valid_acf = acf[min_lag:max_lag]
    valid_lags = np.arange(min_lag, max_lag)
    valid_times = valid_lags * hop_size / sr
    
    peak_idx = np.argmax(valid_acf)
    beat_period = valid_times[peak_idx]
    bpm = 60.0 / beat_period
    confidence = valid_acf[peak_idx] / np.mean(valid_acf)
    
    return round(float(bpm), 2), round(float(beat_period), 4), round(float(confidence), 3)


def track_beats(bpm, beat_period, total_duration, onset_events):
    print("  [4/5] Tracking beats...")
    strong_onsets = [e for e in onset_events if e['strength'] > 0.5]
    start_offset = strong_onsets[0]['time'] if strong_onsets else 0.0
    
    n_beats = int((total_duration - start_offset) / beat_period) + 1
    grid = start_offset + np.arange(n_beats) * beat_period
    
    beats = []
    for i, g in enumerate(grid):
        nearest_onset = None
        min_dist = 0.04
        for e in onset_events:
            dist = abs(e['time'] - g)
            if dist < min_dist:
                min_dist = dist
                nearest_onset = e
        
        beat_time = nearest_onset['time'] if nearest_onset else round(float(g), 4)
        beat_in_bar = (i % 4) + 1
        is_downbeat = (beat_in_bar == 1)
        is_backbeat = (beat_in_bar == 3)
        
        beats.append({
            'time': round(float(beat_time), 4),
            'type': 'beat',
            'beat_index': i,
            'beat_in_bar': beat_in_bar,
            'is_downbeat': is_downbeat,
            'is_backbeat': is_backbeat,
            'bpm': bpm,
            'strength': 1.0 if is_downbeat else (0.7 if is_backbeat else 0.4)
        })
    return beats


def analyze_energy_levels(total_energy, times, sr, hop_size):
    print("  [5/5] Analyzing energy levels...")
    window_sec = 2.0
    window_frames = int(window_sec * sr / hop_size)
    local_rms = moving_average(total_energy, window_frames)
    
    local_rms_norm = (local_rms - np.min(local_rms)) / (np.max(local_rms) - np.min(local_rms) + 1e-10)
    
    level_names = ['low', 'medium', 'high', 'intense']
    thresholds = [0.25, 0.5, 0.75]
    
    events = []
    current_level = 0
    level_start = 0.0
    
    for i, energy in enumerate(local_rms_norm):
        t = times[i]
        new_level = sum(1 for th in thresholds if energy > th)
        if new_level != current_level:
            events.append({
                'time': round(float(t), 4),
                'type': 'energy_level_change',
                'from_level': level_names[current_level],
                'to_level': level_names[new_level],
                'from_index': current_level,
                'to_index': new_level,
                'duration': round(float(t - level_start), 4)
            })
            current_level = new_level
            level_start = t
    
    return events, local_rms_norm


def detect_structure_boundaries(spec, times, sr, hop_size):
    print("  [Extra] Detecting structure boundaries...")
    freqs = np.fft.rfftfreq(CONFIG['n_fft'], 1.0/sr)
    spectral_centroid = np.sum(spec * freqs[:, np.newaxis], axis=0) / (np.sum(spec, axis=0) + 1e-10)
    
    window = int(CONFIG['section_window'] * sr / hop_size)
    centroid_std = np.array([
        np.std(spectral_centroid[max(0, i-window//2):min(len(spectral_centroid), i+window//2)])
        for i in range(len(spectral_centroid))
    ])
    
    peaks = local_maxima(centroid_std, int(2.0 * sr / hop_size))
    events = []
    for p in peaks:
        if centroid_std[p] > np.mean(centroid_std) * 1.5:
            events.append({
                'time': round(float(times[p]), 4),
                'type': 'structure_change',
                'feature': 'spectral_centroid_variance',
                'confidence': round(float(centroid_std[p] / np.max(centroid_std)), 3)
            })
    return events


def analyze_audio_file(audio_path):
    """Analyze a single audio file and return rhythm map."""
    print(f"\n{'='*60}")
    print(f"Analyzing: {os.path.basename(audio_path)}")
    print(f"{'='*60}")
    
    # Load audio
    if not os.path.exists(audio_path):
        print(f"[ERROR] File not found: {audio_path}")
        return None
    
    try:
        import soundfile as sf
        y, sr = sf.read(audio_path)
        if y.ndim > 1:
            y = y.mean(axis=1)
        print(f"[OK] Loaded: {audio_path}")
    except ImportError:
        print("[ERROR] soundfile not installed.")
        print("        Run: D:\\Python\\Python3.12\\python.exe -m pip install soundfile")
        return None
    except Exception as e:
        print(f"[ERROR] Failed to load audio: {e}")
        return None
    
    print(f"    Sample rate: {sr} Hz")
    print(f"    Duration: {len(y)/sr:.2f} s")
    print()
    
    # Run analysis pipeline
    times, spec, band_energy, total_energy = analyze_spectrum(y, sr, CONFIG['n_fft'], CONFIG['hop_size'])
    onset_events = detect_all_onsets(band_energy, total_energy, times, sr, CONFIG['hop_size'])
    bpm, beat_period, confidence = estimate_bpm_acf(total_energy, sr, CONFIG['hop_size'])
    beat_events = track_beats(bpm, beat_period, len(y)/sr, onset_events)
    energy_events, energy_curve = analyze_energy_levels(total_energy, times, sr, CONFIG['hop_size'])
    structure_events = detect_structure_boundaries(spec, times, sr, CONFIG['hop_size'])
    
    all_events = onset_events + beat_events + energy_events + structure_events
    all_events.sort(key=lambda x: x['time'])
    
    rhythm_map = {
        'metadata': {
            'source_file': os.path.basename(audio_path),
            'audio_duration': round(len(y)/sr, 3),
            'sample_rate': sr,
            'bpm': bpm,
            'beat_period': beat_period,
            'beat_confidence': confidence,
            'total_events': len(all_events),
            'event_breakdown': {
                'onsets': len(onset_events),
                'beats': len(beat_events),
                'energy_changes': len(energy_events),
                'structure_changes': len(structure_events)
            }
        },
        'events': all_events,
        'beat_grid': beat_events,
        'energy_curve': {
            'times': [round(float(t), 3) for t in times],
            'values': [round(float(v), 4) for v in energy_curve]
        }
    }
    return rhythm_map


def export_rhythm_map(rhythm_map, output_dir, base_name):
    json_path = os.path.join(output_dir, f"{base_name}_rhythm_map.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(rhythm_map, f, indent=2, ensure_ascii=False)
    print(f"  [OK] JSON: {json_path}")
    return json_path


def export_for_stm32(rhythm_map, output_dir, base_name):
    c_path = os.path.join(output_dir, f"{base_name}_rhythm_map.h")
    events = rhythm_map['events']
    
    hw_events = []
    for e in events:
        if e['type'] == 'beat':
            hw_events.append(e)
        elif e['type'] == 'onset' and e.get('strength', 0) > 0.5:
            hw_events.append(e)
        elif e['type'] in ('energy_level_change', 'structure_change'):
            hw_events.append(e)
    
    lines = []
    lines.append(f"// Rhythm Map for STM32")
    lines.append(f"// Source: {rhythm_map['metadata']['source_file']}")
    lines.append(f"// BPM: {rhythm_map['metadata']['bpm']}")
    lines.append(f"// Total HW events: {len(hw_events)}")
    lines.append("")
    lines.append(f"#define RHYTHM_BPM {int(rhythm_map['metadata']['bpm'])}")
    lines.append(f"#define RHYTHM_EVENT_COUNT {len(hw_events)}")
    lines.append("")
    lines.append("// Event type enum")
    lines.append("#define EVT_BEAT 0")
    lines.append("#define EVT_ONSET 1")
    lines.append("#define EVT_ENERGY_CHANGE 2")
    lines.append("#define EVT_STRUCTURE 3")
    lines.append("")
    lines.append("typedef struct {")
    lines.append("    uint32_t time_ms;")
    lines.append("    uint8_t  event_type;")
    lines.append("    uint8_t  subtype;")
    lines.append("    uint8_t  strength;")
    lines.append("    uint8_t  reserved;")
    lines.append("} RhythmEvent_t;")
    lines.append("")
    lines.append(f"const RhythmEvent_t rhythmEvents[RHYTHM_EVENT_COUNT] = {{")
    
    type_map = {'beat': 0, 'onset': 1, 'energy_level_change': 2, 'structure_change': 3}
    
    for e in hw_events:
        t_ms = int(e['time'] * 1000)
        evt_type = type_map.get(e['type'], 0)
        
        if e['type'] == 'beat':
            subtype = e.get('beat_in_bar', 0)
        elif e['type'] == 'onset':
            band_map = {'sub':0, 'kick':1, 'bass':2, 'low_mid':3, 'mid':4, 'high':5, 'air':6, 'full':7}
            subtype = band_map.get(e.get('band', 'full'), 7)
        elif e['type'] == 'energy_level_change':
            subtype = e.get('to_index', 0)
        else:
            subtype = 0
        
        strength = int(e.get('strength', 0.5) * 100)
        lines.append(f"    {{{t_ms}, {evt_type}, {subtype}, {strength}, 0}},")
    
    lines.append("};")
    
    with open(c_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"  [OK] C Header: {c_path}")
    print(f"       HW events: {len(hw_events)}")
    return c_path


def print_summary(rhythm_map):
    meta = rhythm_map['metadata']
    print(f"\n  Summary:")
    print(f"    BPM: {meta['bpm']}")
    print(f"    Duration: {meta['audio_duration']}s")
    print(f"    Beats: {meta['event_breakdown']['beats']}")
    print(f"    Onsets: {meta['event_breakdown']['onsets']}")
    print(f"    Energy changes: {meta['event_breakdown']['energy_changes']}")
    print(f"    Structure changes: {meta['event_breakdown']['structure_changes']}")


# ============================================
# Main Entry
# ============================================
if __name__ == "__main__":
    print("=" * 60)
    print("Step 1: Rhythm Point Analysis Engine")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Files to analyze: {len(AUDIO_FILES)}")
    
    for audio_path in AUDIO_FILES:
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        
        rhythm_map = analyze_audio_file(audio_path)
        if rhythm_map:
            export_rhythm_map(rhythm_map, OUTPUT_DIR, base_name)
            export_for_stm32(rhythm_map, OUTPUT_DIR, base_name)
            print_summary(rhythm_map)
        else:
            print(f"[SKIP] Failed to analyze: {audio_path}")
    
    print(f"\n{'='*60}")
    print("All tasks completed.")
    print(f"Output files are in: {OUTPUT_DIR}")
    print("Next: Use *_rhythm_map.json for action choreography (Step 2)")
    print("=" * 60)