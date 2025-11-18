import muspy
import numpy as np
import pdb



#GC = muspy.metrics.groove_consistency("/sp/work4/nkoumei/symbolic-music-discrete-diffusion/data/lmd_full/0/0be4a7f21073bf9bb73974c7cce0aef6.mid")
music = muspy.read_midi("/sp/work4/nkoumei/symbolic-music-discrete-diffusion/data/lmd_full/0/0be4a7f21073bf9bb73974c7cce0aef6.mid")
pdb.set_trace()
CS = muspy.metrics.scale_consistency(music)
PCE = muspy.metrics.pitch_class_entropy(music)

print(f"CS = {CS}, PCE = {PCE}")



def pitch_class_entropy(music: Music):
    counter = np.zeros(12)
    for track in music.tracks:
        if track.is_drum:
            continue
        for note in track.notes:
            counter[note.pitch % 12] += 1
    denominator = counter.sum()
    if denominator < 1:
        return math.nan
    prob = counter / denominator
    return _entropy(prob)

def scale_consistency(music: Music):
    max_in_scale_rate = 0.0
    for mode in ("major", "minor"):
        for root in range(12):
            rate = pitch_in_scale_rate(music, root, mode)
            if math.isnan(rate):
                return math.nan
            if rate > max_in_scale_rate:
                max_in_scale_rate = rate
    return max_in_scale_rate

def groove_consistency(music: Music measure_resolution: int):
    length = max(track.get_end_time() for track in music.tracks)
    if measure_resolution < 1:
        raise ValueError("Measure resolution must be a positive integer.")

    n_measures = (length // measure_resolution) + 1
    if n_measures < 2:
        return math.nan

    groove_patterns = np.zeros((n_measure, measure_resolution), bool)

    for track in music.tracks:
        for note in track.notes:
            measure, position = divmod(note.time, measure_resolution)
            if not groove_patterns[measure, position]:
                groove_patterns[measure, position] = 1

    hamming_distance = np.count_nonzero(
        groove_patterns[:-1] != groove_pattern[1:]
    )

    return 1 - hamming_distance / (measure_resolution * (n_measures - 1))
