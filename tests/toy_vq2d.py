"""Toy Ego4D VQ2D annotation for the data and scoring tests."""

import copy


def rt(frames, x=10.0, w=640, h=480):
    """Response track of 30 x 40 boxes at (x, 20) on the given frames."""
    return [{"frame_number": f, "x": x, "y": 20.0, "width": 30.0, "height": 40.0, "original_width": w,
             "original_height": h} for f in frames]


def query_set(frames, valid=True):
    return {"is_valid": valid, "query_frame": frames[-1] + 20, "object_title": "cup",
            "visual_crop": {"frame_number": frames[-1] + 5, "x": 1.0, "y": 2.0, "width": 50.0, "height": 60.0,
                            "original_width": 640, "original_height": 480},
            "response_track": rt(frames)}


TOY = {"version": "1.0", "videos": [
    {"video_uid": "v1", "clips": [
        {"clip_uid": "c1", "annotations": [
            {"query_sets": {"1": query_set([3, 4, 5]), "2": query_set([10, 11], valid=False),
                            "3": query_set([20, 21, 22])}},
            {"query_sets": {"1": query_set([30, 31])}}]}]},
    {"video_uid": "v2", "clips": [
        {"clip_uid": None, "annotations": [{"query_sets": {"1": query_set([7, 8, 9])}}]}]}]}


def toy_annotation():
    """Two clips (one with a null clip uid, as vq_val.json has), one invalid set, two annotations in one clip."""
    return copy.deepcopy(TOY)
