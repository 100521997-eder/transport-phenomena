import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def relative_concentration(measurement, reference):
    if reference == 0:
        raise ValueError("Reference intensity is zero.")
    return 1 - measurement / reference


def roi_mean(gray, roi):
    x, y, width, height = roi
    return np.mean(gray[y:y + height, x:x + width])


def calibrate_scale(point_a, point_b, diameter_cm):
    distance_pixels = np.linalg.norm(np.subtract(point_a, point_b))
    if distance_pixels == 0:
        raise ValueError("Calibration points must be different.")
    return diameter_cm / distance_pixels


def select_calibration_points(frame):
    points = []
    window = "Click two points across the dish diameter (Esc to cancel)"

    def on_click(event, x, y, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_click)
    while len(points) < 2:
        display = frame.copy()
        for point in points:
            cv2.circle(display, point, 5, (0, 0, 255), -1)
        cv2.imshow(window, display)
        if cv2.waitKey(20) & 0xFF == 27:
            raise SystemExit("Scale calibration was cancelled.")
    cv2.destroyWindow(window)
    return points


def load_selection_cache(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as json_file:
        cache = json.load(json_file)
    if not isinstance(cache, dict):
        raise ValueError(f"Selection file must contain a JSON object: {path}")
    return cache


def cached_selection(cache, video_key, mode, frame_size, video_signature):
    video_cache = cache.get(video_key, {})
    if not isinstance(video_cache, dict):
        raise ValueError(f"Invalid video entry in selection cache: {video_key}")
    selection = video_cache.get(mode)
    if selection is not None and not isinstance(selection, dict):
        raise ValueError(f"Invalid {mode} selection in cache for {video_key}")
    if selection is None:
        return None
    if (
        selection.get("frame_size") != frame_size
        or selection.get("video_signature") != video_signature
    ):
        return None
    return selection


def save_selection_cache(path, cache, video_key, mode, selection):
    video_cache = cache.setdefault(video_key, {})
    if not isinstance(video_cache, dict):
        raise ValueError(f"Invalid video entry in selection cache: {video_key}")
    video_cache[mode] = selection
    with path.open("w", encoding="utf-8") as json_file:
        json.dump(cache, json_file, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Measure ink spreading in a video.")
    parser.add_argument("video", nargs="?", default="diffusion_reference.mp4")
    parser.add_argument(
        "--mode",
        choices=("timecourse", "profile"),
        default="timecourse",
        help="Measure fixed regions over time or spatial profiles",
    )
    parser.add_argument("--interval", type=float, default=2.0, help="Sampling interval in seconds")
    parser.add_argument(
        "--injection-time",
        type=float,
        default=0.0,
        help="Video time when ink is injected, in seconds",
    )
    parser.add_argument(
        "--times",
        type=float,
        nargs="+",
        help="Profile times in seconds after injection (at least three)",
    )
    parser.add_argument(
        "--dish-diameter",
        type=float,
        help="Known Petri dish diameter in centimetres for profile mode",
    )
    parser.add_argument("--output", help="Output CSV file (PNG is saved beside it)")
    parser.add_argument(
        "--selection-file",
        default="diffusion_analysis_selections.json",
        help="JSON file for reusing selected regions and scale",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = (
            "concentration_timecourse.csv"
            if args.mode == "timecourse"
            else "concentration_profiles.csv"
        )
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be greater than zero")
    if not math.isfinite(args.injection_time) or args.injection_time < 0:
        parser.error("--injection-time cannot be negative")
    if args.mode == "profile":
        if (
            args.times is None
            or len(args.times) < 3
            or any(t < 0 or not math.isfinite(t) for t in args.times)
        ):
            parser.error("profile mode needs at least three non-negative --times")
        if (
            args.dish_diameter is None
            or not math.isfinite(args.dish_diameter)
            or args.dish_diameter <= 0
        ):
            parser.error("profile mode needs a positive --dish-diameter in cm")

    video = cv2.VideoCapture(args.video)
    if not video.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    try:
        ok, frame = video.read()
        if not ok:
            raise SystemExit("The video contains no readable frames.")

        fps = video.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise SystemExit("Could not determine the video's frame rate.")
        frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise SystemExit("Could not determine the video's frame count.")

        if args.mode == "timecourse":
            start_frame = math.ceil(args.injection_time * fps)
            sample_frames = max(1, round(args.interval * fps))
            if start_frame >= frame_count:
                raise SystemExit(f"No video frame at injection time {args.injection_time:g} s.")
            selection_frame = start_frame + (
                (frame_count - 1 - start_frame) // sample_frames
            ) * sample_frames
        else:
            profile_frames = [
                math.ceil((args.injection_time + elapsed_time) * fps)
                for elapsed_time in args.times
            ]
            if any(frame_number >= frame_count for frame_number in profile_frames):
                raise SystemExit("A requested profile time is beyond the end of the video.")
            selection_frame = max(profile_frames)

        video.set(cv2.CAP_PROP_POS_FRAMES, selection_frame)
        ok, selection_frame_image = video.read()
        if not ok:
            raise SystemExit("Could not read the final analysis frame for region selection.")

        frame_size = [selection_frame_image.shape[1], selection_frame_image.shape[0]]
        video_path = Path(args.video).resolve()
        video_key = str(video_path)
        stat = video_path.stat()
        video_signature = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        cache_path = Path(args.selection_file)
        cache = load_selection_cache(cache_path)
        selection = cached_selection(
            cache, video_key, args.mode, frame_size, video_signature
        )

        if selection is None:
            print("Select regions on the final analysis frame.")
            if args.mode == "timecourse":
                print("Select each region with the mouse, then press Enter or Space.")
                measurement_roi = cv2.selectROI(
                    "Measurement region", selection_frame_image
                )
                reference_roi = cv2.selectROI(
                    "Clear-water reference region", selection_frame_image
                )
                if measurement_roi[2] == 0 or measurement_roi[3] == 0:
                    raise SystemExit("Measurement region selection was cancelled.")
                if reference_roi[2] == 0 or reference_roi[3] == 0:
                    raise SystemExit("Reference region selection was cancelled.")
                selection = {
                    "frame_size": frame_size,
                    "video_signature": video_signature,
                    "measurement_roi": list(measurement_roi),
                    "reference_roi": list(reference_roi),
                }
            else:
                points = select_calibration_points(selection_frame_image)
                scale = calibrate_scale(points[0], points[1], args.dish_diameter)
                print(f"Scale: {scale:.6f} cm/pixel")

                print("Select a narrow strip along the ink path, then press Enter or Space.")
                strip_roi = cv2.selectROI("Ink profile strip", selection_frame_image)
                reference_roi = cv2.selectROI(
                    "Clear-water reference region", selection_frame_image
                )
                if strip_roi[2] == 0 or strip_roi[3] == 0:
                    raise SystemExit("Profile strip selection was cancelled.")
                if reference_roi[2] == 0 or reference_roi[3] == 0:
                    raise SystemExit("Reference region selection was cancelled.")
                selection = {
                    "frame_size": frame_size,
                    "video_signature": video_signature,
                    "calibration_points": [list(point) for point in points],
                    "dish_diameter_cm": args.dish_diameter,
                    "scale_cm_per_pixel": scale,
                    "strip_roi": list(strip_roi),
                    "reference_roi": list(reference_roi),
                }
            save_selection_cache(
                cache_path, cache, video_key, args.mode, selection
            )
        else:
            print("Reusing saved regions and scale.")
            if args.mode == "timecourse":
                measurement_roi = tuple(selection["measurement_roi"])
                reference_roi = tuple(selection["reference_roi"])
            else:
                points = selection["calibration_points"]
                if selection["dish_diameter_cm"] != args.dish_diameter:
                    scale = calibrate_scale(
                        points[0], points[1], args.dish_diameter
                    )
                    selection["dish_diameter_cm"] = args.dish_diameter
                    selection["scale_cm_per_pixel"] = scale
                    save_selection_cache(cache, cache_path, video_key, args.mode, selection)
                else:
                    scale = selection["scale_cm_per_pixel"]
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError("Saved scale must be greater than zero.")
                strip_roi = tuple(selection["strip_roi"])
                reference_roi = tuple(selection["reference_roi"])

        cv2.destroyAllWindows()
        if args.mode == "profile":
            strip_roi = tuple(selection["strip_roi"])
            reference_roi = tuple(selection["reference_roi"])
        output_path = Path(args.output)
        plot_path = output_path.with_suffix(".png")
        csv_rows = []

        if args.mode == "timecourse":
            measurement_roi = tuple(selection["measurement_roi"])
            reference_roi = tuple(selection["reference_roi"])
            video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            ok, frame = video.read()
            if not ok:
                raise SystemExit(f"No video frame at injection time {args.injection_time:g} s.")

            sample_frames = max(1, round(args.interval * fps))
            times, measurements, references, concentrations = [], [], [], []
            frame_number = start_frame
            while ok:
                if (frame_number - start_frame) % sample_frames == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    im = roi_mean(gray, measurement_roi)
                    ir = roi_mean(gray, reference_roi)
                    times.append((frame_number - start_frame) / fps)
                    measurements.append(im)
                    references.append(ir)
                    concentrations.append(relative_concentration(im, ir))

                ok, frame = video.read()
                frame_number += 1

            headers = ["time_s", "Im", "Ir", "C"]
            csv_rows = zip(times, measurements, references, concentrations)
            plt.plot(times, concentrations, marker="o")
            plt.xlabel("Time after ink injection (seconds)")
            plt.ylabel("Relative concentration, C (dimensionless)")
        else:
            profile_rows = []
            for elapsed_time in args.times:
                frame_number = math.ceil((args.injection_time + elapsed_time) * fps)
                video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = video.read()
                if not ok:
                    raise SystemExit(
                        f"No video frame at {elapsed_time:g} s after injection."
                    )

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                x, y, width, height = strip_roi
                strip = gray[y:y + height, x:x + width]
                axis = 0 if width >= height else 1
                measurement_profile = strip.mean(axis=axis)
                ir = roi_mean(gray, reference_roi)
                concentration_profile = relative_concentration(measurement_profile, ir)
                positions = np.arange(measurement_profile.size) * scale

                plt.plot(positions, concentration_profile, label=f"{elapsed_time:g} s")
                profile_rows.extend(
                    (elapsed_time, position, intensity, ir, concentration)
                    for position, intensity, concentration in zip(
                        positions, measurement_profile, concentration_profile
                    )
                )

            headers = ["time_after_injection_s", "position_cm", "Im", "Ir", "C"]
            csv_rows = profile_rows
            plt.xlabel("Position along strip (cm)")
            plt.ylabel("Relative concentration, C (dimensionless)")
            plt.legend(title="Time after injection")
    finally:
        video.release()
        cv2.destroyAllWindows()

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        writer.writerows(csv_rows)

    plt.savefig(plot_path)
    print(f"Saved CSV: {output_path}")
    print(f"Saved plot: {plot_path}")
    plt.show()


if __name__ == "__main__":
    main()