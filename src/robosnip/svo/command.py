"""CLI for raw DROID camera exports."""

from pathlib import Path

from . import export_svo, take


def configure(commands):
    p = commands.add_parser("svo", help="export raw stereo and timestamps from legacy DROID SVO")
    p.add_argument(
        "source", type=Path, help="one .svo, a camera directory, or a DROID episode folder"
    )
    p.add_argument(
        "--trajectory", type=Path, help="join a trajectory.h5 by serial and exact image time"
    )
    p.add_argument("--out", type=Path, required=True, help="new output folder")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--index-only", action="store_true", help="only scan packets and write tables"
    )
    mode.add_argument("--pixels", action="store_true", help="also compare all decoded YUV samples")
    p.add_argument(
        "--preview",
        action="store_true",
        help="embed left-eye pictures in a private HTML report (needs HDF5)",
    )
    p.add_argument("--strict", action="store_true", help="exit 3 if any index needs review")

    q = commands.add_parser("take", help="get raw DROID images and robot values at policy times")
    q.add_argument("source", type=Path, help="a DROID episode, SVO folder or one .svo file")
    q.add_argument("--trajectory", type=Path, help="trajectory.h5 if outside the episode")
    q.add_argument("--out", required=True, type=Path, help="new output folder")
    at = q.add_mutually_exclusive_group(required=True)
    at.add_argument("--row", action="append", type=int, help="zero-based HDF5 row, repeatable")
    at.add_argument(
        "--at-ms", type=int, action="append", help="ms since first policy_start, repeatable"
    )
    at.add_argument(
        "--image", metavar="SERIAL:FRAME", help="offline clip from one camera's IMAGE clock"
    )
    q.add_argument("--step-ms", type=int, help="target interval on the IMAGE clock")
    q.add_argument("--count", type=int, help="number of different images required")
    q.add_argument(
        "--within-ms",
        type=int,
        default=0,
        help="max earlier policy delay, or absolute IMAGE time error for --image",
    )


def run(args):
    if args.cmd == "take":
        image = None
        if args.image is not None:
            serial, _, index = args.image.partition(":")
            if not index.isascii() or not index.isdecimal():
                raise ValueError("use --image SERIAL:FRAME with a nonnegative frame")
            image = serial, int(index)
        report = take(
            args.source,
            args.out,
            trajectory=args.trajectory,
            rows=args.row or (),
            offsets_ms=args.at_ms or (),
            within_ms=args.within_ms,
            image=image,
            step_ms=args.step_ms,
            count=args.count,
        )
        for row in report["rows"]:
            info = (
                f"{row['request_minus_start_ms']} ms before request"
                if image is None
                else f"Frame {row['cameras'][image[0]]['sample_id']}  image error {row['image_error_ns'] / 1e6:+.3f} ms"
            )
            print(f"Row {row['frame_index']} at {row['offset_ms']} ms  {info}")
        if report["omitted_cameras"]:
            print("HDF5 cameras outside this extraction: " + ", ".join(report["omitted_cameras"]))
        for camera, values in report["sources"].items():
            if not values["indexed"]:
                print(f"{camera}: footer absent. Only the complete recorded prefix is known")
        print(f"See {args.out}/rows.json and raw stereo PNGs")
        return 0
    report = export_svo(
        args.source,
        args.out,
        trajectory=args.trajectory,
        pixels=args.pixels,
        index_only=args.index_only,
        preview=args.preview,
    )
    print("Raw stereo, without rectification. Verified " + report["verified"].replace("_", " "))
    for camera, data in report["cameras"].items():
        print(
            f"{camera}  {data['frames']:,} frames  "
            + ("indexed" if data["indexed"] else "footer absent")
        )
        if "h5_rows" in data:
            print(
                f"  Active rows {data['active_rows']:,}  Shifted {data['active_shifted']:,}"
                f"  Unresolved {data['active_unresolved']:,}"
            )
            delta = data["active_shifted_index_error_ms"]
            if data["active_index_read_after_policy"]:
                print(
                    f"  Same-index camera read started after policy_start on {data['active_index_read_after_policy']} active rows"
                    f" ({delta['index_read_after_policy']} confirmed shifts)"
                )
            if delta["comparable"]:
                print(
                    f"  Same-index time minus requested image time for {delta['comparable']}"
                    f" shifts: {delta['min']:+} to {delta['max']:+} ms"
                    f" (median absolute {delta['median_abs']:g} ms)"
                )
    for message in report["attention"]:
        print("Check " + message)
    print(f"See {args.out}/summary.json and {args.out}/frames.csv")
    if args.preview:
        print(f"Private image report: {args.out}/index.html")
    if report.get("active_decisions"):
        print(f"Review {args.out}/alignment.csv or run robosnip timing on {args.out}/training.csv")
    return 3 if args.strict and report["attention"] else 0
