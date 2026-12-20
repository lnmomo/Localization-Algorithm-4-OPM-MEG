"""Build exploratory point-sensor forwards for the OPM handoff cases."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from mne.io.constants import FIFF
from scipy.spatial import ConvexHull

from opm_meg.data.check_opm_inputs import audit
from opm_meg.data.prepare_squid_pairs import head_to_mri


def cortical_envelope(subject, folder):
    """Create an explicitly approximate boundary for a head-model comparison."""
    cortex = np.concatenate([mne.read_surface(subject / "surf" / f"{hemi}.pial.T1",
                                              verbose="ERROR")[0] for hemi in ("lh", "rh")])
    hull = ConvexHull(cortex)
    center = cortex[hull.vertices].mean(axis=0)
    vertices = cortex[hull.vertices] - center
    vertices += 4 * vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    vertices += center
    expanded = ConvexHull(vertices)
    triangles = expanded.simplices.copy()
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    reverse = np.einsum("ij,ij->i", np.cross(b-a, c-a), a-center) < 0
    triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
    local = folder / "envelope" / "bem"
    local.mkdir(parents=True)
    mne.write_surface(local / "inner_skull.surf", vertices, triangles, verbose="ERROR")
    model = mne.make_bem_model("envelope", ico=None, conductivity=.3, subjects_dir=folder,
                               verbose="ERROR")
    bem = mne.make_bem_solution(model, verbose="ERROR")
    return bem, expanded


def build(input_root, coreg, output, case, use_envelope, sensor_offset_mm=0., mindist_mm=0.,
          native_coil=False, transform_path=None):
    patient = input_root / case
    epochs = mne.read_epochs(patient / "opm-spike-epo.fif", preload=False, verbose="ERROR")
    covariance = mne.read_cov(patient / "noise-qc/opm-baseline-cov.fif", verbose="ERROR")
    path = coreg / case / "opm"
    report = json.loads((path / "coreg_summary.json").read_text(encoding="utf-8"))
    subject = Path(report["t1"]).parent.parent
    transform_file = transform_path or path / "opm-candidate-trans.fif"
    transform = head_to_mri(transform_file)
    info = epochs.info.copy()
    if info["dev_head_t"] is None or any(
            ch["coord_frame"] != FIFF.FIFFV_COORD_DEVICE
            or ch["coil_type"] != FIFF.FIFFV_COIL_VV_MAG_T3 for ch in info["chs"]):
        raise ValueError(f"{case}: expected device-frame sensor poses with original coil ID 3024")
    for channel in info["chs"]:
        if not native_coil:
            channel["coil_type"] = FIFF.FIFFV_COIL_POINT_MAGNETOMETER
        channel["loc"][:3] += channel["loc"][9:12] * (sensor_offset_mm / 1000)
    sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info, verbose="ERROR")
    source = mne.setup_source_space(subject.name, spacing="ico3", subjects_dir=subject.parent,
                                   add_dist=False, verbose="ERROR")
    folder = output / case
    folder.mkdir()
    mode, bem, sensor_inside = "sphere", sphere, None
    if use_envelope:
        mode = "envelope-bem"
        bem, hull = cortical_envelope(subject, folder)
        loc = np.array([channel["loc"][:3] for channel in info["chs"]])
        head = mne.transforms.apply_trans(info["dev_head_t"], loc)
        mri = mne.transforms.apply_trans(transform, head) * 1000
        inside = np.all(mri @ hull.equations[:, :3].T + hull.equations[:, 3] <= 0, axis=1)
        sensor_inside = int(inside.sum())
        if sensor_inside:
            raise ValueError(f"{case}: {sensor_inside} sensors inside the conductor envelope")
        # Keep exactly the vertices from the spherical model for a paired sensitivity test.
        spherical = mne.make_forward_solution(info, trans=transform, src=source, bem=sphere,
                                               meg=True, eeg=False, n_jobs=1, verbose="ERROR")
        for src, reference in zip(source, spherical["src"], strict=True):
            src["vertno"] = reference["vertno"].copy()
            src["inuse"] = reference["inuse"].copy()
            src["nuse"] = reference["nuse"]
    forward = mne.make_forward_solution(info, trans=transform, src=source, bem=bem,
                                        meg=True, eeg=False, mindist=mindist_mm,
                                        n_jobs=1, verbose="ERROR")
    coil = "fiff3024" if native_coil else "point"
    filename = folder / f"opm-{coil}-{mode}-fwd.fif"
    mne.write_forward_solution(filename, forward, verbose="ERROR")
    forward = mne.read_forward_solution(filename, verbose="ERROR")
    checks = audit(epochs, covariance, forward)
    if use_envelope and any(not np.array_equal(a["vertno"], b["vertno"])
                            for a, b in zip(forward["src"], spherical["src"], strict=True)):
        raise ValueError(f"{case}: sphere and envelope source vertices differ")
    distances = []
    for src in forward["src"]:
        positions = src["rr"][src["vertno"]]
        distances.extend(np.linalg.norm(positions - sphere["r0"], axis=1))
    (folder / "forward_summary.json").write_text(json.dumps(
        dict(case=case, status="exploratory_unverified_sensor_pose",
             approximation="FIF 3024 coil model" if native_coil else "point magnetometer along local FIF Z",
             sensor_offset_along_local_z_mm=sensor_offset_mm,
             min_source_boundary_distance_mm=mindist_mm,
             mri_registration="candidate", mri_transform=str(transform_file.resolve()), conductor=mode,
             envelope_construction="pial convex hull expanded radially 4 mm" if use_envelope else None,
             sensors_inside_envelope=sensor_inside,
             mne_version=mne.__version__, cortex_grid="individual white surface ico3",
             sphere_origin_head_m=sphere["r0"].tolist(), sphere_radius_m=float(sphere.radius),
             source_radius_max_mm=float(max(distances)) * 1000,
             sources_outside_sphere=int(np.count_nonzero(np.array(distances) > sphere.radius)),
             checks=checks), indent=2, allow_nan=False), encoding="utf-8")
    print(case, checks["sources"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("opm_inputs", "coreg", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cortical-envelope", action="store_true",
                        help="Use an exploratory BEM boundary derived from the pial surfaces")
    parser.add_argument("--sensor-offset-mm", type=float, default=0.,
                        help="Move sensor origins along their recorded local Z axes for sensitivity testing")
    parser.add_argument("--mindist-mm", type=float, default=0.,
                        help="Set minimum source-to-boundary distance for the test grid")
    parser.add_argument("--native-coil", action="store_true",
                        help="Keep the FIF 3024 coil definition for software sensitivity testing")
    parser.add_argument("--transform-root", type=Path,
                        help="Use a replacement registration from each case directory")
    parser.add_argument("--transform-name", default="opm-candidate-trans.fif")
    args = parser.parse_args()
    if not np.isfinite(args.sensor_offset_mm):
        parser.error("--sensor-offset-mm must be finite")
    if not np.isfinite(args.mindist_mm) or args.mindist_mm < 0:
        parser.error("--mindist-mm must be finite and nonnegative")
    args.output.mkdir(parents=True)
    cases = json.loads((args.opm_inputs / "summary.json").read_text(encoding="utf-8"))
    for case in cases:
        transform_path = (args.transform_root / case["case"] / args.transform_name
                          if args.transform_root else None)
        build(args.opm_inputs, args.coreg, args.output, case["case"], args.cortical_envelope,
              args.sensor_offset_mm, args.mindist_mm, args.native_coil, transform_path)


if __name__ == "__main__":
    main()
