
"""Validate the documented CPU outputs and local documentation targets."""

import json
import re
import sys
import tomllib
from pathlib import Path


def result_rows(result):
    image, ranging = result["image"], result["range"]
    clock, fidelity = result["clock"], result["fidelity"]
    errors = fidelity["same_direction_errors"]
    return "\n".join([
        "| Check | Design | Observed result |",
        "| --- | --- | --- |",
        f"| RF forward/adjoint | {image['measurement_pairs']} Tx/Rx pairs, {image['frequency_bins']} RF bins | Relative discrepancy below $10^{{-12}}$ |",
        f"| 2D backprojection | {image['synthetic_scatterers']} simulated point scatterers | Strongest peak within {image['strongest_peak_error_m'] * 1000:.2f} mm of its simulated location |",
        f"| Synchronized plane profile | True distance {ranging['truth_m']:.3f} m | Interior candidate {ranging['conditional_candidate_m']:.3f} m |",
        f"| Shared-clock sensitivity | {clock['distance_samples']} distances, {clock['aperture_baselines']} baselines | Fitted far-range log–log slope {clock['far_range_log_log_slope']:.4f} |",
        f"| Joint ridge fidelity | {fidelity['support_size']}-column support at $\\lambda={fidelity['scatter_penalty']}$ and $\\mu={fidelity['background_penalty']}$ | Same-direction increment {errors['background_increment']:.2%}, total error {errors['total_error']:.2%}, worst total ratio {fidelity['worst_total_ratio']:.4f} |",
    ])


def check_links(root):
    files = [root / "README.md", root / "CHANGELOG.md", *root.glob("docs/*.md"), *root.glob("paper/*.md")]
    for file in files:
        text = file.read_text(encoding="utf-8")
        text = re.sub(r"\$\$.*?\$\$|\$[^\n$]*\$", "", text, flags=re.S)
        links = re.findall(r"\]\(([^)\s]+)\)", text)
        links.extend(re.findall(r'(?:src|srcset)="([^"\s]+)"', text))
        for link in links:
            if "://" in link or link.startswith("mailto:"):
                continue
            path, _, fragment = link.partition("#")
            target = (file.parent / path).resolve() if path else file
            assert target.is_relative_to(root) and target.is_file(), (file.name, link)
            if fragment:
                headings = re.findall(r"^#{1,6} (.+)$", target.read_text(encoding="utf-8"), re.M)
                anchors = {
                    re.sub(r"[^a-z0-9 _-]", "", heading.lower()).replace(" ", "-")
                    for heading in headings
                }
                assert fragment in anchors, (file.name, link)


def main():
    root = Path(__file__).resolve().parents[1]
    result, sparse = (json.loads(Path(arg).read_text()) for arg in sys.argv[1:3])
    assert result["scope"] == "independent_synthetic"
    assert result["image"]["relative_adjoint_error"] < 1e-12
    assert result["range"]["status"] == "interior_candidate"
    assert result["fidelity"]["certificate_status"] == "certified_on_fixed_support"
    assert result_rows(result) in (root / "README.md").read_text(), "README results differ from the documented rounding."
    assert sparse["recovered_support"] == sparse["true_support"]
    assert sparse["solver_status"]["criterion_met"] and sparse["kkt_residual"] < 1e-8

    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    assert f"\nversion: {version}\n" in (root / "CITATION.cff").read_text()
    assert f"\n## {version}\n" in (root / "CHANGELOG.md").read_text()
    check_links(root)
    print("README outputs, sparse recovery, release metadata and local links verified.")


if __name__ == "__main__":
    main()
