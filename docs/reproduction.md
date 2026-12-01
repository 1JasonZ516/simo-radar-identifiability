# Reproduction

## Level 1. Standalone CPU demonstration

Run from the checked-out repository:

    python -m pip install .
    simo-radar --output outputs/quick-start.json
    python -m unittest discover -s tests

The default seed is 4127. Two synthetic scatterers are imaged using 36 transmitter/receiver pairs and 48 native bins. The plane-ranging example supplies synchronized spectra with a known response. The clock calculation sweeps 96 distances on four synthetic baselines. The error analysis sweeps 64 ridge penalties on a two-column model. Each count describes the design of a single worked example.

## Level 2. Controlled numerical studies

    python -m pip install '.[figures]'
    python experiments/render_figures.py --output-dir outputs/figures
    python experiments/sparse_recovery.py

The renderer regenerates the synthetic overview and fidelity figures from the same synthetic model definitions used by the CLI. Small floating-point and rendering differences may occur across scientific Python and font versions. The sparse experiment uses one scene, 12 candidate columns and seed 729. It reports support recovery at an explicit magnitude threshold, coefficient error, solver stopping status, and KKT residual. Scope and denominators are retained in the JSON outputs.

Additional tests cover the RF phase against directly sampled RF, complex and real-stack adjoints, finite mirror/edge geometry, quadrature derivatives, continuous optimization, conditional profiles, structured covariance, sparse inference, and supported numerical refusal. The tests use authored synthetic arrays.

Cite the software and the version you ran using [CITATION.cff](../CITATION.cff). The standalone software is available under the [BSD 3-Clause License](../LICENSE).

## Level 3. Full-scale archived research

The measured study used separate calibration, fixed descriptive evaluation, and full-aperture imaging runs. The large training-side inverse problems used matrix-free blocks and iterative regularization paths on GPU. Access to original observations, labels, measurement geometry files, calibration products, and the formal production runner requires the corresponding custodian. Full-scale results are archived evidence. The large GPU workflows and inherited production configurations depend on sealed resource and observation protocols.

Use the optional GPU extra to access the portable Torch operator on a locally available compatible PyTorch/CUDA installation. The included numerical figures and CPU study have no device dependency. The full-scale research examined continuous fitting, SBL, sparse regularization, multipath, and other research alternatives. TV remains an archived exploratory result that failed its original KKT gate. Training-side held apertures support conditional comparisons.
