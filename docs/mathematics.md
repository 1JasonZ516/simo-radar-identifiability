# Mathematical formulation

## Near-field measurement model

The point operator maps complex scatterer coefficients to one spectrum per transmitter/receiver pair. It uses metres, seconds, and hertz. The positive digital DFT bins $k$ in the second Nyquist zone have physical frequencies $f_k=f_s-kf_s/N$. A propagation delay $\tau$ contributes $\exp(+2\pi i f_k \tau)$ in those stored coordinates. This sign follows the conjugation of the positive digital branch after RF folding. The bistatic path length is $L=\lVert p-t\rVert+\lVert p-r\rVert$ and the default spreading factor is $1/(\lVert p-t\rVert\lVert p-r\rVert)$.

The point operator applies this model in blocks. The complex adjoint conjugates all complex factors. Real processing and whitening act on the stacked real and imaginary parts and use the corresponding real transpose. Coherent backprojection accumulates contributions over receiver pairs and divides by the diagonal of the weighted normal operator. Spatial grid spacing and physical resolution have separate definitions.

## Range sensitivity after common-clock elimination

For a planar reflector parallel to the array, let $d>0$ be perpendicular range, $b_i$ the bistatic baselines, $s_i=b_i^2$, and $w_i$ normalized nonnegative frequency-sensitivity weights. The path length is $\sqrt{4d^2+s_i}$ and its derivative in delay units is $(2/c)g_i$ with $g_i=(1+s_i/(4d^2))^{-1/2}$.

Here the phase-only model profiles an independent complex amplitude on each receiver. The weights include the effective spectral information after removing constant phase. A shared clock contributes the same delay slope to each receiver. Its range-tangent projection subtracts $\mathbb{E}_w g$, so the retained fraction is

$$
\rho(d)=\frac{\mathrm{Var}_w(g)}{\mathbb{E}_w[g^2]}.
$$

The pairwise identity $\mathrm{Var}_w(g)=\tfrac12\sum_{i,j}w_iw_j(g_i-g_j)^2$ bounds the numerator by the variance of $s$ times the extreme squared slopes of $g(s)$. With $q_i=s_i/(4d^2)$, $V=\mathrm{Var}_w(s)$, and extrema over informative receivers,

$$
\frac{V}{64d^4\mathbb{E}_w[g^2](1+q_{\max})^3}
\ \leq\ \rho(d)\ \leq\
\frac{V}{64d^4\mathbb{E}_w[g^2](1+q_{\min})^3}.
$$

This gives $\lim_{d\to\infty}d^4\rho(d)=V/64$ for fixed weights and baselines. Equal informative baselines give zero retained sensitivity. The bounds describe the local phase derivative under the stated gain and clock model. Absolute time, multipath association, and uncertainty calibration each require separate evidence.

For general real parameters, stack the whitened real and imaginary tangents of the parameters of interest in $J$, and the nuisance tangents in $N$. The projected Gram is $J^T(I-P_N)J$, with $P_N$ the orthogonal projector onto $\mathrm{col}(N)$. The code estimates that subspace by SVD and exposes the rank tolerance. A change in nuisance basis preserves the projection when the span and numerical rank are preserved.

## Schur response error on a held aperture

Let $A_F,B_F$ be scatterer and background bases in fit coordinates, and $A_H,B_H$ their held counterparts. Consider joint ridge estimation with scatterer penalty $\lambda>0$ and background penalty $\mu>0$, taking $A_F x$ as the fit input. Set

$$
Q=A_F^*A_F+\lambda I,\qquad U=A_F^*B_F,\qquad K=Q^{-1}U,\qquad S=B_F^*B_F+\mu I-U^*K.
$$

For the scatterer-only refit, the held response bias is $E_0x=-\lambda A_HQ^{-1}x$. Eliminating the scatterer fit in the joint normal equations gives background coefficients $\lambda S^{-1}K^*x$. The held increment relative to the scatterer-only prediction is $Dx=\lambda (B_H-A_HK)S^{-1}K^*x$. Thus the joint held error is $(E_0+D)x$. Its squared norm includes $2\mathrm{Re}\langle E_0x,Dx\rangle$. Compare all terms on the same $x$, using $\lVert A_Hx\rVert$ as the common denominator.

The [synthetic ridge path](../figures/synthetic-fidelity.svg) holds one coefficient direction fixed. The background increment can stay small while the baseline ridge bias dominates the total error.

### Fixed-support worst-case ratios

For a fixed finite support, take a linear response $R$ and error map $T$. The ratio $\sup_x\lVert Tx\rVert/\lVert Rx\rVert$ is finite exactly when $\ker R\subseteq\ker T$, provided there is at least one informative direction. When $R^*R$ is positive definite, square the ratio and solve the generalized Hermitian eigenproblem for $(T^*T,R^*R)$. An exact common null space can be quotiented out. If $Rz=0$ and $Tz\ne0$, perturb $z$ by a direction with nonzero response to obtain an unbounded ratio.

The implementation checks the numerical denominator spectrum and generalized residual. It reports unresolved near-null directions. Structural examples give exact null-space evidence independently of the floating-point rank test. Adding a ridge to the denominator would change the certificate being evaluated.
