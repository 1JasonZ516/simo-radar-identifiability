"""Physical complex propagation and explicit real processing.

Reference arithmetic is complex128/float64. No physical nuisance is estimated here.
The raw positive-digital branch uses exp(+i 2 pi (fs-fd) L/c).
"""
from dataclasses import dataclass
import time
import numpy as np

C0 = 299792458.0
PHASE_ID = 'positive_digital_second_zone_v04'

def real_stack(z):
    z = np.asarray(z).reshape(-1)
    return np.concatenate((z.real, z.imag))

def complex_unstack(x):
    x = np.asarray(x)
    if x.ndim != 1 or x.size % 2 or np.iscomplexobj(x):
        raise ValueError('Expected an even one-dimensional real global stack.')
    n = x.size // 2
    return x[:n] + 1j*x[n:]

def real_design(A):
    A = np.asarray(A)
    if A.ndim != 2: raise ValueError('A matrix is required.')
    return np.block([[A.real, -A.imag], [A.imag, A.real]])

def rf_from_bins(bins, fs_hz=4e9, period_samples=4000):
    b = np.asarray(bins)
    if b.ndim != 1 or not np.issubdtype(b.dtype, np.integer):
        raise ValueError('Original integer digital Fourier bins are required.')
    if fs_hz <= 0 or period_samples <= 0 or np.any(b <= 0) or np.any(b >= period_samples/2):
        raise ValueError('Bins must belong to the strictly positive non-Nyquist branch.')
    if len(np.unique(b)) != len(b): raise ValueError('Duplicate frequency bins.')
    return fs_hz - b.astype(np.float64)*fs_hz/period_samples

def _xyz(x, name):
    a = np.array(x, dtype=np.float64, copy=True)
    if a.ndim!=2 or a.shape[1]!=3 or not np.all(np.isfinite(a)) or len(a)==0:
        raise ValueError(name+' must be a nonempty finite [N,3] array in metres.')
    a.setflags(write=False)
    return a

class PointKernel:
    """Chunked free-space node map; weights define the integration convention.

    Output vector index = measurement * K + frequency. The adjoint contains
    conjugated transfer, amplitude and quadrature weights exactly once.
    """
    def __init__(self, tx_m, rx_m, rf_hz, nodes_m, weights=None, transfer=None,
                 obs_chunk=512, node_chunk=128, dtype=np.complex128):
        self.tx = _xyz(tx_m,'tx'); self.rx = _xyz(rx_m,'rx'); self.nodes = _xyz(nodes_m,'nodes')
        if self.tx.shape != self.rx.shape: raise ValueError('Tx/Rx measurement shapes differ.')
        self.rf = np.array(rf_hz,dtype=np.float64,copy=True)
        if self.rf.ndim!=1 or len(self.rf)==0 or np.any(self.rf<=0) or not np.all(np.isfinite(self.rf)):
            raise ValueError('Positive finite RF frequencies are required.')
        self.rf.setflags(write=False)
        self.M,self.K,self.Q = len(self.tx),len(self.rf),len(self.nodes)
        self.shape = (self.M*self.K,self.Q)
        self.dtype=np.dtype(dtype)
        if self.dtype not in (np.dtype('complex128'),np.dtype('complex64')):
            raise ValueError('Only explicit complex128 or complex64 is supported.')
        self.weights=np.ones(self.Q,dtype=float) if weights is None else np.array(weights,dtype=float,copy=True)
        if self.weights.shape!=(self.Q,) or not np.all(np.isfinite(self.weights)):
            raise ValueError('Finite node weights are required.')
        self.weights.setflags(write=False)
        h = 1.+0j if transfer is None else transfer
        self.transfer=np.array(np.broadcast_to(h,(self.M,self.K)),dtype=self.dtype,copy=True).ravel()
        if not np.all(np.isfinite(self.transfer)): raise ValueError('Nonfinite transfer.')
        self.transfer.setflags(write=False)
        self.obs_chunk=int(obs_chunk); self.node_chunk=int(node_chunk)
        if self.obs_chunk<1 or self.node_chunk<1: raise ValueError('Positive chunk sizes required.')
        self.stats={'forward_calls':0,'adjoint_calls':0,'kernel_evaluations':0,
                    'max_kernel_elements':0,'elapsed_seconds':0.}

    def block(self, ob, nb):
        idx=np.arange(ob.start,ob.stop); m,k=idx//self.K,idx%self.K
        rt=np.linalg.norm(self.nodes[nb][None,:,:]-self.tx[m,None,:],axis=2)
        rr=np.linalg.norm(self.nodes[nb][None,:,:]-self.rx[m,None,:],axis=2)
        if np.any(rt<=0) or np.any(rr<=0):
            raise ValueError('Scatterer coincides with a sensor; spreading model is undefined.')
        phase=(2*np.pi/C0)*self.rf[k,None]*(rt+rr)  # retain FP64 phase even for a complex64 candidate
        a=(self.transfer[ob,None]/(rt*rr))*np.exp(1j*phase)*self.weights[nb][None,:]
        self.stats['kernel_evaluations']+=int(a.size)
        self.stats['max_kernel_elements']=max(self.stats['max_kernel_elements'],int(a.size))
        return a.astype(self.dtype,copy=False)

    def blocks(self):
        for i in range(0,self.shape[0],self.obs_chunk):
            ob=slice(i,min(i+self.obs_chunk,self.shape[0]))
            for j in range(0,self.Q,self.node_chunk):
                yield ob,slice(j,min(j+self.node_chunk,self.Q))

    def forward(self,a):
        a=np.asarray(a,dtype=self.dtype)
        if a.shape!=(self.Q,) or not np.all(np.isfinite(a)): raise ValueError('Invalid coefficient vector.')
        t=time.perf_counter(); out=np.zeros(self.shape[0],dtype=self.dtype)
        for ob,nb in self.blocks(): out[ob]+=self.block(ob,nb)@a[nb]
        self.stats['forward_calls']+=1; self.stats['elapsed_seconds']+=time.perf_counter()-t
        return out

    def adjoint(self,z):
        z=np.asarray(z,dtype=self.dtype)
        if z.shape!=(self.shape[0],) or not np.all(np.isfinite(z)): raise ValueError('Invalid observation vector.')
        t=time.perf_counter(); out=np.zeros(self.Q,dtype=self.dtype)
        for ob,nb in self.blocks(): out[nb]+=self.block(ob,nb).conj().T@z[ob]
        self.stats['adjoint_calls']+=1; self.stats['elapsed_seconds']+=time.perf_counter()-t
        return out

    def dense_reference(self,max_elements=2_000_000):
        if self.shape[0]*self.shape[1]>max_elements:
            raise MemoryError('Dense construction is restricted to small independent references.')
        out=np.empty(self.shape,dtype=self.dtype)
        for ob,nb in self.blocks(): out[ob,nb]=self.block(ob,nb)
        return out

class RealProcessedOperator:
    """B = E R(T A), whose backward operation is B.T on REAL vectors.

    E is a fixed supported real whitener; it is not silently treated as complex.
    T/E can be matrices or objects with shape, forward, adjoint. None is identity.
    """
    def __init__(self,physical,processing=None,real_whitener=None):
        self.physical=physical; self.processing=processing; self.whitener=real_whitener
        n=physical.shape[0]
        if processing is not None:
            if processing.shape[1]!=n: raise ValueError('Processing dimension mismatch.')
            n=processing.shape[0]
        self.n_complex=n
        if real_whitener is not None and real_whitener.shape[1]!=2*n:
            raise ValueError('Whitener must map global real/imaginary coordinates.')
        if real_whitener is not None:
            declared=getattr(real_whitener,'dtype',None)
            if ((declared is not None and np.issubdtype(declared,np.complexfloating))
                    or (not hasattr(real_whitener,'forward') and np.iscomplexobj(real_whitener))):
                raise ValueError('Real whitening requires real coordinates, not a complex matrix.')
        nr=2*n if real_whitener is None else real_whitener.shape[0]
        self.shape=(nr,2*physical.shape[1])

    @staticmethod
    def apply(matrix,x,transpose=False):
        if matrix is None:return x
        if hasattr(matrix,'forward'):
            return matrix.adjoint(x) if transpose else matrix.forward(x)
        return matrix.conj().T@x if transpose else matrix@x

    def process_complex(self,z):
        out=self.apply(self.whitener,real_stack(self.apply(self.processing,z)))
        if np.iscomplexobj(out):raise ValueError('Real whitener returned complex coordinates.')
        return out

    def unprocess_adjoint(self,z):
        out=self.apply(self.whitener,z,True)
        if np.iscomplexobj(out):raise ValueError('Real whitener transpose returned complex coordinates.')
        return self.apply(self.processing,complex_unstack(out),True)

    def forward(self,a_real):
        return self.process_complex(self.physical.forward(complex_unstack(a_real)))

    def adjoint(self,z_real):
        z=np.asarray(z_real)
        if np.iscomplexobj(z) or z.shape!=(self.shape[0],): raise ValueError('Real output vector required.')
        return real_stack(self.physical.adjoint(self.unprocess_adjoint(z)))

@dataclass
class SupportedWhitener:
    matrix: np.ndarray
    null_vectors: np.ndarray
    eigenvalues: np.ndarray
    threshold: float

    @property
    def rank(self): return self.matrix.shape[0]
    @property
    def shape(self): return self.matrix.shape
    def forward(self,x): return self.matrix@x
    def adjoint(self,x): return self.matrix.T@x

    @classmethod
    def from_covariance(cls,C,rtol=1e-12,atol=0.):
        if np.iscomplexobj(C):raise ValueError('Real covariance must be explicitly real, without silent casting.')
        C=np.asarray(C,dtype=float)
        if C.ndim!=2 or C.shape[0]!=C.shape[1] or not np.all(np.isfinite(C)):
            raise ValueError('Finite square real covariance required.')
        if not np.allclose(C,C.T,rtol=rtol,atol=atol): raise ValueError('Covariance is not symmetric.')
        d,U=np.linalg.eigh(C)
        t=max(float(atol),float(rtol)*max(float(np.max(np.abs(d))),1e-300))
        if np.any(d < -t): raise ValueError('Covariance is not positive semidefinite.')
        keep=d>t
        if not np.any(keep): raise ValueError('Covariance has no supported coordinates.')
        return cls(U[:,keep].T/np.sqrt(d[keep])[:,None],U[:,~keep],d[keep],t)

    def check_supported(self,residual,atol=1e-10):
        r=np.asarray(residual,dtype=float)
        if np.linalg.norm(self.null_vectors.T@r)>atol:
            raise ValueError('Residual has a component in a deterministically removed direction.')
